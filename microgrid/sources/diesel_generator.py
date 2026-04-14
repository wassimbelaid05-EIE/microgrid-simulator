"""
Diesel Generator Model — Physics-based diesel genset simulation
Implements Willans line fuel consumption, emission model, startup/shutdown

Standards: ISO 8528, IEC 60034
Author: Wassim BELAID
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional
from collections import deque
from enum import Enum


class GensetStatus(Enum):
    OFF      = "off"
    STARTING = "starting"
    RUNNING  = "running"
    STOPPING = "stopping"
    FAULT    = "fault"


@dataclass
class DieselGensetParams:
    """Diesel generator parameters."""
    name: str = "Diesel Genset 80kW"
    P_rated_kw: float = 80.0        # Rated power (kW)
    P_min_kw: float = 20.0          # Minimum stable power (25% load)
    cos_phi: float = 0.8            # Power factor
    voltage_v: float = 400.0        # Output voltage (V)
    frequency_hz: float = 50.0      # Output frequency (Hz)
    # Fuel consumption (Willans line: FC = a + b×P)
    fc_a_l_h: float = 2.5           # No-load fuel consumption (L/h)
    fc_b_l_kwh: float = 0.27        # Specific fuel consumption slope (L/kWh)
    # Startup/Shutdown
    startup_time_s: float = 30.0    # Time to reach stable operation
    shutdown_time_s: float = 15.0   # Cooldown time
    startup_fuel_l: float = 0.5     # Extra fuel for startup
    min_run_time_min: float = 15.0  # Minimum run time (avoid short cycling)
    # Emissions (g/kWh at rated load)
    co2_g_l: float = 2640           # CO2 per liter of diesel
    nox_g_kwh: float = 7.0          # NOx emission factor
    soot_g_kwh: float = 0.3         # Particulate matter
    # Maintenance
    oil_change_hours: float = 250   # Oil change interval
    major_overhaul_hours: float = 10000  # Major overhaul
    # Costs
    fuel_cost_eur_l: float = 1.45   # Diesel price (€/L)
    startup_cost_eur: float = 2.0   # Startup wear cost (€)


class DieselGenerator:
    """
    Physics-based diesel generator model.

    Models:
    - Willans line fuel consumption (FC = a + b×P)
    - State machine: OFF → STARTING → RUNNING → STOPPING
    - Emission model (CO2, NOx, particulates)
    - Ramp rate limiting (dP/dt constraints)
    - Minimum load constraint (avoid wet stacking)
    - Maintenance tracking (run hours, oil changes)
    - Economic model (fuel cost, startup cost)

    Usage:
        gen = DieselGenerator(DieselGensetParams())
        gen.start()
        state = gen.step(P_setpoint_kw=60, dt=1.0)
        print(state["power_kw"], state["fuel_consumption_lh"])
    """

    # Ramp rate: 10% of rated power per second
    RAMP_RATE_KW_S = 8.0  # kW/s

    def __init__(self, params: DieselGensetParams = None):
        self.params = params or DieselGensetParams()
        self._status = GensetStatus.OFF
        self._power_kw = 0.0
        self._setpoint_kw = 0.0
        self._t = 0.0
        self._run_hours = 0.0
        self._total_fuel_liters = 0.0
        self._startup_timer = 0.0
        self._shutdown_timer = 0.0
        self._run_timer_min = 0.0
        self._n_starts = 0
        self._history: deque = deque(maxlen=1440)

        # Accumulators
        self._energy_kwh = 0.0
        self._co2_kg = 0.0
        self._nox_g = 0.0
        self._fuel_cost_eur = 0.0

    def start(self) -> bool:
        """Command genset to start."""
        if self._status == GensetStatus.OFF:
            self._status = GensetStatus.STARTING
            self._startup_timer = 0.0
            self._n_starts += 1
            self._fuel_cost_eur += self.params.startup_cost_eur
            return True
        return False

    def stop(self) -> bool:
        """Command genset to stop (respects min run time)."""
        if self._status == GensetStatus.RUNNING:
            if self._run_timer_min >= self.params.min_run_time_min:
                self._status = GensetStatus.STOPPING
                self._shutdown_timer = 0.0
                return True
        return False

    def emergency_stop(self):
        """Emergency stop — immediate."""
        self._status = GensetStatus.OFF
        self._power_kw = 0.0

    def step(self, P_setpoint_kw: float, dt: float = 1.0) -> Dict[str, float]:
        """
        Advance genset by dt seconds.

        Args:
            P_setpoint_kw: Power setpoint from EMS (kW)
            dt: Time step (seconds)

        Returns:
            State dictionary
        """
        self._t += dt
        self._setpoint_kw = P_setpoint_kw

        # ── State machine ──────────────────────────────────────────────────
        if self._status == GensetStatus.STARTING:
            self._startup_timer += dt
            # Linear ramp up during startup
            startup_progress = self._startup_timer / self.params.startup_time_s
            if startup_progress >= 1.0:
                self._status = GensetStatus.RUNNING
                self._run_timer_min = 0.0
            else:
                # During startup: consume fuel but deliver no power
                self._total_fuel_liters += self.params.fc_a_l_h * dt / 3600
                state = self._build_state(0.0, "starting")
                self._history.append(state)
                return state

        elif self._status == GensetStatus.STOPPING:
            self._shutdown_timer += dt
            if self._shutdown_timer >= self.params.shutdown_time_s:
                self._status = GensetStatus.OFF
                self._power_kw = 0.0
            state = self._build_state(0.0, "stopping")
            self._history.append(state)
            return state

        elif self._status == GensetStatus.OFF:
            state = self._build_state(0.0, "off")
            self._history.append(state)
            return state

        # ── Running state ──────────────────────────────────────────────────
        if self._status == GensetStatus.RUNNING:
            self._run_timer_min += dt / 60

            # Clamp setpoint to limits
            P_target = np.clip(
                P_setpoint_kw,
                self.params.P_min_kw,
                self.params.P_rated_kw
            )

            # Ramp rate limiting
            dP_max = self.RAMP_RATE_KW_S * dt
            dP = np.clip(P_target - self._power_kw, -dP_max, dP_max)
            self._power_kw += dP
            self._power_kw = np.clip(self._power_kw, 0, self.params.P_rated_kw)

            # Fuel consumption — Willans line: FC(L/h) = a + b × P(kW)
            fc_l_h = self.params.fc_a_l_h + self.params.fc_b_l_kwh * self._power_kw
            fc_l = fc_l_h * dt / 3600
            self._total_fuel_liters += fc_l

            # Emissions
            co2_kg = fc_l * self.params.co2_g_l / 1000
            nox_g = self._power_kw * self.params.nox_g_kwh * dt / 3600
            soot_g = self._power_kw * self.params.soot_g_kwh * dt / 3600
            self._co2_kg += co2_kg
            self._nox_g += nox_g

            # Energy
            self._energy_kwh += self._power_kw * dt / 3600
            self._run_hours += dt / 3600

            # Fuel cost
            self._fuel_cost_eur += fc_l * self.params.fuel_cost_eur_l

            # Loading fraction
            load_pct = self._power_kw / self.params.P_rated_kw * 100

            # Specific fuel consumption (g/kWh) — Brake Specific Fuel Consumption
            diesel_density = 0.835  # kg/L
            bsfc = (fc_l_h * diesel_density * 1000 /
                    max(self._power_kw, 0.01)) if self._power_kw > 0 else 0
            # BSFC in g/kWh (typical diesel: 220-280 g/kWh at rated)

            # Maintenance warnings
            maintenance_needed = self._run_hours >= self.params.oil_change_hours

            state = self._build_state(self._power_kw, "running")
            state.update({
                "fuel_consumption_lh": round(fc_l_h, 4),
                "fuel_total_liters": round(self._total_fuel_liters, 3),
                "load_pct": round(load_pct, 1),
                "co2_kg_h": round(co2_kg * 3600 / dt, 4),
                "co2_total_kg": round(self._co2_kg, 3),
                "nox_g_h": round(nox_g * 3600 / dt, 4),
                "bsfc_g_kwh": round(bsfc, 1),
                "run_hours": round(self._run_hours, 3),
                "fuel_cost_eur": round(self._fuel_cost_eur, 3),
                "maintenance_needed": maintenance_needed,
                "efficiency_pct": round(
                    self._power_kw / max(fc_l_h * 9.96, 0.01) * 100, 2
                ),  # Diesel heating value: ~9.96 kWh/L
            })
            self._history.append(state)
            return state

        state = self._build_state(0.0, self._status.value)
        self._history.append(state)
        return state

    def _build_state(self, power_kw: float, status_str: str) -> Dict:
        return {
            "power_kw": round(power_kw, 4),
            "status": status_str,
            "setpoint_kw": round(self._setpoint_kw, 2),
            "fuel_consumption_lh": 0.0,
            "fuel_total_liters": round(self._total_fuel_liters, 3),
            "load_pct": round(power_kw / self.params.P_rated_kw * 100, 1),
            "co2_kg_h": 0.0,
            "co2_total_kg": round(self._co2_kg, 3),
            "nox_g_h": 0.0,
            "bsfc_g_kwh": 0.0,
            "run_hours": round(self._run_hours, 3),
            "fuel_cost_eur": round(self._fuel_cost_eur, 3),
            "maintenance_needed": False,
            "efficiency_pct": 0.0,
            "n_starts": self._n_starts,
        }

    @property
    def is_running(self) -> bool:
        return self._status == GensetStatus.RUNNING

    @property
    def is_available(self) -> bool:
        return self._status in (GensetStatus.RUNNING, GensetStatus.OFF)

    @property
    def status(self) -> str:
        return self._status.value

    @property
    def power_kw(self) -> float:
        return self._power_kw

    @property
    def energy_kwh(self) -> float:
        return round(self._energy_kwh, 3)

    @property
    def total_fuel_liters(self) -> float:
        return round(self._total_fuel_liters, 3)

    @property
    def co2_total_kg(self) -> float:
        return round(self._co2_kg, 3)

    @property
    def history(self) -> List[Dict]:
        return list(self._history)
