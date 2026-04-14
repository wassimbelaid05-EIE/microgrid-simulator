"""
MicroGrid Simulation Orchestrator
Integrates all components into a real-time simulation.

Author: Wassim BELAID
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import deque
from datetime import datetime, timedelta

from microgrid.sources.solar_pv import SolarPV, PVArrayParams
from microgrid.sources.wind_turbine import WindTurbine, WindTurbineParams
from microgrid.sources.diesel_generator import DieselGenerator, DieselGensetParams
from microgrid.storage.battery import Battery, BatteryParams
from microgrid.protection.islanding_detection import IslandingDetectionSystem, IslandingDetectionParams
from optimization.dispatch import OptimalDispatch, DispatchParams
from data.profiles import MicrogridProfiles


@dataclass
class GridState:
    """Complete microgrid state snapshot."""
    timestamp: datetime
    t_sim_s: float

    # Power flows (kW)
    P_solar_kw: float = 0.0
    P_wind_kw: float = 0.0
    P_diesel_kw: float = 0.0
    P_battery_kw: float = 0.0   # + = charging
    P_load_kw: float = 0.0
    P_loadshed_kw: float = 0.0
    P_curtail_kw: float = 0.0
    P_net_balance_kw: float = 0.0

    # Renewable fraction
    renewable_fraction_pct: float = 0.0

    # Battery state
    soc_pct: float = 60.0
    battery_status: str = "idle"

    # Generator state
    diesel_status: str = "off"
    fuel_consumption_lh: float = 0.0
    fuel_total_liters: float = 0.0
    co2_total_kg: float = 0.0

    # Grid parameters
    frequency_hz: float = 50.0
    voltage_pu: float = 1.0

    # Protection
    islanding_detected: bool = False
    rocof_hz_s: float = 0.0
    alarms: List[str] = field(default_factory=list)

    # Costs
    dispatch_cost_eur: float = 0.0
    cumulative_cost_eur: float = 0.0

    # Irradiance and wind
    irradiance_wm2: float = 0.0
    wind_speed_ms: float = 0.0

    def to_dict(self) -> dict:
        d = {}
        for k, v in self.__dataclass_fields__.items():
            val = getattr(self, k)
            if isinstance(val, datetime):
                val = val.isoformat()
            d[k] = val
        return d


class MicroGridSimulator:
    """
    Complete isolated MicroGrid simulation.

    Components:
    - Solar PV: 100 kWp (Sandia model + MPPT)
    - Wind Turbine: 75 kW (PMSG + pitch control)
    - Diesel Generator: 80 kW (Willans line + emissions)
    - Battery BESS: 200 kWh / 50 kW (ECM + BMS + aging)
    - Optimal Dispatch: LP/MILP (SciPy)
    - Islanding Detection: ROCOF + Vector Shift + SFS
    - Load profiles: Industrial + residential mix

    Usage:
        sim = MicroGridSimulator()
        sim.start()
        state = sim.step()  # advance 1 tick
        df = sim.get_history_df()
    """

    DT_SIM = 1.0  # Simulation time step (seconds)
    DT_DISPATCH = 60.0  # Dispatch interval (seconds)

    def __init__(self, season: str = "summer", month: int = 6):
        # Initialize components
        self.solar = SolarPV(PVArrayParams(P_rated_kw=100.0))
        self.wind = WindTurbine(WindTurbineParams(P_rated_kw=75.0))
        self.diesel = DieselGenerator(DieselGensetParams(P_rated_kw=80.0))
        self.battery = Battery(BatteryParams(E_rated_kwh=200.0, P_max_kw=50.0))
        self.islanding = IslandingDetectionSystem(IslandingDetectionParams())
        self.dispatch = OptimalDispatch(DispatchParams())
        self.profiles = MicrogridProfiles()

        # Generate 24h profiles
        self._profiles = self.profiles.generate(month=month, season=season)
        self._n_profile_points = len(self._profiles["time_h"])
        self._profile_dt_h = 24 / self._n_profile_points

        # Simulation state
        self._t = 0.0
        self._tick = 0
        self._dispatch_tick = 0
        self._running = False
        self._islanded = False  # Grid connection status
        self._cumulative_cost = 0.0
        self._start_time = datetime.now()

        # Current dispatch setpoints
        self._dispatch_result = None
        self._P_diesel_setpoint = 0.0
        self._P_battery_setpoint = 0.0

        # History
        self._history: deque = deque(maxlen=2000)
        self._current_state: Optional[GridState] = None

        # Frequency/voltage simulation (simplified droop model)
        self._frequency = 50.0
        self._voltage_pu = 1.0
        self._phase_deg = 0.0

    def start(self):
        """Start the microgrid."""
        self._running = True

    def stop(self):
        self._running = False
        self.diesel.emergency_stop()

    def inject_islanding(self, duration_s: float = 10.0):
        """Simulate grid disconnection (islanding) event."""
        self._islanded = True

    def reconnect_grid(self):
        """Reconnect to main grid."""
        self._islanded = False
        self.islanding.reset_trips()

    def _get_profile_values(self) -> Tuple[float, float, float]:
        """Get current profile values (interpolated)."""
        t_h = (self._t / 3600) % 24
        idx = t_h / self._profile_dt_h
        idx_int = int(idx) % self._n_profile_points
        idx_next = (idx_int + 1) % self._n_profile_points
        frac = idx - int(idx)

        def interp(key):
            v0 = self._profiles[key][idx_int]
            v1 = self._profiles[key][idx_next]
            return v0 + frac * (v1 - v0)

        return (interp("irradiance_wm2"), interp("wind_speed_ms"), interp("load_kw"))

    def _simulate_frequency(self, P_imbalance_kw: float, dt: float) -> float:
        """
        Simulate grid frequency using swing equation.
        Δf = -f₀/(2H×S_rated) × P_imbalance × dt
        """
        H = 3.0       # Inertia constant (seconds)
        S_rated = 200  # System rating (kW)
        f0 = 50.0

        if self._islanded:
            # In island mode: frequency deviation driven by power imbalance
            df = -f0 / (2 * H * S_rated) * P_imbalance_kw * dt
            self._frequency += df
            # Governor droop: frequency recovers with diesel response
            droop_recovery = (50.0 - self._frequency) * 0.1 * dt
            self._frequency += droop_recovery
        else:
            # Grid-connected: frequency = 50 Hz (stiff grid)
            self._frequency = 50.0 + np.random.normal(0, 0.01)

        # Simulate phase accumulation
        self._phase_deg += (self._frequency - 50.0) * 360 * dt
        self._phase_deg = self._phase_deg % 360

        return self._frequency

    def _simulate_voltage(self, P_balance_kw: float) -> float:
        """Simplified voltage magnitude estimation."""
        if self._islanded:
            # Voltage drops with power imbalance
            V_droop = 1.0 - 0.002 * P_balance_kw / 100
            self._voltage_pu += (V_droop - self._voltage_pu) * 0.05
        else:
            self._voltage_pu = 1.0 + np.random.normal(0, 0.005)

        return np.clip(self._voltage_pu, 0.7, 1.2)

    def step(self, dt: float = None) -> GridState:
        """
        Advance simulation by one time step.
        Returns complete GridState.
        """
        if dt is None:
            dt = self.DT_SIM

        self._t += dt
        self._tick += 1

        now = self._start_time + timedelta(seconds=self._t)

        # ── Get weather and load data ──────────────────────────────────────
        irradiance, wind_speed, P_load = self._get_profile_values()

        # ── Run optimal dispatch (every DT_DISPATCH seconds) ───────────────
        if self._tick % int(self.DT_DISPATCH / dt) == 0 or self._dispatch_result is None:
            self._dispatch_tick += 1
            dr = self.dispatch.solve(
                P_solar_avail_kw=self.solar.power_ac_kw,
                P_wind_avail_kw=self.wind.power_kw,
                P_load_kw=P_load,
                SoC=self.battery.soc,
                P_diesel_prev_kw=self.diesel.power_kw,
                diesel_on=self.diesel.is_running,
                dt_s=self.DT_DISPATCH,
            )
            self._dispatch_result = dr
            self._P_diesel_setpoint = dr.P_diesel_kw
            self._P_battery_setpoint = dr.P_battery_kw

            # Start/stop diesel based on dispatch
            if dr.diesel_on and not self.diesel.is_running:
                self.diesel.start()
            elif not dr.diesel_on and self.diesel.is_running:
                self.diesel.stop()

            self._cumulative_cost += dr.total_cost_eur

        # ── Step physics models ────────────────────────────────────────────
        solar_state = self.solar.step(irradiance, 28.0, wind_speed, dt)
        wind_state = self.wind.step(wind_speed, dt)
        diesel_state = self.diesel.step(self._P_diesel_setpoint, dt)
        battery_state = self.battery.step(self._P_battery_setpoint, dt)

        # ── Power balance ──────────────────────────────────────────────────
        P_gen = (solar_state["power_ac_kw"] + wind_state["power_kw"] +
                 diesel_state["power_kw"])
        P_bat_net = -battery_state["power_kw"]  # - = discharge (supply)
        P_supply = P_gen + P_bat_net
        P_shed = self._dispatch_result.P_loadshed_kw if self._dispatch_result else 0
        P_balance = P_supply - (P_load - P_shed)

        # ── Frequency & voltage simulation ────────────────────────────────
        freq = self._simulate_frequency(P_balance, dt)
        volt = self._simulate_voltage(P_balance)

        # ── Islanding detection ────────────────────────────────────────────
        isl_result = self.islanding.update(freq, volt, self._phase_deg, dt)

        # ── Renewable fraction ─────────────────────────────────────────────
        P_ren = solar_state["power_ac_kw"] + wind_state["power_kw"]
        P_total = max(P_supply, 0.001)
        ren_frac = min(100, P_ren / P_total * 100)

        # ── Alarms ────────────────────────────────────────────────────────
        alarms = []
        if isl_result["trip_command"]:
            alarms.append(f"ISLANDING: {isl_result['trip_cause']}")
        if battery_state.get("alarms"):
            alarms.extend(battery_state["alarms"])
        if diesel_state.get("maintenance_needed"):
            alarms.append("DIESEL: Maintenance required")
        if P_shed > 1.0:
            alarms.append(f"LOAD_SHED: {P_shed:.1f} kW")
        if freq < 49.0 or freq > 51.0:
            alarms.append(f"FREQ: {freq:.2f} Hz")

        # ── Build state ────────────────────────────────────────────────────
        state = GridState(
            timestamp=now,
            t_sim_s=round(self._t, 1),
            P_solar_kw=round(solar_state["power_ac_kw"], 3),
            P_wind_kw=round(wind_state["power_kw"], 3),
            P_diesel_kw=round(diesel_state["power_kw"], 3),
            P_battery_kw=round(battery_state["power_kw"], 3),
            P_load_kw=round(P_load, 3),
            P_loadshed_kw=round(P_shed, 3),
            P_curtail_kw=round(self._dispatch_result.P_curtail_solar_kw +
                               self._dispatch_result.P_curtail_wind_kw
                               if self._dispatch_result else 0, 3),
            P_net_balance_kw=round(P_balance, 4),
            renewable_fraction_pct=round(ren_frac, 1),
            soc_pct=round(battery_state["soc_pct"], 2),
            battery_status=battery_state["status"],
            diesel_status=diesel_state["status"],
            fuel_consumption_lh=round(diesel_state["fuel_consumption_lh"], 4),
            fuel_total_liters=round(diesel_state["fuel_total_liters"], 3),
            co2_total_kg=round(diesel_state["co2_total_kg"], 3),
            frequency_hz=round(freq, 4),
            voltage_pu=round(volt, 4),
            islanding_detected=isl_result["trip_command"],
            rocof_hz_s=round(isl_result["rocof_hz_s"], 4),
            alarms=alarms,
            dispatch_cost_eur=round(
                self._dispatch_result.total_cost_eur if self._dispatch_result else 0, 4),
            cumulative_cost_eur=round(self._cumulative_cost, 3),
            irradiance_wm2=round(irradiance, 2),
            wind_speed_ms=round(wind_speed, 2),
        )

        self._current_state = state
        self._history.append(state)
        return state

    def get_history_df(self, n: int = 500) -> pd.DataFrame:
        states = list(self._history)[-n:]
        if not states:
            return pd.DataFrame()
        return pd.DataFrame([s.to_dict() for s in states])

    def get_24h_forecast(self) -> Dict:
        """Return the 24h profile data for planning display."""
        return self._profiles

    @property
    def current_state(self) -> Optional[GridState]:
        return self._current_state

    @property
    def dispatch_kpis(self) -> Dict:
        return self.dispatch.get_kpis()

    def get_component_status(self) -> Dict:
        s = self._current_state
        if not s:
            return {}
        return {
            "solar": {"power_kw": s.P_solar_kw, "irradiance": s.irradiance_wm2},
            "wind": {"power_kw": s.P_wind_kw, "wind_speed": s.wind_speed_ms},
            "diesel": {"power_kw": s.P_diesel_kw, "status": s.diesel_status,
                      "fuel_lh": s.fuel_consumption_lh},
            "battery": {"power_kw": s.P_battery_kw, "soc_pct": s.soc_pct,
                       "status": s.battery_status},
            "grid": {"frequency_hz": s.frequency_hz, "voltage_pu": s.voltage_pu,
                    "islanding": s.islanding_detected},
        }
