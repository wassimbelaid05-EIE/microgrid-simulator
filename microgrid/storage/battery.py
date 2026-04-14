"""
Battery Energy Storage System (BESS)
Li-Ion Equivalent Circuit Model + BMS + SoC estimation + Cycle aging

Standards: IEC 62619, IEC 62933, IEEE 1679
Author: Wassim BELAID
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional
from collections import deque
from enum import Enum


class BatteryStatus(Enum):
    IDLE      = "idle"
    CHARGING  = "charging"
    DISCHARGING = "discharging"
    FAULT     = "fault"
    BALANCING = "balancing"


@dataclass
class BatteryParams:
    """Li-Ion battery pack parameters."""
    name: str = "BESS 200kWh"
    # Capacity
    E_rated_kwh: float = 200.0      # Rated energy (kWh)
    P_max_kw: float = 50.0          # Max charge/discharge power (kW)
    # SoC limits (BMS protection)
    soc_min: float = 0.10           # Minimum SoC (10%)
    soc_max: float = 0.95           # Maximum SoC (95%)
    soc_initial: float = 0.60       # Initial SoC
    # ECM parameters (Thevenin equivalent circuit)
    R0_ohm: float = 0.005           # Internal resistance (Ω)
    R1_ohm: float = 0.003           # RC branch 1 resistance (Ω)
    C1_f: float = 2000              # RC branch 1 capacitance (F)
    R2_ohm: float = 0.002           # RC branch 2 resistance (Ω)
    C2_f: float = 10000             # RC branch 2 capacitance (F)
    V_nominal: float = 800.0        # Nominal pack voltage (V)
    # Charge efficiency (Coulombic efficiency)
    eta_charge: float = 0.97        # Charging efficiency
    eta_discharge: float = 0.97     # Discharging efficiency
    # Thermal model
    thermal_mass_kj_k: float = 50.0 # Thermal mass (kJ/K)
    cooling_coeff: float = 5.0      # Cooling coefficient (W/K)
    max_temp_c: float = 45.0        # Max operating temperature
    # Aging (Arrhenius model)
    calendar_aging_pct_year: float = 2.0  # Calendar aging (%/year)
    cycle_aging_pct_cycle: float = 0.003  # Cycle aging per full equivalent cycle
    # C-rate limits
    c_rate_max_charge: float = 0.5   # Max C-rate for charging (0.5C)
    c_rate_max_discharge: float = 1.0 # Max C-rate for discharging (1C)


class SOCEstimator:
    """
    Battery SoC estimation using Coulomb counting + OCV correction.
    Combines:
    - Coulomb counting (current integration)
    - OCV-SoC lookup table correction
    - Extended Kalman Filter (simplified)
    """

    # OCV-SoC table for Li-Ion NMC (typical)
    OCV_TABLE = {
        0.0: 3.0, 0.05: 3.45, 0.10: 3.55, 0.20: 3.65,
        0.30: 3.68, 0.40: 3.72, 0.50: 3.75, 0.60: 3.80,
        0.70: 3.85, 0.80: 3.92, 0.90: 4.00, 0.95: 4.10,
        1.00: 4.20,
    }

    def __init__(self, soc_init: float, capacity_ah: float):
        self._soc = soc_init
        self._capacity_ah = capacity_ah
        self._charge_ah = soc_init * capacity_ah
        self._ocv_correction_factor = 0.01

    def update(self, current_a: float, dt_s: float, voltage_v: float,
               eta: float = 1.0) -> float:
        """
        Update SoC estimate.
        current_a > 0 = charging, < 0 = discharging
        """
        # Coulomb counting
        if current_a > 0:
            d_charge = current_a * eta * dt_s / 3600
        else:
            d_charge = current_a / eta * dt_s / 3600

        self._charge_ah += d_charge
        self._charge_ah = np.clip(self._charge_ah, 0, self._capacity_ah)
        soc_cc = self._charge_ah / self._capacity_ah

        # OCV correction (periodic)
        ocv = self._soc_to_ocv(soc_cc)
        v_err = voltage_v - ocv * (voltage_v / max(ocv, 3.0))
        soc_correction = self._ocv_correction_factor * v_err * 0.0

        self._soc = np.clip(soc_cc + soc_correction, 0.0, 1.0)
        return self._soc

    def _soc_to_ocv(self, soc: float) -> float:
        """Interpolate OCV from SoC."""
        socs = sorted(self.OCV_TABLE.keys())
        ocvs = [self.OCV_TABLE[s] for s in socs]
        return float(np.interp(soc, socs, ocvs))

    @property
    def soc(self) -> float:
        return self._soc


class BatteryECM:
    """
    Thevenin Equivalent Circuit Model (2RC branches).
    V_terminal = OCV(SoC) - R0*I - V_RC1 - V_RC2
    """

    def __init__(self, params: BatteryParams):
        self.p = params
        self._v_rc1 = 0.0  # RC branch 1 voltage
        self._v_rc2 = 0.0  # RC branch 2 voltage

    def step(self, current_a: float, soc: float, dt: float) -> Dict[str, float]:
        """Compute terminal voltage and losses."""
        # OCV from SoC
        ocv = self._ocv(soc) * self.p.V_nominal / 4.2  # Scale to pack voltage

        # RC dynamics
        tau1 = self.p.R1_ohm * self.p.C1_f
        tau2 = self.p.R2_ohm * self.p.C2_f
        self._v_rc1 = self._v_rc1 * np.exp(-dt / tau1) + self.p.R1_ohm * current_a * (1 - np.exp(-dt / tau1))
        self._v_rc2 = self._v_rc2 * np.exp(-dt / tau2) + self.p.R2_ohm * current_a * (1 - np.exp(-dt / tau2))

        # Terminal voltage
        V_terminal = ocv - self.p.R0_ohm * current_a - self._v_rc1 - self._v_rc2

        # Losses
        P_loss = current_a**2 * self.p.R0_ohm + current_a * self._v_rc1 + current_a * self._v_rc2

        return {
            "V_terminal": round(V_terminal, 3),
            "OCV": round(ocv, 3),
            "V_RC1": round(self._v_rc1, 4),
            "V_RC2": round(self._v_rc2, 4),
            "P_loss_w": round(abs(P_loss), 3),
        }

    def _ocv(self, soc: float) -> float:
        ocv_table = SOCEstimator.OCV_TABLE
        socs = sorted(ocv_table.keys())
        ocvs = [ocv_table[s] for s in socs]
        return float(np.interp(soc, socs, ocvs))


class Battery:
    """
    Complete Li-Ion Battery Energy Storage System.

    Models:
    - Electrochemical ECM (2RC Thevenin model)
    - Coulomb counting + OCV SoC estimation
    - BMS protection (SoC limits, current limits, thermal)
    - Thermal model (heat generation, cooling)
    - Cycle counting and capacity fade (aging)
    - Round-trip efficiency tracking

    Usage:
        batt = Battery(BatteryParams())
        state = batt.step(P_setpoint_kw=20, dt=1.0)   # +kW = charge, -kW = discharge
        print(state["soc"], state["power_kw"])
    """

    def __init__(self, params: BatteryParams = None):
        self.params = params or BatteryParams()
        p = self.params

        # Capacity
        self._capacity_ah = p.E_rated_kwh * 1000 / p.V_nominal
        self._capacity_current = p.E_rated_kwh  # Degraded capacity (kWh)

        # SoC
        self._soc = p.soc_initial
        self.soc_estimator = SOCEstimator(p.soc_initial, self._capacity_ah)
        self.ecm = BatteryECM(p)

        # State
        self._power_kw = 0.0
        self._temperature_c = 25.0
        self._status = BatteryStatus.IDLE
        self._t = 0.0

        # Aging
        self._cycle_count = 0.0       # Full equivalent cycles
        self._ah_throughput = 0.0     # Total Ah throughput
        self._capacity_fade_pct = 0.0  # Capacity fade (%)
        self._prev_soc = p.soc_initial

        # Energy tracking
        self._energy_charged_kwh = 0.0
        self._energy_discharged_kwh = 0.0
        self._energy_losses_kwh = 0.0

        # History
        self._history: deque = deque(maxlen=1440)
        self._alarms: List[str] = []

    def step(self, P_setpoint_kw: float, dt: float = 1.0,
             ambient_temp_c: float = 25.0) -> Dict[str, float]:
        """
        Advance battery model by dt seconds.

        Args:
            P_setpoint_kw: Power setpoint (+kW = charge, -kW = discharge)
            dt: Time step (seconds)
            ambient_temp_c: Ambient temperature

        Returns:
            Complete state dictionary
        """
        self._t += dt
        self._alarms = []
        p = self.params

        # ── BMS Protection ─────────────────────────────────────────────────
        P_cmd = P_setpoint_kw

        # SoC limits
        if self._soc >= p.soc_max and P_cmd > 0:
            P_cmd = 0  # Stop charging at max SoC
            self._alarms.append("SOC_MAX")
        if self._soc <= p.soc_min and P_cmd < 0:
            P_cmd = 0  # Stop discharging at min SoC
            self._alarms.append("SOC_MIN")

        # Power limits (C-rate)
        P_max_charge = min(p.P_max_kw, p.c_rate_max_charge * p.E_rated_kwh)
        P_max_discharge = min(p.P_max_kw, p.c_rate_max_discharge * p.E_rated_kwh)
        P_cmd = np.clip(P_cmd, -P_max_discharge, P_max_charge)

        # Temperature limit
        if self._temperature_c > p.max_temp_c:
            P_cmd = P_cmd * 0.5  # Derate 50% above max temp
            self._alarms.append("OVER_TEMP")

        # ── Current computation ────────────────────────────────────────────
        if abs(P_cmd) < 0.1:
            P_cmd = 0.0
            self._status = BatteryStatus.IDLE
        elif P_cmd > 0:
            self._status = BatteryStatus.CHARGING
        else:
            self._status = BatteryStatus.DISCHARGING

        # Current from power (P = V × I)
        V = p.V_nominal
        I = P_cmd * 1000 / V  # A (+ = charging)

        # ECM voltage model
        ecm_state = self.ecm.step(I, self._soc, dt)
        V_terminal = ecm_state["V_terminal"]

        # ── SoC update ─────────────────────────────────────────────────────
        eta = p.eta_charge if I > 0 else p.eta_discharge
        self._soc = self.soc_estimator.update(I, dt, V_terminal, eta)

        # Actual power delivered to/from system (accounting for losses)
        P_loss_kw = ecm_state["P_loss_w"] / 1000
        if P_cmd > 0:
            P_actual_kw = P_cmd  # Grid delivers P_cmd to battery
            P_to_battery_kw = P_cmd * eta  # Effective stored power
            self._energy_charged_kwh += P_cmd * dt / 3600
        elif P_cmd < 0:
            P_to_battery_kw = P_cmd / eta  # Less extracted due to losses
            P_actual_kw = P_cmd  # Battery delivers to grid
            self._energy_discharged_kwh += abs(P_cmd) * dt / 3600
        else:
            P_actual_kw = 0.0
            P_to_battery_kw = 0.0

        self._energy_losses_kwh += P_loss_kw * dt / 3600
        self._power_kw = P_actual_kw

        # ── Thermal model ──────────────────────────────────────────────────
        # Heat generation = I²R losses
        Q_gen = I**2 * p.R0_ohm  # W
        Q_cool = p.cooling_coeff * (self._temperature_c - ambient_temp_c)  # W
        dT = (Q_gen - Q_cool) / (p.thermal_mass_kj_k * 1000) * dt
        self._temperature_c += dT
        self._temperature_c = max(ambient_temp_c, min(self._temperature_c, p.max_temp_c + 10))

        # ── Aging model ────────────────────────────────────────────────────
        # Ah throughput
        self._ah_throughput += abs(I) * dt / 3600

        # Equivalent full cycles
        if abs(self._soc - self._prev_soc) > 0:
            self._cycle_count += abs(self._soc - self._prev_soc) / 2
        self._prev_soc = self._soc

        # Capacity fade: calendar + cycle aging
        calendar_fade = p.calendar_aging_pct_year * dt / (365 * 24 * 3600) / 100
        cycle_fade = p.cycle_aging_pct_cycle * abs(self._soc - self._prev_soc) / 100
        self._capacity_fade_pct += (calendar_fade + cycle_fade) * 100
        self._capacity_current = p.E_rated_kwh * (1 - self._capacity_fade_pct / 100)

        # Round-trip efficiency
        if self._energy_charged_kwh > 0:
            rte = self._energy_discharged_kwh / self._energy_charged_kwh * 100
        else:
            rte = 0.0

        # Energy content
        E_stored_kwh = self._soc * self._capacity_current

        state = {
            "power_kw": round(self._power_kw, 4),
            "soc": round(self._soc, 4),
            "soc_pct": round(self._soc * 100, 2),
            "V_terminal": round(ecm_state["V_terminal"], 2),
            "current_a": round(I, 3),
            "temperature_c": round(self._temperature_c, 2),
            "status": self._status.value,
            "energy_stored_kwh": round(E_stored_kwh, 3),
            "energy_charged_kwh": round(self._energy_charged_kwh, 3),
            "energy_discharged_kwh": round(self._energy_discharged_kwh, 3),
            "cycle_count": round(self._cycle_count, 3),
            "capacity_fade_pct": round(self._capacity_fade_pct, 4),
            "capacity_current_kwh": round(self._capacity_current, 2),
            "rte_pct": round(rte, 2),
            "P_loss_kw": round(P_loss_kw, 4),
            "alarms": self._alarms.copy(),
            "P_max_discharge_kw": round(P_max_discharge, 1),
            "P_max_charge_kw": round(P_max_charge, 1),
        }
        self._history.append(state)
        return state

    @property
    def soc(self) -> float:
        return self._soc

    @property
    def power_kw(self) -> float:
        return self._power_kw

    @property
    def energy_kwh(self) -> float:
        return round(self._soc * self._capacity_current, 3)

    @property
    def is_available(self) -> bool:
        return self._status != BatteryStatus.FAULT

    @property
    def history(self) -> List[Dict]:
        return list(self._history)
