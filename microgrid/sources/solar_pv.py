"""
Solar PV Model — Physics-based photovoltaic simulation
Implements Sandia PV Array Performance Model + MPPT P&O algorithm

Standards: IEC 61724, IEC 61853
Author: Wassim BELAID
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from collections import deque


@dataclass
class PVModuleParams:
    """Sandia PV module parameters (from Sandia database)."""
    name: str = "Generic 400W Mono"
    # STC parameters (Standard Test Conditions: 1000 W/m², 25°C)
    P_mp0: float = 400.0       # Peak power at STC (W)
    V_mp0: float = 37.2        # Voltage at max power (V)
    I_mp0: float = 10.75       # Current at max power (A)
    V_oc0: float = 45.8        # Open circuit voltage (V)
    I_sc0: float = 11.42       # Short circuit current (A)
    # Temperature coefficients
    alpha_Isc: float = 0.0005  # %/°C — current temp coeff
    beta_Voc: float = -0.0028  # %/°C — voltage temp coeff
    gamma_Pmp: float = -0.0035 # %/°C — power temp coeff
    # Module thermal params
    NOCT: float = 45.0         # Normal Operating Cell Temperature (°C)
    # Module physical
    area_m2: float = 1.95      # Module area
    n_cells: int = 96          # Number of cells


@dataclass
class PVArrayParams:
    """PV Array configuration."""
    name: str = "Solar PV Array"
    module: PVModuleParams = field(default_factory=PVModuleParams)
    n_strings: int = 10        # Strings in parallel
    n_series: int = 2          # Modules in series per string
    inverter_efficiency: float = 0.97
    cable_loss: float = 0.02
    soiling_factor: float = 0.97   # 3% soiling losses
    shading_factor: float = 0.98   # 2% shading losses
    mismatch_factor: float = 0.98  # 2% mismatch losses
    P_rated_kw: float = 100.0      # Array rated power kWp


class MPPTController:
    """
    Maximum Power Point Tracker — Perturb & Observe Algorithm.

    Steps through voltage perturbations to find the MPP.
    Implements incremental conductance check for faster convergence.
    """

    def __init__(self, v_step: float = 0.5, period_s: float = 0.1):
        self.v_step = v_step          # Perturbation step (V)
        self.period = period_s
        self._v_ref = 37.0            # Reference voltage
        self._p_prev = 0.0
        self._v_prev = 37.0
        self._direction = 1           # +1 or -1

    def update(self, v_measured: float, p_measured: float) -> float:
        """
        P&O MPPT update.
        Returns new voltage reference for converter.
        """
        dp = p_measured - self._p_prev
        dv = v_measured - self._v_prev

        if abs(dp) < 0.1:
            return self._v_ref  # At MPP

        if dp > 0:
            if dv > 0:
                self._direction = 1   # Increase voltage
            else:
                self._direction = -1  # Decrease voltage
        else:
            if dv > 0:
                self._direction = -1
            else:
                self._direction = 1

        self._v_ref += self._direction * self.v_step
        self._v_ref = np.clip(self._v_ref, 10.0, 50.0)

        self._p_prev = p_measured
        self._v_prev = v_measured
        return self._v_ref


class SolarPV:
    """
    Physics-based Solar PV model using Sandia Array Performance Model.

    Models:
    - Irradiance-dependent current generation
    - Temperature derating (cell temperature from NOCT model)
    - MPPT P&O control
    - Inverter efficiency curve
    - Soiling, shading, mismatch, cable losses

    Usage:
        pv = SolarPV(PVArrayParams())
        state = pv.step(irradiance_wm2=800, ambient_temp_c=30, wind_speed=3)
        print(state["power_ac_kw"])
    """

    def __init__(self, params: PVArrayParams = None):
        self.params = params or PVArrayParams()
        self.mppt = MPPTController()
        self._t = 0.0
        self._energy_kwh = 0.0
        self._history: deque = deque(maxlen=1440)  # 24h at 1min intervals

        # State
        self.power_dc_kw = 0.0
        self.power_ac_kw = 0.0
        self.cell_temp_c = 25.0
        self.v_mpp = self.params.module.V_mp0
        self.efficiency = 0.0

    def _cell_temperature(self, irradiance: float, ambient_c: float, wind_ms: float) -> float:
        """
        NOCT cell temperature model (IEC 61215).
        T_cell = T_ambient + (NOCT - 20) / 800 × G
        """
        noct = self.params.module.NOCT
        T_cell = ambient_c + (noct - 20.0) / 800.0 * irradiance
        # Wind cooling correction
        T_cell -= wind_ms * 0.5  # ~0.5°C per m/s wind cooling
        return max(ambient_c, T_cell)

    def _sandia_model(self, irradiance: float, cell_temp: float) -> Dict[str, float]:
        """
        Sandia PV Array Performance Model.
        Computes Imp, Vmp, Isc, Voc as functions of G and T.
        """
        m = self.params.module
        G = irradiance
        G0 = 1000.0  # STC irradiance
        dT = cell_temp - 25.0  # Temperature difference from STC

        if G <= 0:
            return {"Isc": 0, "Imp": 0, "Voc": 0, "Vmp": 0, "Pmp": 0}

        # Sandia model equations
        Isc = m.I_sc0 * (G / G0) * (1 + m.alpha_Isc * dT)
        Imp = m.I_mp0 * (G / G0) * (1 + 0.0004 * dT)
        Voc = m.V_oc0 * (1 + m.beta_Voc * dT) + 0.04 * np.log(G / G0 + 1e-6)
        Vmp = m.V_mp0 * (1 + m.beta_Voc * dT * 0.85) + 0.026 * np.log(G / G0 + 1e-6)
        Pmp = m.P_mp0 * (G / G0) * (1 + m.gamma_Pmp * dT)

        return {"Isc": Isc, "Imp": Imp, "Voc": Voc, "Vmp": Vmp, "Pmp": max(0, Pmp)}

    def _inverter_efficiency(self, P_dc_kw: float) -> float:
        """
        Inverter efficiency curve (European efficiency model).
        η = f(P_dc/P_rated) — parabolic approximation
        """
        P_rated = self.params.P_rated_kw
        if P_rated <= 0 or P_dc_kw <= 0:
            return 0.0

        loading = P_dc_kw / P_rated
        # European efficiency curve approximation
        eta = self.params.inverter_efficiency * (
            1 - 0.03 * np.exp(-3 * loading) - 0.005 * loading**2
        )
        return max(0.0, min(1.0, eta))

    def step(self, irradiance_wm2: float, ambient_temp_c: float = 25.0,
             wind_speed_ms: float = 2.0, dt: float = 60.0) -> Dict[str, float]:
        """
        Advance PV model by dt seconds.

        Args:
            irradiance_wm2: Global horizontal irradiance (W/m²)
            ambient_temp_c: Ambient temperature (°C)
            wind_speed_ms: Wind speed for cooling (m/s)
            dt: Time step (seconds)

        Returns:
            State dictionary with all computed values
        """
        self._t += dt

        # 1. Cell temperature
        self.cell_temp_c = self._cell_temperature(irradiance_wm2, ambient_temp_c, wind_speed_ms)

        # 2. Module parameters at current conditions
        params_now = self._sandia_model(irradiance_wm2, self.cell_temp_c)

        # 3. Array output (n_strings × n_series)
        n_s = self.params.n_series
        n_p = self.params.n_strings
        P_array_w = params_now["Pmp"] * n_s * n_p  # Total DC power (W)

        # 4. MPPT update
        v_array = params_now["Vmp"] * n_s
        self.v_mpp = self.mppt.update(v_array, P_array_w)

        # 5. System losses
        losses_factor = (
            self.params.soiling_factor *
            self.params.shading_factor *
            self.params.mismatch_factor *
            (1 - self.params.cable_loss)
        )

        self.power_dc_kw = P_array_w * losses_factor / 1000.0

        # 6. Inverter AC output
        inv_eta = self._inverter_efficiency(self.power_dc_kw)
        self.power_ac_kw = self.power_dc_kw * inv_eta

        # 7. Overall efficiency
        P_irradiance = irradiance_wm2 * self.params.module.area_m2 * n_s * n_p / 1000
        self.efficiency = self.power_ac_kw / max(P_irradiance, 0.001) * 100

        # 8. Energy accumulation
        self._energy_kwh += self.power_ac_kw * dt / 3600

        state = {
            "power_dc_kw": round(self.power_dc_kw, 4),
            "power_ac_kw": round(self.power_ac_kw, 4),
            "irradiance_wm2": round(irradiance_wm2, 2),
            "cell_temp_c": round(self.cell_temp_c, 2),
            "ambient_temp_c": round(ambient_temp_c, 2),
            "v_mpp": round(self.v_mpp, 2),
            "efficiency_pct": round(self.efficiency, 2),
            "inverter_eta": round(inv_eta * 100, 2),
            "energy_kwh": round(self._energy_kwh, 4),
            "isc": round(params_now["Isc"] * self.params.n_strings, 3),
            "voc": round(params_now["Voc"] * self.params.n_series, 3),
            "losses_factor": round(losses_factor * 100, 2),
        }
        self._history.append(state)
        return state

    @property
    def energy_kwh(self) -> float:
        return round(self._energy_kwh, 3)

    @property
    def history(self) -> List[Dict]:
        return list(self._history)

    def capacity_factor(self) -> float:
        """Capacity factor = actual energy / maximum possible energy."""
        if not self._history:
            return 0.0
        actual = sum(h["power_ac_kw"] for h in self._history)
        maximum = self.params.P_rated_kw * len(self._history)
        return actual / max(maximum, 1e-6)
