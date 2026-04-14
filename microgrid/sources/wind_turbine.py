"""
Wind Turbine Model — Physics-based PMSG wind turbine simulation
Implements power curve, Weibull wind model, pitch control, PMSG

Standards: IEC 61400-1, IEC 61400-12
Author: Wassim BELAID
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import deque
from scipy import stats


@dataclass
class WindTurbineParams:
    """Wind turbine parameters."""
    name: str = "Wind Turbine 75kW"
    P_rated_kw: float = 75.0         # Rated power (kW)
    v_cutin_ms: float = 3.0          # Cut-in wind speed (m/s)
    v_rated_ms: float = 12.0         # Rated wind speed (m/s)
    v_cutout_ms: float = 25.0        # Cut-out wind speed (m/s)
    rotor_diameter_m: float = 28.0   # Rotor diameter (m)
    hub_height_m: float = 40.0       # Hub height (m)
    Cp_max: float = 0.45             # Max power coefficient
    lambda_opt: float = 7.5          # Optimal tip speed ratio
    rho_air: float = 1.225           # Air density (kg/m³)
    generator_efficiency: float = 0.94
    gearbox_efficiency: float = 0.97
    # PMSG parameters
    poles: int = 48                  # Pole pairs (direct drive)
    n_rated_rpm: float = 30.0        # Rated rotor speed (RPM)
    # Pitch control
    pitch_rate_deg_s: float = 8.0    # Max pitch rate (°/s)
    # Weibull wind parameters (site specific)
    weibull_k: float = 2.0           # Shape factor
    weibull_c_ms: float = 7.5        # Scale factor (m/s)


class PitchController:
    """
    Pitch angle controller for above-rated wind speed.
    PI controller that adjusts blade pitch to limit power.
    """

    def __init__(self, Kp: float = 0.5, Ki: float = 0.1,
                 pitch_rate_max: float = 8.0):
        self.Kp = Kp
        self.Ki = Ki
        self.pitch_rate_max = pitch_rate_max
        self._integral = 0.0
        self._pitch = 0.0         # Current pitch angle (degrees)

    def update(self, P_actual_kw: float, P_rated_kw: float, dt: float) -> float:
        """
        PI pitch control.
        Returns pitch angle (degrees).
        """
        error = P_actual_kw - P_rated_kw  # Positive = over-power

        if error < 0:
            # Below rated — no pitch needed
            self._integral = 0
            target_pitch = 0.0
        else:
            self._integral += error * dt
            self._integral = np.clip(self._integral, 0, 45 / self.Ki)
            target_pitch = self.Kp * error / P_rated_kw * 45 + self.Ki * self._integral

        # Rate limiting
        d_pitch = np.clip(target_pitch - self._pitch, -self.pitch_rate_max * dt,
                         self.pitch_rate_max * dt)
        self._pitch = np.clip(self._pitch + d_pitch, 0.0, 90.0)
        return self._pitch

    @property
    def pitch_angle(self) -> float:
        return self._pitch


class PMSGModel:
    """
    Permanent Magnet Synchronous Generator model.
    Computes electrical output from mechanical torque/speed.
    """

    def __init__(self, params: WindTurbineParams):
        self.p = params
        # PMSG equivalent circuit parameters (simplified)
        self.Rs = 0.02   # Stator resistance (pu)
        self.Ld = 0.8    # d-axis inductance (pu)
        self.Lq = 0.9    # q-axis inductance (pu)
        self.flux_pm = 0.95  # Permanent magnet flux (pu)

    def compute(self, omega_mech_rad_s: float, T_mech_nm: float) -> Dict[str, float]:
        """Compute generator electrical output."""
        omega_elec = omega_mech_rad_s * self.p.poles / 2
        P_mech = T_mech_nm * omega_mech_rad_s

        # Generator losses (simplified)
        P_copper = self.Rs * (T_mech_nm / max(self.flux_pm, 0.01))**2 * 0.01
        P_iron = 0.005 * P_mech
        P_elec = max(0, P_mech - P_copper - P_iron)

        # Frequency output
        f_elec = omega_elec / (2 * np.pi)

        return {
            "P_mechanical_kw": round(P_mech / 1000, 4),
            "P_electrical_kw": round(P_elec / 1000, 4),
            "generator_freq_hz": round(f_elec, 3),
            "copper_loss_kw": round(P_copper / 1000, 4),
            "iron_loss_kw": round(P_iron / 1000, 4),
        }


class WindTurbine:
    """
    Complete physics-based wind turbine model.

    Models:
    - Aerodynamic power extraction (Betz law, Cp-λ curve)
    - Pitch control (PI controller for rated power limiting)
    - PMSG generator (direct drive, no gearbox loss option)
    - Tower shadow and turbulence effects
    - IEC 61400-12 power curve implementation

    Usage:
        wt = WindTurbine(WindTurbineParams())
        state = wt.step(wind_speed_ms=10.0, dt=1.0)
        print(state["power_kw"])
    """

    def __init__(self, params: WindTurbineParams = None):
        self.params = params or WindTurbineParams()
        self.pitch_ctrl = PitchController(pitch_rate_max=params.pitch_rate_deg_s if params else 8.0)
        self.pmsg = PMSGModel(self.params)

        # State
        self.omega_rotor = 0.0        # Rotor angular speed (rad/s)
        self.power_kw = 0.0
        self.pitch_angle = 0.0
        self.Cp = 0.0
        self._t = 0.0
        self._energy_kwh = 0.0
        self._history: deque = deque(maxlen=1440)

        # Rotor inertia
        R = self.params.rotor_diameter_m / 2
        self.J_rotor = 0.5 * 15000 * R**2  # kg·m² (simplified)

    def _cp_lambda_curve(self, lambda_tsr: float, pitch_deg: float) -> float:
        """
        Cp(λ, β) — Power coefficient as function of tip speed ratio and pitch.
        Empirical formula based on standard wind turbine characteristics.
        """
        beta = pitch_deg
        # Betz coefficient calculation
        lambda_i = 1.0 / (1.0 / (lambda_tsr + 0.08 * beta) - 0.035 / (beta**3 + 1))
        Cp = 0.5176 * (116 / lambda_i - 0.4 * beta - 5) * np.exp(-21 / lambda_i) + 0.0068 * lambda_tsr
        return max(0.0, min(Cp, 0.59))  # Betz limit: 0.593

    def _power_from_wind(self, v_ms: float, pitch_deg: float) -> Tuple[float, float]:
        """Aerodynamic power from wind speed."""
        if v_ms < self.params.v_cutin_ms or v_ms >= self.params.v_cutout_ms:
            return 0.0, 0.0

        R = self.params.rotor_diameter_m / 2
        A = np.pi * R**2  # Rotor swept area

        # Optimal tip speed ratio control (below rated)
        omega_opt = self.params.lambda_opt * v_ms / R
        omega_rotor = min(omega_opt, self.omega_rotor if self.omega_rotor > 0 else omega_opt)

        lambda_tsr = omega_rotor * R / max(v_ms, 0.1)
        Cp = self._cp_lambda_curve(lambda_tsr, pitch_deg)
        self.Cp = Cp

        # Aerodynamic power (W)
        P_aero = 0.5 * self.params.rho_air * A * v_ms**3 * Cp
        T_aero = P_aero / max(omega_rotor, 0.01)

        return P_aero, T_aero

    def _turbulence_model(self, v_ms: float, ti: float = 0.12) -> float:
        """Add turbulence (IEC 61400-1 turbulence intensity model)."""
        sigma = ti * v_ms  # Standard deviation
        return v_ms + np.random.normal(0, sigma * 0.3)  # Smoothed turbulence

    def step(self, wind_speed_ms: float, dt: float = 1.0,
             add_turbulence: bool = True) -> Dict[str, float]:
        """
        Advance wind turbine model by dt seconds.

        Args:
            wind_speed_ms: Hub height wind speed (m/s)
            dt: Time step (seconds)
            add_turbulence: Add IEC turbulence model

        Returns:
            State dictionary
        """
        self._t += dt

        # Add turbulence
        if add_turbulence and wind_speed_ms > 0:
            v_eff = self._turbulence_model(wind_speed_ms)
        else:
            v_eff = wind_speed_ms

        v_eff = max(0, v_eff)

        # Check cut-in / cut-out
        if v_eff < self.params.v_cutin_ms or v_eff >= self.params.v_cutout_ms:
            self.power_kw = 0.0
            self.Cp = 0.0
            state = {
                "power_kw": 0.0, "wind_speed_ms": round(v_eff, 2),
                "pitch_angle_deg": self.pitch_angle, "Cp": 0.0,
                "omega_rpm": 0.0, "status": "stopped",
                "energy_kwh": self._energy_kwh,
                "P_aero_kw": 0.0, "generator_freq_hz": 0.0,
            }
            self._history.append(state)
            return state

        # Aerodynamic power
        P_aero_w, T_aero = self._power_from_wind(v_eff, self.pitch_angle)

        # Drivetrain dynamics: J × dω/dt = T_aero - T_generator
        omega_n = self.params.lambda_opt * v_eff / (self.params.rotor_diameter_m / 2)
        # Simplified: track optimal speed
        self.omega_rotor += (omega_n - self.omega_rotor) * 0.1 * dt

        P_mech_w = T_aero * self.omega_rotor if self.omega_rotor > 0 else P_aero_w

        # Generator losses
        P_gen_w = P_mech_w * self.params.generator_efficiency * self.params.gearbox_efficiency
        P_kw = P_gen_w / 1000.0

        # Pitch control (limit to rated power)
        P_rated = self.params.P_rated_kw
        self.pitch_angle = self.pitch_ctrl.update(P_kw, P_rated, dt)

        # Apply pitch effect on power
        if self.pitch_angle > 0:
            pitch_factor = np.cos(np.radians(self.pitch_angle)) ** 2
            P_kw = min(P_kw * pitch_factor, P_rated)
        else:
            P_kw = min(P_kw, P_rated)

        self.power_kw = max(0.0, P_kw)

        # PMSG output
        omega_elec = self.omega_rotor * self.params.poles / 2
        f_grid = omega_elec / (2 * np.pi)

        # Energy
        self._energy_kwh += self.power_kw * dt / 3600

        # Operating status
        if v_eff < self.params.v_rated_ms:
            status = "partial_load"
        else:
            status = "rated"

        state = {
            "power_kw": round(self.power_kw, 4),
            "wind_speed_ms": round(v_eff, 3),
            "wind_speed_nominal_ms": round(wind_speed_ms, 2),
            "pitch_angle_deg": round(self.pitch_angle, 2),
            "Cp": round(self.Cp, 4),
            "omega_rpm": round(self.omega_rotor * 60 / (2 * np.pi), 2),
            "P_aero_kw": round(P_aero_w / 1000, 4),
            "generator_freq_hz": round(f_grid, 2),
            "energy_kwh": round(self._energy_kwh, 3),
            "status": status,
        }
        self._history.append(state)
        return state

    @property
    def energy_kwh(self) -> float:
        return round(self._energy_kwh, 3)

    @property
    def capacity_factor(self) -> float:
        if not self._history:
            return 0.0
        actual = sum(h["power_kw"] for h in self._history)
        maximum = self.params.P_rated_kw * len(self._history)
        return actual / max(maximum, 1e-6)

    @property
    def history(self) -> List[Dict]:
        return list(self._history)

    def generate_wind_profile(self, hours: int = 24, dt_min: float = 1.0) -> List[float]:
        """
        Generate realistic wind speed profile using Weibull distribution + temporal correlation.
        """
        k = self.params.weibull_k
        c = self.params.weibull_c_ms
        n = int(hours * 60 / dt_min)

        # Weibull samples
        wind = np.random.weibull(k, n) * c

        # Add temporal correlation (AR(1) process)
        ar_coeff = 0.95
        wind_corr = np.zeros(n)
        wind_corr[0] = wind[0]
        for i in range(1, n):
            wind_corr[i] = ar_coeff * wind_corr[i-1] + (1 - ar_coeff) * wind[i]

        # Add diurnal pattern (wind stronger in afternoon)
        t = np.linspace(0, hours * 2 * np.pi / 24, n)
        diurnal = 1.0 + 0.2 * np.sin(t - np.pi / 4)

        return list(np.maximum(0, wind_corr * diurnal))

