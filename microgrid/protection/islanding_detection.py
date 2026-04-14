"""
Islanding Detection System
Implements ROCOF, Vector Shift, Sandia Frequency Shift (SFS) algorithms

Standards: IEEE 1547, VDE-AR-N 4105, IEC 62116
Author: Wassim BELAID
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from collections import deque
from enum import Enum


class GridEvent(Enum):
    NORMAL         = "normal"
    ISLANDING      = "islanding"
    FREQUENCY_TRIP = "frequency_trip"
    VOLTAGE_TRIP   = "voltage_trip"
    ROCOF_TRIP     = "rocof_trip"
    VECTOR_SHIFT   = "vector_shift"


@dataclass
class IslandingDetectionParams:
    """Islanding detection parameters per IEEE 1547 / VDE-AR-N 4105."""
    # ROCOF (Rate of Change of Frequency)
    rocof_threshold_hz_s: float = 1.0    # Hz/s — IEEE 1547 default
    rocof_window_cycles: int = 5         # Number of cycles for ROCOF calculation

    # Vector Shift
    vector_shift_threshold_deg: float = 6.0   # degrees — VDE default

    # Sandia Frequency Shift (SFS) — Active method
    sfs_cf: float = 0.05              # Chopping fraction
    sfs_ki: float = 2.0               # Integral gain

    # Under/Overvoltage (IEEE 1547 Table 1)
    v_min_pu: float = 0.88            # 88% → trip in 2s
    v_max_pu: float = 1.10            # 110% → trip in 1s
    v_min_fast_pu: float = 0.50       # 50% → trip in 160ms

    # Under/Overfrequency (IEEE 1547 Table 2)
    f_min_hz: float = 49.0            # Hz → trip in 0.16s
    f_max_hz: float = 51.0            # Hz → trip in 0.16s
    f_nom_hz: float = 50.0

    # Nominal values
    v_nom_pu: float = 1.0
    v_nom_v: float = 400.0


class ROCOFDetector:
    """
    Rate of Change of Frequency detector.

    ROCOF = Δf / Δt (Hz/s)
    Trips when |ROCOF| > threshold.

    IEEE 1547: 1.0 Hz/s typical threshold.
    Issue: May false-trip during normal grid disturbances.
    """

    def __init__(self, threshold: float = 1.0, window_cycles: int = 5,
                 f_nom: float = 50.0):
        self.threshold = threshold
        self.window = window_cycles
        self.f_nom = f_nom
        self._freq_history: deque = deque(maxlen=window_cycles * 2)
        self._rocof = 0.0
        self._trip = False

    def update(self, frequency_hz: float, dt: float) -> Tuple[bool, float]:
        """
        Update ROCOF estimate.
        Returns (is_tripped, rocof_hz_s)
        """
        self._freq_history.append(frequency_hz)

        if len(self._freq_history) < 3:
            return False, 0.0

        # Least squares linear fit for ROCOF estimation
        y = np.array(list(self._freq_history))
        x = np.arange(len(y)) * dt
        if len(x) > 1:
            A = np.vstack([x, np.ones(len(x))]).T
            slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
            self._rocof = slope
        else:
            self._rocof = 0.0

        self._trip = abs(self._rocof) > self.threshold
        return self._trip, round(self._rocof, 4)

    @property
    def rocof(self) -> float:
        return self._rocof


class VectorShiftDetector:
    """
    Vector Shift (Phase Jump) detector.

    Detects abrupt change in voltage phase angle.
    More sensitive than ROCOF for sudden islanding events.

    VDE-AR-N 4105: threshold typically 6°.
    """

    def __init__(self, threshold_deg: float = 6.0):
        self.threshold = threshold_deg
        self._prev_phase = 0.0
        self._phase_jump = 0.0
        self._trip = False

    def update(self, voltage_phase_deg: float) -> Tuple[bool, float]:
        """
        Compute phase jump.
        Returns (is_tripped, phase_jump_deg)
        """
        # Unwrap phase
        self._phase_jump = voltage_phase_deg - self._prev_phase
        # Normalize to [-180, 180]
        while self._phase_jump > 180:
            self._phase_jump -= 360
        while self._phase_jump < -180:
            self._phase_jump += 360

        self._trip = abs(self._phase_jump) > self.threshold
        self._prev_phase = voltage_phase_deg
        return self._trip, round(self._phase_jump, 3)


class SandiaFrequencyShift:
    """
    Sandia Frequency Shift (SFS) — Active islanding detection.

    Actively destabilizes the resonant frequency of an island
    by shifting the inverter output frequency as a function of
    measured frequency deviation.

    Has zero Non-Detection Zone (NDZ).
    """

    def __init__(self, cf: float = 0.05, ki: float = 2.0, f_nom: float = 50.0):
        self.cf = cf      # Chopping fraction
        self.ki = ki      # Integral gain
        self.f_nom = f_nom
        self._omega_shift = 0.0
        self._integral = 0.0
        self._islanding_confirmed = False

    def update(self, frequency_hz: float, dt: float) -> Tuple[bool, float]:
        """
        Compute frequency shift perturbation.
        Returns (islanding_detected, frequency_perturbation_hz)
        """
        f_err = frequency_hz - self.f_nom

        # Positive feedback: amplify frequency deviation
        self._integral += f_err * dt
        self._omega_shift = self.cf * f_err + self.ki * self._integral

        # Islanding confirmed when frequency deviation grows beyond bounds
        freq_perturbed = frequency_hz + self._omega_shift
        self._islanding_confirmed = abs(freq_perturbed - self.f_nom) > 1.5

        return self._islanding_confirmed, round(self._omega_shift, 4)


class IslandingDetectionSystem:
    """
    Multi-algorithm islanding detection system.
    Combines ROCOF + Vector Shift + SFS for robust detection.

    Ensemble decision: trip if any 2 of 3 algorithms agree.

    Also monitors:
    - Under/Overvoltage (IEEE 1547 Table 1)
    - Under/Overfrequency (IEEE 1547 Table 2)
    - Power quality metrics

    Usage:
        ids = IslandingDetectionSystem()
        result = ids.update(frequency=50.1, voltage_pu=1.0, phase_deg=0, dt=0.02)
        if result["trip_command"]:
            disconnect_inverter()
    """

    def __init__(self, params: IslandingDetectionParams = None):
        self.params = params or IslandingDetectionParams()
        p = self.params

        self.rocof = ROCOFDetector(p.rocof_threshold_hz_s, p.rocof_window_cycles, p.f_nom_hz)
        self.vector_shift = VectorShiftDetector(p.vector_shift_threshold_deg)
        self.sfs = SandiaFrequencyShift(p.sfs_cf, p.sfs_ki, p.f_nom_hz)

        self._trip_command = False
        self._trip_cause = GridEvent.NORMAL
        self._trip_time = 0.0
        self._t = 0.0
        self._islanding_start: Optional[float] = None

        self._frequency_hz = p.f_nom_hz
        self._voltage_pu = p.v_nom_pu

        self._history: deque = deque(maxlen=1000)
        self._event_log: List[Dict] = []

        # Trip timers (IEEE 1547 intentional delay)
        self._uv_timer = 0.0
        self._ov_timer = 0.0
        self._uf_timer = 0.0
        self._of_timer = 0.0

    def update(self, frequency_hz: float, voltage_pu: float,
               phase_deg: float, dt: float = 0.02) -> Dict:
        """
        Run all islanding detection algorithms.

        Args:
            frequency_hz: Grid frequency (Hz)
            voltage_pu: Grid voltage magnitude (pu)
            phase_deg: Grid voltage phase angle (°)
            dt: Time step (seconds, default 20ms = 1 cycle at 50Hz)

        Returns:
            Detection result dictionary
        """
        self._t += dt
        self._frequency_hz = frequency_hz
        self._voltage_pu = voltage_pu

        trip_command = False
        trip_cause = GridEvent.NORMAL
        votes = []

        # ── 1. ROCOF Detection ─────────────────────────────────────────────
        rocof_trip, rocof_val = self.rocof.update(frequency_hz, dt)
        if rocof_trip:
            votes.append(("ROCOF", rocof_val))

        # ── 2. Vector Shift Detection ──────────────────────────────────────
        vs_trip, vs_val = self.vector_shift.update(phase_deg)
        if vs_trip:
            votes.append(("VectorShift", vs_val))

        # ── 3. SFS Active Detection ────────────────────────────────────────
        sfs_trip, sfs_shift = self.sfs.update(frequency_hz, dt)
        if sfs_trip:
            votes.append(("SFS", sfs_shift))

        # ── Ensemble decision: 2 of 3 algorithms ──────────────────────────
        if len(votes) >= 2:
            trip_command = True
            trip_cause = GridEvent.ISLANDING
            self._log_event("ISLANDING_DETECTED",
                           f"Detected by: {[v[0] for v in votes]}", frequency_hz, voltage_pu)

        # ── 4. Under/Overvoltage (IEEE 1547 Table 1) ──────────────────────
        if voltage_pu < self.params.v_min_fast_pu:
            # Immediate trip < 50% voltage
            trip_command = True
            trip_cause = GridEvent.VOLTAGE_TRIP
            self._log_event("UV_FAST_TRIP", f"V={voltage_pu:.3f}pu < {self.params.v_min_fast_pu}pu", frequency_hz, voltage_pu)

        elif voltage_pu < self.params.v_min_pu:
            self._uv_timer += dt
            if self._uv_timer > 2.0:  # 2s intentional delay
                trip_command = True
                trip_cause = GridEvent.VOLTAGE_TRIP
                self._log_event("UV_TRIP", f"V={voltage_pu:.3f}pu < {self.params.v_min_pu}pu", frequency_hz, voltage_pu)
        else:
            self._uv_timer = max(0, self._uv_timer - dt * 2)

        if voltage_pu > self.params.v_max_pu:
            self._ov_timer += dt
            if self._ov_timer > 1.0:  # 1s delay
                trip_command = True
                trip_cause = GridEvent.VOLTAGE_TRIP
                self._log_event("OV_TRIP", f"V={voltage_pu:.3f}pu > {self.params.v_max_pu}pu", frequency_hz, voltage_pu)
        else:
            self._ov_timer = max(0, self._ov_timer - dt * 2)

        # ── 5. Under/Overfrequency (IEEE 1547 Table 2) ────────────────────
        if frequency_hz < self.params.f_min_hz:
            self._uf_timer += dt
            if self._uf_timer > 0.16:  # 160ms trip
                trip_command = True
                trip_cause = GridEvent.FREQUENCY_TRIP
                self._log_event("UF_TRIP", f"f={frequency_hz:.3f}Hz < {self.params.f_min_hz}Hz", frequency_hz, voltage_pu)
        else:
            self._uf_timer = max(0, self._uf_timer - dt * 2)

        if frequency_hz > self.params.f_max_hz:
            self._of_timer += dt
            if self._of_timer > 0.16:
                trip_command = True
                trip_cause = GridEvent.FREQUENCY_TRIP
                self._log_event("OF_TRIP", f"f={frequency_hz:.3f}Hz > {self.params.f_max_hz}Hz", frequency_hz, voltage_pu)
        else:
            self._of_timer = max(0, self._of_timer - dt * 2)

        self._trip_command = trip_command
        self._trip_cause = trip_cause

        result = {
            "trip_command": trip_command,
            "trip_cause": trip_cause.value,
            "frequency_hz": round(frequency_hz, 4),
            "voltage_pu": round(voltage_pu, 4),
            "rocof_hz_s": round(rocof_val, 4),
            "vector_shift_deg": round(vs_val, 3),
            "sfs_shift_hz": round(sfs_shift, 4),
            "rocof_tripped": rocof_trip,
            "vs_tripped": vs_trip,
            "sfs_tripped": sfs_trip,
            "votes": len(votes),
            "detection_methods": [v[0] for v in votes],
            "uv_timer_s": round(self._uv_timer, 3),
            "uf_timer_s": round(self._uf_timer, 3),
            "timestamp": round(self._t, 3),
        }
        self._history.append(result)
        return result

    def _log_event(self, event_type: str, message: str,
                   freq: float, voltage: float):
        self._event_log.append({
            "timestamp": round(self._t, 3),
            "event_type": event_type,
            "message": message,
            "frequency_hz": round(freq, 4),
            "voltage_pu": round(voltage, 4),
        })

    def reset_trips(self):
        """Reset all trip conditions after reconnection."""
        self._trip_command = False
        self._trip_cause = GridEvent.NORMAL
        self._uv_timer = 0.0
        self._ov_timer = 0.0
        self._uf_timer = 0.0
        self._of_timer = 0.0

    @property
    def event_log(self) -> List[Dict]:
        return self._event_log

    @property
    def history(self) -> List[Dict]:
        return list(self._history)

    @property
    def is_tripped(self) -> bool:
        return self._trip_command
