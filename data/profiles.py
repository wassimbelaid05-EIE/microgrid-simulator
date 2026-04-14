"""
Load Profiles and Renewable Resource Profiles
Generates realistic 24h profiles for solar, wind and electrical loads

Author: Wassim BELAID
"""

import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime, timedelta


class SolarProfile:
    """Generates realistic solar irradiance profiles."""

    @staticmethod
    def clearsky_irradiance(hour: float, month: int = 6,
                            latitude_deg: float = 36.7) -> float:
        """
        Clear sky GHI using simplified Ineichen model.
        hour: decimal hour (0-24)
        """
        # Solar declination
        day_of_year = (month - 1) * 30.5 + 15
        declination = 23.45 * np.sin(np.radians(360 / 365 * (day_of_year - 81)))

        # Hour angle
        hour_angle = (hour - 12) * 15  # degrees

        # Solar altitude
        lat = latitude_deg
        alt = np.degrees(np.arcsin(
            np.sin(np.radians(lat)) * np.sin(np.radians(declination)) +
            np.cos(np.radians(lat)) * np.cos(np.radians(declination)) *
            np.cos(np.radians(hour_angle))
        ))

        if alt <= 0:
            return 0.0

        # Clear sky GHI (simplified)
        air_mass = 1.0 / np.sin(np.radians(alt))
        G0 = 1367  # Solar constant (W/m²)
        tau = 0.7   # Atmospheric transmittance
        GHI = G0 * np.sin(np.radians(alt)) * tau ** air_mass
        return max(0, GHI)

    @staticmethod
    def generate_24h(n_points: int = 96, month: int = 6,
                     cloud_factor: float = 0.85,
                     latitude_deg: float = 36.7) -> List[float]:
        """
        Generate 24h solar irradiance profile with realistic variability.
        n_points: number of time steps (default 96 = 15-min intervals)
        """
        profile = []
        dt_h = 24 / n_points

        for i in range(n_points):
            hour = i * dt_h
            ghi = SolarProfile.clearsky_irradiance(hour, month, latitude_deg)

            # Cloud variability
            if ghi > 50:
                cloud_noise = np.random.normal(cloud_factor, 0.08)
                cloud_noise = max(0.2, min(1.0, cloud_noise))
                ghi *= cloud_noise

                # Random cloud transients
                if np.random.random() < 0.05:
                    ghi *= np.random.uniform(0.2, 0.6)

            profile.append(max(0, ghi))

        return profile


class WindProfile:
    """Generates realistic wind speed profiles using Weibull + AR(1)."""

    @staticmethod
    def generate_24h(n_points: int = 96, weibull_k: float = 2.0,
                     weibull_c: float = 7.5) -> List[float]:
        """24h wind speed profile with temporal correlation."""
        # Weibull samples
        wind = np.random.weibull(weibull_k, n_points) * weibull_c

        # AR(1) temporal correlation
        ar = 0.92
        for i in range(1, n_points):
            wind[i] = ar * wind[i-1] + (1 - ar) * wind[i]

        # Diurnal pattern (stronger afternoon wind)
        t = np.linspace(0, 2 * np.pi, n_points)
        diurnal = 1.0 + 0.25 * np.sin(t - np.pi / 3)

        return list(np.maximum(0, wind * diurnal))


class LoadProfile:
    """
    Generates realistic industrial + residential load profiles.
    Based on typical isolated community: industrial plant + housing.
    """

    @staticmethod
    def generate_24h(n_points: int = 96, peak_kw: float = 135.0,
                     profile_type: str = "industrial") -> List[float]:
        """
        Generate 24h load profile.
        Types: "industrial", "residential", "mixed"
        """
        dt_h = 24 / n_points
        profile = []

        for i in range(n_points):
            hour = i * dt_h

            if profile_type == "industrial":
                # Industrial: flat day, reduced night
                if 6 <= hour < 22:
                    base = 0.85
                elif 22 <= hour < 24 or 0 <= hour < 6:
                    base = 0.45
                else:
                    base = 0.65
                # Shift peaks
                if 8 <= hour < 9 or 13 <= hour < 14 or 18 <= hour < 19:
                    base += 0.15

            elif profile_type == "residential":
                # Morning and evening peaks
                if 6 <= hour < 9:
                    base = 0.75
                elif 11 <= hour < 14:
                    base = 0.55
                elif 17 <= hour < 22:
                    base = 0.90
                elif 0 <= hour < 6:
                    base = 0.25
                else:
                    base = 0.45

            else:  # mixed
                # Combined industrial + residential
                if 7 <= hour < 9 or 17 <= hour < 20:
                    base = 0.92
                elif 9 <= hour < 17:
                    base = 0.80
                elif 20 <= hour < 23:
                    base = 0.70
                else:
                    base = 0.35

            # Add realistic noise
            noise = np.random.normal(0, 0.03)
            load = peak_kw * (base + noise)
            profile.append(max(0, load))

        return profile

    @staticmethod
    def prioritized_loads(total_kw: float) -> Dict[str, float]:
        """
        Split load into priority levels for load shedding.
        Priority 1 (Critical) > Priority 2 (Important) > Priority 3 (Deferrable)
        """
        return {
            "critical": total_kw * 0.22,     # Safety, comms, critical process
            "industrial": total_kw * 0.45,    # Production loads
            "residential": total_kw * 0.33,   # Housing, non-critical
        }


class MicrogridProfiles:
    """
    Combined profiles for all microgrid components.
    Generates synchronized 24h profiles for simulation.
    """

    def __init__(self, P_solar_rated_kw: float = 100,
                 P_wind_rated_kw: float = 75,
                 P_load_peak_kw: float = 135,
                 n_points: int = 96):
        self.P_solar_rated = P_solar_rated_kw
        self.P_wind_rated = P_wind_rated_kw
        self.P_load_peak = P_load_peak_kw
        self.n_points = n_points
        self.dt_h = 24 / n_points

    def generate(self, month: int = 6, season: str = "summer") -> Dict[str, List[float]]:
        """Generate complete 24h profile set."""
        # Adjust parameters for season
        if season == "summer":
            cloud = 0.88
            wind_c = 7.0
            load_factor = 1.0
        elif season == "winter":
            cloud = 0.70
            wind_c = 9.0
            load_factor = 1.15
        else:  # spring/autumn
            cloud = 0.80
            wind_c = 8.0
            load_factor = 1.05

        # Solar irradiance (W/m²)
        irradiance = SolarProfile.generate_24h(self.n_points, month, cloud)

        # Solar power (kW) — simplified conversion
        solar_power = [g / 1000 * self.P_solar_rated * 0.18 for g in irradiance]

        # Wind speed (m/s)
        wind_speed = WindProfile.generate_24h(self.n_points, weibull_c=wind_c)

        # Wind power from power curve (simplified)
        wind_power = []
        for v in wind_speed:
            if v < 3.0 or v >= 25.0:
                P = 0
            elif v < 12.0:
                P = self.P_wind_rated * ((v - 3) / (12 - 3)) ** 3
            else:
                P = self.P_wind_rated
            wind_power.append(min(P, self.P_wind_rated))

        # Load profile (kW)
        load = LoadProfile.generate_24h(self.n_points, self.P_load_peak * load_factor, "mixed")

        # Time axis
        times = [i * self.dt_h for i in range(self.n_points)]

        return {
            "time_h": times,
            "irradiance_wm2": irradiance,
            "solar_power_kw": [round(p, 2) for p in solar_power],
            "wind_speed_ms": [round(v, 2) for v in wind_speed],
            "wind_power_kw": [round(p, 2) for p in wind_power],
            "load_kw": [round(l, 2) for l in load],
            "renewable_total_kw": [round(s + w, 2) for s, w in zip(solar_power, wind_power)],
            "load_minus_ren_kw": [round(l - s - w, 2)
                                   for l, s, w in zip(load, solar_power, wind_power)],
        }
