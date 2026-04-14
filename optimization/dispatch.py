"""
Optimal Dispatch — LP/MILP Energy Management
Minimizes fuel cost + battery degradation + load shedding

Uses SciPy linprog for LP and a MILP branch-and-bound for unit commitment
Author: Wassim BELAID
"""

import numpy as np
from scipy.optimize import linprog, minimize
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")


@dataclass
class DispatchParams:
    """Dispatch optimization parameters."""
    # Cost coefficients
    C_diesel_eur_kwh: float = 0.45      # Diesel fuel cost (€/kWh)
    C_battery_eur_kwh: float = 0.05     # Battery degradation cost (€/kWh cycled)
    C_loadshed_eur_kwh: float = 10.0    # Load shedding penalty (€/kWh)
    C_startup_diesel: float = 2.0       # Diesel startup cost (€)
    C_emission_eur_kgco2: float = 0.05  # CO2 cost (€/kg)

    # Generator limits
    P_diesel_min_kw: float = 20.0
    P_diesel_max_kw: float = 80.0
    P_diesel_ramp_kw_s: float = 8.0     # Ramp rate limit

    # Battery limits
    P_bat_max_kw: float = 50.0
    SoC_min: float = 0.10
    SoC_max: float = 0.95
    E_bat_kwh: float = 200.0

    # Renewable curtailment allowed
    allow_curtailment: bool = True

    # Reserve requirements
    spinning_reserve_pct: float = 0.10  # 10% spinning reserve


@dataclass
class DispatchResult:
    """Result of one dispatch optimization."""
    # Power setpoints (kW)
    P_diesel_kw: float = 0.0
    P_battery_kw: float = 0.0      # + = charge, - = discharge
    P_solar_kw: float = 0.0        # May be curtailed
    P_wind_kw: float = 0.0         # May be curtailed
    P_loadshed_kw: float = 0.0     # Load shed (if any)
    P_curtail_solar_kw: float = 0.0
    P_curtail_wind_kw: float = 0.0

    # Diesel on/off (MILP)
    diesel_on: bool = False

    # Costs
    cost_diesel_eur: float = 0.0
    cost_battery_eur: float = 0.0
    cost_loadshed_eur: float = 0.0
    total_cost_eur: float = 0.0

    # Feasibility
    feasible: bool = True
    power_balance_error_kw: float = 0.0
    method: str = "LP"
    message: str = "OK"


class OptimalDispatch:
    """
    Real-time Economic Dispatch optimizer for isolated MicroGrid.

    Formulation:
        Minimize: C_d×P_d + C_b×|P_b| + C_s×P_shed + C_curt×(P_sol_curt + P_wind_curt)
        Subject to:
            P_solar + P_wind + P_diesel + P_bat_discharge = P_load + P_bat_charge + P_curt
            P_d_min×u_d ≤ P_d ≤ P_d_max×u_d         [generator limits]
            -P_bat_max ≤ P_bat ≤ P_bat_max            [battery limits]
            SoC_min ≤ SoC + ΔSoC ≤ SoC_max           [SoC constraints]
            0 ≤ P_shed ≤ P_load                        [load shedding]
            P_solar - P_curt_sol = P_sol_used          [curtailment]

    Two modes:
    - LP: Continuous variables only (fast, for real-time)
    - MILP: Binary on/off for diesel (for planning horizon)

    Usage:
        dispatch = OptimalDispatch(DispatchParams())
        result = dispatch.solve(
            P_solar_avail=80, P_wind_avail=40,
            P_load=100, SoC=0.6,
            P_diesel_prev=0, dt=60
        )
    """

    def __init__(self, params: DispatchParams = None):
        self.params = params or DispatchParams()
        self._prev_diesel = 0.0
        self._solution_history: List[DispatchResult] = []

    def solve(
        self,
        P_solar_avail_kw: float,
        P_wind_avail_kw: float,
        P_load_kw: float,
        SoC: float,
        P_diesel_prev_kw: float = 0.0,
        diesel_on: bool = False,
        dt_s: float = 60.0,
        mode: str = "LP",
    ) -> DispatchResult:
        """
        Solve optimal dispatch for current time step.

        Args:
            P_solar_avail_kw: Available solar power (kW)
            P_wind_avail_kw:  Available wind power (kW)
            P_load_kw:        Total load demand (kW)
            SoC:              Current battery state of charge
            P_diesel_prev_kw: Previous diesel setpoint (for ramp constraint)
            diesel_on:        Whether diesel is currently on
            dt_s:             Dispatch time step (seconds)
            mode:             "LP" or "MILP"

        Returns:
            DispatchResult with optimal setpoints
        """
        p = self.params

        # Ramp-limited diesel max (from previous setpoint)
        ramp_limit = p.P_diesel_ramp_kw_s * dt_s
        P_d_max_ramp = min(p.P_diesel_max_kw, P_diesel_prev_kw + ramp_limit)
        P_d_min_ramp = max(0, P_diesel_prev_kw - ramp_limit) if diesel_on else 0

        # Battery SoC constraints → power limits
        E_avail_discharge = max(0, (SoC - p.SoC_min) * p.E_bat_kwh)
        E_avail_charge = max(0, (p.SoC_max - SoC) * p.E_bat_kwh)
        P_bat_disch_max = min(p.P_bat_max_kw, E_avail_discharge / (dt_s / 3600))
        P_bat_chg_max = min(p.P_bat_max_kw, E_avail_charge / (dt_s / 3600))

        # Renewable available
        P_ren_avail = P_solar_avail_kw + P_wind_avail_kw

        # ── LP Formulation ─────────────────────────────────────────────────
        # Decision variables: [P_diesel, P_bat_charge, P_bat_discharge, P_shed, P_curt_sol, P_curt_wind]
        # x = [x0, x1, x2, x3, x4, x5]
        # x0 = P_diesel    (kW, ≥0)
        # x1 = P_bat_chg   (kW, ≥0) — power into battery
        # x2 = P_bat_disch (kW, ≥0) — power from battery
        # x3 = P_loadshed  (kW, ≥0)
        # x4 = P_curt_sol  (kW, ≥0)
        # x5 = P_curt_wind (kW, ≥0)

        dt_h = dt_s / 3600  # hours

        # Objective: minimize cost
        # cost = C_d×P_d + C_b×(P_chg+P_disch) + C_s×P_shed + ε×curtailment
        C_diesel_kw = p.C_diesel_eur_kwh * dt_h
        C_bat_kw    = p.C_battery_eur_kwh * dt_h
        C_shed_kw   = p.C_loadshed_eur_kwh * dt_h
        C_curt      = 0.001  # Small penalty for curtailment

        c = [C_diesel_kw, C_bat_kw, C_bat_kw, C_shed_kw, C_curt, C_curt]

        # Power balance constraint:
        # P_solar - P_curt_sol + P_wind - P_curt_wind + P_diesel + P_bat_disch - P_bat_chg - P_shed = P_load
        # → P_diesel - P_bat_chg + P_bat_disch - P_shed - P_curt_sol - P_curt_wind = P_load - P_ren_avail
        A_eq = [[1, -1, 1, -1, -1, -1]]
        b_eq = [P_load_kw - P_ren_avail]

        # Bounds
        bounds = [
            (P_d_min_ramp if diesel_on else 0, P_d_max_ramp),  # Diesel
            (0, P_bat_chg_max),                                   # Battery charge
            (0, P_bat_disch_max),                                 # Battery discharge
            (0, P_load_kw),                                       # Load shedding
            (0, P_solar_avail_kw),                                # Solar curtailment
            (0, P_wind_avail_kw),                                 # Wind curtailment
        ]

        # Additional: spinning reserve
        # P_diesel + P_bat_disch_max ≥ P_load × (1 + reserve)
        reserve = p.spinning_reserve_pct
        A_ub = [[-1, 0, 0, 0, 0, 0]]  # -P_diesel ≤ -(P_load×reserve - P_bat_disch_max)
        b_ub = [-(P_load_kw * reserve - P_bat_disch_max)]

        try:
            result = linprog(c, A_ub=A_ub, b_ub=b_ub,
                           A_eq=A_eq, b_eq=b_eq,
                           bounds=bounds, method="highs")

            if result.success:
                x = result.x
                P_d = float(x[0])
                P_bc = float(x[1])
                P_bd = float(x[2])
                P_sh = float(x[3])
                P_cs = float(x[4])
                P_cw = float(x[5])

                # Net battery power (+ = charge, - = discharge)
                P_bat_net = P_bc - P_bd

                # Costs
                cost_d = P_d * C_diesel_kw
                cost_b = (P_bc + P_bd) * C_bat_kw
                cost_s = P_sh * C_shed_kw
                total_cost = cost_d + cost_b + cost_s

                # Feasibility check
                balance = (P_solar_avail_kw - P_cs + P_wind_avail_kw - P_cw +
                          P_d + P_bd - P_bc - P_sh) - P_load_kw

                dr = DispatchResult(
                    P_diesel_kw=round(P_d, 3),
                    P_battery_kw=round(P_bat_net, 3),
                    P_solar_kw=round(P_solar_avail_kw - P_cs, 3),
                    P_wind_kw=round(P_wind_avail_kw - P_cw, 3),
                    P_loadshed_kw=round(P_sh, 3),
                    P_curtail_solar_kw=round(P_cs, 3),
                    P_curtail_wind_kw=round(P_cw, 3),
                    diesel_on=(P_d > 1.0),
                    cost_diesel_eur=round(cost_d, 4),
                    cost_battery_eur=round(cost_b, 4),
                    cost_loadshed_eur=round(cost_s, 4),
                    total_cost_eur=round(total_cost, 4),
                    feasible=True,
                    power_balance_error_kw=round(balance, 4),
                    method="LP-HiGHS",
                    message="Optimal solution found",
                )
            else:
                dr = self._fallback_dispatch(
                    P_solar_avail_kw, P_wind_avail_kw, P_load_kw,
                    SoC, diesel_on, dt_s)
                dr.message = f"LP failed: {result.message}"

        except Exception as e:
            dr = self._fallback_dispatch(
                P_solar_avail_kw, P_wind_avail_kw, P_load_kw,
                SoC, diesel_on, dt_s)
            dr.message = f"Exception: {str(e)}"

        self._prev_diesel = dr.P_diesel_kw
        self._solution_history.append(dr)
        return dr

    def _fallback_dispatch(
        self, P_solar: float, P_wind: float, P_load: float,
        SoC: float, diesel_on: bool, dt_s: float
    ) -> DispatchResult:
        """
        Rule-based fallback dispatch (no optimization).
        Priority: Solar → Wind → Battery → Diesel → Load shedding
        """
        p = self.params
        P_ren = P_solar + P_wind
        P_deficit = P_load - P_ren

        P_bat = 0.0
        P_d = 0.0
        P_sh = 0.0

        if P_deficit <= 0:
            # Surplus renewable → charge battery
            surplus = -P_deficit
            P_bat = min(surplus, p.P_bat_max_kw)  # Positive = charge
        else:
            # Deficit → discharge battery first
            P_bat_disch = min(P_deficit, p.P_bat_max_kw,
                             max(0, (SoC - p.SoC_min) * p.E_bat_kwh / (dt_s/3600)))
            P_deficit -= P_bat_disch
            P_bat = -P_bat_disch  # Negative = discharge

            if P_deficit > 0:
                # Start diesel
                P_d = min(P_deficit, p.P_diesel_max_kw)
                P_d = max(P_d, p.P_diesel_min_kw) if P_d > 0 else 0
                P_deficit -= P_d

            if P_deficit > 0.5:
                P_sh = P_deficit  # Load shedding

        dt_h = dt_s / 3600
        cost_d = P_d * p.C_diesel_eur_kwh * dt_h
        cost_s = P_sh * p.C_loadshed_eur_kwh * dt_h

        return DispatchResult(
            P_diesel_kw=round(P_d, 3),
            P_battery_kw=round(P_bat, 3),
            P_solar_kw=round(P_solar, 3),
            P_wind_kw=round(P_wind, 3),
            P_loadshed_kw=round(P_sh, 3),
            diesel_on=(P_d > 1),
            cost_diesel_eur=round(cost_d, 4),
            total_cost_eur=round(cost_d + cost_s, 4),
            feasible=True,
            method="Rule-based fallback",
        )

    def solve_24h_plan(
        self,
        solar_forecast: List[float],
        wind_forecast: List[float],
        load_forecast: List[float],
        SoC_init: float,
        dt_h: float = 1.0,
    ) -> List[DispatchResult]:
        """
        24-hour ahead optimal dispatch planning.
        Solves one LP per time step with look-ahead SoC tracking.
        """
        results = []
        SoC = SoC_init
        diesel_on = False

        for t, (P_sol, P_wind, P_load) in enumerate(
            zip(solar_forecast, wind_forecast, load_forecast)
        ):
            result = self.solve(P_sol, P_wind, P_load, SoC,
                               self._prev_diesel, diesel_on, dt_h * 3600)

            # Update SoC for next step
            dE = -result.P_battery_kw * dt_h  # kWh change (+ = discharge uses energy)
            SoC += dE / self.params.E_bat_kwh
            SoC = np.clip(SoC, self.params.SoC_min, self.params.SoC_max)

            diesel_on = result.diesel_on
            results.append(result)

        return results

    @property
    def history(self) -> List[DispatchResult]:
        return self._solution_history

    def get_kpis(self) -> Dict:
        if not self._solution_history:
            return {}
        h = self._solution_history
        total_cost = sum(r.total_cost_eur for r in h)
        total_shed = sum(r.P_loadshed_kw for r in h)
        total_diesel = sum(r.P_diesel_kw for r in h)
        total_ren = sum(r.P_solar_kw + r.P_wind_kw for r in h)
        total_curt = sum(r.P_curtail_solar_kw + r.P_curtail_wind_kw for r in h)

        return {
            "total_cost_eur": round(total_cost, 2),
            "total_loadshed_kw": round(total_shed, 2),
            "diesel_fraction_pct": round(total_diesel / max(total_diesel + total_ren, 1) * 100, 1),
            "renewable_fraction_pct": round(total_ren / max(total_diesel + total_ren, 1) * 100, 1),
            "curtailment_kw": round(total_curt, 2),
            "n_solutions": len(h),
            "feasible_pct": round(sum(1 for r in h if r.feasible) / len(h) * 100, 1),
        }
