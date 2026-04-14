# ⚡ MicroGrid Simulator

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red)](https://streamlit.io)
[![SciPy](https://img.shields.io/badge/SciPy-1.12+-orange)](https://scipy.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Enterprise-grade isolated MicroGrid simulator** with physics-based renewable energy sources (solar PV, wind turbine), battery storage, diesel generator, optimal dispatch (LP/MILP), islanding detection, protection coordination and real-time energy management dashboard.

Implements standards: **IEC 62898** (MicroGrids), **IEEE 1547** (DER interconnection), **IEC 61850** (protection), **IEC 61968** (energy management).

---

## 🏗️ MicroGrid Architecture

```
╔══════════════════════════════════════════════════════════════════════════╗
║                    MICROGRID — ISOLATED MODE                             ║
║                                                                          ║
║  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────────────┐    ║
║  │ SOLAR PV │   │  WIND    │   │ DIESEL   │   │ BATTERY STORAGE  │    ║
║  │ 100 kWp  │   │ TURBINE  │   │  GEN     │   │  200 kWh / 50kW  │    ║
║  │ MPPT     │   │ 75 kW    │   │  80 kW   │   │  Li-Ion BMS      │    ║
║  │ 3-phase  │   │ PMSG     │   │  Diesel  │   │  SoC 20-95%      │    ║
║  └────┬─────┘   └────┬─────┘   └────┬─────┘   └────────┬─────────┘    ║
║       │              │               │                   │              ║
║  ┌────▼──────────────▼───────────────▼───────────────────▼──────┐      ║
║  │                   AC BUS — 400V / 50Hz                        │      ║
║  │                   (3-phase, TN-S system)                      │      ║
║  └────────────────────────────┬──────────────────────────────────┘      ║
║                               │                                          ║
║  ┌────────────────────────────▼──────────────────────────────────┐      ║
║  │                   LOAD BUSES                                   │      ║
║  │  Critical Load   │  Industrial Load  │  Residential Load       │      ║
║  │  (30 kW, prio 1) │  (60 kW, prio 2) │  (45 kW, prio 3)       │      ║
║  └───────────────────────────────────────────────────────────────┘      ║
║                                                                          ║
║  ┌──────────────────────────────────────────────────────────────┐       ║
║  │              ENERGY MANAGEMENT SYSTEM (EMS)                  │       ║
║  │  • Optimal Dispatch (LP/MILP)    • Islanding Detection       │       ║
║  │  • MPPT Control                  • Protection Coordination    │       ║
║  │  • Battery BMS                   • Fault Management          │       ║
║  │  • Load Shedding                 • Power Quality Monitor      │       ║
║  └──────────────────────────────────────────────────────────────┘       ║
╚══════════════════════════════════════════════════════════════════════════╝
```

---

## 🎯 Features

### Physics-Based Energy Sources
- **Solar PV** — Sandia PV model, MPPT P&O algorithm, temperature derating, soiling factor, shading model
- **Wind Turbine** — Weibull wind distribution, power curve (cut-in/rated/cut-out), pitch control, PMSG model
- **Diesel Generator** — Fuel consumption curve (Willans line), startup/shutdown delays, emission model (CO2, NOx)
- **Battery Storage** — ECM (Equivalent Circuit Model), SoC estimation, thermal model, cycle aging, BMS protection

### Optimal Dispatch (LP/MILP)
- **Linear Programming** (SciPy) for real-time economic dispatch
- **MILP** (binary on/off) for unit commitment with startup costs
- Objective: minimize fuel cost + battery degradation + load shedding penalty
- Constraints: power balance, ramp rates, SoC limits, generator min/max

### Grid Control & Protection
- **Islanding detection** — Rate of Change of Frequency (ROCOF), Vector Shift, Sandia Frequency Shift
- **Voltage/frequency regulation** — droop control (P-f and Q-V)
- **Load shedding** — priority-based automatic load disconnection
- **Protection coordination** — overcurrent, under/overvoltage, under/overfrequency relays
- **Power quality** — THD, voltage unbalance, flicker monitoring

### Energy Management System (EMS)
- 24h ahead forecasting (solar, wind, load)
- Economic dispatch with time-of-use pricing
- Battery scheduling optimization
- Fault diagnosis and automatic recovery

---

## 📁 Project Structure

```
microgrid-simulator/
├── microgrid/
│   ├── sources/
│   │   ├── solar_pv.py          # PV model with MPPT, Sandia model
│   │   ├── wind_turbine.py      # Wind model with power curve, pitch control
│   │   └── diesel_generator.py  # Diesel model with fuel consumption, emissions
│   ├── storage/
│   │   └── battery.py           # Li-Ion ECM model, SoC, BMS, aging
│   ├── loads/
│   │   └── load_profile.py      # Load profiles, demand forecasting
│   ├── grid/
│   │   └── ac_bus.py            # AC bus, power flow, power quality
│   ├── control/
│   │   ├── droop_control.py     # P-f and Q-V droop control
│   │   └── load_shedding.py     # Priority-based load shedding
│   └── protection/
│       ├── islanding_detection.py # ROCOF, Vector Shift, SFS algorithms
│       └── relay_protection.py   # Overcurrent, OVP, UVP, OFP, UFP
├── optimization/
│   └── dispatch.py              # LP/MILP optimal dispatch (SciPy)
├── simulation/
│   └── microgrid_sim.py         # Main simulation orchestrator
├── monitoring/
│   └── power_quality.py         # THD, unbalance, flicker
├── dashboard/
│   └── app.py                   # Streamlit real-time dashboard
├── data/
│   └── profiles.py              # Solar irradiance, wind speed, load profiles
├── tests/
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

```bash
git clone https://github.com/wassimbelaid05-EIE/microgrid-simulator.git
cd microgrid-simulator
pip install -r requirements.txt
streamlit run dashboard/app.py
```

---

## 📊 Optimization Objective

```
minimize:  Σ [C_diesel × P_diesel(t) + C_degradation × |ΔSoC(t)| + C_shed × P_shed(t)]

subject to:
  P_solar(t) + P_wind(t) + P_diesel(t) + P_bat_discharge(t) = P_load(t) + P_bat_charge(t)
  P_diesel_min ≤ P_diesel(t) ≤ P_diesel_max
  SoC_min ≤ SoC(t) ≤ SoC_max
  |ΔP_diesel(t)| ≤ Ramp_rate × Δt
  P_bat ≤ P_bat_max (C-rate limit)
```

---

## 🛡️ Islanding Detection

| Method | Detection Time | NDZ | Standard |
|--------|---------------|-----|---------|
| ROCOF | 160–500 ms | Small | IEEE 1547 |
| Vector Shift | 100–300 ms | Medium | VDE-AR-N 4105 |
| Sandia Freq. Shift (SFS) | 200–500 ms | None | IEEE 1547.1 |
| Combined (ensemble) | 80–200 ms | None | This project |

---

## 🌍 Real Reference

Based on isolated MicroGrid projects in North Africa (Algeria, similar to SIBEA context):
- Industrial sites far from main grid
- Remote mining operations
- Military/telecom installations
- Island communities

---

## 👤 Author

**Wassim BELAID** — MSc Electrical Engineering, HES-SO Lausanne
[GitHub](https://github.com/wassimbelaid05-EIE)
