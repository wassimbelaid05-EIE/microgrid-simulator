"""
MicroGrid Simulator Dashboard
Author: Wassim BELAID
Run: streamlit run dashboard/app.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime
from simulation.microgrid_sim import MicroGridSimulator

st.set_page_config(page_title="MicroGrid Simulator", page_icon="⚡", layout="wide")
st_autorefresh(interval=500, key="mg_refresh")
st.markdown("""<style>
.kpi{background:#0d1526;border-radius:10px;padding:14px;border:1px solid #1a2840;text-align:center;margin:4px 0;}
.alarm{background:#1a0000;border-left:4px solid #ff0000;padding:8px 12px;border-radius:0 6px 6px 0;margin:3px 0;font-size:12px;}
</style>""", unsafe_allow_html=True)

if "mg_init" not in st.session_state:
    st.session_state.sim = MicroGridSimulator(season="summer", month=6)
    st.session_state.sim.start()
    st.session_state.tick = 0
    st.session_state.mg_init = True

sim = st.session_state.sim
st.session_state.tick += 1
for _ in range(5):
    state = sim.step(dt=1.0)

with st.sidebar:
    st.markdown("## ⚡ MicroGrid Simulator")
    st.caption("Isolated MicroGrid: 100kW Solar + 75kW Wind + 80kW Diesel + 200kWh BESS")
    st.divider()
    st.subheader("Controls")
    season = st.selectbox("Season", ["summer","winter","spring"])
    if st.button("Reset Simulation", use_container_width=True):
        month = {"summer":6,"winter":1,"spring":4}[season]
        st.session_state.sim = MicroGridSimulator(season=season, month=month)
        st.session_state.sim.start()
        st.rerun()
    st.divider()
    st.subheader("Fault Injection")
    if st.button("Simulate Islanding", use_container_width=True, type="secondary"):
        sim.inject_islanding()
        st.toast("Islanding activated!", icon="warning")
    if st.button("Reconnect Grid", use_container_width=True):
        sim.reconnect_grid()
    st.divider()
    kpis = sim.dispatch_kpis
    st.markdown(f"""**Dispatch KPIs**
- Renewable: **{kpis.get("renewable_fraction_pct",0):.0f}%**
- Diesel: **{kpis.get("diesel_fraction_pct",0):.0f}%**
- Cost: **€{kpis.get("total_cost_eur",0):.2f}**
- Load shed: **{kpis.get("total_loadshed_kw",0):.1f} kW**""")

st.markdown("## ⚡ MicroGrid Simulator — Isolated Network (IEC 62898 / IEEE 1547)")
st.caption(f"Tick #{st.session_state.tick} | Sim: {state.t_sim_s:.0f}s | {datetime.now().strftime(\'%H:%M:%S\')}")

if state.islanding_detected:
    st.error("ISLANDING DETECTED — Grid disconnected!")
for a in state.alarms[:3]:
    st.warning(f"⚠️ {a}")

k1,k2,k3,k4,k5,k6,k7,k8 = st.columns(8)
ren_c = "#00cc66" if state.renewable_fraction_pct > 70 else ("#ff8c00" if state.renewable_fraction_pct > 40 else "#ff3333")
soc_c = "#ff3333" if state.soc_pct < 20 else ("#ff8c00" if state.soc_pct < 40 else "#00cc66")
freq_c = "#ff3333" if abs(state.frequency_hz-50)>0.5 else "#00cc66"
for col,label,val,color in [
    (k1,"Solar",f"{state.P_solar_kw:.1f} kW","#FFD700"),(k2,"Wind",f"{state.P_wind_kw:.1f} kW","#00bcd4"),
    (k3,"Diesel",f"{state.P_diesel_kw:.1f} kW","#ff8c00"),(k4,"Battery",f"{state.P_battery_kw:+.1f} kW","#9C27B0"),
    (k5,"Load",f"{state.P_load_kw:.1f} kW","#ff4444"),(k6,"SoC",f"{state.soc_pct:.1f}%",soc_c),
    (k7,"Frequency",f"{state.frequency_hz:.3f} Hz",freq_c),(k8,"Renewable",f"{state.renewable_fraction_pct:.0f}%",ren_c),
]:
    col.markdown(f'''<div class="kpi"><p style="color:#aaa;font-size:10px">{label}</p><h3 style="color:{color};margin:4px 0">{val}</h3></div>''', unsafe_allow_html=True)

st.divider()
tab1,tab2,tab3,tab4,tab5 = st.tabs(["Power Flow","Battery & BESS","Renewables","Protection","24h Forecast"])
hist_df = sim.get_history_df(300)

with tab1:
    col_p1,col_p2 = st.columns([3,1])
    with col_p1:
        if not hist_df.empty and len(hist_df)>5:
            fig = go.Figure()
            for col_n,color,name in [("P_solar_kw","#FFD700","Solar"),("P_wind_kw","#00bcd4","Wind"),("P_diesel_kw","#ff8c00","Diesel"),("P_load_kw","#ff3333","Load")]:
                if col_n in hist_df.columns:
                    fig.add_trace(go.Scatter(y=hist_df[col_n].values,mode="lines",line=dict(color=color,width=2),name=name))
            fig.update_layout(template="plotly_dark",height=300,margin=dict(l=0,r=0,t=10,b=0),yaxis_title="kW")
            st.plotly_chart(fig,use_container_width=True)
            if "P_battery_kw" in hist_df.columns:
                bv = hist_df["P_battery_kw"].values
                fig2 = go.Figure(go.Bar(y=bv,marker_color=["#00cc66" if v>0 else "#ff4444" for v in bv],name="Battery"))
                fig2.update_layout(template="plotly_dark",height=180,margin=dict(l=0,r=0,t=10,b=0),yaxis_title="Battery (kW)")
                st.plotly_chart(fig2,use_container_width=True)
    with col_p2:
        P_s = {k:v for k,v in {"Solar":max(0,state.P_solar_kw),"Wind":max(0,state.P_wind_kw),"Diesel":max(0,state.P_diesel_kw),"BESS":max(0,-state.P_battery_kw)}.items() if v>0.5}
        if P_s:
            fig3 = go.Figure(go.Pie(labels=list(P_s.keys()),values=list(P_s.values()),hole=0.4,marker_colors=["#FFD700","#00bcd4","#ff8c00","#9C27B0"]))
            fig3.update_layout(template="plotly_dark",height=230,margin=dict(l=0,r=0,t=10,b=0),title="Generation Mix")
            st.plotly_chart(fig3,use_container_width=True)
        dr = sim._dispatch_result
        if dr:
            st.markdown(f"**Last Dispatch (LP)**\n- Diesel: **{dr.P_diesel_kw:.1f} kW**\n- Battery: **{dr.P_battery_kw:+.1f} kW**\n- Shed: **{dr.P_loadshed_kw:.1f} kW**\n- Cost: **€{dr.total_cost_eur:.3f}**\n- {'✅' if dr.feasible else '❌'} {dr.method}")
        st.markdown(f"**Economics**\n- Cumulative: **€{state.cumulative_cost_eur:.2f}**\n- Fuel: **{state.fuel_total_liters:.1f} L**\n- CO₂: **{state.co2_total_kg:.1f} kg**")

with tab2:
    col_b1,col_b2 = st.columns([2,1])
    with col_b1:
        if not hist_df.empty and len(hist_df)>5:
            fig_soc = make_subplots(rows=2,cols=1,shared_xaxes=True,
                subplot_titles=["SoC (%)","Battery Power (kW)"],vertical_spacing=0.12)
            if "soc_pct" in hist_df.columns:
                fig_soc.add_trace(go.Scatter(y=hist_df["soc_pct"].values,mode="lines",line=dict(color="#9C27B0",width=2)),row=1,col=1)
                fig_soc.add_hline(y=95,line_dash="dash",line_color="orange",row=1,col=1)
                fig_soc.add_hline(y=10,line_dash="dash",line_color="red",row=1,col=1)
            if "P_battery_kw" in hist_df.columns:
                bv=hist_df["P_battery_kw"].values
                fig_soc.add_trace(go.Bar(y=bv,marker_color=["#00cc66" if v>0 else "#ff4444" for v in bv]),row=2,col=1)
            fig_soc.update_layout(template="plotly_dark",height=360,margin=dict(l=0,r=0,t=30,b=0),showlegend=False)
            st.plotly_chart(fig_soc,use_container_width=True)
    with col_b2:
        sc2 = "#ff3333" if state.soc_pct<20 else ("#ff8c00" if state.soc_pct<40 else "#00cc66")
        fig_g = go.Figure(go.Indicator(mode="gauge+number",value=state.soc_pct,
            gauge={"axis":{"range":[0,100]},"bar":{"color":sc2},
                   "steps":[{"range":[0,10],"color":"#3d0000"},{"range":[10,20],"color":"#3d1500"},{"range":[20,95],"color":"#001a08"},{"range":[95,100],"color":"#3d2200"}],
                   "threshold":{"line":{"color":"white","width":2},"value":20}},
            number={"suffix":"%","font":{"color":sc2}},title={"text":"Battery SoC","font":{"color":"#aaa"}}))
        fig_g.update_layout(template="plotly_dark",height=220,margin=dict(l=10,r=10,t=30,b=10))
        st.plotly_chart(fig_g,use_container_width=True)
        b=sim.battery
        bh=b._history[-1] if b._history else {}
        st.markdown(f"**BESS: `{state.battery_status.upper()}`**\n- SoC: **{state.soc_pct:.1f}%**\n- Power: **{state.P_battery_kw:+.1f} kW**\n- Energy: **{b.energy_kwh:.1f} kWh**\n- Cycles: **{b._cycle_count:.2f}**\n- Fade: **{b._capacity_fade_pct:.3f}%**\n- RTE: **{bh.get('rte_pct',0):.1f}%**")

with tab3:
    if not hist_df.empty and len(hist_df)>5:
        fig_ren=make_subplots(rows=2,cols=2,subplot_titles=["Solar Power (kW)","Irradiance (W/m²)","Wind Power (kW)","Wind Speed (m/s)"],vertical_spacing=0.15)
        for col_n,row,col,color in [("P_solar_kw",1,1,"#FFD700"),("irradiance_wm2",1,2,"#FF9800"),("P_wind_kw",2,1,"#00bcd4"),("wind_speed_ms",2,2,"#2196F3")]:
            if col_n in hist_df.columns:
                fig_ren.add_trace(go.Scatter(y=hist_df[col_n].values,mode="lines",line=dict(color=color,width=2),showlegend=False),row=row,col=col)
        fig_ren.add_hline(y=100,line_dash="dash",line_color="#FFD700",row=1,col=1)
        fig_ren.add_hline(y=75,line_dash="dash",line_color="#00bcd4",row=2,col=1)
        fig_ren.add_hline(y=25,line_dash="dash",line_color="red",row=2,col=2)
        fig_ren.update_layout(template="plotly_dark",height=420,margin=dict(l=0,r=0,t=30,b=0))
        st.plotly_chart(fig_ren,use_container_width=True)
    c1,c2=st.columns(2)
    with c1:
        s=sim.solar
        st.markdown(f"**Solar PV (Sandia)**\n- AC: **{s.power_ac_kw:.2f} kW**\n- Cell T: **{s.cell_temp_c:.1f}°C**\n- V_MPP: **{s.v_mpp:.1f}V**\n- η: **{s.efficiency:.1f}%**")
    with c2:
        wh=sim.wind.history[-1] if sim.wind.history else {}
        st.markdown(f"**Wind Turbine (PMSG)**\n- Power: **{state.P_wind_kw:.2f} kW**\n- Pitch: **{wh.get('pitch_angle_deg',0):.2f}°**\n- Cp: **{wh.get('Cp',0):.4f}**\n- RPM: **{wh.get('omega_rpm',0):.1f}**")

with tab4:
    if not hist_df.empty and len(hist_df)>5:
        fig_p=make_subplots(rows=2,cols=2,subplot_titles=["Frequency (Hz)","Voltage (pu)","ROCOF (Hz/s)","Renewable (%)"],vertical_spacing=0.15)
        for col_n,row,col,color in [("frequency_hz",1,1,"#2196F3"),("voltage_pu",1,2,"#FF9800"),("rocof_hz_s",2,1,"#ff3333"),("renewable_fraction_pct",2,2,"#00cc66")]:
            if col_n in hist_df.columns:
                fig_p.add_trace(go.Scatter(y=hist_df[col_n].values,mode="lines",line=dict(color=color,width=2),showlegend=False),row=row,col=col)
        fig_p.add_hline(y=49,line_dash="dash",line_color="red",row=1,col=1)
        fig_p.add_hline(y=51,line_dash="dash",line_color="red",row=1,col=1)
        fig_p.add_hline(y=0.88,line_dash="dash",line_color="orange",row=1,col=2)
        fig_p.add_hline(y=1.1,line_dash="dash",line_color="orange",row=1,col=2)
        fig_p.add_hline(y=1.0,line_dash="dash",line_color="orange",row=2,col=1)
        fig_p.add_hline(y=-1.0,line_dash="dash",line_color="orange",row=2,col=1)
        fig_p.update_layout(template="plotly_dark",height=420,margin=dict(l=0,r=0,t=30,b=0))
        st.plotly_chart(fig_p,use_container_width=True)
    c1,c2=st.columns(2)
    with c1:
        ids=sim.islanding
        ih=ids.history[-1] if ids.history else {}
        st.markdown(f"**Islanding Detection (IEEE 1547)**\n- ROCOF: **{ih.get('rocof_hz_s',0):.4f} Hz/s**\n- VS: **{ih.get('vector_shift_deg',0):.3f}°**\n- SFS: **{ih.get('sfs_shift_hz',0):.4f} Hz**\n- ROCOF trip: **{'🔴 YES' if ih.get('rocof_tripped') else '🟢 NO'}**\n- VS trip: **{'🔴 YES' if ih.get('vs_tripped') else '🟢 NO'}**\n- SFS trip: **{'🔴 YES' if ih.get('sfs_tripped') else '🟢 NO'}**\n- **ISLANDING: {'🔴 YES' if state.islanding_detected else '🟢 NO'}**")
        for ev in reversed(ids.event_log[-5:]):
            st.markdown(f'''<div class="alarm">t={ev["timestamp"]:.1f}s [{ev["event_type"]}] {ev["message"]}</div>''', unsafe_allow_html=True)
    with c2:
        st.markdown(f"**Diesel Generator**\n- Status: **{state.diesel_status.upper()}**\n- Power: **{state.P_diesel_kw:.2f} kW** ({state.P_diesel_kw/80*100:.0f}%)\n- Fuel: **{state.fuel_consumption_lh:.2f} L/h**\n- Total: **{state.fuel_total_liters:.1f} L**\n- CO₂: **{state.co2_total_kg:.2f} kg**\n- Mode: **{'🏝️ ISLANDED' if sim._islanded else '🔌 GRID'}**")

with tab5:
    profiles = sim.get_24h_forecast()
    if profiles:
        fig_f=make_subplots(rows=3,cols=1,subplot_titles=["Solar + Wind (kW)","Load (kW)","Net Load = Load - Renewables (kW)"],vertical_spacing=0.10,shared_xaxes=True)
        t=profiles["time_h"]
        fig_f.add_trace(go.Scatter(x=t,y=profiles["solar_power_kw"],name="Solar",line=dict(color="#FFD700",width=2),fill="tozeroy",fillcolor="rgba(255,215,0,0.15)"),row=1,col=1)
        fig_f.add_trace(go.Scatter(x=t,y=profiles["wind_power_kw"],name="Wind",line=dict(color="#00bcd4",width=2),fill="tozeroy",fillcolor="rgba(0,188,212,0.15)"),row=1,col=1)
        fig_f.add_trace(go.Scatter(x=t,y=profiles["load_kw"],name="Load",line=dict(color="#ff3333",width=2),fill="tozeroy",fillcolor="rgba(255,51,51,0.1)"),row=2,col=1)
        nl=profiles["load_minus_ren_kw"]
        fig_f.add_trace(go.Bar(x=t,y=nl,marker_color=["#ff3333" if v>0 else "#00cc66" for v in nl],name="Net Load"),row=3,col=1)
        fig_f.add_hline(y=0,line_color="white",line_width=1,row=3,col=1)
        fig_f.update_layout(template="plotly_dark",height=560,margin=dict(l=0,r=0,t=30,b=0),xaxis3_title="Hour")
        st.plotly_chart(fig_f,use_container_width=True)
        dh=24/len(t)
        Es=sum(profiles["solar_power_kw"])*dh; Ew=sum(profiles["wind_power_kw"])*dh; El=sum(profiles["load_kw"])*dh
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Solar 24h",f"{Es:.0f} kWh"); c2.metric("Wind 24h",f"{Ew:.0f} kWh")
        c3.metric("Load 24h",f"{El:.0f} kWh"); c4.metric("Renewable %",f"{(Es+Ew)/El*100:.0f}%")
