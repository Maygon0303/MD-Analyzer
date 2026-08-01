"""PPR sidebar + charts."""
from __future__ import annotations
import numpy as np

def _get_st():
    import streamlit as st; return st
def _get_go():
    import plotly.graph_objects as go; return go

ANALYZER_META = {"name": "PPR", "icon": "\U0001f4ca",
    "description": "Phonon Participation Ratio"}


def render_sidebar(state: object):
    st = _get_st()
    st.subheader(f"{ANALYZER_META['icon']} {ANALYZER_META['name']}")
    if state.universe is None:
        st.warning("请先在总侧边栏加载含速度的轨迹。"); return

    dt = state.universe.trajectory.dt
    nyquist = 1.0 / (2.0 * max(dt, 0.001))
    st.caption(f"Nyquist: {nyquist:.1f} THz | Frames: {len(state.universe.trajectory)}")

    st.caption("**原子分组**")
    opts = [f"type {t} ({c})" for t, c in state.atom_types]
    tids = [t for t, _ in state.atom_types]
    gn = st.text_input("Group name", key="pr_gn")
    sel = st.multiselect("Types", opts, key="pr_gt")
    if st.button("+ Add group", key="pr_ag", disabled=not gn or not sel):
        state.ppr["groups"][gn] = [tids[opts.index(x)] for x in sel]
    if state.ppr["groups"]:
        rm = None
        for i, (n, ts) in enumerate(state.ppr["groups"].items()):
            c = st.columns([1,8])
            with c[0]:
                if st.button("x", key=f"pr_rm_{i}"): rm = n
            with c[1]: st.caption(f"{n}: {ts}")
        if rm is not None: del state.ppr["groups"][rm]; st.rerun()

    st.divider(); st.caption("**参数**")
    state.ppr["window"] = st.selectbox("Window", ["hamming","hanning","blackman","none"], index=0, key="pr_wn")
    state.ppr["max_freq"] = st.number_input("Max freq (THz)", 1.0, 200.0, float(state.ppr["max_freq"]), step=1.0, key="pr_mf")
    state.ppr["smooth_method"] = st.selectbox("Smoothing", ["savgol","gaussian","none"], index=0, key="pr_sm")
    state.ppr["smooth_window"] = st.number_input("Smooth window (THz)", 0.1, 10.0, float(state.ppr["smooth_window"]), step=0.1, key="pr_sw")
    state.ppr["exclude_frozen"] = st.checkbox("排除零速度原子", value=state.ppr.get("exclude_frozen", True), key="pr_ef")

    # Region
    st.divider(); st.caption("**Region**")
    state.ppr["interface_mode"] = st.checkbox("Interface mode", value=state.ppr.get("interface_mode", False), key="pr_if")
    if not state.ppr["interface_mode"]:
        rtype = st.selectbox("Type", ["Box","Spherical"], index=0, key="pr_rt")
        state.ppr["region_type"] = rtype.lower()
        mode = st.selectbox("Mode", ["Full","Custom"], index=0, key="pr_rm")
        state.ppr["region_mode"] = mode.lower()
        if mode == "Custom":
            box = state.universe.dimensions[:3]
            if rtype == "Box":
                if st.button("Auto-fill", key="pr_ab"):
                    for i, ax in enumerate(["x","y","z"]):
                        state.ppr[f"{ax}_min"]=0.0; state.ppr[f"{ax}_max"]=float(box[i])
                c1,c2,c3=st.columns(3)
                with c1:
                    state.ppr["x_min"]=st.number_input("x min",value=float(state.ppr.get("x_min",0)),step=0.5,key="pr_x1")
                    state.ppr["x_max"]=st.number_input("x max",value=float(state.ppr.get("x_max",box[0])),step=0.5,key="pr_x2")
                with c2:
                    state.ppr["y_min"]=st.number_input("y min",value=float(state.ppr.get("y_min",0)),step=0.5,key="pr_y1")
                    state.ppr["y_max"]=st.number_input("y max",value=float(state.ppr.get("y_max",box[1])),step=0.5,key="pr_y2")
                with c3:
                    state.ppr["z_min"]=st.number_input("z min",value=float(state.ppr.get("z_min",0)),step=0.5,key="pr_z1")
                    state.ppr["z_max"]=st.number_input("z max",value=float(state.ppr.get("z_max",box[2])),step=0.5,key="pr_z2")
            else:
                half = np.sqrt(float(box[0]/2)**2+float(box[1]/2)**2+float(box[2]/2)**2)
                if st.button("Auto-fill", key="pr_as"):
                    for i,ax in enumerate(["x","y","z"]): state.ppr[f"c{ax}"]=float(box[i]/2)
                    state.ppr["r_max"]=half
                c1,c2,c3,c4=st.columns(4)
                with c1: state.ppr["cx"]=st.number_input("cx",value=float(state.ppr.get("cx",box[0]/2)),step=0.5,key="pr_cx")
                with c2: state.ppr["cy"]=st.number_input("cy",value=float(state.ppr.get("cy",box[1]/2)),step=0.5,key="pr_cy")
                with c3: state.ppr["cz"]=st.number_input("cz",value=float(state.ppr.get("cz",box[2]/2)),step=0.5,key="pr_cz")
                with c4: state.ppr["r_max"]=st.number_input("r_max",value=float(state.ppr.get("r_max",half)),step=0.5,key="pr_rmx")


def render_results(results, state):
    st = _get_st(); go = _get_go()
    if not results: st.info("No results."); return
    if "_error" in results: st.error(results["_error"]["error"]); return
    info = results.pop("_info", "")
    if info: st.caption(info)
    valid = {k: v for k, v in results.items() if v.get("error") is None}
    cm = st.radio("Display", ["Overlay","Individual"], index=0, horizontal=True, key="pr_cm")
    colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
    if cm == "Overlay":
        fig = go.Figure()
        for idx, (k, d) in enumerate(valid.items()):
            c = colors[idx % len(colors)]
            y = d.get("ppr_smooth", d["ppr_raw"])
            fig.add_trace(go.Scatter(x=d["freq"], y=y, mode="lines", line=dict(width=2, color=c), name=f"{k} ({d.get('n_atoms',0)} at)"))
        fig.update_layout(xaxis_title="Frequency (THz)", yaxis_title="PPR", yaxis=dict(range=[0,1]), height=500, margin=dict(t=40,b=40,l=60,r=40), legend=dict(orientation="h", y=1.15, font=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True, key="pr_overlay")
    else:
        for k, d in valid.items():
            y = d.get("ppr_smooth", d["ppr_raw"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=d["freq"], y=y, mode="lines", line=dict(width=2), name=k))
            fig.update_layout(title=k, xaxis_title="Frequency (THz)", yaxis_title="PPR", yaxis=dict(range=[0,1]), height=350, margin=dict(t=40,b=40,l=60,r=40), legend=dict(orientation="h", y=1.02, font=dict(size=10)))
            st.plotly_chart(fig, use_container_width=True, key=f"pr_{k}")


def render_summary(results, state):
    if not results or "_error" in results: return None
    lines = [f"{'Group':<16} {'N_atoms':>8} {'max_PPR':>10}"]
    for k, d in results.items():
        if k.startswith("_"): continue
        if d.get("error"): continue
        y = d.get("ppr_smooth", d["ppr_raw"])
        lines.append(f"{k:<16} {d.get('n_atoms',0):>8} {np.max(y):>10.4f}")
    return "\n".join(lines)


def build_export_data(results):
    exports = {}
    for k, d in results.items():
        if k.startswith("_") or d.get("error"): continue
        y = d.get("ppr_smooth", d["ppr_raw"])
        arr = np.column_stack([d["freq"], y, d["ppr_raw"]])
        exports[f"ppr_{k}.txt"] = (f"Freq(THz) PPR_smooth PPR_raw  # {k}", arr)
    return exports
