"""VDOS sidebar + charts."""
from __future__ import annotations
import numpy as np

def _get_st():
    import streamlit as st; return st
def _get_go():
    import plotly.graph_objects as go; return go

ANALYZER_META = {"name": "VDOS", "icon": "\U0001f3b5",
    "description": "Vibrational Density of States"}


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
    gn = st.text_input("Group name", key="vd_gn")
    sel = st.multiselect("Types", opts, key="vd_gt")
    if st.button("+ Add group", key="vd_ag", disabled=not gn or not sel):
        state.vdos["groups"][gn] = [tids[opts.index(x)] for x in sel]
    if state.vdos["groups"]:
        rm = None
        for i, (n, ts) in enumerate(state.vdos["groups"].items()):
            c = st.columns([1,8])
            with c[0]:
                if st.button("x", key=f"vd_rm_{i}"): rm = n
            with c[1]: st.caption(f"{n}: {ts}")
        if rm is not None: del state.vdos["groups"][rm]; st.rerun()

    st.divider(); st.caption("**参数**")
    state.vdos["window"] = st.selectbox("Window", ["hamming","hanning","blackman","none"],
        index=0, key="vd_wn")
    state.vdos["max_freq"] = st.number_input("Max freq (THz)", 1.0, 200.0,
        float(state.vdos["max_freq"]), step=1.0, key="vd_mf")
    state.vdos["smooth_method"] = st.selectbox("Smoothing", ["savgol","gaussian","none"],
        index=0, key="vd_sm")
    state.vdos["smooth_window"] = st.number_input("Smooth window (THz)", 0.1, 10.0,
        float(state.vdos["smooth_window"]), step=0.1, key="vd_sw")

    # Region
    st.divider(); st.caption("**Region**")
    state.vdos["interface_mode"] = st.checkbox("Interface mode", value=state.vdos.get("interface_mode", False), key="vd_if")
    if not state.vdos["interface_mode"]:
        rtype = st.selectbox("Type", ["Box","Spherical"], index=0, key="vd_rt")
        state.vdos["region_type"] = rtype.lower()
        mode = st.selectbox("Mode", ["Full","Custom"], index=0, key="vd_rm")
        state.vdos["region_mode"] = mode.lower()
        if mode == "Custom":
            box = state.universe.dimensions[:3]
            if rtype == "Box":
                if st.button("Auto-fill", key="vd_ab"):
                    for i, ax in enumerate(["x","y","z"]):
                        state.vdos[f"{ax}_min"]=0.0; state.vdos[f"{ax}_max"]=float(box[i])
                c1,c2,c3=st.columns(3)
                with c1:
                    state.vdos["x_min"]=st.number_input("x min",value=float(state.vdos.get("x_min",0)),step=0.5,key="vd_x1")
                    state.vdos["x_max"]=st.number_input("x max",value=float(state.vdos.get("x_max",box[0])),step=0.5,key="vd_x2")
                with c2:
                    state.vdos["y_min"]=st.number_input("y min",value=float(state.vdos.get("y_min",0)),step=0.5,key="vd_y1")
                    state.vdos["y_max"]=st.number_input("y max",value=float(state.vdos.get("y_max",box[1])),step=0.5,key="vd_y2")
                with c3:
                    state.vdos["z_min"]=st.number_input("z min",value=float(state.vdos.get("z_min",0)),step=0.5,key="vd_z1")
                    state.vdos["z_max"]=st.number_input("z max",value=float(state.vdos.get("z_max",box[2])),step=0.5,key="vd_z2")
            else:
                half = np.sqrt(float(box[0]/2)**2+float(box[1]/2)**2+float(box[2]/2)**2)
                if st.button("Auto-fill", key="vd_as"):
                    for i,ax in enumerate(["x","y","z"]): state.vdos[f"c{ax}"]=float(box[i]/2)
                    state.vdos["r_max"]=half
                c1,c2,c3,c4=st.columns(4)
                with c1: state.vdos["cx"]=st.number_input("cx",value=float(state.vdos.get("cx",box[0]/2)),step=0.5,key="vd_cx")
                with c2: state.vdos["cy"]=st.number_input("cy",value=float(state.vdos.get("cy",box[1]/2)),step=0.5,key="vd_cy")
                with c3: state.vdos["cz"]=st.number_input("cz",value=float(state.vdos.get("cz",box[2]/2)),step=0.5,key="vd_cz")
                with c4: state.vdos["r_max"]=st.number_input("r_max",value=float(state.vdos.get("r_max",half)),step=0.5,key="vd_rmx")

    # ── K-L 散度 ──
    st.divider()
    kl_has_vdos = st.session_state.get("vdos_results") is not None
    st.caption("**K-L 散度** (需要先计算 VDOS)")
    gn = list(state.vdos["groups"].keys())
    if len(gn) >= 2:
        c1, c2 = st.columns(2)
        with c1: pg1 = st.selectbox("Group 1", gn, key="vd_kl1")
        with c2: pg2 = st.selectbox("Group 2", gn, key="vd_kl2", index=min(1, len(gn)-1))
        if st.button("+ Add pair", key="vd_kl_add", disabled=pg1==pg2):
            p = sorted([pg1, pg2])
            if p not in state.vdos["kl_pairs"]:
                state.vdos["kl_pairs"].append(list(p))
    if state.vdos["kl_pairs"]:
        rm = None
        for i, (a, b) in enumerate(state.vdos["kl_pairs"]):
            c = st.columns([1, 8])
            with c[0]:
                if st.button("x", key=f"vd_kl_rm_{i}"): rm = i
            with c[1]: st.caption(f"{a} - {b}")
        if rm is not None: del state.vdos["kl_pairs"][rm]; st.rerun()
    c1, c2 = st.columns(2)
    with c1: state.vdos["kl_min_freq"] = st.number_input("Min freq", 0.0, 100.0, float(state.vdos.get("kl_min_freq", 0.1)), step=0.1, key="vd_kl_mi")
    with c2: state.vdos["kl_max_freq"] = st.number_input("Max freq", 0.0, 100.0, float(state.vdos.get("kl_max_freq", 30.0)), step=1.0, key="vd_kl_ma")
    # KL button
    from analyzers.vdos.engine import compute_kl
    if st.button("Compute K-L", key="vd_kl_go", disabled=not kl_has_vdos or not state.vdos["kl_pairs"]):
        state.vdos["kl_results"] = compute_kl(state)

    # ── IAR ──
    st.divider()
    kl_res = state.vdos.get("kl_results")
    iar_pairs = []
    if kl_res and not isinstance(kl_res, dict) == False:
        for k, r in kl_res.items():
            if isinstance(r, dict) and r.get("KL_AB", 0) > 1.0:
                iar_pairs.append(k)
    st.caption(f"**IAR** (KL>1 的配对: {len(iar_pairs)})")
    if iar_pairs:
        st.caption("KL>1 配对的非弹性散射贡献")
        state.vdos["traj_low_T"] = st.text_input("Low-T force traj", value=state.vdos.get("traj_low_T", ""), key="vd_iar_traj", placeholder="低温力轨迹")
        state.vdos["iar_window"] = st.number_input("Interface window (A)", 0.5, 50.0, float(state.vdos.get("iar_window", 5.0)), step=0.5, key="vd_iar_w")
        from analyzers.vdos.engine import compute_iar
        if st.button("Compute IAR", key="vd_iar_go", disabled=not state.vdos.get("traj_low_T")):
            state.vdos["iar_results"] = compute_iar(state)


def render_results(results, state):
    st = _get_st(); go = _get_go()
    if not results: st.info("No results."); return
    if "_error" in results: st.error(results["_error"]["error"]); return
    info = results.pop("_info", "")
    if info: st.caption(info)
    valid = {k: v for k, v in results.items() if v.get("error") is None}
    cm = st.radio("Display", ["Overlay","Individual"], index=0, horizontal=True, key="vd_cm")
    colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
    if cm == "Overlay":
        fig = go.Figure()
        for idx, (k, d) in enumerate(valid.items()):
            c = colors[idx % len(colors)]
            y = d.get("vdos_smooth", d["vdos_raw"])
            fig.add_trace(go.Scatter(x=d["freq"], y=y, mode="lines", line=dict(width=2, color=c), name=f"{k} ({d.get('n_atoms',0)} at)"))
        fig.update_layout(xaxis_title="Frequency (THz)", yaxis_title="VDOS", height=500, margin=dict(t=40,b=40,l=60,r=40), legend=dict(orientation="h", y=1.15, font=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True, key="vd_overlay")
    else:
        for k, d in valid.items():
            y = d.get("vdos_smooth", d["vdos_raw"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=d["freq"], y=y, mode="lines", line=dict(width=2), name=k))
            fig.update_layout(title=k, xaxis_title="Frequency (THz)", yaxis_title="VDOS", height=350, margin=dict(t=40,b=40,l=60,r=40), legend=dict(orientation="h", y=1.02, font=dict(size=10)))
            st.plotly_chart(fig, use_container_width=True, key=f"vd_{k}")

    # KL Table
    kl = state.vdos.get("kl_results")
    if kl and "_error" not in kl:
        st.subheader("K-L Divergence")
        rows = []
        for k, r in kl.items():
            if r.get("error"): continue
            rows.append([k, f"{r['KL_AB']:.4f}", f"{r['KL_BA']:.4f}", f"{r['JS']:.4f}", f"{r['Overlap']:.4f}", f"{r['Cosine']:.4f}"])
        if rows:
            st.dataframe(rows, column_config={0:"Pair",1:"KL(A||B)",2:"KL(B||A)",3:"JS",4:"Overlap",5:"Cosine"}, use_container_width=True)

    # IAR Table
    iar = state.vdos.get("iar_results")
    if iar and "_error" not in iar:
        st.subheader("IAR")
        rows = []
        for k, r in iar.items():
            if r.get("error"): continue
            rows.append([k, f"{r['sigma_F']:.6f}"])
        if rows:
            st.dataframe(rows, column_config={0:"Pair",1:"sigma_F"}, use_container_width=True)


def render_summary(results, state):
    if not results or "_error" in results: return None
    lines = [f"{'Group':<16} {'N_atoms':>8} {'max_VDOS':>12}"]
    for k, d in results.items():
        if k.startswith("_"): continue
        if d.get("error"): continue
        y = d.get("vdos_smooth", d["vdos_raw"])
        lines.append(f"{k:<16} {d.get('n_atoms',0):>8} {np.max(y):>12.4f}")
    return "\n".join(lines)


def build_export_data(results):
    exports = {}
    for k, d in results.items():
        if k.startswith("_") or d.get("error"): continue
        y = d.get("vdos_smooth", d["vdos_raw"])
        arr = np.column_stack([d["freq"], y, d["vdos_raw"]])
        exports[f"vdos_{k}.txt"] = (f"Freq(THz) VDOS_smooth VDOS_raw  # {k}", arr)
    return exports
