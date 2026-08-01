"""Spectral Heat Flux: sidebar + spectrum charts."""
from __future__ import annotations
import numpy as np

def _get_st():
    import streamlit as st; return st
def _get_go():
    import plotly.graph_objects as go; return go

ANALYZER_META = {"name": "Spectral Heat Flux", "icon": "\U0001f525",
    "description": "Interface thermal conductance spectrum G(w)"}


def render_sidebar(state: object):
    st = _get_st()
    st.subheader(f"{ANALYZER_META['icon']} {ANALYZER_META['name']}")

    # Sampling guidance
    with st.expander("Sampling requirements", expanded=False):
        st.markdown("""
        - 建议总帧数 >= 5000
        - 频率分辨率 df = 1/(N_seg * dt_frame) THz
        - Nyquist 频率 = 1/(2 * dt_frame) THz
        - 收敛判据: |mean|/RMS < 0.3
        """)

    # Files
    st.caption("**Force Trajectory Files**")
    files_text = st.text_area("One file per line", value="\n".join(state.spectral_hf.get("traj_files", [])),
                              placeholder="e.g. D:/.../trajectory_force1.xyz", height=100, key="shf_files")
    state.spectral_hf["traj_files"] = [f.strip() for f in files_text.split("\n") if f.strip()]

    # Channels
    st.divider(); st.caption("**Channels**")
    ch_name = st.text_input("Channel name", key="shf_cn")
    c1, c2 = st.columns(2)
    with c1: L_str = st.text_input("L types (comma)", "1,2", key="shf_lt")
    with c2: R_str = st.text_input("R types (comma)", "3,4,5,6,7", key="shf_rt")
    if st.button("+ Add channel", key="shf_ac", disabled=not ch_name):
        state.spectral_hf["channels"][ch_name] = {
            "L": [int(x.strip()) for x in L_str.split(",") if x.strip()],
            "R": [int(x.strip()) for x in R_str.split(",") if x.strip()],
        }
    if state.spectral_hf["channels"]:
        rm = None
        for i, (n, ch) in enumerate(state.spectral_hf["channels"].items()):
            c = st.columns([1, 8])
            with c[0]:
                if st.button("x", key=f"shf_rc_{i}"): rm = n
            with c[1]: st.caption(f"{n}: L={ch['L']} R={ch['R']}")
        if rm is not None: del state.spectral_hf["channels"][rm]; st.rerun()

    # Params
    st.divider(); st.caption("**Parameters**")
    c1, c2 = st.columns(2)
    with c1: state.spectral_hf["timestep"] = st.number_input("Timestep (ps)", 0.0001, 10.0, float(state.spectral_hf.get("timestep", 0.001)), step=0.0001, format="%.4f", key="shf_ts")
    with c2: state.spectral_hf["dump_freq"] = st.number_input("Dump freq", 1, 100000, int(state.spectral_hf.get("dump_freq", 20)), step=1, key="shf_df")
    state.spectral_hf["interface_width"] = st.number_input("Interface width (A)", 0.0, 50.0, float(state.spectral_hf.get("interface_width", 10.0)), step=0.5, key="shf_iw")
    state.spectral_hf["n_segment"] = st.slider("FFT segment length", 64, 2048, int(state.spectral_hf.get("n_segment", 256)), step=64, key="shf_ns")
    state.spectral_hf["overlap"] = st.slider("Overlap", 0.0, 0.9, float(state.spectral_hf.get("overlap", 0.5)), step=0.05, key="shf_ov")
    c1, c2 = st.columns(2)
    with c1: state.spectral_hf["min_freq"] = st.number_input("Min freq", 0.0, 100.0, float(state.spectral_hf.get("min_freq", 0.3)), step=0.1, key="shf_mi")
    with c2: state.spectral_hf["max_freq"] = st.number_input("Max freq", 0.0, 200.0, float(state.spectral_hf.get("max_freq", 25.0)), step=0.5, key="shf_ma")
    state.spectral_hf["smooth_method"] = st.selectbox("Smoothing", ["savgol", "none"], index=0 if state.spectral_hf.get("smooth_method","savgol")=="savgol" else 1, key="shf_sm")


def render_results(results, state):
    st = _get_st(); go = _get_go()
    if not results: st.info("No results yet."); return
    if "_error" in results:
        st.error(results["_error"]["error"]); return
    area = results.pop("_area", 0); frames = results.pop("_frames", 0)
    st.caption(f"Area: {area:.1f} A^2 | Frames: {frames}")

    cm = st.radio("Display", ["Overlay", "Individual"], index=0, horizontal=True, key="shf_cm")
    colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
    valid = {k: v for k, v in results.items() if k not in ("_area","_frames") and v.get("error") is None}

    if cm == "Overlay":
        fig = go.Figure()
        for idx, (k, d) in enumerate(valid.items()):
            c = colors[idx % len(colors)]
            y = d.get("q_smooth", d["q_rms"])
            conv = d.get("convergence", 0)
            leg = f"{k} (conv={conv:.2f})"
            fig.add_trace(go.Scatter(x=d["freq"], y=y, mode="lines", line=dict(width=2, color=c), name=leg))
        fig.update_layout(xaxis_title="Frequency (THz)", yaxis_title="q (GW/m^2/THz)", height=500,
            margin=dict(t=40,b=40,l=60,r=40), legend=dict(orientation="h", y=1.15, font=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True, key="shf_overlay")
    else:
        for k, d in valid.items():
            y = d.get("q_smooth", d["q_rms"]); conv = d.get("convergence", 0)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=d["freq"], y=y, mode="lines", line=dict(width=2), name=f"{k} (conv={conv:.2f})"))
            fig.update_layout(title=k, xaxis_title="Frequency (THz)", yaxis_title="q (GW/m^2/THz)",
                height=350, margin=dict(t=40,b=40,l=60,r=40), legend=dict(orientation="h", y=1.02, font=dict(size=10)))
            st.plotly_chart(fig, use_container_width=True, key=f"shf_{k}")


def render_summary(results, state):
    if not results or "_error" in results: return None
    lines = [f"{'Channel':<20} {'N_seg':>8} {'conv':>8} {'max_q':>12}"]
    for k, d in results.items():
        if k.startswith("_"): continue
        if d.get("error"): continue
        y = d.get("q_smooth", d["q_rms"])
        lines.append(f"{k:<20} {d.get('n_segments',0):>8} {d.get('convergence',0):>8.3f} {np.max(y):>12.4f}")
    return "\n".join(lines)


def build_export_data(results):
    exports = {}
    for k, d in results.items():
        if k.startswith("_") or d.get("error"): continue
        y = d.get("q_smooth", d["q_rms"])
        arr = np.column_stack([d["freq"], y, d["q_rms"]])
        exports[f"spectral_hf_{k}.txt"] = (f"Freq(THz) q_smooth q_raw  # {k}", arr)
    return exports
