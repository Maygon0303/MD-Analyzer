"""RDF analyzer: sidebar controls and result rendering."""
from __future__ import annotations
import numpy as np

def _get_st():
    import streamlit as st
    return st

def _get_go():
    import plotly.graph_objects as go
    return go

ANALYZER_META = {"name": "RDF", "icon": "\U0001f4ca",
    "description": "Radial Distribution Function & Coordination Number"}


def render_sidebar(state: object):
    st = _get_st()
    st.subheader(f"{ANALYZER_META['icon']} {ANALYZER_META['name']}")
    type_options = [f"type {t} ({c} atoms)" for t, c in state.atom_types]
    type_ids = [t for t, _ in state.atom_types]
    if len(type_options) == 0:
        st.warning("Load files first."); return

    col1, col2 = st.columns(2)
    with col1:
        ref_sel = st.selectbox("Ref type", type_options, key="rdf_ref_sel")
        ref_type = type_ids[type_options.index(ref_sel)]
    with col2:
        tgt_sel = st.selectbox("Tgt type", type_options, key="rdf_tgt_sel")
        tgt_type = type_ids[type_options.index(tgt_sel)]

    if st.button("+ Add pair", use_container_width=True):
        pair = (ref_type, tgt_type)
        if pair not in state.rdf["pairs"]: state.rdf["pairs"].append(pair)

    if state.rdf["pairs"]:
        st.caption("**Selected pairs:**"); to_remove = None
        for i, (r, t) in enumerate(state.rdf["pairs"]):
            cols = st.columns([1, 8])
            with cols[0]:
                if st.button("x", key=f"rm_pair_{i}"): to_remove = i
            with cols[1]: st.caption(f"type {r} -> type {t}")
        if to_remove is not None:
            state.rdf["pairs"].pop(to_remove); st.rerun()

    st.divider()
    st.caption("**Region**")
    state.rdf["interface_mode"] = st.checkbox("Interface mode", value=state.rdf.get("interface_mode", False), key="rdf_if")
    if state.rdf["interface_mode"]:
        marker_options = [f"type {t} ({c})" for t, c in state.atom_types]
        m = st.selectbox("Surface marker", marker_options, key="rdf_im")
        state.rdf["surface_marker_type"] = type_ids[marker_options.index(m)]
        state.rdf["interface_cutoff"] = st.slider("Cutoff", 0.5, 20.0, float(state.rdf.get("interface_cutoff", 5.0)), 0.5, key="rdf_co")
        state.rdf["bulk_margin"] = st.slider("Margin", 0.0, 20.0, float(state.rdf.get("bulk_margin", 2.0)), 0.5, key="rdf_ma")
    else:
        rtype = st.selectbox("Type", ["Box", "Spherical"], index=0 if state.rdf.get("region_type","box")=="box" else 1, key="rdf_rt")
        state.rdf["region_type"] = rtype.lower()
        mode = st.selectbox("Mode", ["Full","Unified","Independent"], index=["full","unified","independent"].index(state.rdf.get("region_mode","independent")), key="rdf_rm")
        state.rdf["region_mode"] = mode.lower()
        if mode != "Full":
            box_dims = state.universe.dimensions[:3] if state.universe else (20.0, 20.0, 20.0)
            if rtype == "Box":
                if st.button("Auto-fill from box", key="rdf_ab"):
                    for w in (["ref"] if mode=="Unified" else ["ref","tgt"]):
                        for i, ax in enumerate(["x","y","z"]):
                            state.rdf[f"{w}_{ax}_min"] = 0.0; state.rdf[f"{w}_{ax}_max"] = float(box_dims[i])
                targets = ["ref"] if mode == "Unified" else ["ref", "tgt"]
                for w in targets:
                    st.caption(f"**{w.upper()}**")
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        state.rdf[f"{w}_x_min"] = st.number_input(f"{w} x min", value=float(state.rdf.get(f"{w}_x_min",0)), step=0.5, key=f"rdf_{w}x1")
                        state.rdf[f"{w}_x_max"] = st.number_input(f"{w} x max", value=float(state.rdf.get(f"{w}_x_max",box_dims[0])), step=0.5, key=f"rdf_{w}x2")
                    with c2:
                        state.rdf[f"{w}_y_min"] = st.number_input(f"{w} y min", value=float(state.rdf.get(f"{w}_y_min",0)), step=0.5, key=f"rdf_{w}y1")
                        state.rdf[f"{w}_y_max"] = st.number_input(f"{w} y max", value=float(state.rdf.get(f"{w}_y_max",box_dims[1])), step=0.5, key=f"rdf_{w}y2")
                    with c3:
                        state.rdf[f"{w}_z_min"] = st.number_input(f"{w} z min", value=float(state.rdf.get(f"{w}_z_min",0)), step=0.5, key=f"rdf_{w}z1")
                        state.rdf[f"{w}_z_max"] = st.number_input(f"{w} z max", value=float(state.rdf.get(f"{w}_z_max",box_dims[2])), step=0.5, key=f"rdf_{w}z2")
            else:
                half = np.sqrt(float(box_dims[0]/2)**2 + float(box_dims[1]/2)**2 + float(box_dims[2]/2)**2)
                if st.button("Auto-fill center", key="rdf_as"):
                    for w in (["ref"] if mode=="Unified" else ["ref","tgt"]):
                        for i, ax in enumerate(["x","y","z"]): state.rdf[f"{w}_c{ax}"] = float(box_dims[i]/2)
                        state.rdf[f"{w}_r_max"] = half
                targets = ["ref"] if mode == "Unified" else ["ref", "tgt"]
                for w in targets:
                    st.caption(f"**{w.upper()}**")
                    c1, c2, c3, c4 = st.columns(4)
                    with c1: state.rdf[f"{w}_cx"] = st.number_input(f"{w} cx", value=float(state.rdf.get(f"{w}_cx",box_dims[0]/2)), step=0.5, key=f"rdf_{w}cx")
                    with c2: state.rdf[f"{w}_cy"] = st.number_input(f"{w} cy", value=float(state.rdf.get(f"{w}_cy",box_dims[1]/2)), step=0.5, key=f"rdf_{w}cy")
                    with c3: state.rdf[f"{w}_cz"] = st.number_input(f"{w} cz", value=float(state.rdf.get(f"{w}_cz",box_dims[2]/2)), step=0.5, key=f"rdf_{w}cz")
                    with c4: state.rdf[f"{w}_r_max"] = st.number_input(f"{w} r_max", value=float(state.rdf.get(f"{w}_r_max",half)), step=0.5, key=f"rdf_{w}rm")

    st.divider(); st.caption("**RDF parameters**")
    state.rdf["r_max"] = st.number_input("r_max", 5.0, 30.0, value=state.rdf["r_max"], step=1.0, key="rdf_r_max", help="Unit: A")
    state.rdf["dr"] = st.number_input("bin width dr", 0.01, 0.5, value=state.rdf["dr"], step=0.01, key="rdf_dr", help="Unit: A")
    state.rdf["n_sample_frames"] = st.slider("Sample frames", 10, 500, value=state.rdf["n_sample_frames"], step=10, key="rdf_n_frames")


def render_results(results: dict, state: object):
    st = _get_st(); go = _get_go()
    if not results: st.info("No results yet."); return
    valid = {k: v for k, v in results.items() if v.get("error") is None}
    errors = {k: v for k, v in results.items() if v.get("error")}
    for key, data in errors.items(): st.warning(f"**{key}**: {data['error']}")
    if not valid: return
    chart_mode = state.rdf.get("chart_mode", "individual")
    new_mode = st.radio("Display mode", ["Overlay (all on one plot)", "Individual (one per pair)"],
                        index=1 if chart_mode=="individual" else 0, horizontal=True, key="rdf_cm")
    state.rdf["chart_mode"] = "overlay" if "Overlay" in new_mode else "individual"
    if state.rdf["chart_mode"] == "overlay": _render_rdf_overlay(valid, go, st)
    else: _render_rdf_individual(valid, go, st)


def _render_rdf_overlay(valid, go, st):
    colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
    tab_g, tab_cn = st.tabs(["g(r)", "CN(r)"])
    with tab_g:
        fig = go.Figure()
        for idx, (key, data) in enumerate(valid.items()):
            color = colors[idx % len(colors)]
            fig.add_trace(go.Scatter(x=data["r"], y=data["g"], mode="lines", line=dict(width=2, color=color), name=key))
            if data.get("peaks"):
                fig.add_trace(go.Scatter(x=[data["peaks"]["r_peak"]], y=[data["peaks"]["g_peak"]], mode="markers", marker=dict(color=color, size=8, symbol="triangle-down"), showlegend=False))
        fig.add_hline(y=1.0, line_dash="dash", line_color="gray", annotation_text="g=1")
        fig.update_layout(xaxis_title="r (A)", yaxis_title="g(r)", height=500, margin=dict(t=40,b=40), legend=dict(orientation="h", y=1.12, font=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True, key="g_overlay")
    with tab_cn:
        fig2 = go.Figure()
        for idx, (key, data) in enumerate(valid.items()):
            color = colors[idx % len(colors)]
            fig2.add_trace(go.Scatter(x=data["r"], y=data["cn"], mode="lines", line=dict(width=2, color=color), name=key))
            if data.get("peaks") and not np.isnan(data["peaks"].get("r_min", np.nan)):
                fig2.add_trace(go.Scatter(x=[data["peaks"]["r_min"]], y=[data["peaks"]["cn_min"]], mode="markers", marker=dict(color=color, size=8, symbol="circle"), showlegend=False))
        fig2.update_layout(xaxis_title="r (A)", yaxis_title="CN(r)", height=500, margin=dict(t=40,b=40), legend=dict(orientation="h", y=1.12, font=dict(size=10)))
        st.plotly_chart(fig2, use_container_width=True, key="cn_overlay")


def _render_rdf_individual(valid, go, st):
    for pair_key, data in valid.items():
        ref_t, tgt_t = pair_key.split("_")
        st.subheader(f"type {ref_t}  ->  type {tgt_t}")
        st.caption(f"N_ref = {data['n_ref']}, N_tgt = {data['n_tgt']}")
        tab_g, tab_cn = st.tabs(["g(r)", "CN(r)"])
        with tab_g:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=data["r"], y=data["g"], mode="lines", line=dict(width=2), name="g(r)"))
            fig.add_hline(y=1.0, line_dash="dash", line_color="gray", annotation_text="g=1")
            if data.get("peaks"):
                p = data["peaks"]
                fig.add_trace(go.Scatter(x=[p["r_peak"]], y=[p["g_peak"]], mode="markers+text", marker=dict(color="red", size=10, symbol="triangle-down"), text=[f"r={p['r_peak']:.2f}, g={p['g_peak']:.3f}"], textposition="top center", name="1st peak"))
            fig.update_layout(xaxis_title="r (A)", yaxis_title="g(r)", height=450, margin=dict(t=40,b=40))
            st.plotly_chart(fig, use_container_width=True, key=f"g_{pair_key}")
        with tab_cn:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=data["r"], y=data["cn"], mode="lines", line=dict(width=2, color="green"), name="CN(r)"))
            if data.get("peaks"):
                p = data["peaks"]
                if not np.isnan(p["r_min"]):
                    fig2.add_trace(go.Scatter(x=[p["r_min"]], y=[p["cn_min"]], mode="markers+text", marker=dict(color="green", size=10, symbol="circle"), text=[f"CN({p['r_min']:.2f})={p['cn_min']:.2f}"], textposition="top center", name="1st min CN"))
            fig2.update_layout(xaxis_title="r (A)", yaxis_title="CN(r)", height=450, margin=dict(t=40,b=40))
            st.plotly_chart(fig2, use_container_width=True, key=f"cn_{pair_key}")


def render_summary(results, state):
    if not results: return None
    lines = []
    for k, d in results.items():
        if d.get("error"): lines.append(f"{k}: ERROR - {d['error']}"); continue
        p = d.get("peaks")
        if p: lines.append(f"{k}: r_peak={p['r_peak']:.3f} A, g_peak={p['g_peak']:.3f}, r_min={p['r_min']:.3f} A, CN_1st={p['cn_min']:.3f}")
        else: lines.append(f"{k}: computed (no peaks detected)")
    return "\n".join(lines)


def build_export_data(results):
    exports = {}
    for k, d in results.items():
        if d.get("error"): continue
        arr = np.column_stack([d["r"], d["g"], d["cn"]])
        header = f"r(A)  g(r)  CN(r)  # {k}"
        exports[f"rdf_{k}.txt"] = (header, arr)
    return exports
