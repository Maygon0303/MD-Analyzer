"""MSD analyzer: sidebar controls and result rendering."""
from __future__ import annotations
import numpy as np

def _get_st():
    import streamlit as st; return st

def _get_go():
    import plotly.graph_objects as go; return go

ANALYZER_META = {"name": "MSD", "icon": "\U0001f4c8", "description": "均方位移 & 扩散系数"}


def render_sidebar(state: object):
    st = _get_st()
    st.subheader(f"{ANALYZER_META['icon']} {ANALYZER_META['name']}")
    type_options = [f"type {t} ({c})" for t, c in state.atom_types]
    type_ids = [t for t, _ in state.atom_types]
    if len(type_options) == 0: st.warning("请先加载文件。"); return

    st.caption("**添加分析选项**")
    selected_labels = st.multiselect("原子类型 (可多选)", type_options, key="msd_sel_types")
    selected_ids = [type_ids[type_options.index(lbl)] for lbl in selected_labels]

    st.caption("**区域选择**")
    state.msd["interface_mode"] = st.checkbox("Interface mode", value=state.msd.get("interface_mode", False), key="msd_if")
    if state.msd["interface_mode"]:
        marker_options = [f"type {t} ({c})" for t, c in state.atom_types]
        m = st.selectbox("Surface marker", marker_options, key="msd_im")
        state.msd["surface_marker_type"] = type_ids[marker_options.index(m)]
        state.msd["interface_cutoff"] = st.slider("Cutoff", 0.5, 20.0, float(state.msd.get("interface_cutoff", 5.0)), 0.5, key="msd_co")
        state.msd["bulk_margin"] = st.slider("Margin", 0.0, 20.0, float(state.msd.get("bulk_margin", 2.0)), 0.5, key="msd_ma")
    else:
        rtype = st.selectbox("Type", ["Box", "Spherical"], index=0 if state.msd.get("region_type","box")=="box" else 1, key="msd_rt")
        state.msd["region_type"] = rtype.lower()
        mode = st.selectbox("Mode", ["Full","Unified","Independent"], index=["full","unified","independent"].index(state.msd.get("region_mode","full")), key="msd_rm")
        state.msd["region_mode"] = mode.lower()
        if mode != "Full":
            box_dims = state.universe.dimensions[:3] if state.universe else (20.0, 20.0, 20.0)
            if rtype == "Box":
                if st.button("Auto-fill from box", key="msd_ab"):
                    for w in (["ref"] if mode=="Unified" else ["ref","tgt"]):
                        for i, ax in enumerate(["x","y","z"]):
                            state.msd[f"{w}_{ax}_min"] = 0.0; state.msd[f"{w}_{ax}_max"] = float(box_dims[i])
                targets = ["ref"] if mode == "Unified" else ["ref", "tgt"]
                for w in targets:
                    st.caption(f"**{w.upper()}**")
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        state.msd[f"{w}_x_min"] = st.number_input(f"{w} x min", value=float(state.msd.get(f"{w}_x_min",0)), step=0.5, key=f"msd_{w}x1")
                        state.msd[f"{w}_x_max"] = st.number_input(f"{w} x max", value=float(state.msd.get(f"{w}_x_max",box_dims[0])), step=0.5, key=f"msd_{w}x2")
                    with c2:
                        state.msd[f"{w}_y_min"] = st.number_input(f"{w} y min", value=float(state.msd.get(f"{w}_y_min",0)), step=0.5, key=f"msd_{w}y1")
                        state.msd[f"{w}_y_max"] = st.number_input(f"{w} y max", value=float(state.msd.get(f"{w}_y_max",box_dims[1])), step=0.5, key=f"msd_{w}y2")
                    with c3:
                        state.msd[f"{w}_z_min"] = st.number_input(f"{w} z min", value=float(state.msd.get(f"{w}_z_min",0)), step=0.5, key=f"msd_{w}z1")
                        state.msd[f"{w}_z_max"] = st.number_input(f"{w} z max", value=float(state.msd.get(f"{w}_z_max",box_dims[2])), step=0.5, key=f"msd_{w}z2")
            else:
                half = np.sqrt(float(box_dims[0]/2)**2 + float(box_dims[1]/2)**2 + float(box_dims[2]/2)**2)
                if st.button("Auto-fill center", key="msd_as"):
                    for w in (["ref"] if mode=="Unified" else ["ref","tgt"]):
                        for i, ax in enumerate(["x","y","z"]): state.msd[f"{w}_c{ax}"] = float(box_dims[i]/2)
                        state.msd[f"{w}_r_max"] = half
                targets = ["ref"] if mode == "Unified" else ["ref", "tgt"]
                for w in targets:
                    st.caption(f"**{w.upper()}**")
                    c1, c2, c3, c4 = st.columns(4)
                    with c1: state.msd[f"{w}_cx"] = st.number_input(f"{w} cx", value=float(state.msd.get(f"{w}_cx",box_dims[0]/2)), step=0.5, key=f"msd_{w}cx")
                    with c2: state.msd[f"{w}_cy"] = st.number_input(f"{w} cy", value=float(state.msd.get(f"{w}_cy",box_dims[1]/2)), step=0.5, key=f"msd_{w}cy")
                    with c3: state.msd[f"{w}_cz"] = st.number_input(f"{w} cz", value=float(state.msd.get(f"{w}_cz",box_dims[2]/2)), step=0.5, key=f"msd_{w}cz")
                    with c4: state.msd[f"{w}_r_max"] = st.number_input(f"{w} r_max", value=float(state.msd.get(f"{w}_r_max",half)), step=0.5, key=f"msd_{w}rm")

    # Add button
    if len(selected_ids) == 1: label = f"Type {selected_ids[0]}"
    else: label = "+".join(str(t) for t in selected_ids)
    if st.button("+ Add selection", use_container_width=True, key="msd_add", disabled=len(selected_ids)==0):
        entry = (selected_ids, label)
        if entry not in [(s[0], s[1]) for s in state.msd["selections"]]:
            state.msd["selections"].append((selected_ids, label))

    if state.msd["selections"]:
        st.caption("**Selections:**"); to_remove = None
        for i, entry in enumerate(state.msd["selections"]):
            if len(entry) >= 2: lbl = entry[1]
            else: lbl = str(entry)
            cols = st.columns([1,8])
            with cols[0]:
                if st.button("x", key=f"msd_rm_{i}"): to_remove = i
            with cols[1]: st.caption(lbl)
        if to_remove is not None: state.msd["selections"].pop(to_remove); st.rerun()

    st.divider(); st.caption("**Parameters**")
    state.msd["timestep"] = st.number_input("Timestep (ps/frame)", 0.00001, 10.0, value=float(state.msd["timestep"]), step=0.0001, format="%.4f", key="msd_ts")
    state.msd["fit_start"] = st.slider("Fit start frame", 0, 500, value=int(state.msd["fit_start"]), step=1, key="msd_fs")
    state.msd["com_subtract"] = st.checkbox("Subtract COM drift", value=state.msd["com_subtract"], key="msd_cm")
    state.msd["show_fit"] = st.checkbox("Show fit lines", value=state.msd["show_fit"], key="msd_sf")


# Results
def render_results(results, state):
    st = _get_st(); go = _get_go()
    if not results: st.info("No results yet."); return
    valid = {k: v for k, v in results.items() if v.get("error") is None}
    errors = {k: v for k, v in results.items() if v.get("error")}
    for key, data in errors.items(): st.warning(f"**{data.get('label',key)}**: {data['error']}")
    if not valid: return

    show_fit = state.msd.get("show_fit", True)
    new_mode = st.radio("Display mode", ["Overlay", "Individual"],
                        index=0 if state.msd.get("chart_mode","overlay")=="overlay" else 1, horizontal=True, key="msd_cm")
    state.msd["chart_mode"] = new_mode.lower()
    if new_mode == "Overlay": _render_overlay(valid, show_fit, go, st)
    else: _render_individual(valid, show_fit, go, st)


def _build_legend(data, key):
    label = data.get("label", key); D = data.get("D"); R2 = data.get("R2")
    if D is not None:
        s = f"{label}  D={D:.2f} x10^-9 m^2/s"
        if R2 is not None: s += f"  R^2={R2:.3f}"
        return s
    return label


def _render_overlay(valid, show_fit, go, st):
    colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
    fig = go.Figure()
    for idx, (key, data) in enumerate(valid.items()):
        color = colors[idx % len(colors)]; D_val = data.get("D")
        fig.add_trace(go.Scatter(x=data["t"], y=data["msd"], mode="lines", line=dict(width=2, color=color), name=_build_legend(data, key)))
        if show_fit and D_val is not None and data.get("slope") is not None:
            fs = _get_fit_start(key); t_fit = data["t"][fs:]; slope = data["slope"]
            intercept = np.mean(data["msd"][fs:] - slope * data["t"][fs:])
            fig.add_trace(go.Scatter(x=t_fit, y=slope*t_fit+intercept, mode="lines", line=dict(width=1.5, color=color, dash="dash"), showlegend=False))
    y_max = max(np.nanmax(d["msd"]) for d in valid.values()); x_max = max(np.nanmax(d["t"]) for d in valid.values())
    fig.update_layout(xaxis_title="t (ps)", yaxis_title="MSD (A^2)", xaxis=dict(range=[0, x_max*1.02]), yaxis=dict(range=[0, y_max*1.05]), height=500, margin=dict(t=40,b=40,l=60,r=40), legend=dict(orientation="h", y=1.18, font=dict(size=10)))
    st.plotly_chart(fig, use_container_width=True, key="msd_overlay")


def _render_individual(valid, show_fit, go, st):
    for key, data in valid.items():
        D_val = data.get("D"); label = data.get("label", key)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data["t"], y=data["msd"], mode="lines", line=dict(width=2), name=_build_legend(data, key)))
        if show_fit and D_val is not None and data.get("slope") is not None:
            fs = _get_fit_start(key); t_fit = data["t"][fs:]; slope = data["slope"]
            intercept = np.mean(data["msd"][fs:] - slope * data["t"][fs:])
            fig.add_trace(go.Scatter(x=t_fit, y=slope*t_fit+intercept, mode="lines", line=dict(width=1.5, dash="dash"), name="fit"))
        y_max = np.nanmax(data["msd"]); x_max = np.nanmax(data["t"])
        fig.update_layout(title=label, xaxis_title="t (ps)", yaxis_title="MSD (A^2)", xaxis=dict(range=[0, x_max*1.02]), yaxis=dict(range=[0, y_max*1.08]), height=380, margin=dict(t=50,b=40,l=60,r=40), legend=dict(orientation="h", y=1.02, font=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True, key=f"msd_{key}")


def _get_fit_start(_key):
    try:
        st = _get_st(); return st.session_state.state.msd.get("fit_start", 9)
    except: return 9


def render_summary(results, state):
    if not results: return None
    lines = [f"{'Selection':<28} {'N_atoms':>8} {'D (x10^-9 m^2/s)':>18} {'R^2':>8}", "-"*66]
    for k, d in results.items():
        lbl = d.get("label", k); n = d.get("n_atoms", 0); D = d.get("D"); R2 = d.get("R2"); err = d.get("error")
        if err: lines.append(f"{lbl:<28} {'ERROR':>8}   {err}")
        elif D is not None: lines.append(f"{lbl:<28} {n:>8} {D:>18.3f} {R2:>8.4f}" if R2 is not None else f"{lbl:<28} {n:>8} {D:>18.3f} {'N/A':>8}")
        else: lines.append(f"{lbl:<28} {n:>8} {'fit failed':>18}")
    return "\n".join(lines)


def build_export_data(results):
    exports = {}
    for k, d in results.items():
        if d.get("error"): continue
        arr = np.column_stack([d["t"], d["msd"]])
        exports[f"msd_{k}.txt"] = (f"t(ps)  MSD(A^2)  # {k}", arr)
    return exports
