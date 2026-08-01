"""H-Bond analyzer: sidebar controls and result rendering."""
from __future__ import annotations
import numpy as np

def _get_st():
    import streamlit as st; return st

def _get_go():
    import plotly.graph_objects as go; return go

ANALYZER_META = {"name": "H-Bond", "icon": "\U0001f517",
    "description": "Hydrogen Bond analysis & Lifetime"}


def render_sidebar(state: object):
    st = _get_st()
    st.subheader(f"{ANALYZER_META['icon']} {ANALYZER_META['name']}")
    opts = [f"type {t} ({c})" for t, c in state.atom_types]
    tids = [t for t, _ in state.atom_types]
    if not opts: st.warning("Load files first."); return

    st.caption("**HB pair (D-H...A)**")
    c1, c2, c3 = st.columns(3)
    with c1:
        ds = st.selectbox("Donor", opts, key="hb_d")
        don = tids[opts.index(ds)]
    with c2:
        hs = st.selectbox("Hydrogen", opts, key="hb_h")
        hyd = tids[opts.index(hs)]
    with c3:
        as_ = st.selectbox("Acceptor", opts, key="hb_a")
        acc = tids[opts.index(as_)]

    col1, col2 = st.columns(2)
    with col1:
        custom_label = st.text_input("Label (optional)", "", key="hb_label",
                                     placeholder=f"{don}-{acc}")
    with col2:
        pass

    label = custom_label if custom_label else f"{don}-{acc}"
    if st.button("+ Add pair", use_container_width=True, key="hb_add"):
        entry = (don, hyd, acc, label)
        if entry not in state.hbond["pairs"]:
            state.hbond["pairs"].append(entry)

    if state.hbond["pairs"]:
        st.caption("**Pairs:**"); rm = None
        for i, (d, h, a, lbl) in enumerate(state.hbond["pairs"]):
            c = st.columns([1, 8])
            with c[0]:
                if st.button("x", key=f"hb_rm_{i}"): rm = i
            with c[1]: st.caption(f"{lbl} (D:{d} H:{h} A:{a})")
        if rm is not None: state.hbond["pairs"].pop(rm); st.rerun()

    st.divider(); st.caption("**Region**")
    state.hbond["interface_mode"] = st.checkbox("Interface mode",
        value=state.hbond.get("interface_mode", False), key="hb_if")
    if state.hbond["interface_mode"]:
        mopts = [f"type {t} ({c})" for t, c in state.atom_types]
        m = st.selectbox("Surface marker", mopts, key="hb_im")
        state.hbond["surface_marker_type"] = tids[mopts.index(m)]
        state.hbond["interface_cutoff"] = st.slider("Cutoff", 0.5, 20.0,
            float(state.hbond.get("interface_cutoff", 5.0)), 0.5, key="hb_co")
        state.hbond["bulk_margin"] = st.slider("Margin", 0.0, 20.0,
            float(state.hbond.get("bulk_margin", 2.0)), 0.5, key="hb_ma")
    else:
        rtype = st.selectbox("Type", ["Box", "Spherical"],
            index=0 if state.hbond.get("region_type","box")=="box" else 1, key="hb_rt")
        state.hbond["region_type"] = rtype.lower()
        mode = st.selectbox("Mode", ["Full","Unified","Independent"],
            index=["full","unified","independent"].index(state.hbond.get("region_mode","full")),
            key="hb_rm")
        state.hbond["region_mode"] = mode.lower()
        if mode != "Full":
            box = state.universe.dimensions[:3] if state.universe else (20,20,20)
            if rtype == "Box":
                if st.button("Auto-fill from box", key="hb_ab"):
                    for w in (["ref"] if mode=="Unified" else ["ref","tgt"]):
                        for i, ax in enumerate(["x","y","z"]):
                            state.hbond[f"{w}_{ax}_min"]=0.0; state.hbond[f"{w}_{ax}_max"]=float(box[i])
                for w in (["ref"] if mode=="Unified" else ["ref","tgt"]):
                    st.caption(f"**{w.upper()}**")
                    c1,c2,c3=st.columns(3)
                    with c1:
                        state.hbond[f"{w}_x_min"]=st.number_input(f"{w} x min",value=float(state.hbond.get(f"{w}_x_min",0)),step=0.5,key=f"hb_{w}x1")
                        state.hbond[f"{w}_x_max"]=st.number_input(f"{w} x max",value=float(state.hbond.get(f"{w}_x_max",box[0])),step=0.5,key=f"hb_{w}x2")
                    with c2:
                        state.hbond[f"{w}_y_min"]=st.number_input(f"{w} y min",value=float(state.hbond.get(f"{w}_y_min",0)),step=0.5,key=f"hb_{w}y1")
                        state.hbond[f"{w}_y_max"]=st.number_input(f"{w} y max",value=float(state.hbond.get(f"{w}_y_max",box[1])),step=0.5,key=f"hb_{w}y2")
                    with c3:
                        state.hbond[f"{w}_z_min"]=st.number_input(f"{w} z min",value=float(state.hbond.get(f"{w}_z_min",0)),step=0.5,key=f"hb_{w}z1")
                        state.hbond[f"{w}_z_max"]=st.number_input(f"{w} z max",value=float(state.hbond.get(f"{w}_z_max",box[2])),step=0.5,key=f"hb_{w}z2")
            else:
                half = np.sqrt(float(box[0]/2)**2+float(box[1]/2)**2+float(box[2]/2)**2)
                if st.button("Auto-fill center", key="hb_as"):
                    for w in (["ref"] if mode=="Unified" else ["ref","tgt"]):
                        for i,ax in enumerate(["x","y","z"]): state.hbond[f"{w}_c{ax}"]=float(box[i]/2)
                        state.hbond[f"{w}_r_max"]=half
                for w in (["ref"] if mode=="Unified" else ["ref","tgt"]):
                    st.caption(f"**{w.upper()}**")
                    c1,c2,c3,c4=st.columns(4)
                    with c1: state.hbond[f"{w}_cx"]=st.number_input(f"{w} cx",value=float(state.hbond.get(f"{w}_cx",box[0]/2)),step=0.5,key=f"hb_{w}cx")
                    with c2: state.hbond[f"{w}_cy"]=st.number_input(f"{w} cy",value=float(state.hbond.get(f"{w}_cy",box[1]/2)),step=0.5,key=f"hb_{w}cy")
                    with c3: state.hbond[f"{w}_cz"]=st.number_input(f"{w} cz",value=float(state.hbond.get(f"{w}_cz",box[2]/2)),step=0.5,key=f"hb_{w}cz")
                    with c4: state.hbond[f"{w}_r_max"]=st.number_input(f"{w} r_max",value=float(state.hbond.get(f"{w}_r_max",half)),step=0.5,key=f"hb_{w}rm")

    st.divider(); st.caption("**HB Criteria**")
    state.hbond["d_a_cutoff"] = st.number_input("D-A cutoff", 1.0, 10.0,
        value=float(state.hbond["d_a_cutoff"]), step=0.1, key="hb_da",
        help="Donor-Acceptor distance, default 3.5 A")
    state.hbond["d_h_a_angle_cutoff"] = st.slider("D-H-A angle cutoff",
        90, 180, value=int(state.hbond["d_h_a_angle_cutoff"]), step=5, key="hb_ang",
        help="Default 150 deg")
    c1, c2 = st.columns(2)
    with c1:
        state.hbond["timestep_fs"] = st.number_input("Timestep (fs)",
            0.01, 10.0, value=float(state.hbond["timestep_fs"]), step=0.1, key="hb_ts")
    with c2:
        state.hbond["dump_every"] = st.number_input("Dump every (steps)",
            1, 100000, value=int(state.hbond["dump_every"]), step=100, key="hb_de")
    state.hbond["fit_biexponential"] = st.checkbox("Bi-exponential fit",
        value=state.hbond["fit_biexponential"], key="hb_bi",
        help="Fit A1*exp(-t/tau1) + A2*exp(-t/tau2)")


def render_results(results, state):
    st = _get_st(); go = _get_go()
    if not results: st.info("No results yet."); return
    valid = {k: v for k, v in results.items() if v.get("error") is None}
    errors = {k: v for k, v in results.items() if v.get("error")}
    for k, d in errors.items(): st.warning(f"**{d.get('label',k)}**: {d['error']}")
    if not valid: return

    cmode = state.hbond.get("chart_mode", "overlay")
    new_mode = st.radio("Display mode", ["Overlay", "Individual"],
        index=0 if cmode=="overlay" else 1, horizontal=True, key="hb_cm")
    state.hbond["chart_mode"] = "overlay" if new_mode == "Overlay" else "individual"

    # C(t) tab + Counts tab
    tab_ct, tab_cnt = st.tabs(["C(t) Lifetime", "HB Counts"])
    with tab_ct:
        if state.hbond["chart_mode"] == "overlay":
            _overlay_ct(valid, go, st)
        else:
            _individual_ct(valid, go, st)
    with tab_cnt:
        _overlay_counts(valid, go, st)


def _overlay_ct(valid, go, st):
    colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
    fig = go.Figure()
    for idx, (k, d) in enumerate(valid.items()):
        c = colors[idx % len(colors)]
        tau = d.get("tau_avg") or d.get("tau")
        leg = f"{d.get('label',k)}"
        if tau: leg += f"  tau={tau:.2f} ps"
        fig.add_trace(go.Scatter(x=d["t"], y=d["ct"], mode="lines", line=dict(width=2, color=c), name=leg))
    fig.update_layout(xaxis_title="t (ps)", yaxis_title="C(t)", height=500, margin=dict(t=40,b=40,l=60,r=40),
        legend=dict(orientation="h", y=1.15, font=dict(size=10)))
    st.plotly_chart(fig, use_container_width=True, key="hb_ct_overlay")


def _individual_ct(valid, go, st):
    for k, d in valid.items():
        tau = d.get("tau_avg") or d.get("tau")
        leg = d.get("label", k)
        if tau: leg += f"  tau={tau:.2f} ps"
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d["t"], y=d["ct"], mode="lines", line=dict(width=2), name=leg))
        fig.update_layout(title=d.get("label",k), xaxis_title="t (ps)", yaxis_title="C(t)",
            height=380, margin=dict(t=50,b=40,l=60,r=40), legend=dict(orientation="h", y=1.02, font=dict(size=10)))
        st.plotly_chart(fig, use_container_width=True, key=f"hb_ct_{k}")


def _overlay_counts(valid, go, st):
    colors = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f"]
    fig = go.Figure()
    for idx, (k, d) in enumerate(valid.items()):
        c = colors[idx % len(colors)]
        fig.add_trace(go.Scatter(x=d["t"], y=d["counts"], mode="lines", line=dict(width=1.5, color=c),
            name=f"{d.get('label',k)} ({d.get('n_events',0)} events)"))
    fig.update_layout(xaxis_title="t (ps)", yaxis_title="HB count per frame", height=400,
        margin=dict(t=40,b=40,l=60,r=40), legend=dict(orientation="h", y=1.15, font=dict(size=10)))
    st.plotly_chart(fig, use_container_width=True, key="hb_cnt")


def render_summary(results, state):
    if not results: return None
    lines = [f"{'Label':<28} {'N_events':>10} {'tau(ps)':>10} {'tau1':>8} {'tau2':>8} {'tau_avg':>10} {'R2':>8}", "-"*82]
    for k, d in results.items():
        if d.get("error"): continue
        lbl = d.get("label", k)
        tau = d.get("tau"); t1 = d.get("tau1"); t2 = d.get("tau2"); ta = d.get("tau_avg")
        r2 = d.get("r2_bi") or d.get("r2")
        lines.append(f"{lbl:<28} {d.get('n_events',0):>10} "
            f"{tau or 'N/A':>10} {t1 or 'N/A':>8} {t2 or 'N/A':>8} {ta or 'N/A':>10} "
            f"{r2:.4f if r2 else 'N/A':>8}")
    return "\n".join(lines)


def build_export_data(results):
    exports = {}
    for k, d in results.items():
        if d.get("error"): continue
        arr = np.column_stack([d["t"], d["ct"], d["counts"]])
        exports[f"hbond_{k}.txt"] = (f"t(ps)  C(t)  HB_count  # {k}", arr)
    return exports
