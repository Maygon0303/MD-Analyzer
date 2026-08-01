"""Interaction Energy: sidebar controls and three-line table results."""
from __future__ import annotations
import numpy as np

def _get_st():
    import streamlit as st; return st
def _get_plt():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt; return plt

ANALYZER_META = {"name": "Interaction Energy", "icon": "\u26a1",
    "description": "LAMMPS single-point interaction energy"}


def render_sidebar(state: object):
    st = _get_st()
    st.subheader(f"{ANALYZER_META['icon']} {ANALYZER_META['name']}")

    # LAMMPS check
    from analyzers.interface_energy.engine import check_lammps
    have_lammps, lammps_msg = check_lammps()
    if have_lammps:
        st.success("LAMMPS: detected")
    else:
        st.error(f"LAMMPS: not available ({lammps_msg})")

    # In file
    st.caption("**Input file**")
    in_file = st.text_input("In file path", value=state.ifenergy.get("in_file", ""),
                            placeholder="e.g. D:/.../TiO2_KOH.in", key="ie_in")
    state.ifenergy["in_file"] = in_file
    if not in_file:
        st.caption("LAMMPS input script (force field params will be parsed from it)")

    # Groups
    st.divider(); st.caption("**Atom Groups**")
    if state.atom_types:
        from analyzers.interface_energy.engine import parse_in_file
        if in_file and __import__('os').path.exists(in_file):
            parsed = parse_in_file(in_file)
            if parsed.get("groups"):
                state.ifenergy["groups"] = parsed["groups"]

    gname = st.text_input("Group name", "", key="ie_gn")
    type_opts = [f"type {t}" for t, _ in state.atom_types]
    type_ids = [t for t, _ in state.atom_types]
    sel_types = st.multiselect("Types", type_opts, key="ie_gt")
    if st.button("+ Add group", key="ie_ag", disabled=not gname or not sel_types):
        tids = [type_ids[type_opts.index(x)] for x in sel_types]
        state.ifenergy["groups"][gname] = tids

    if state.ifenergy["groups"]:
        rm_g = None
        for gn, gts in list(state.ifenergy["groups"].items()):
            c = st.columns([1, 8])
            with c[0]:
                if st.button("x", key=f"ie_rmg_{gn}"): rm_g = gn
            with c[1]: st.caption(f"{gn}: {gts}")
        if rm_g: del state.ifenergy["groups"][rm_g]; st.rerun()

    # Pairs
    st.divider(); st.caption("**Pairs**")
    gnames = list(state.ifenergy["groups"].keys())
    if len(gnames) >= 2:
        c1, c2 = st.columns(2)
        with c1: g1 = st.selectbox("Group 1", gnames, key="ie_g1")
        with c2: g2 = st.selectbox("Group 2", gnames, key="ie_g2")
        if st.button("+ Add pair", key="ie_ap", disabled=g1==g2):
            pair = sorted([g1, g2])
            if pair not in state.ifenergy["pairs"]:
                state.ifenergy["pairs"].append(pair)

    if state.ifenergy["pairs"]:
        rm_p = None
        for i, (a, b) in enumerate(state.ifenergy["pairs"]):
            c = st.columns([1, 8])
            with c[0]:
                if st.button("x", key=f"ie_rmp_{i}"): rm_p = i
            with c[1]: st.caption(f"{a} - {b}")
        if rm_p is not None: state.ifenergy["pairs"].pop(rm_p); st.rerun()

    # Region
    st.divider(); st.caption("**Region**")
    state.ifenergy["interface_mode"] = st.checkbox("Interface mode",
        value=state.ifenergy.get("interface_mode", False), key="ie_if")
    if state.ifenergy["interface_mode"]:
        mopts = [f"type {t} ({c})" for t, c in state.atom_types]
        m = st.selectbox("Surface marker", mopts, key="ie_im")
        state.ifenergy["surface_marker_type"] = type_ids[mopts.index(m)]
        state.ifenergy["interface_cutoff"] = st.slider("Cutoff", 0.5, 20.0,
            float(state.ifenergy.get("interface_cutoff", 5.0)), 0.5, key="ie_co")
        state.ifenergy["bulk_margin"] = st.slider("Margin", 0.0, 20.0,
            float(state.ifenergy.get("bulk_margin", 2.0)), 0.5, key="ie_ma")
    else:
        rtype = st.selectbox("Type", ["Box", "Spherical"],
            index=0 if state.ifenergy.get("region_type","box")=="box" else 1, key="ie_rt")
        state.ifenergy["region_type"] = rtype.lower()
        mode = st.selectbox("Mode", ["Full", "Custom"],
            index=0 if state.ifenergy.get("region_mode","full")=="full" else 1, key="ie_rm")
        state.ifenergy["region_mode"] = mode.lower()
        if mode == "Custom":
            box = state.universe.dimensions[:3] if state.universe else (20,20,20)
            if rtype == "Box":
                if st.button("Auto-fill", key="ie_ab"):
                    for i, ax in enumerate(["x","y","z"]):
                        state.ifenergy[f"{ax}_min"]=0.0
                        state.ifenergy[f"{ax}_max"]=float(box[i])
                c1,c2,c3=st.columns(3)
                with c1:
                    state.ifenergy["x_min"]=st.number_input("x min",value=float(state.ifenergy.get("x_min",0)),step=0.5,key="ie_x1")
                    state.ifenergy["x_max"]=st.number_input("x max",value=float(state.ifenergy.get("x_max",box[0])),step=0.5,key="ie_x2")
                with c2:
                    state.ifenergy["y_min"]=st.number_input("y min",value=float(state.ifenergy.get("y_min",0)),step=0.5,key="ie_y1")
                    state.ifenergy["y_max"]=st.number_input("y max",value=float(state.ifenergy.get("y_max",box[1])),step=0.5,key="ie_y2")
                with c3:
                    state.ifenergy["z_min"]=st.number_input("z min",value=float(state.ifenergy.get("z_min",0)),step=0.5,key="ie_z1")
                    state.ifenergy["z_max"]=st.number_input("z max",value=float(state.ifenergy.get("z_max",box[2])),step=0.5,key="ie_z2")
            else:
                half = np.sqrt(float(box[0]/2)**2+float(box[1]/2)**2+float(box[2]/2)**2)
                if st.button("Auto-fill", key="ie_as"):
                    for i,ax in enumerate(["x","y","z"]): state.ifenergy[f"c{ax}"]=float(box[i]/2)
                    state.ifenergy["r_min"]=0.0; state.ifenergy["r_max"]=half
                c1,c2,c3,c4,c5=st.columns(5)
                with c1: state.ifenergy["cx"]=st.number_input("cx",value=float(state.ifenergy.get("cx",box[0]/2)),step=0.5,key="ie_cx")
                with c2: state.ifenergy["cy"]=st.number_input("cy",value=float(state.ifenergy.get("cy",box[1]/2)),step=0.5,key="ie_cy")
                with c3: state.ifenergy["cz"]=st.number_input("cz",value=float(state.ifenergy.get("cz",box[2]/2)),step=0.5,key="ie_cz")
                with c4: state.ifenergy["r_min"]=st.number_input("r_min",value=float(state.ifenergy.get("r_min",0)),step=0.5,key="ie_rmn")
                with c5: state.ifenergy["r_max"]=st.number_input("r_max",value=float(state.ifenergy.get("r_max",half)),step=0.5,key="ie_rmx")


def render_results(results: dict, state: object):
    st = _get_st(); plt = _get_plt()
    if not results: st.info("No results yet."); return
    if "_error" in results:
        st.error(f"Calculation failed: {results['_error']['error']}"); return

    # Three-line table via matplotlib
    data = []
    for key, r in results.items():
        if r.get("error"): continue
        data.append([r.get("label", key), f"{r.get('n_a',0)+r.get('n_b',0)}",
                     f"{r['E_int']:.2f}", f"{r['E_ads']:.4f}",
                     f"{r['W_ad_eV']:.4f}", f"{r['W_ad_J']:.3f}"])
    if not data: return

    cols = ["Pair", "N_atoms", "E_int (eV)", "E_ads (eV/atom)", "W_ad (eV/A^2)", "W_ad (J/m^2)"]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(data) + 0.6))
    ax.axis("off")
    tbl = ax.table(cellText=data, colLabels=cols, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    # Three-line style
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(0)
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_edgecolor("black")
            cell.set_linewidth(1.5)
            cell.visible_edges = "BT"
        elif row == len(data):
            cell.visible_edges = "B"
            cell.set_edgecolor("black")
            cell.set_linewidth(1.5)
    # Header bottom line
    for col in range(len(cols)):
        tbl[0, col].visible_edges = "BT"
    buf = __import__('io').BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", pad_inches=0.1)
    buf.seek(0)
    st.image(buf, use_column_width=True)
    __import__('matplotlib').pyplot.close(fig)

    # Also show summary text
    summary_lines = [f"Box area: {results[list(results.keys())[0]].get('box_area',0):.1f} A^2"]
    st.caption("\n".join(summary_lines))


def render_summary(results: dict, state: object) -> str | None:
    if not results or "_error" in results: return None
    lines = [f"{'Pair':<20} {'E_int(eV)':>12} {'E_ads(eV/at)':>14} {'W_ad(J/m2)':>12}"]
    for k, r in results.items():
        if r.get("error"): continue
        lines.append(f"{r.get('label',k):<20} {r['E_int']:>12.2f} {r['E_ads']:>14.4f} {r['W_ad_J']:>12.3f}")
    return "\n".join(lines)


def build_export_data(results: dict) -> dict:
    exports = {}
    if results and "_error" not in results:
        lines = ["Pair,N_atoms,E_int(eV),E_ads(eV/atom),W_ad(eV/A2),W_ad(J/m2)"]
        for k, r in results.items():
            if r.get("error"): continue
            lines.append(f"{r.get('label',k)},{r.get('n_a',0)+r.get('n_b',0)},{r['E_int']:.4f},{r['E_ads']:.6f},{r['W_ad_eV']:.6f},{r['W_ad_J']:.4f}")
        from io import BytesIO
        buf = BytesIO(); buf.write("\n".join(lines).encode()); buf.seek(0)
        exports["interaction_energy.csv"] = ("Pair,N_atoms,E_int,E_ads,W_ad_eV,W_ad_J",
                                              np.array([[0]]))
        # Save as text
        import os, tempfile
        fn = os.path.join(tempfile.gettempdir(), "ie_export.csv")
        with open(fn, "w") as f: f.write("\n".join(lines))
    return exports
