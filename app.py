"""MD Analysis Toolkit — Streamlit entry point."""
from __future__ import annotations
import os, json

# ── Force single-threaded BLAS/MKL — MUST be set BEFORE numpy import ──
for _key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import streamlit as st
import numpy as np
import plotly.graph_objects as go

from core.state import AppState
from core.loader import load_universe, get_axis_limits
from core.density import compute_density
from core.selector import render_density_chart, render_region_sliders
from core.exporter import build_download_buffer, plotly_to_png_bytes

from analyzers.rdf.ui import (
    ANALYZER_META as RDF_META,
    render_sidebar as rdf_sidebar,
    render_results as rdf_results,
    render_summary as rdf_summary,
    build_export_data as rdf_export,
)
from analyzers.rdf.engine import compute as rdf_compute
from analyzers.msd.ui import (
    ANALYZER_META as MSD_META,
    render_sidebar as msd_sidebar,
    render_results as msd_results,
    render_summary as msd_summary,
    build_export_data as msd_export,
)
from analyzers.msd.engine import compute as msd_compute
from analyzers.hbond.ui import (
    ANALYZER_META as HB_META,
    render_sidebar as hb_sidebar,
    render_results as hb_results,
    render_summary as hb_summary,
    build_export_data as hb_export,
)
from analyzers.hbond.engine import compute as hb_compute
from analyzers.interface_energy.ui import (
    ANALYZER_META as IE_META,
    render_sidebar as ie_sidebar,
    render_results as ie_results,
    render_summary as ie_summary,
    build_export_data as ie_export,
)
from analyzers.interface_energy.engine import compute as ie_compute
from analyzers.spectral_heatflux.ui import (
    ANALYZER_META as SHF_META,
    render_sidebar as shf_sidebar,
    render_results as shf_results,
    render_summary as shf_summary,
    build_export_data as shf_export,
)
from analyzers.spectral_heatflux.engine import compute as shf_compute
from analyzers.vdos.ui import (
    ANALYZER_META as VD_META,
    render_sidebar as vd_sidebar,
    render_results as vd_results,
    render_summary as vd_summary,
    build_export_data as vd_export,
)
from analyzers.vdos.engine import compute_vdos as vd_compute
from analyzers.ppr.ui import (
    ANALYZER_META as PR_META,
    render_sidebar as pr_sidebar,
    render_results as pr_results,
    render_summary as pr_summary,
    build_export_data as pr_export,
)
from analyzers.ppr.engine import compute_ppr as pr_compute

# ── Page config ──
st.set_page_config(page_title="MD Analyzer", layout="wide")
st.title("MD Analyzer")

# ── Session state init ──
if "state" not in st.session_state:
    st.session_state.state = AppState()
state: AppState = st.session_state.state

# ── Analyzer registry ──
ANALYZERS = {
    "rdf": {
        "meta": RDF_META,
        "sidebar": rdf_sidebar,
        "compute": rdf_compute,
        "render": rdf_results,
        "summary": rdf_summary,
        "export": rdf_export,
        "result_key": "rdf_results",
    },
    "msd": {
        "meta": MSD_META,
        "sidebar": msd_sidebar,
        "compute": msd_compute,
        "render": msd_results,
        "summary": msd_summary,
        "export": msd_export,
        "result_key": "msd_results",
    },
    "hbond": {
        "meta": HB_META,
        "sidebar": hb_sidebar,
        "compute": hb_compute,
        "render": hb_results,
        "summary": hb_summary,
        "export": hb_export,
        "result_key": "hbond_results",
    },
    "ifenergy": {
        "meta": IE_META,
        "sidebar": ie_sidebar,
        "compute": ie_compute,
        "render": ie_results,
        "summary": ie_summary,
        "export": ie_export,
        "result_key": "ifenergy_results",
    },
    "shf": {
        "meta": SHF_META,
        "sidebar": shf_sidebar,
        "compute": shf_compute,
        "render": shf_results,
        "summary": shf_summary,
        "export": shf_export,
        "result_key": "shf_results",
    },
    "vdos": {
        "meta": VD_META,
        "sidebar": vd_sidebar,
        "compute": vd_compute,
        "render": vd_results,
        "summary": vd_summary,
        "export": vd_export,
        "result_key": "vdos_results",
    },
    "ppr": {
        "meta": PR_META,
        "sidebar": pr_sidebar,
        "compute": pr_compute,
        "render": pr_results,
        "summary": pr_summary,
        "export": pr_export,
        "result_key": "ppr_results",
    },
}

if "active_analyzer" not in st.session_state:
    st.session_state.active_analyzer = "rdf"
active = st.session_state.active_analyzer
analyzer = ANALYZERS[active]


def _has_selections(active_key: str, state: AppState) -> bool:
    """Check if the active analyzer has at least one selection."""
    if active_key == "rdf":
        return len(state.rdf.get("pairs", [])) > 0
    elif active_key == "msd":
        return len(state.msd.get("selections", [])) > 0
    elif active_key == "hbond":
        return len(state.hbond.get("pairs", [])) > 0
    elif active_key == "ifenergy":
        return len(state.ifenergy.get("pairs", [])) > 0
    elif active_key == "shf":
        return len(state.spectral_hf.get("channels", {})) > 0 and len(state.spectral_hf.get("traj_files", [])) > 0
    elif active_key == "vdos":
        return len(state.vdos.get("groups", {})) > 0
    elif active_key == "ppr":
        return len(state.ppr.get("groups", {})) > 0
    return False

# ═══════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════
with st.sidebar:
    st.header("📁 Load")
    data_file = st.text_input(
        "Data file", value=state.data_path,
        placeholder="e.g. D:/.../Layer.data",
        key="sb_data",
    )
    traj_file = st.text_input(
        "Trajectory file", value=state.traj_path,
        placeholder="e.g. D:/.../trajectory_nve.xyz",
        key="sb_traj",
    )

    if st.button("🔍 Load files", use_container_width=True):
        if data_file and traj_file:
            with st.spinner("Loading..."):
                u, types, n_frames, err = load_universe(data_file, traj_file)
                if err:
                    st.error(err)
                else:
                    state.universe = u
                    state.data_path = data_file
                    state.traj_path = traj_file
                    state.atom_types = types
                    state.n_frames = n_frames
                    state.reset_core()
                    # Auto-set region to full z range
                    lo, hi = get_axis_limits(u, "z")
                    state.axis = "z"
                    state.axis_range = (lo, hi)
                    state.ref_region = (lo, hi)
                    state.tgt_region = (lo, hi)
                    state.rdf["pairs"] = []
                    state.msd["selections"] = []
                    state.hbond["pairs"] = []
                    st.success(f"Loaded — {n_frames} frames, {len(types)} atom types")
                    st.rerun()
        else:
            st.warning("Enter both file paths.")

    # ── Only show analysis controls after loading ──
    if state.universe is not None:
        st.divider()
        st.header("⚙️ Axis & Region")

        axis = st.radio(
            "Axis", ["x", "y", "z"],
            horizontal=True,
            index={"x": 0, "y": 1, "z": 2}[state.axis],
        )
        if axis != state.axis:
            state.axis = axis
            lo, hi = get_axis_limits(state.universe, axis)
            state.axis_range = (lo, hi)
            state.ref_region = (lo, hi)
            state.tgt_region = (lo, hi)

        mode = st.radio(
            "Region mode",
            ["independent", "unified", "full"],
            horizontal=True,
            index=["independent", "unified", "full"].index(state.region_mode),
            format_func=lambda x: {
                "independent": "Independent",
                "unified": "Unified",
                "full": "Full box",
            }[x],
            key="region_mode_radio",
        )
        state.region_mode = mode

        region_updates = render_region_sliders(
            state.axis_range, state.ref_region,
            state.tgt_region, state.region_mode,
        )
        for k, v in region_updates.items():
            setattr(state, k, v)

        st.divider()

        # Analyzer-specific sidebar
        analyzer["sidebar"](state)

        st.divider()

        # Compute button
        has_selections = _has_selections(active, state)
        if st.button(
            f"🚀 开始计算 {analyzer['meta']['name']}",
            use_container_width=True,
            disabled=not has_selections,
        ):
            result_key = analyzer["result_key"]
            st.session_state[result_key] = None

            progress_bar = st.empty()
            status_text = st.empty()

            with st.spinner(f"计算 {analyzer['meta']['name']} 中..."):
                results = analyzer["compute"](state)

                # Show progress
                ns_map = {"rdf": state.rdf, "msd": state.msd, "hbond": state.hbond, "ifenergy": state.ifenergy, "shf": state.spectral_hf, "vdos": state.vdos, "ppr": state.ppr}
                ns = ns_map.get(active, state.rdf)
                prog = ns.get("progress", {})
                if prog:
                    n = prog.get("frame", 0)
                    total = prog.get("n_frames", 1)
                    pct = min(n / total, 1.0) if total > 0 else 0
                    progress_bar.progress(pct)
                    status_text.caption(
                        f"{prog.get('phase', '')}: frame {n}/{total}"
                    )

            st.session_state[result_key] = results
            elapsed = ns.get("elapsed", 0)
            st.success(f"完成，耗时 {elapsed:.1f}s")
            st.rerun()

        # Config save / load
        st.divider()
        st.caption("**配置**")
        cfg_col1, cfg_col2 = st.columns(2)
        with cfg_col1:
            if st.button("💾 保存", use_container_width=True):
                cfg = json.dumps({
                    "axis": state.axis,
                    "region_mode": state.region_mode,
                    "ref_region": list(state.ref_region),
                    "tgt_region": list(state.tgt_region),
                    "rdf": {
                        "pairs": [(int(r), int(t)) for r, t in state.rdf["pairs"]],
                        "r_max": state.rdf["r_max"],
                        "dr": state.rdf["dr"],
                        "n_sample_frames": state.rdf["n_sample_frames"],
                    },
                    "msd": {
                        "selections": [
                            (t if isinstance(t, list) else [int(t)], r, l)
                            for t, r, l in state.msd["selections"]
                        ],
                        "timestep": state.msd["timestep"],
                        "fit_start": state.msd["fit_start"],
                        "com_subtract": state.msd["com_subtract"],
                        "show_fit": state.msd["show_fit"],
                        "surface_marker_type": state.msd["surface_marker_type"],
                        "interface_cutoff": state.msd["interface_cutoff"],
                        "bulk_margin": state.msd["bulk_margin"],
                    },
                }, indent=2)
                st.download_button(
                    "⬇️ 下载配置",
                    cfg, "md_config.json", "application/json",
                )
        with cfg_col2:
            uploaded_cfg = st.file_uploader(
                "📂 加载", type=["json"], label_visibility="collapsed",
            )
            if uploaded_cfg is not None:
                try:
                    cfg = json.loads(uploaded_cfg.read())
                    state.axis = cfg.get("axis", "z")
                    state.region_mode = cfg.get("region_mode", "independent")
                    state.ref_region = tuple(cfg.get("ref_region", (0, 0)))
                    state.tgt_region = tuple(cfg.get("tgt_region", (0, 0)))
                    if "rdf" in cfg:
                        state.rdf["pairs"] = [
                            (int(r), int(t)) for r, t in cfg["rdf"]["pairs"]
                        ]
                        state.rdf["r_max"] = cfg["rdf"].get("r_max", 12.0)
                        state.rdf["dr"] = cfg["rdf"].get("dr", 0.05)
                        state.rdf["n_sample_frames"] = cfg["rdf"].get("n_sample_frames", 100)
                    if "msd" in cfg:
                        state.msd["selections"] = [
                            (t if isinstance(t, list) else [int(t)], r, str(l))
                            for t, r, l in cfg["msd"]["selections"]
                        ]
                        state.msd["timestep"] = cfg["msd"].get("timestep", 0.0005)
                        state.msd["fit_start"] = cfg["msd"].get("fit_start", 9)
                        state.msd["com_subtract"] = cfg["msd"].get("com_subtract", True)
                        state.msd["show_fit"] = cfg["msd"].get("show_fit", True)
                        state.msd["surface_marker_type"] = cfg["msd"].get("surface_marker_type")
                        state.msd["interface_cutoff"] = cfg["msd"].get("interface_cutoff", 5.0)
                        state.msd["bulk_margin"] = cfg["msd"].get("bulk_margin", 2.0)
                    st.success("配置已加载")
                    st.rerun()
                except (json.JSONDecodeError, KeyError, TypeError):
                    st.error("无效的配置文件")

# ═══════════════════════════════════════════
# MAIN AREA
# ═══════════════════════════════════════════
if state.universe is None:
    st.info(
        "👈 Enter data & trajectory file paths in the sidebar, "
        "then click **Load files**."
    )
    st.markdown("""
    ### Supported formats
    - **Data file:** LAMMPS data file (`.data`)
    - **Trajectory file:** LAMMPS dump (`.lammpstrj`) or XYZ dump (`.xyz`)
    - Both files must describe the same system (same atom count/ordering).

    ### Features
    - 📈 Visual density profile with draggable region selection
    - 🔬 Select any atom-type pair for RDF analysis
    - 📊 Interactive g(r) and CN(r) plots with peak annotation
    - 📋 Export data (txt) and figures (PNG)
    - 💾 Save/load analysis configurations
    """)
else:
    # Analyzer picker row
    cols = st.columns(len(ANALYZERS))
    for i, (key, a) in enumerate(ANALYZERS.items()):
        with cols[i]:
            btn_label = f"{a['meta']['icon']} {a['meta']['name']}"
            btn_type = "primary" if key == active else "secondary"
            if st.button(btn_label, use_container_width=True,
                         type=btn_type, key=f"pick_{key}"):
                st.session_state.active_analyzer = key
                st.rerun()

    tab1, tab2, tab3 = st.tabs([
        "📈 Density & Region",
        f"{analyzer['meta']['icon']} Results",
        "📋 Summary & Export",
    ])

    with tab1:
        density_data = compute_density(state.universe, state.axis)
        fig = render_density_chart(
            density_data, state.axis,
            state.ref_region, state.tgt_region,
            state.region_mode,
        )
        st.plotly_chart(fig, use_container_width=True, key="density_chart")

        with st.expander("Detected atom types"):
            cols_type = st.columns(4)
            for i, (tid, cnt) in enumerate(state.atom_types):
                with cols_type[i % 4]:
                    st.metric(f"Type {tid}", f"{cnt} atoms")

    with tab2:
        result_key = analyzer["result_key"]
        results = st.session_state.get(result_key, {})
        analyzer["render"](results, state)

    with tab3:
        result_key = analyzer["result_key"]
        results = st.session_state.get(result_key, {})
        summary = analyzer["summary"](results, state)
        if summary:
            st.subheader("结果汇总")
            st.code(summary, language=None)
        else:
            st.info("暂无计算结果。")

        if results:
            st.subheader("导出数据")
            export_data = analyzer["export"](results)
            for filename, (header, arr) in export_data.items():
                buf = build_download_buffer(arr, header)
                st.download_button(
                    f"⬇️ {filename}", buf, filename, "text/plain",
                )

            st.subheader("导出图表")
            for pair_key, data in results.items():
                if data.get("error"):
                    continue
                fig_g = go.Figure()
                if active == "rdf":
                    fig_g.add_trace(go.Scatter(
                        x=data["r"], y=data["g"],
                        mode="lines", line=dict(width=2),
                    ))
                    fig_g.add_hline(y=1.0, line_dash="dash", line_color="gray")
                    fig_g.update_layout(
                        title=f"RDF: {pair_key}",
                        xaxis_title="r (Å)", yaxis_title="g(r)",
                    )
                elif active == "msd":
                    fig_g.add_trace(go.Scatter(
                        x=data["t"], y=data["msd"],
                        mode="lines", line=dict(width=2),
                    ))
                    fig_g.update_layout(
                        title=f"MSD: {pair_key}",
                        xaxis_title="t (ps)", yaxis_title="MSD (Å²)",
                    )
                elif active == "hbond":
                    fig_g.add_trace(go.Scatter(
                        x=data["t"], y=data["ct"],
                        mode="lines", line=dict(width=2),
                    ))
                    fig_g.update_layout(
                        title=f"H-Bond: {pair_key}",
                        xaxis_title="t (ps)", yaxis_title="C(t)",
                    )
                png_bytes = plotly_to_png_bytes(fig_g)
                fmt_labels = {"rdf": "g(r)", "msd": "MSD", "hbond": "HB"}
                fmt_label = fmt_labels.get(active, active)
                st.download_button(
                    f"📷 {fmt_label} {pair_key} (PNG)",
                    png_bytes, f"{active}_{pair_key}.png", "image/png",
                )
