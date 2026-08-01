"""Density chart with draggable rectangle region selectors."""
from __future__ import annotations
import numpy as np


def render_density_chart(density_data: dict, axis: str,
                         ref_region: tuple[float, float],
                         tgt_region: tuple[float, float],
                         region_mode: str) -> go.Figure:
    """Build a Plotly figure with density traces and region overlays.

    Args:
        density_data: {type_id: (bin_centers, counts)} from compute_density()
        axis: "x" | "y" | "z" for axis label
        ref_region: (min, max) for reference region
        tgt_region: (min, max) for target region
        region_mode: "unified" | "independent" | "full"

    Returns:
        plotly.graph_objects.Figure
    """
    import plotly.graph_objects as go
    fig = go.Figure()

    # Density bar traces per atom type
    for type_id, (centers, counts) in sorted(density_data.items()):
        fig.add_trace(go.Bar(
            x=centers, y=counts,
            name=f"type {type_id}",
            opacity=0.7,
            hovertemplate=f"type {type_id}<br>{axis}={{{{x:.2f}}}}Å<br>count={{{{y}}}}<extra></extra>",
        ))

    # Region overlay rectangles
    y_max = 0
    for _, c in density_data.values():
        if len(c) > 0:
            y_max = max(y_max, int(np.max(c)))
    if y_max == 0:
        y_max = 1

    if region_mode != "full":
        _add_region_rect(fig, ref_region, y_max, "Ref", "rgba(255,0,0,0.15)", "red")
        if region_mode == "independent":
            _add_region_rect(fig, tgt_region, y_max, "Tgt", "rgba(0,0,255,0.15)", "blue")

    fig.update_layout(
        barmode="stack",
        xaxis_title=f"{axis} (Å)",
        yaxis_title="Atom count",
        legend=dict(orientation="h", y=1.12),
        height=400,
        margin=dict(t=40, b=40),
    )
    return fig


def _add_region_rect(fig: go.Figure, region: tuple[float, float],
                     y_max: float, label: str, color: str, border: str):
    """Add a vertical rectangle annotation for a spatial region."""
    if region[0] >= region[1]:
        return
    fig.add_shape(
        type="rect",
        x0=region[0], x1=region[1], y0=0, y1=y_max,
        fillcolor=color, line=dict(color=border, width=1.5, dash="dash"),
        name=label,
    )
    # Label at top of rectangle
    fig.add_annotation(
        x=(region[0] + region[1]) / 2, y=y_max * 0.95,
        text=f"<b>{label}</b>", showarrow=False,
        font=dict(color=border, size=12),
    )


def render_region_sliders(axis_range: tuple[float, float],
                          ref_region: tuple[float, float],
                          tgt_region: tuple[float, float],
                          region_mode: str,
                          prefix: str = "") -> dict:
    """Render region sliders in sidebar. Returns updated region dict.

    Args:
        axis_range: (lo, hi) of the full axis
        prefix: unique key prefix for Streamlit widgets
    """
    import streamlit as st

    lo, hi = axis_range
    result = {}

    if region_mode == "full":
        result["ref_region"] = (lo, hi)
        result["tgt_region"] = (lo, hi)
        return result

    if region_mode == "unified":
        rmin = st.slider(
            f"{prefix}Region min (Å)", lo, hi,
            value=float(ref_region[0]), step=0.5, key=f"{prefix}_rmin"
        )
        rmax = st.slider(
            f"{prefix}Region max (Å)", lo, hi,
            value=float(ref_region[1]), step=0.5, key=f"{prefix}_rmax"
        )
        rg = (min(rmin, rmax), max(rmin, rmax))
        result["ref_region"] = rg
        result["tgt_region"] = rg
    else:  # independent
        col1, col2 = st.columns(2)
        with col1:
            st.caption("**Ref region**")
            ref_min = st.slider(
                "Ref min (Å)", lo, hi,
                value=float(ref_region[0]), step=0.5,
                key=f"{prefix}_ref_min",
            )
            ref_max = st.slider(
                "Ref max (Å)", lo, hi,
                value=float(ref_region[1]), step=0.5,
                key=f"{prefix}_ref_max",
            )
            result["ref_region"] = (min(ref_min, ref_max), max(ref_min, ref_max))
        with col2:
            st.caption("**Tgt region**")
            tgt_min = st.slider(
                "Tgt min (Å)", lo, hi,
                value=float(tgt_region[0]), step=0.5,
                key=f"{prefix}_tgt_min",
            )
            tgt_max = st.slider(
                "Tgt max (Å)", lo, hi,
                value=float(tgt_region[1]), step=0.5,
                key=f"{prefix}_tgt_max",
            )
            result["tgt_region"] = (min(tgt_min, tgt_max), max(tgt_min, tgt_max))

    return result


def filter_atoms_by_region(universe: object, axis: str,
                           region: tuple[float, float],
                           type_id: int) -> np.ndarray:
    """Return atom indices of given type within the spatial region."""
    idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    universe.trajectory[0]
    ag = universe.select_atoms(f"type {type_id}")
    if len(ag) == 0:
        return np.array([], dtype=int)
    pos = ag.positions[:, idx]
    mask = (pos >= region[0]) & (pos <= region[1])
    return ag.ids[mask] - 1  # 0-indexed


def filter_atoms_spatial(ag, region_params: dict, which: str = "ref"):
    """Filter an AtomGroup by region settings (single-set flat keys).

    Keys: interface_mode, region_type, region_mode (full|custom),
          x_min/x_max, y_min/y_max, z_min/z_max (box),
          cx/cy/cz, r_max (sphere)

    Returns filtered AtomGroup.
    """
    import numpy as np

    if region_params.get("interface_mode"):
        return ag

    mode = region_params.get("region_mode", "full")
    if mode == "full":
        return ag

    rtype = region_params.get("region_type", "box")
    pos = ag.positions

    if rtype == "sphere":
        cx = region_params.get("cx", 0.0)
        cy = region_params.get("cy", 0.0)
        cz = region_params.get("cz", 0.0)
        r_min = region_params.get("r_min", 0.0)
        r_max = region_params.get("r_max", 10.0)
        dist = np.sqrt((pos[:, 0] - cx)**2 + (pos[:, 1] - cy)**2 + (pos[:, 2] - cz)**2)
        mask = (dist >= r_min) & (dist <= r_max)
    else:
        mask = np.ones(len(ag), dtype=bool)
        for axis, idx in [("x", 0), ("y", 1), ("z", 2)]:
            lo = region_params.get(f"{axis}_min", -1e9)
            hi = region_params.get(f"{axis}_max", 1e9)
            mask &= (pos[:, idx] >= lo) & (pos[:, idx] <= hi)

    return ag[mask]
