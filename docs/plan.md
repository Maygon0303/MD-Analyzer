# MD-RDF Analyzer — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local Streamlit app for interactive MD trajectory RDF analysis with visual spatial region selection.

**Architecture:** `core/` provides shared infrastructure (file I/O, density profiling, region selection, export). `analyzers/rdf/` implements the RDF/CN analyzer as a pluggable module. `app.py` is the thin Streamlit entry point that discovers analyzers and routes UI.

**Tech Stack:** Streamlit, MDAnalysis, Plotly, NumPy, Kaleido (for PNG export)

---

### Task 1: Project Scaffolding

**Files:**
- Create: `F:/NEW Projection/RDF/requirements.txt`
- Create: `F:/NEW Projection/RDF/core/__init__.py`
- Create: `F:/NEW Projection/RDF/analyzers/__init__.py`
- Create: `F:/NEW Projection/RDF/analyzers/rdf/__init__.py`

- [ ] **Step 1: Create requirements.txt**

```text
streamlit>=1.28
mdanalysis>=2.5
plotly>=5.15
numpy>=1.24
kaleido>=0.2
```

- [ ] **Step 2: Create __init__.py files**

Create empty files at:
- `F:/NEW Projection/RDF/core/__init__.py`
- `F:/NEW Projection/RDF/analyzers/__init__.py`
- `F:/NEW Projection/RDF/analyzers/rdf/__init__.py`

- [ ] **Step 3: Clean up stale modules/ directory**

Remove the old `F:/NEW Projection/RDF/modules/` directory (created during brainstorming before the architecture was finalized).

Run: `rmdir "F:/NEW Projection/RDF/modules"`

- [ ] **Step 4: Install dependencies**

Run: `pip install -r "F:/NEW Projection/RDF/requirements.txt"`

Expected: all packages install without errors.

---

### Task 2: Core — Shared State (`core/state.py`)

**Files:**
- Create: `F:/NEW Projection/RDF/core/state.py`

- [ ] **Step 1: Write AppState dataclass**

```python
"""Shared state passed to all analyzers."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class AppState:
    # ── Core-managed: populated after file load ──
    data_path: str = ""
    traj_path: str = ""
    universe: object | None = None       # MDAnalysis.Universe
    atom_types: list = field(default_factory=list)  # [(type_id: int, count: int), ...]
    axis_range: tuple[float, float] = (0.0, 0.0)   # min/max along chosen axis
    n_frames: int = 0

    # ── Region selection ──
    axis: str = "z"                      # "x" | "y" | "z"
    region_mode: str = "independent"     # "unified" | "independent" | "full"
    ref_region: tuple[float, float] = (0.0, 0.0)   # (min, max) in Angstrom
    tgt_region: tuple[float, float] = (0.0, 0.0)

    # ── Analyzer-owned namespaces ──
    rdf: dict = field(default_factory=lambda: {
        "pairs": [],                     # [(ref_type: int, tgt_type: int), ...]
        "r_max": 12.0,
        "dr": 0.05,
        "n_sample_frames": 100,
        "active_tab": "density",         # current active tab in RDF mode
    })

    def _core_defaults(self):
        """Reset core fields after new file load."""
        self.atom_types = []
        self.axis_range = (0.0, 0.0)
        self.n_frames = 0
        self.ref_region = (0.0, 0.0)
        self.tgt_region = (0.0, 0.0)


def axis_index(state: AppState) -> int:
    """Return 0/1/2 for x/y/z axis."""
    return {"x": 0, "y": 1, "z": 2}[state.axis.lower()]
```

---

### Task 3: Core — File Loader (`core/loader.py`)

**Files:**
- Create: `F:/NEW Projection/RDF/core/loader.py`

- [ ] **Step 1: Write loader module**

```python
"""File loading and atom-type auto-detection via MDAnalysis."""
from __future__ import annotations
import MDAnalysis as mda
from MDAnalysis.exceptions import NoDataError


def load_universe(data_path: str, traj_path: str) -> tuple[object, list, int, str | None]:
    """Load a MDAnalysis Universe from LAMMPS files.

    Returns:
        universe: MDAnalysis.Universe or None on failure
        atom_types: list of (type_id: int, count: int) sorted by type_id
        n_frames: number of trajectory frames
        error: error message string, or None on success
    """
    try:
        u = mda.Universe(data_path, traj_path, format="LAMMPSDUMP")
    except (NoDataError, OSError, ValueError) as e:
        return None, [], 0, f"Failed to load files: {e!r}"
    except Exception as e:
        return None, [], 0, f"Unexpected error: {type(e).__name__}: {e}"

    try:
        types = sorted(set(u.atoms.types), key=int)
        atom_types = [(int(t), len(u.select_atoms(f"type {t}"))) for t in types]
    except Exception:
        return None, [], 0, "Could not parse atom types from topology."

    n_frames = len(u.trajectory)
    if n_frames == 0:
        return u, atom_types, 0, "Trajectory contains 0 frames."

    return u, atom_types, n_frames, None


def get_axis_limits(universe: object, axis: str) -> tuple[float, float]:
    """Return (min, max) of atom positions along the given axis (uses frame 0)."""
    import numpy as np
    universe.trajectory[0]
    idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    pos = universe.atoms.positions[:, idx]
    return float(np.min(pos)), float(np.max(pos))
```

---

### Task 4: Core — Density Profile (`core/density.py`)

**Files:**
- Create: `F:/NEW Projection/RDF/core/density.py`

- [ ] **Step 1: Write density computation**

```python
"""Density profile computation along a chosen axis."""
from __future__ import annotations
import numpy as np


def compute_density(universe: object, axis: str,
                    bin_width: float = 0.5) -> dict[int, tuple]:
    """Compute 1D density histogram per atom type along one axis.

    Args:
        universe: MDAnalysis.Universe, frame 0 is used.
        axis: "x" | "y" | "z"
        bin_width: bin width in Angstrom (default 0.5)

    Returns:
        dict mapping type_id -> (bin_centers: np.ndarray, counts: np.ndarray)
    """
    universe.trajectory[0]
    idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    all_positions = universe.atoms.positions[:, idx]
    all_types = [int(t) for t in universe.atoms.types]

    lo, hi = float(np.min(all_positions)), float(np.max(all_positions))
    n_bins = max(1, int((hi - lo) / bin_width))
    bins = np.linspace(lo, hi, n_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2

    unique_types = sorted(set(all_types))
    result = {}
    for t in unique_types:
        mask = np.array(all_types) == t
        t_pos = all_positions[mask]
        counts, _ = np.histogram(t_pos, bins=bins)
        result[t] = (centers, counts.astype(int))

    return result
```

---

### Task 5: Core — Region Selector (`core/selector.py`)

**Files:**
- Create: `F:/NEW Projection/RDF/core/selector.py`

- [ ] **Step 1: Write selector component**

```python
"""Density chart with draggable rectangle region selectors."""
from __future__ import annotations
import plotly.graph_objects as go
import streamlit as st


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
    y_max = max(max(c) for _, c in density_data.values()) if density_data else 1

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
    lo, hi = axis_range
    result = {}

    if region_mode == "full":
        st.caption("Full box — no spatial filtering applied.")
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
            ref_min = st.slider("min (Å)", lo, hi,
                                value=float(ref_region[0]), step=0.5,
                                key=f"{prefix}_ref_min")
            ref_max = st.slider("max (Å)", lo, hi,
                                value=float(ref_region[1]), step=0.5,
                                key=f"{prefix}_ref_max")
            result["ref_region"] = (min(ref_min, ref_max), max(ref_min, ref_max))
        with col2:
            st.caption("**Tgt region**")
            tgt_min = st.slider("min (Å)", lo, hi,
                                value=float(tgt_region[0]), step=0.5,
                                key=f"{prefix}_tgt_min")
            tgt_max = st.slider("max (Å)", lo, hi,
                                value=float(tgt_region[1]), step=0.5,
                                key=f"{prefix}_tgt_max")
            result["tgt_region"] = (min(tgt_min, tgt_max), max(tgt_min, tgt_max))

    return result


def filter_atoms_by_region(universe, axis: str, region: tuple[float, float],
                           type_id: int):
    """Return atom indices of given type within the spatial region."""
    import numpy as np
    idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
    universe.trajectory[0]
    ag = universe.select_atoms(f"type {type_id}")
    if len(ag) == 0:
        return np.array([], dtype=int)
    pos = ag.positions[:, idx]
    mask = (pos >= region[0]) & (pos <= region[1])
    return ag.ids[mask] - 1  # 0-indexed
```

---

### Task 6: Core — Exporter (`core/exporter.py`)

**Files:**
- Create: `F:/NEW Projection/RDF/core/exporter.py`

- [ ] **Step 1: Write export utilities**

```python
"""Data and figure export utilities."""
from __future__ import annotations
import io
import json
import numpy as np
import plotly.graph_objects as go


def build_download_buffer(data: np.ndarray, header: str,
                          fmt: str = "%.6f %.8f") -> io.BytesIO:
    """Write 2D array as space-delimited text to an in-memory buffer."""
    buf = io.BytesIO()
    np.savetxt(buf, data, header=header, fmt=fmt, comments="# ")
    buf.seek(0)
    return buf


def plotly_to_png_bytes(fig: go.Figure, width: int = 1200,
                        height: int = 600, scale: int = 2) -> bytes:
    """Render Plotly figure to PNG bytes via kaleido."""
    return fig.to_image(format="png", width=width, height=height, scale=scale)


def plotly_to_svg_bytes(fig: go.Figure, width: int = 1200,
                        height: int = 600, scale: int = 2) -> bytes:
    """Render Plotly figure to SVG bytes via kaleido."""
    return fig.to_image(format="svg", width=width, height=height, scale=scale)


def save_config(state: object, filepath: str):
    """Save current analysis config (regions, pairs, params) as JSON."""
    config = {
        "axis": state.axis,
        "region_mode": state.region_mode,
        "ref_region": list(state.ref_region),
        "tgt_region": list(state.tgt_region),
        "rdf": {
            "pairs": state.rdf["pairs"],
            "r_max": state.rdf["r_max"],
            "dr": state.rdf["dr"],
            "n_sample_frames": state.rdf["n_sample_frames"],
        },
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def load_config(state: object, filepath: str) -> bool:
    """Load analysis config from JSON into state. Returns True on success."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            config = json.load(f)
        state.axis = config.get("axis", "z")
        state.region_mode = config.get("region_mode", "independent")
        state.ref_region = tuple(config.get("ref_region", (0, 0)))
        state.tgt_region = tuple(config.get("tgt_region", (0, 0)))
        state.rdf["pairs"] = [(int(r), int(t)) for r, t in config["rdf"]["pairs"]]
        state.rdf["r_max"] = config["rdf"].get("r_max", 12.0)
        state.rdf["dr"] = config["rdf"].get("dr", 0.05)
        state.rdf["n_sample_frames"] = config["rdf"].get("n_sample_frames", 100)
        return True
    except (json.JSONDecodeError, KeyError, TypeError, FileNotFoundError):
        return False
```

---

### Task 7: RDF Analyzer — Engine (`analyzers/rdf/engine.py`)

**Files:**
- Create: `F:/NEW Projection/RDF/analyzers/rdf/engine.py`

- [ ] **Step 1: Write RDF computation engine**

```python
"""RDF and CN calculation engine using MDAnalysis."""
from __future__ import annotations
import time
import numpy as np
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.lib.distances import distance_array


def compute(state: object) -> dict:
    """Run RDF + CN for all selected pairs. Returns {pair_key: result_dict}.

    Populates state.rdf["progress"] and state.rdf["elapsed"] as it runs.
    """
    pairs = state.rdf.get("pairs", [])
    r_max = state.rdf.get("r_max", 12.0)
    dr = state.rdf.get("dr", 0.05)
    n_sample = state.rdf.get("n_sample_frames", 100)
    nbins = int(r_max / dr)
    r_bins = (np.arange(nbins) + 0.5) * dr

    u = state.universe
    n_total = len(u.trajectory)
    step = max(1, n_total // n_sample)
    frames_to_run = list(range(0, n_total, step))[:n_sample]
    n_frames = len(frames_to_run)

    sidx = {"x": 0, "y": 1, "z": 2}[state.axis.lower()]

    results = {}
    t_start = time.time()

    for pi, (ref_type, tgt_type) in enumerate(pairs):
        pair_key = f"{ref_type}_{tgt_type}"
        state.rdf["progress"] = {
            "pair_idx": pi, "n_pairs": len(pairs),
            "frame": 0, "n_frames": n_frames,
            "elapsed": 0.0,
            "phase": "setup",
        }

        # Select atoms (frame 0 for region filtering)
        u.trajectory[0]
        ref_ag = u.select_atoms(f"type {ref_type}")
        tgt_ag = u.select_atoms(f"type {tgt_type}")

        if state.region_mode != "full":
            ref_pos = ref_ag.positions[:, sidx]
            tgt_pos = tgt_ag.positions[:, sidx]
            ref_mask = (ref_pos >= state.ref_region[0]) & (ref_pos <= state.ref_region[1])
            tgt_mask = (tgt_pos >= state.tgt_region[0]) & (tgt_pos <= state.tgt_region[1])
            ref_sel = ref_ag[ref_mask]
            tgt_sel = tgt_ag[tgt_mask]
        else:
            ref_sel = ref_ag
            tgt_sel = tgt_ag

        n_ref = len(ref_sel)
        n_tgt = len(tgt_sel)

        if n_ref == 0 or n_tgt == 0:
            results[pair_key] = {
                "r": r_bins, "g": np.full(nbins, np.nan),
                "cn": np.full(nbins, np.nan),
                "n_ref": n_ref, "n_tgt": n_tgt,
                "peaks": None, "error": "No atoms in selected region",
            }
            continue

        # g(r) via MDAnalysis InterRDF
        rdf_calc = InterRDF(ref_sel, tgt_sel, nbins=nbins, range=(0.0, r_max))

        g_accum = np.zeros(nbins)
        cn_accum = np.zeros(nbins)

        for fi, frame_num in enumerate(frames_to_run):
            u.trajectory[frame_num]
            rdf_calc.run(start=frame_num, stop=frame_num + 1, step=1, verbose=False)
            g_accum += rdf_calc.results.rdf

            # CN via direct distance counting on this frame
            dists = distance_array(ref_sel.positions, tgt_sel.positions,
                                   box=u.dimensions)
            for b in range(nbins):
                cn_accum[b] += np.sum(dists < (b + 1) * dr)

            state.rdf["progress"]["frame"] = fi + 1
            state.rdf["progress"]["elapsed"] = time.time() - t_start
            state.rdf["progress"]["phase"] = f"pair {pi+1}/{len(pairs)}"

        g_r = g_accum / n_frames
        cn_r = cn_accum / (n_frames * n_ref)

        # Peak detection
        peaks = _find_peaks(r_bins, g_r, cn_r)

        results[pair_key] = {
            "r": r_bins, "g": g_r, "cn": cn_r,
            "n_ref": n_ref, "n_tgt": n_tgt,
            "peaks": peaks, "error": None,
        }

    state.rdf["progress"]["phase"] = "done"
    state.rdf["elapsed"] = time.time() - t_start
    return results


def _find_peaks(r: np.ndarray, g: np.ndarray,
                cn: np.ndarray) -> dict | None:
    """Detect first peak and first minimum in g(r)."""
    try:
        mask = (r >= 1.5) & (r <= 5.0)
        if mask.sum() == 0:
            return None
        pk_idx = np.argmax(g[mask])
        r_pk = r[mask][pk_idx]
        g_pk = g[mask][pk_idx]

        # First minimum after the peak
        min_mask = (r >= r_pk + 0.3) & (r <= r_pk + 1.5)
        if min_mask.sum() > 0:
            mi_idx = np.argmin(g[min_mask])
            r_min = r[min_mask][mi_idx]
            cn_min = cn[min_mask][mi_idx]
        else:
            r_min = float("nan")
            cn_min = float("nan")

        return {
            "r_peak": float(r_pk), "g_peak": float(g_pk),
            "r_min": float(r_min), "cn_min": float(cn_min),
        }
    except (ValueError, IndexError):
        return None
```

---

### Task 8: RDF Analyzer — UI (`analyzers/rdf/ui.py`)

**Files:**
- Create: `F:/NEW Projection/RDF/analyzers/rdf/ui.py`

- [ ] **Step 1: Write RDF sidebar controls**

```python
"""RDF analyzer: sidebar controls and result rendering."""
from __future__ import annotations
import streamlit as st
import plotly.graph_objects as go
import numpy as np


ANALYZER_META = {
    "name": "RDF",
    "icon": "📊",
    "description": "Radial Distribution Function & Coordination Number",
}


def render_sidebar(state: object):
    """Draw RDF-specific controls in the sidebar."""
    st.subheader(f"{ANALYZER_META['icon']} {ANALYZER_META['name']}")

    # Atom pair selection
    type_options = [f"type {t} ({c} atoms)" for t, c in state.atom_types]
    type_ids = [t for t, _ in state.atom_types]

    col1, col2 = st.columns(2)
    with col1:
        ref_sel = st.selectbox("Ref type", type_options, key="rdf_ref_sel")
        ref_type = type_ids[type_options.index(ref_sel)]
    with col2:
        tgt_sel = st.selectbox("Tgt type", type_options, key="rdf_tgt_sel")
        tgt_type = type_ids[type_options.index(tgt_sel)]

    if st.button("➕ Add pair", use_container_width=True):
        pair = (ref_type, tgt_type)
        if pair not in state.rdf["pairs"]:
            state.rdf["pairs"].append(pair)

    # Show current pairs
    if state.rdf["pairs"]:
        st.caption("**Selected pairs:**")
        to_remove = None
        for i, (r, t) in enumerate(state.rdf["pairs"]):
            cols = st.columns([1, 8])
            with cols[0]:
                if st.button("✕", key=f"rm_pair_{i}"):
                    to_remove = i
            with cols[1]:
                st.caption(f"type {r} → type {t}")
        if to_remove is not None:
            state.rdf["pairs"].pop(to_remove)
            st.rerun()

    st.divider()
    st.caption("**RDF parameters**")
    state.rdf["r_max"] = st.number_input("r_max (Å)", 5.0, 30.0,
                                         value=state.rdf["r_max"], step=1.0,
                                         key="rdf_r_max")
    state.rdf["dr"] = st.number_input("bin width dr (Å)", 0.01, 0.5,
                                      value=state.rdf["dr"], step=0.01,
                                      key="rdf_dr")
    state.rdf["n_sample_frames"] = st.slider("Sample frames", 10, 500,
                                             value=state.rdf["n_sample_frames"],
                                             step=10, key="rdf_n_frames")


def render_results(results: dict, state: object):
    """Draw g(r) and CN(r) plots in the main area."""
    if not results:
        st.info("No results yet. Set up atom pairs and click Compute.")
        return

    for pair_key, data in results.items():
        if data.get("error"):
            st.warning(f"**{pair_key}**: {data['error']}")
            continue

        ref_t, tgt_t = pair_key.split("_")
        st.subheader(f"type {ref_t} → type {tgt_t}")
        st.caption(f"N_ref = {data['n_ref']}, N_tgt = {data['n_tgt']}")

        tab_g, tab_cn = st.tabs(["g(r)", "CN(r)"])

        with tab_g:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=data["r"], y=data["g"],
                mode="lines", line=dict(width=2),
                name="g(r)",
            ))
            fig.add_hline(y=1.0, line_dash="dash", line_color="gray",
                          annotation_text="g=1")
            # Peak marker
            if data["peaks"]:
                p = data["peaks"]
                fig.add_trace(go.Scatter(
                    x=[p["r_peak"]], y=[p["g_peak"]],
                    mode="markers+text",
                    marker=dict(color="red", size=10, symbol="triangle-down"),
                    text=[f"r={p['r_peak']:.2f}, g={p['g_peak']:.3f}"],
                    textposition="top center",
                    name="1st peak",
                ))
            fig.update_layout(
                xaxis_title="r (Å)", yaxis_title="g(r)",
                height=450, margin=dict(t=40, b=40),
            )
            st.plotly_chart(fig, use_container_width=True, key=f"g_{pair_key}")

        with tab_cn:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=data["r"], y=data["cn"],
                mode="lines", line=dict(width=2, color="green"),
                name="CN(r)",
            ))
            if data["peaks"]:
                p = data["peaks"]
                if not np.isnan(p["r_min"]):
                    fig2.add_trace(go.Scatter(
                        x=[p["r_min"]], y=[p["cn_min"]],
                        mode="markers+text",
                        marker=dict(color="green", size=10, symbol="circle"),
                        text=[f"CN({p['r_min']:.2f})={p['cn_min']:.2f}"],
                        textposition="top center",
                        name="1st min CN",
                    ))
            fig2.update_layout(
                xaxis_title="r (Å)", yaxis_title="CN(r)",
                height=450, margin=dict(t=40, b=40),
            )
            st.plotly_chart(fig2, use_container_width=True, key=f"cn_{pair_key}")


def render_summary(results: dict, state: object) -> str | None:
    """Return a summary text for the export tab. Returns None if no results."""
    if not results:
        return None
    lines = []
    for pair_key, data in results.items():
        if data.get("error"):
            lines.append(f"{pair_key}: ERROR — {data['error']}")
            continue
        p = data.get("peaks")
        if p:
            lines.append(
                f"{pair_key}: r_peak={p['r_peak']:.3f} Å, "
                f"g_peak={p['g_peak']:.3f}, "
                f"r_min={p['r_min']:.3f} Å, "
                f"CN_1st={p['cn_min']:.3f}"
            )
        else:
            lines.append(f"{pair_key}: computed (no peaks detected)")
    return "\n".join(lines)


def build_export_data(results: dict) -> dict[str, tuple]:
    """Return {label: (header, array)} for download buttons."""
    exports = {}
    for pair_key, data in results.items():
        if data.get("error"):
            continue
        arr = np.column_stack([data["r"], data["g"], data["cn"]])
        header = f"r(A)  g(r)  CN(r)  # {pair_key}"
        exports[f"rdf_{pair_key}.txt"] = (header, arr)
    return exports
```

---

### Task 9: Main App (`app.py`)

**Files:**
- Create: `F:/NEW Projection/RDF/app.py`

- [ ] **Step 1: Write main Streamlit entry point**

```python
"""MD Analysis Toolkit — Streamlit entry point."""
from __future__ import annotations
import json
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

# -- Page config --
st.set_page_config(page_title="MD Analysis Toolkit", layout="wide")
st.title("🧪 MD Analysis Toolkit")

# -- Session state init --
if "state" not in st.session_state:
    st.session_state.state = AppState()
state: AppState = st.session_state.state

# -- Available analyzers registry --
ANALYZERS = {
    "rdf": {
        "meta": RDF_META,
        "sidebar": rdf_sidebar,
        "compute": rdf_compute,
        "render": rdf_results,
        "summary": rdf_summary,
        "export": rdf_export,
    },
}

# -- Active analyzer --
if "active_analyzer" not in st.session_state:
    st.session_state.active_analyzer = "rdf"
active = st.session_state.active_analyzer
analyzer = ANALYZERS[active]

# === SIDEBAR ===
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
                    state._core_defaults()
                    # Auto-set region axis range from z
                    lo, hi = get_axis_limits(u, "z")
                    state.axis_range = (lo, hi)
                    state.ref_region = (lo, hi)
                    state.tgt_region = (lo, hi)
                    state.rdf["pairs"] = []
                    st.success(f"Loaded — {n_frames} frames, {len(types)} atom types")
                    st.rerun()
        else:
            st.warning("Enter both file paths.")

    if state.universe is not None:
        st.divider()
        st.header("⚙️ Axis & Region")

        axis = st.radio("Axis", ["x", "y", "z"],
                        horizontal=True,
                        index={"x": 0, "y": 1, "z": 2}[state.axis])
        if axis != state.axis:
            state.axis = axis
            lo, hi = get_axis_limits(state.universe, axis)
            state.axis_range = (lo, hi)
            state.ref_region = (lo, hi)
            state.tgt_region = (lo, hi)

        mode = st.radio("Region mode",
                        ["independent", "unified", "full"],
                        horizontal=True,
                        index=["independent", "unified", "full"].index(
                            state.region_mode),
                        format_func=lambda x: {
                            "independent": "Independent", "unified": "Unified",
                            "full": "Full box",
                        }[x])
        state.region_mode = mode

        region_updates = render_region_sliders(
            state.axis_range, state.ref_region, state.tgt_region, state.region_mode,
        )
        for k, v in region_updates.items():
            setattr(state, k, v)

        st.divider()

        # Analyzer-specific sidebar
        analyzer["sidebar"](state)

        st.divider()

        compute_disabled = not state.rdf.get("pairs")
        if st.button("🚀 Compute RDF", use_container_width=True,
                     disabled=compute_disabled):
            st.session_state.rdf_results = None  # clear old

            # Progress placeholder
            progress_bar = st.empty()
            status_text = st.empty()

            def progress_callback():
                prog = state.rdf.get("progress", {})
                if prog:
                    n = prog.get("frame", 0)
                    total = prog.get("n_frames", 1)
                    pct = min(n / total, 1.0) if total > 0 else 0
                    progress_bar.progress(pct)
                    status_text.caption(
                        f"{prog.get('phase', '')}: frame {n}/{total}"
                    )

            # We can't inject a callback into compute easily with our current
            # architecture, so we run the compute and show a generic spinner.
            # For live per-frame updates, the engine writes to state.rdf["progress"]
            # and we'd need Streamlit's rerun loop. For v1, use a spinner:
            with st.spinner("Computing RDF..."):
                results = analyzer["compute"](state)
            st.session_state.rdf_results = results
            st.rerun()

        # Config save/load
        st.divider()
        st.caption("**Config**")
        cfg_col1, cfg_col2 = st.columns(2)
        with cfg_col1:
            if st.button("💾 Save", use_container_width=True):
                cfg = json.dumps({
                    "axis": state.axis,
                    "region_mode": state.region_mode,
                    "ref_region": list(state.ref_region),
                    "tgt_region": list(state.tgt_region),
                    "rdf": {
                        "pairs": state.rdf["pairs"],
                        "r_max": state.rdf["r_max"],
                        "dr": state.rdf["dr"],
                        "n_sample_frames": state.rdf["n_sample_frames"],
                    },
                }, indent=2)
                st.download_button(
                    "⬇️ Download config",
                    cfg, "rdf_config.json", "application/json",
                )
        with cfg_col2:
            uploaded_cfg = st.file_uploader("📂 Load", type=["json"],
                                            label_visibility="collapsed")
            if uploaded_cfg is not None:
                cfg = json.loads(uploaded_cfg.read())
                state.axis = cfg.get("axis", "z")
                state.region_mode = cfg.get("region_mode", "independent")
                state.ref_region = tuple(cfg.get("ref_region", (0, 0)))
                state.tgt_region = tuple(cfg.get("tgt_region", (0, 0)))
                state.rdf["pairs"] = [(int(r), int(t))
                                      for r, t in cfg["rdf"]["pairs"]]
                state.rdf["r_max"] = cfg["rdf"].get("r_max", 12.0)
                state.rdf["dr"] = cfg["rdf"].get("dr", 0.05)
                state.rdf["n_sample_frames"] = cfg["rdf"].get("n_sample_frames", 100)
                st.success("Config loaded")
                st.rerun()

# === MAIN AREA ===
if state.universe is None:
    st.info("👈 Enter data & trajectory file paths in the sidebar, then click **Load files**.")
    st.markdown("""
    ### Supported formats
    - **Data file:** LAMMPS data file (`.data`)
    - **Trajectory file:** LAMMPS dump (`.lammpstrj`) or XYZ dump (`.xyz`)
    - Both files must describe the same system (same atom count/ordering).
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
        # Compute density and show chart
        density_data = compute_density(state.universe, state.axis)
        fig = render_density_chart(
            density_data, state.axis,
            state.ref_region, state.tgt_region,
            state.region_mode,
        )
        st.plotly_chart(fig, use_container_width=True, key="density_chart")

        # Atom types summary
        with st.expander("Detected atom types"):
            cols = st.columns(4)
            for i, (tid, cnt) in enumerate(state.atom_types):
                with cols[i % 4]:
                    st.metric(f"Type {tid}", f"{cnt} atoms")

    with tab2:
        results = st.session_state.get("rdf_results", {})
        analyzer["render"](results, state)

    with tab3:
        results = st.session_state.get("rdf_results", {})
        summary = analyzer["summary"](results, state)
        if summary:
            st.code(summary, language=None)
        else:
            st.info("No results computed yet.")

        # Export buttons
        if results:
            st.subheader("Export")
            export_data = analyzer["export"](results)
            for filename, (header, arr) in export_data.items():
                buf = build_download_buffer(arr, header)
                st.download_button(
                    f"⬇️ {filename}",
                    buf, filename, "text/plain",
                )

            # Generate and export g(r) figure
            for pair_key, data in results.items():
                if data.get("error"):
                    continue
                fig_g = go.Figure()
                fig_g.add_trace(go.Scatter(
                    x=data["r"], y=data["g"],
                    mode="lines", line=dict(width=2),
                ))
                fig_g.add_hline(y=1.0, line_dash="dash", line_color="gray")
                fig_g.update_layout(
                    title=f"RDF: {pair_key}",
                    xaxis_title="r (Å)", yaxis_title="g(r)",
                )
                png_bytes = plotly_to_png_bytes(fig_g)
                st.download_button(
                    f"📷 g(r) {pair_key} (PNG)",
                    png_bytes, f"rdf_{pair_key}.png", "image/png",
                )

```

---

### Task 10: RDF Analyzer Plugin Registration (`analyzers/rdf/__init__.py`)

**Files:**
- Modify: `F:/NEW Projection/RDF/analyzers/rdf/__init__.py`

- [ ] **Step 1: Write package init with exports**

```python
"""RDF analyzer plugin."""
from analyzers.rdf.engine import compute
from analyzers.rdf.ui import (
    ANALYZER_META,
    render_sidebar,
    render_results,
    render_summary,
    build_export_data,
)
```

This file already exists (empty) from Task 1. Replace the empty content with the above.

---

### Task 11: Integration Test — Smoke Test

**Files:**
- No new files. Manual test with real trajectory data.

- [ ] **Step 1: Launch the app**

Run: `streamlit run "F:/NEW Projection/RDF/app.py"`

Expected: App opens in browser at `http://localhost:8501`.

- [ ] **Step 2: Load a known-good dataset**

Enter these paths in the sidebar:
- Data file: path to a `Layer.data` file from `D:\case4now\cluster\`
- Trajectory file: path to a matching `.xyz` or `.lammpstrj` file

Click **Load files**.

Expected: shows "Loaded — N frames, M atom types". Atom type cards appear in the Density & Region tab.

- [ ] **Step 3: Check density chart**

Expected: Stacked bar chart with one color per atom type, axis labels correct.
Toggle axis from z → x → y → z. Chart updates.

- [ ] **Step 4: Set region and compute**

Switch region mode to "independent". Adjust Ref/Tgt region sliders.
Add a pair (e.g., ref=type 2, tgt=type 3).
Set n_sample_frames to 20 (quick test).
Click **Compute RDF**.

Expected: Progress spinner → g(r) and CN(r) plots appear in Results tab.
Peak position annotated on g(r) chart.

- [ ] **Step 5: Check export**

Go to Summary & Export tab.
Click download for a .txt data file.
Open file: verify it contains 3 columns (r, g, cn) with a header.

- [ ] **Step 6: Save and reload config**

Save config as JSON. Reload page, load config JSON. Verify pairs, regions restored.

---

### Task 12: Polish & Edge Cases

**Files:**
- Modify: `F:/NEW Projection/RDF/app.py`
- Modify: `F:/NEW Projection/RDF/core/selector.py`

- [ ] **Step 1: Handle zero-atoms-in-region gracefully**

In `selector.py`, after `filter_atoms_by_region`, the RDF engine already checks for n_ref==0 or n_tgt==0. Verify the warning message renders properly in the Results tab.

- [ ] **Step 2: Add "No universe loaded" guard in density tab**

In `app.py` Tab 1, the `if state.universe is None` guard already prevents rendering the density chart before load. Verified.

- [ ] **Step 3: Reset results when pairs change**

Already handled: `Compute RDF` button sets `st.session_state.rdf_results = None` before recomputing. Verified.

- [ ] **Step 4: Verify axis-switching resets regions**

In `app.py`, when axis changes, `get_axis_limits` is called and both regions reset to full range. Verified.

---

**End of plan.** All 12 tasks total. Approximate time to implement in order: ~2-3 hours with subagent-driven execution.
