# MD-RDF Analyzer — Design Spec

**Date:** 2026-07-28
**Working directory:** `F:\NEW Projection\RDF`

---

## 1. Overview

A local Streamlit app that wraps existing RDF computation scripts into an interactive,
visual tool. Users upload LAMMPS trajectory + data files, inspect atomic density
profiles along any axis, graphically select spatial regions, choose atom-type pairs,
and compute g(r) / CN(r) with live interactive plots.

**Key differentiator from the existing CLI scripts:**
- No hardcoded surface detection — the user visually identifies regions of interest
- Works with any geometry (slab, nanoparticle, channel), not just TiO₂ sandwich
- Reference and target atoms can come from independent spatial regions
- Multiple atom pairs computed in one session

---

## 2. Tech Stack

| Layer | Choice | Rationale |
|-------|--------|-----------|
| App framework | Streamlit | Python-native, zero frontend code, rich widget ecosystem |
| Visualization | Plotly | Interactive charts, built-in shape annotations, hover/zoom |
| Trajectory I/O | MDAnalysis | Handles LAMMPS data, lammpstrj, xyz uniformly |
| Computation | NumPy + MDAnalysis InterRDF | Reuse logic from existing `compute_surface_rdf_koh.py` |
| Deployment | N/A (local only) | `streamlit run app.py` |

---

## 3. File Structure

```
F:\NEW Projection\RDF\
├── app.py                      # Streamlit entry point (thin orchestration layer)
├── core/
│   ├── __init__.py
│   ├── loader.py               # File loading + atom-type auto-detection
│   ├── density.py              # Density profile along chosen axis
│   ├── selector.py             # Density chart + draggable region selectors
│   ├── state.py                # Session state init & access helpers
│   └── exporter.py             # Data & figure export utilities
├── analyzers/                  # ★ Pluggable analysis modules
│   ├── __init__.py
│   ├── base.py                 # Abstract base: Analyzer(ABC)
│   └── rdf/
│       ├── __init__.py
│       ├── engine.py           # Core g(r) / CN(r) computation
│       └── ui.py               # RDF-specific sidebar controls + result tabs
├── docs/
│   └── spec.md                 # This document
├── plan.md                     # Implementation plan (to be generated)
└── requirements.txt            # Python dependencies
```

### Key design rules

- `core/` contains **reusable infrastructure** shared by all analyzers (file I/O, density profiling, region selection, export). Never imports from `analyzers/`.
- `analyzers/` contains **one subpackage per analysis type**. Each exposes a standard interface (see §3.1). Adding a new analysis = adding a new subpackage under `analyzers/` — no changes to `core/` or `app.py` needed.
- `app.py` is a thin dispatcher: it discovers available analyzers, delegates to the active one's UI, and routes compute calls.

### 3.1 Analyzer Plugin Interface

Every analyzer subpackage must expose:

```python
# analyzers/<name>/__init__.py
from .engine import compute    # (or a class)
from .ui import render_sidebar, render_results, render_summary

ANALYZER_META = {
    "name": "RDF",
    "icon": "📊",
    "description": "Radial Distribution Function & Coordination Number",
}
```

| Export | Signature | Purpose |
|--------|-----------|---------|
| `ANALYZER_META` | `dict` | Display name, icon, description for the app's analyzer picker |
| `render_sidebar(st, state)` | mutates sidebar | Draw analyzer-specific controls (e.g., atom pair picker, r_max slider) |
| `compute(state)` | returns `dict` | Run the analysis; called when user clicks [Compute] |
| `render_results(st, results, state)` | draws in main area | Render the analysis-specific result tabs |
| `render_summary(st, results, state)` | draws in main area | Text/table summary for export tab |

All functions receive a shared `state` dataclass (see §7). `core/` populates
file-loaded data (universe, atom_types, axis, regions); `analyzer/<name>/`
populates its own params (e.g., `state.rdf_pairs`, `state.rdf_params`).

### 3.2 Future Analyzer Slots

The analyzer architecture is designed for these planned additions:

| Analyzer | Subpackage | Status |
|----------|-----------|--------|
| **RDF / CN** | `analyzers/rdf/` | v1 — now |
| **MSD** | `analyzers/msd/` | planned |
| **H-Bond** | `analyzers/hbond/` | planned |
| **Density Profile** | `analyzers/density_profile/` | planned |
| **Orientation (cosθ)** | `analyzers/orientation/` | planned |
| **Residence Time** | `analyzers/residence/` | planned |

Each added without touching `core/` or `app.py`.

Existing scripts at `D:\case4now\tools\rdf\` are **left untouched**; their
logic is extracted and adapted into `analyzers/rdf/`.

---

## 4. Page Layout

```
┌──────────────────────────────────────────────────────────┐
│  🧪 MD Analysis Toolkit                  [?] Help toggle  │
├──────────────┬───────────────────────────────────────────┤
│   SIDEBAR    │         MAIN AREA                          │
│              │                                           │
│ 📁 Load      │  ┌── Analyzer Picker ──────────────────┐  │
│ ──────────── │  │ [📊 RDF] [📈 MSD] [🔗 H-Bond] ...   │  │
│ Data file    │  │ ← active analyzer highlighted         │  │
│ [Browse...]  │  └──────────────────────────────────────┘  │
│ Traj file    │                                           │
│ [Browse...]  │  Tab 1: 📈 Density & Region               │
│              │  ┌───────────────────────────────────┐   │
│ ⚙️ Axis      │  │  Density profile along [Z ▼]      │   │
│ ○ x ○ y ● z │  │  ████▌         ██████             │   │
│              │  │  ├────┼────────┼─────┤  z(Å)     │   │
│ ──────────── │  │  ▲ Ref          ▲ Tgt              │   │
│ 🔬 RDF       │  │  [========]     [========]         │   │
│ ──────────── │  │  sliders below chart               │   │
│ Ref: [Ot ▼]  │  └───────────────────────────────────┘   │
│ Tgt: [Ow ▼]  │                                           │
│ [+ Add pair] │  Tab 2: 📊 Analysis Results               │
│              │  ┌───────────────────────────────────┐   │
│ ⚙️ RDF params│  │  g(r) + CN(r) interactive plots   │   │
│ ──────────── │  │  (analyzer-specific content)      │   │
│ r_max   12.0 │  │  Peaks annotated · zoom · hover   │   │
│ dr       0.05│  └───────────────────────────────────┘   │
│ n_frames  100│                                           │
│              │  Tab 3: 📋 Summary & Export              │
│ 🚀 [Compute] │  ┌───────────────────────────────────┐   │
│              │  │  Table: pair | r_peak | g_peak    │   │
│ [Save Cfg]   │  │  [Download data] [Download fig]   │   │
│ [Load Cfg]   │  └───────────────────────────────────┘   │
└──────────────┴───────────────────────────────────────────┘
```

---

## 5. Behavior & Data Flow

### 5.1 File Loading (loader.py)

1. User selects a **data file** (`.data`) and **trajectory file** (`.lammpstrj` or `.xyz`)
2. `MDAnalysis.Universe(data_file, traj_file)` parses both
3. Atom types are auto-detected: iterate `u.atoms.types`, count atoms per type,
   report type ID + count + element guess
4. Box dimensions and frame count are extracted
5. If either file is malformed, show a clear error with the offending line

### 5.2 Density Profile (density.py + selector.py)

1. User picks an axis: X, Y, or Z
2. For a sampled frame (or averaged over a few frames), bin atom counts along
   the axis → histogram per atom type
3. Plotly bar/line chart is rendered with one trace per atom type
4. Two **draggable rectangle overlays** are drawn: one for Ref region, one for Tgt region
   - "Unified mode" toggle links both rectangles to move together
   - Each rectangle maps to z_min / z_max (or x_/y_) stored in `st.session_state`
5. Below the chart: `st.slider` pairs for fine numeric control of each region
6. Density profile is re-computed when the frame slider changes

### 5.3 Atom Pair Selection (sidebar)

1. Two dropdowns, populated from detected types: `Ref type` and `Tgt type`
2. A `[+ Add pair]` button appends the current selection to a list of pairs
3. Each pair is shown as a chip/tag with an `✕` to remove
4. When no pairs added yet, RDF compute button is disabled

### 5.4 Analysis Computation (analyzers/rdf/engine.py)

1. On `[Compute]` click, `app.py` calls `analyzers.rdf.compute(state)`
2. For each selected pair:
   - Select ref atoms: `u.select_atoms(f'type {ref_type}')` → filter by ref region
   - Select tgt atoms: `u.select_atoms(f'type {tgt_type}')` → filter by tgt region
   - Compute with `MDAnalysis.analysis.rdf.InterRDF(ref, tgt, nbins, range)`
   - Iterate over sampled frames (step = `n_frames / n_sample_frames`)
3. **Live progress bar** via `st.progress(i/n)` + text showing current frame / total frames
4. Returns `dict` of results per pair key — stored in session state by app.py

### 5.5 Visualization (Tab 2)

1. g(r) plot: Plotly line chart, x=r (Å), y=g(r)
   - Peak markers: `scatter.mode='markers+text'` overlay
   - Horizontal g(r)=1 reference line
2. CN(r) plot: similar, with first-valley annotation
3. Both plots support Plotly native zoom/pan/hover

### 5.6 Export (Tab 3, exporter.py)

- **Data:** `st.download_button` for each pair, CSV or space-delimited txt
- **Figure:** Plotly `write_image` via kaleido for PNG/SVG
- **Config save/load:** JSON with current regions, pairs, params — for reproducibility

---

## 6. Region Selection Modes

| Mode | Behavior | Use Case |
|------|----------|----------|
| **Unified** | Single region selector; both ref and tgt atoms filtered to same spatial window | Quick bulk-RDF of a slab |
| **Independent** | Two separate selectors; ref atoms from one region, tgt from another | Interface RDF: ref=surface Ot, tgt=interfacial water |
| **Full box** | One-click toggle to disable all spatial filtering | Conventional bulk RDF |

---

## 7. Shared State (`core/state.py`)

A dataclass passed to every analyzer function. Split into core-owned fields
(shared by all analyzers) and analyzer-owned namespaces.

```python
from dataclasses import dataclass, field

@dataclass
class AppState:
    # ── Core-managed (populated after file load) ──
    universe: object = None           # MDAnalysis.Universe
    atom_types: list = field(default_factory=list)  # [(type_id, count), ...]
    box: tuple = ()                   # (Lx, Ly, Lz)
    n_frames: int = 0

    # ── Region selection (core/selector.py) ──
    axis: str = "z"                   # "x" | "y" | "z"
    region_mode: str = "independent"  # "unified" | "independent" | "full"
    ref_region: tuple = (0.0, 0.0)    # (min, max) in Å
    tgt_region: tuple = (0.0, 0.0)

    # ── Analyzer-managed namespaces ──
    # Each analyzer gets its own dict for free-form params
    rdf: dict = field(default_factory=lambda: {
        "pairs": [],                  # [(ref_type, tgt_type), ...]
        "r_max": 12.0,
        "dr": 0.05,
        "n_sample_frames": 100,
    })
    # Future: msd: dict, hbond: dict, etc.
```

### Design rules

- `core/` modules only read and write the core fields + region fields
- Analyzers read core fields (universe, atom_types, regions) and write only to
  their own namespace (`state.rdf`, `state.msd`, …)
- `state.py` provides `init_state()` to seed defaults + `get_axis_range(state)`
  for convenience

---

## 8. Error Handling

| Scenario | Behavior |
|----------|----------|
| Invalid file format | Red toast: "Could not parse file. Expected LAMMPS data/dump format." |
| Zero atoms in region | Yellow warning: "Region contains 0 atoms of type X. Widen the selection." |
| MDAnalysis reader error | Show traceback in expandable `st.expander("Details")` for debugging |
| Compute timeout (>5 min) | Streamlit's built-in timeout; suggest reducing frames |

---

## 9. Dependencies

```
streamlit>=1.28
mdanalysis>=2.5
plotly>=5.15
numpy>=1.24
kaleido>=0.2      # for PNG/SVG export
```

Will be pinned in `requirements.txt`.

---

## 10. Out of Scope (v1)

- MSD, H-Bond, density profile, orientation, residence time analyzers (planned for v2+; architecture ready)
- Spherical/radial region selection (axis-based slab selection covers most geometries)
- Online deployment (local `streamlit run` only)
- Multi-frame density averaging (single representative frame for density profile)
- Loading trajectory without a data file (need topology for now)

---

## 11. Notes

- The existing `compute_rdf.py` (pure NumPy) and `compute_surface_rdf_koh.py` (MDAnalysis)
  are left in place at `D:\case4now\tools\rdf\`. The app's RDF analyzer uses the same
  MDAnalysis approach as `compute_surface_rdf_koh.py`, which is more maintainable.
- Plotly region selection: rectangles are drawn via `fig.add_shape()` with coordinates
  synced to Streamlit sliders. Direct drag-to-resize on the Plotly chart is not
  natively supported in Streamlit; sliders below the chart provide the numeric control,
  and the rectangle shapes update reactively.
- The analyzer plugin pattern (§3.1) is the **key extensibility mechanism**. Adding
  MSD or H-bond analysis in the future means: create `analyzers/msd/` with the
  standard interface, register it — zero changes to `core/` or `app.py`.
