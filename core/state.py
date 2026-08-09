"""Shared state passed to all analyzers."""
from __future__ import annotations
from dataclasses import dataclass, field


def _region_defaults():
    """Shared default region params — single-set flat keys (no ref/tgt)."""
    return {
        "interface_mode": False,
        "region_type": "box",
        "region_mode": "full",
        "x_min": 0.0, "x_max": 0.0,
        "y_min": 0.0, "y_max": 0.0,
        "z_min": 0.0, "z_max": 0.0,
        "cx": 0.0, "cy": 0.0, "cz": 0.0, "r_min": 0.0, "r_max": 10.0,
        "surface_marker_type": None,
        "interface_cutoff": 5.0,
        "bulk_margin": 2.0,
    }


@dataclass
class AppState:
    # ── Core-managed: populated after file load ──
    data_path: str = ""
    traj_path: str = ""
    universe: object | None = None       # MDAnalysis.Universe
    atom_types: list = field(default_factory=list)  # [(type_id: int, count: int), ...]
    axis_range: tuple[float, float] = (0.0, 0.0)   # min/max along chosen axis
    n_frames: int = 0

    # ── Density tab region selection ──
    axis: str = "z"                      # "x" | "y" | "z"
    region_mode: str = "independent"     # "unified" | "independent" | "full"
    ref_region: tuple[float, float] = (0.0, 0.0)
    tgt_region: tuple[float, float] = (0.0, 0.0)

    # ── Analyzer-owned namespaces ──
    rdf: dict = field(default_factory=lambda: {
        "pairs": [],
        "r_max": 12.0,
        "dr": 0.05,
        "n_sample_frames": 100,
        "chart_mode": "individual",
        **_region_defaults(),
    })
    msd: dict = field(default_factory=lambda: {
        "selections": [],
        "timestep": 0.0005,
        "fit_start": 9,
        "com_subtract": True,
        "show_fit": True,
        "chart_mode": "overlay",
        **_region_defaults(),
    })
    hbond: dict = field(default_factory=lambda: {
        "pairs": [],                  # [(don_type, hyd_type, acc_type, label), ...]
        "d_a_cutoff": 3.5,
        "d_h_a_angle_cutoff": 150,
        "timestep_fs": 0.5,
        "dump_every": 1000,
        "fit_biexponential": True,
        "chart_mode": "overlay",
        **_region_defaults(),
    })
    ifenergy: dict = field(default_factory=lambda: {
        "in_file": "",
        "groups": {},
        "pairs": [],
        **_region_defaults(),
    })
    vdos: dict = field(default_factory=lambda: {
        "vacf_files": {},
        "window": "hamming",
        "max_freq": 50.0,
        "smooth_method": "savgol",
        "smooth_window": 1.0,
        "chart_mode": "overlay",
        # K-L
        "kl_pairs": [],
        "kl_min_freq": 0.1,
        "kl_max_freq": 30.0,
        "kl_results": None,
        # IAR
        "traj_low_T": "",
        "iar_window": 5.0,
        "iar_results": None,
        **_region_defaults(),
    })
    ppr: dict = field(default_factory=lambda: {
        "groups": {},
        "window": "hamming",
        "max_freq": 50.0,
        "smooth_method": "savgol",
        "smooth_window": 1.0,
        "exclude_frozen": True,
        "chart_mode": "overlay",
        **_region_defaults(),
    })
    spectral_hf: dict = field(default_factory=lambda: {
        "traj_files": [],
        "channels": {},
        "timestep": 0.001,
        "dump_freq": 20,
        "interface_width": 10.0,
        "n_segment": 256,
        "overlap": 0.5,
        "min_segments": 20,
        "min_freq": 0.3,
        "max_freq": 25.0,
        "window": "hamming",
        "smooth_method": "savgol",
        "smooth_window": 0.5,
        "chart_mode": "overlay",
        **_region_defaults(),
    })

    def reset_core(self):
        """Reset core fields after new file load."""
        self.atom_types = []
        self.axis_range = (0.0, 0.0)
        self.n_frames = 0
        self.ref_region = (0.0, 0.0)
        self.tgt_region = (0.0, 0.0)


def axis_index(state: AppState) -> int:
    """Return 0/1/2 for x/y/z axis."""
    return {"x": 0, "y": 1, "z": 2}[state.axis.lower()]
