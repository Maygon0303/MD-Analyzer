"""Data and figure export utilities."""
from __future__ import annotations
import io
import json
import numpy as np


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
            "pairs": [(int(r), int(t)) for r, t in state.rdf["pairs"]],
            "r_max": state.rdf["r_max"],
            "dr": state.rdf["dr"],
            "n_sample_frames": state.rdf["n_sample_frames"],
        },
        "msd": {
            "selections": [
                (t if isinstance(t, list) else [int(t)], r, str(l))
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
        if "rdf" in config:
            state.rdf["pairs"] = [(int(r), int(t)) for r, t in config["rdf"]["pairs"]]
            state.rdf["r_max"] = config["rdf"].get("r_max", 12.0)
            state.rdf["dr"] = config["rdf"].get("dr", 0.05)
            state.rdf["n_sample_frames"] = config["rdf"].get("n_sample_frames", 100)
        if "msd" in config:
            state.msd["selections"] = [
                (t if isinstance(t, list) else [int(t)], r, str(l))
                for t, r, l in config["msd"]["selections"]
            ]
            state.msd["timestep"] = config["msd"].get("timestep", 0.0005)
            state.msd["fit_start"] = config["msd"].get("fit_start", 9)
            state.msd["com_subtract"] = config["msd"].get("com_subtract", True)
            state.msd["show_fit"] = config["msd"].get("show_fit", True)
            state.msd["surface_marker_type"] = config["msd"].get("surface_marker_type")
            state.msd["interface_cutoff"] = config["msd"].get("interface_cutoff", 5.0)
            state.msd["bulk_margin"] = config["msd"].get("bulk_margin", 2.0)
        return True
    except (json.JSONDecodeError, KeyError, TypeError, FileNotFoundError):
        return False
