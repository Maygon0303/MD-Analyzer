"""Density profile computation along an axis or radial from center."""
from __future__ import annotations
import numpy as np


def compute_density(universe: object, axis: str,
                    bin_width: float = 0.5,
                    frame_start: int = 0, frame_end: int = 0,
                    center: tuple = None) -> dict[int, tuple]:
    """Compute 1D density histogram per atom type.

    Args:
        universe: MDAnalysis.Universe
        axis: "x" | "y" | "z" | "radial"
        bin_width: bin width in Angstrom (default 0.5)
        frame_start: first frame (inclusive)
        frame_end: last frame (inclusive)
        center: (cx, cy, cz) for radial mode; auto-computed if None

    Returns:
        dict mapping type_id -> (bin_centers: np.ndarray, counts: np.ndarray)
    """
    # Determine bin edges from first frame
    universe.trajectory[frame_start]
    all_positions = universe.atoms.positions
    all_types = [int(t) for t in universe.atoms.types]

    if axis.lower() == "radial":
        if center is None:
            center = tuple(all_positions.mean(axis=0))
        cx, cy, cz = center
        dists = np.sqrt((all_positions[:, 0] - cx)**2 +
                        (all_positions[:, 1] - cy)**2 +
                        (all_positions[:, 2] - cz)**2)
    else:
        idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]
        dists = all_positions[:, idx]

    lo = float(np.min(dists))
    hi = float(np.max(dists))
    n_bins = max(1, int((hi - lo) / bin_width))
    bins = np.linspace(lo, hi, n_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2
    unique_types = sorted(set(all_types))

    # Accumulate over frame range
    n_frames = frame_end - frame_start + 1
    accum = {t: np.zeros(n_bins, dtype=np.float64) for t in unique_types}

    for fi in range(frame_start, frame_end + 1):
        universe.trajectory[fi]
        pos = universe.atoms.positions
        types = [int(t) for t in universe.atoms.types]

        if axis.lower() == "radial":
            if center is None:
                center = tuple(pos.mean(axis=0))
                cx, cy, cz = center
            d = np.sqrt((pos[:, 0] - cx)**2 + (pos[:, 1] - cy)**2 + (pos[:, 2] - cz)**2)
        else:
            d = pos[:, idx]

        for t in unique_types:
            mask = np.array(types) == t
            counts, _ = np.histogram(d[mask], bins=bins)
            accum[t] += counts.astype(np.float64)

    result = {}
    for t in unique_types:
        result[t] = (centers, (accum[t] / n_frames).astype(int))

    return result
