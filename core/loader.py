"""File loading and atom-type auto-detection via MDAnalysis."""
from __future__ import annotations


def load_universe(data_path: str, traj_path: str) -> tuple[object | None, list, int, str | None]:
    """Load a MDAnalysis Universe from LAMMPS files.

    Returns:
        universe: MDAnalysis.Universe or None on failure
        atom_types: list of (type_id: int, count: int) sorted by type_id
        n_frames: number of trajectory frames
        error: error message string, or None on success
    """
    import MDAnalysis as mda
    from MDAnalysis.exceptions import NoDataError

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
