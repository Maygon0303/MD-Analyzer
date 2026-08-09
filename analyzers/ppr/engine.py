"""PPR engine: per-atom VDOS → Participation Ratio."""
from __future__ import annotations
import os, sys, numpy as np
from analyzers.vdos.engine import _get_velocities, _read_region


def compute_ppr(state, progress_cb=None):
    """Compute PPR for all groups from loaded trajectory."""
    # Prefer PPR-specific trajectory, fallback to main sidebar's universe
    u = state.ppr.get("_u") or state.universe
    if u is None:
        return {"_error": {"error": "No trajectory loaded. Load a velocity trajectory in PPR sidebar.", "label": "error"}}
    groups = state.ppr.get("groups", {})
    if not groups:
        return {"_error": {"error": "No groups defined", "label": "error"}}

    window = state.ppr.get("window", "hamming")
    max_freq = state.ppr.get("max_freq", 50.0)
    smooth_method = state.ppr.get("smooth_method", "savgol")
    smooth_w = state.ppr.get("smooth_window", 1.0)
    exclude_frozen = state.ppr.get("exclude_frozen", True)
    region = _read_region(state.ppr)

    dt = state.ppr.get("_timestep") or u.trajectory.dt
    if dt <= 0: dt = 0.001

    # Phase 1: read velocities (I/O, safe in thread)
    vel_data, n_frames = _get_velocities(u, groups, region, progress_cb)
    if not vel_data:
        return {"_error": {"error": "No atoms found in selected groups/region", "label": "error"}}

    # Phase 2: FFT in subprocess (isolates MKL from main thread)
    return _run_ppr_via_subprocess(
        vel_data, n_frames, dt, window, max_freq,
        smooth_method, smooth_w, exclude_frozen, progress_cb)


def _run_ppr_via_subprocess(vel_data, n_frames, dt, window, max_freq,
                             smooth_method, smooth_w, exclude_frozen,
                             progress_cb=None):
    import subprocess, tempfile, json, shutil

    tmpdir = tempfile.mkdtemp(prefix="md_ppr_")
    try:
        # Save velocity arrays
        group_names = []
        for gname, gd in vel_data.items():
            np.save(os.path.join(tmpdir, f"v_{gname}.npy"), gd["v"])
            np.save(os.path.join(tmpdir, f"m_{gname}.npy"), gd["m"])
            group_names.append(gname)

        params = {
            "groups": group_names,
            "dt": float(dt), "window": str(window),
            "max_freq": float(max_freq), "smooth_method": str(smooth_method),
            "smooth_window": float(smooth_w), "exclude_frozen": bool(exclude_frozen),
        }
        with open(os.path.join(tmpdir, "params.json"), "w") as f:
            json.dump(params, f)

        if progress_cb:
            progress_cb(0, 1, "PPR: subprocess")

        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "_ppr_worker.py")
        env = os.environ.copy()
        for k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(k, "1")

        proc = subprocess.run(
            [sys.executable, worker, tmpdir],
            capture_output=True, text=True, timeout=1200, env=env,
        )
        if proc.returncode != 0:
            err = (proc.stderr.strip() or proc.stdout.strip() or "Unknown error").split("\n")[-1]
            raise RuntimeError(f"PPR subprocess failed (code {proc.returncode}): {err}")

        with open(os.path.join(tmpdir, "results.json"), "r") as f:
            rmeta = json.load(f)

        results = {}
        for gname in group_names:
            freq = np.load(os.path.join(tmpdir, f"freq_{gname}.npy"))
            raw = np.load(os.path.join(tmpdir, f"ppr_raw_{gname}.npy"))
            smooth = np.load(os.path.join(tmpdir, f"ppr_smooth_{gname}.npy"))
            results[gname] = {
                "freq": freq, "ppr_raw": raw, "ppr_smooth": smooth,
                "n_atoms": rmeta[gname].get("n_atoms", 0),
                "label": gname, "error": None,
            }
        results["_info"] = rmeta.get("_info", f"frames={n_frames}")
        return results
    finally:
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass
