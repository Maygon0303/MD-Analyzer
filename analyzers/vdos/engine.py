"""VDOS engine: VACF from MDAnalysis trajectory → FFT → VDOS.

Also provides _load_velocity_trajectory() shared by VDOS and PPR.
"""
from __future__ import annotations
import os, sys, numpy as np

_HAS_SCIPY = False
try:
    from scipy.signal import savgol_filter
    from scipy.ndimage import gaussian_filter1d
    _HAS_SCIPY = True
except Exception:
    pass

def _smooth(freq, y, method="savgol", w_thz=1.0, sigma_thz=0.3, order=3):
    if not _HAS_SCIPY or method == "none" or len(y) < 5:
        return y.copy()
    df = np.mean(np.diff(freq))
    if method == "gaussian":
        s = sigma_thz / df
        if s < 0.5: return y.copy()
        return gaussian_filter1d(y, sigma=s)
    elif method == "savgol":
        w = int(round(w_thz / df))
        if w % 2 == 0: w += 1
        w = max(w, order + 2)
        if w >= len(y): return y.copy()
        return savgol_filter(y, w, order)
    return y.copy()


def _get_velocities(u, groups, region_params, progress_cb=None):
    """Extract velocity arrays per group from MDAnalysis Universe."""
    from core.selector import filter_atoms_spatial
    mass_map = {1:47.867, 2:15.999, 3:15.999, 4:1.008, 5:39.098, 6:15.999, 7:1.008}
    n_frames = len(u.trajectory)
    # First: identify which atoms belong to each group
    use_region = region_params.get("region_mode", "full") != "full"
    group_atoms = {}
    for gname, gtypes in groups.items():
        indices = []
        for tid in gtypes:
            ag = u.select_atoms(f"type {tid}")
            if use_region:
                ag = filter_atoms_spatial(ag, region_params, "ref")
            indices.extend(ag.indices.tolist())
        group_atoms[gname] = sorted(set(indices))

    # Collect velocities
    vel_data = {gname: {"v": np.zeros((n_frames, len(atoms), 3)), "m": []}
                for gname, atoms in group_atoms.items() if atoms}

    for frm in range(n_frames):
        u.trajectory[frm]
        v_all = u.atoms.velocities
        for gname, atoms in group_atoms.items():
            if not atoms: continue
            idx = np.array(atoms)
            vel_data[gname]["v"][frm] = v_all[idx]
        if progress_cb and frm % 50 == 0:
            progress_cb(frm + 1, n_frames, "Reading velocities")

    # Build mass arrays
    for gname, atoms in group_atoms.items():
        if not atoms: continue
        masses = np.array([mass_map.get(u.atoms[i].type, 1.0) for i in atoms])
        vel_data[gname]["m"] = masses
    return vel_data, n_frames


def compute_vdos(state, progress_cb=None):
    """Compute VDOS from VACF files via subprocess (isolates MKL/numpy)."""
    vacf_files = state.vdos.get("vacf_files", {})
    if not vacf_files:
        return {"_error": {"error": "No VACF files added", "label": "error"}}

    dt = state.vdos.get("_timestep", 0.001)
    window = state.vdos.get("window", "hamming")
    max_freq = state.vdos.get("max_freq", 50.0)
    smooth_method = state.vdos.get("smooth_method", "savgol")
    smooth_w = state.vdos.get("smooth_window", 1.0)

    if progress_cb:
        progress_cb(0, 1, "VDOS: subprocess")

    import subprocess, tempfile, json, shutil
    tmpdir = tempfile.mkdtemp(prefix="md_vdos_")
    try:
        params = {
            "vacf_files": vacf_files, "dt": float(dt),
            "window": str(window), "max_freq": float(max_freq),
            "smooth_method": str(smooth_method), "smooth_window": float(smooth_w),
        }
        with open(os.path.join(tmpdir, "params.json"), "w") as f:
            json.dump(params, f)

        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "_vdos_worker.py")
        env = os.environ.copy()
        for k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.setdefault(k, "1")

        proc = subprocess.run(
            [sys.executable, worker, tmpdir],
            capture_output=True, text=True, timeout=300, env=env,
        )
        if proc.returncode != 0:
            # Try to read worker log for diagnostics
            worker_log = ""
            log_path = os.path.join(tmpdir, "worker.log")
            if os.path.exists(log_path):
                with open(log_path, "r") as f:
                    worker_log = f.read()[-500:]
            err = (proc.stderr.strip() or proc.stdout.strip() or worker_log or "Unknown error").split("\n")[-1]
            raise RuntimeError(f"VDOS subprocess failed (code {proc.returncode}): {err}")

        with open(os.path.join(tmpdir, "results.json"), "r") as f:
            rmeta = json.load(f)

        results = {}
        for label in vacf_files:
            freq = np.load(os.path.join(tmpdir, f"freq_{label}.npy"))
            raw = np.load(os.path.join(tmpdir, f"vdos_raw_{label}.npy"))
            smooth = np.load(os.path.join(tmpdir, f"vdos_smooth_{label}.npy"))
            results[label] = {
                "freq": freq, "vdos_raw": raw, "vdos_smooth": smooth,
                "n_atoms": 0, "label": label, "error": None,
            }
        results["_info"] = rmeta.get("_info", "")
        return results
    finally:
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass


def _read_region(ns):
    return {"region_mode": ns.get("region_mode", "full"),
            "region_type": ns.get("region_type", "box"),
            "interface_mode": ns.get("interface_mode", False),
            "x_min": ns.get("x_min", -1e9), "x_max": ns.get("x_max", 1e9),
            "y_min": ns.get("y_min", -1e9), "y_max": ns.get("y_max", 1e9),
            "z_min": ns.get("z_min", -1e9), "z_max": ns.get("z_max", 1e9),
            "cx": ns.get("cx", 0), "cy": ns.get("cy", 0), "cz": ns.get("cz", 0),
            "r_max": ns.get("r_max", 10)}


def _norm_vdos(freq, vdos):
    """Normalize VDOS so integral = 1."""
    df = np.mean(np.diff(freq))
    s = np.sum(vdos) * df
    return vdos / s if s > 1e-15 else vdos


def _interp_common(freqs_list, vdos_list):
    """Interpolate all VDOS to common frequency grid."""
    lo = max(f[0] for f in freqs_list)
    hi = min(f[-1] for f in freqs_list)
    n = min(len(f) for f in freqs_list)
    f_common = np.linspace(lo, hi, n)
    df = np.mean(np.diff(f_common))
    result = []
    for f, v in zip(freqs_list, vdos_list):
        result.append(np.interp(f_common, f, v))
    return f_common, result, df


def compute_kl(state, progress_cb=None):
    """Compute KL divergence between VDOS pairs from stored VDOS results."""
    vdos_results = getattr(state, "vd_results", None)
    if vdos_results is None:
        # Try session state
        try:
            import streamlit as st
            vdos_results = st.session_state.get("vdos_results", None)
        except Exception:
            pass
    if vdos_results is None or "_error" in vdos_results:
        return {"_error": {"error": "请先计算 VDOS", "label": "KL"}}

    pairs = state.vdos.get("kl_pairs", [])
    if not pairs:
        return {"_error": {"error": "请添加 VDOS 配对", "label": "KL"}}

    min_f = state.vdos.get("kl_min_freq", 0.1)
    max_f = state.vdos.get("kl_max_freq", 30.0)

    valid = {k: v for k, v in vdos_results.items() if not k.startswith("_") and v.get("error") is None}
    results = {}
    for (n1, n2) in pairs:
        key = f"{n1}-{n2}"
        if n1 not in valid or n2 not in valid:
            results[key] = {"error": f"Missing VDOS for {n1} or {n2}", "label": key}
            continue
        d1 = valid[n1]; d2 = valid[n2]
        y1 = d1.get("vdos_smooth", d1["vdos_raw"])
        y2 = d2.get("vdos_smooth", d2["vdos_raw"])
        # Clip freq range
        fm, ys, df = _interp_common([d1["freq"][(d1["freq"]>=min_f)&(d1["freq"]<=max_f)],
                                      d2["freq"][(d2["freq"]>=min_f)&(d2["freq"]<=max_f)]],
                                     [y1[(d1["freq"]>=min_f)&(d1["freq"]<=max_f)],
                                      y2[(d2["freq"]>=min_f)&(d2["freq"]<=max_f)]])
        p, q = _norm_vdos(fm, ys[0]), _norm_vdos(fm, ys[1])
        # KL: Σ P·ln(P/Q)·df
        eps = 1e-15
        p_s = np.clip(p, eps, 1); q_s = np.clip(q, eps, 1)
        dkl_pq = np.sum(p * np.log(p_s / q_s)) * df
        dkl_qp = np.sum(q * np.log(q_s / p_s)) * df
        # JS
        m = (p + q) / 2
        js = (np.sum(p * np.log(p_s / (m + eps))) + np.sum(q * np.log(q_s / (m + eps)))) * df / 2
        # Overlap
        overlap = np.sum(np.minimum(p, q)) * df
        # Cosine
        cos = np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q))
        results[key] = {"KL_AB": dkl_pq, "KL_BA": dkl_qp, "JS": js, "Overlap": overlap,
                         "Cosine": cos, "label": key, "error": None, "needs_iar": dkl_pq > 1.0}
    return results


def compute_iar(state, progress_cb=None):
    """Compute IAR from force trajectory for pairs with KL>1."""
    traj_file = state.vdos.get("traj_low_T", "")
    if not traj_file or not __import__('os').path.exists(traj_file):
        return {"_error": {"error": "请选择有效的低温力轨迹文件", "label": "IAR"}}

    kl_results = state.vdos.get("kl_results")
    if kl_results is None or "_error" in kl_results:
        return {"_error": {"error": "请先计算 KL 散度", "label": "IAR"}}

    groups = state.vdos.get("groups", {})
    window = state.vdos.get("iar_window", 5.0)

    # Collect all group type lists
    results = {}
    for key, kr in kl_results.items():
        if kr.get("error"): continue
        if kr.get("KL_AB", 0) <= 1.0 and kr.get("KL_BA", 0) <= 1.0:
            continue
        parts = key.split("-")
        if len(parts) != 2: continue
        g1, g2 = parts
        t1 = groups.get(g1, []); t2 = groups.get(g2, [])
        if not t1 or not t2: continue
        sigma = _compute_sigma_from_traj(traj_file, t1, t2, window)
        if sigma is not None:
            results[key] = {"sigma_F": sigma, "label": key, "error": None}
    return results


def _compute_sigma_from_traj(filename, left_types, right_types, window=5.0):
    """Read force trajectory and compute sigma[F] for interface pairs."""
    try:
        with open(filename, 'r') as f:
            first = f.readline()
    except Exception:
        return None
    # Detect format
    has_pos = 'x' in first.lower() or 'ITEM: ATOMS' in first
    forces_all = []
    with open(filename, 'r') as f:
        lines = f.readlines()

    # Simple parser for LAMMPS dump
    i = 0; n_lines = len(lines)
    while i < n_lines:
        line = lines[i].strip()
        if line.startswith('ITEM: ATOMS'):
            headers = line.split()[2:]
            try:
                idx_id = headers.index('id'); idx_type = headers.index('type')
                idx_x = headers.index('x') if 'x' in headers else headers.index('xu')
                idx_y = headers.index('y') if 'y' in headers else headers.index('yu')
                idx_z = headers.index('z') if 'z' in headers else headers.index('zu')
                idx_fx = headers.index('fx'); idx_fy = headers.index('fy'); idx_fz = headers.index('fz')
            except ValueError:
                i += 1; continue
            i += 1
            frame_f = []
            while i < n_lines and not lines[i].strip().startswith('ITEM:'):
                parts = lines[i].split()
                if len(parts) >= max(idx_fx, idx_fy, idx_fz) + 1:
                    tid = int(parts[idx_type])
                    x = float(parts[idx_x]); y = float(parts[idx_y]); z = float(parts[idx_z])
                    fx = float(parts[idx_fx]); fy = float(parts[idx_fy]); fz = float(parts[idx_fz])
                    frame_f.append((tid, x, y, z, fx, fy, fz))
                i += 1
            if frame_f:
                forces_all.append(np.array(frame_f))
        else:
            i += 1

    if not forces_all:
        return None

    # Use first frame for Z-position based interface detection
    fr0 = np.array(forces_all[0])
    mask_L = np.isin(fr0[:, 0].astype(int), left_types)
    mask_R = np.isin(fr0[:, 0].astype(int), right_types)
    if not mask_L.any() or not mask_R.any():
        return None
    z_L_max = fr0[mask_L, 3].max()
    z_R_min = fr0[mask_R, 3].min()
    z_mid = (z_L_max + z_R_min) / 2

    # Collect forces near interface
    all_F2 = []
    for fr in forces_all:
        fr_a = np.array(fr)
        near = (fr_a[:, 3] >= z_mid - window) & (fr_a[:, 3] <= z_mid + window)
        if near.any():
            F = fr_a[near, 4:7]
            all_F2.append(np.sum(F**2) / (3 * len(F)))
    if not all_F2:
        return None
    return float(np.sqrt(np.mean(all_F2)))


# ═══════════════════════════════════════════════════════════════
#  Velocity trajectory loader (shared by VDOS and PPR)
# ═══════════════════════════════════════════════════════════════

class _VelTrajectory:
    """Lightweight trajectory proxy for custom-parsed velocity dumps."""
    def __init__(self, n_frames, dt):
        self.n_frames = n_frames
        self.dt = dt
        self.frame = 0

    def __len__(self):
        return self.n_frames

    def __getitem__(self, frame):
        self.frame = frame
        return self


class _VelAtom:
    """Single atom proxy with .index and .type."""
    __slots__ = ('index', 'type')
    def __init__(self, idx, atype):
        self.index = idx; self.type = atype


class _VelAtomGroup:
    """Result of select_atoms: has .indices list."""
    def __init__(self, indices):
        self.indices = np.array(indices, dtype=int)


class _VelAtoms:
    """Lightweight atoms proxy backed by full (n_frames, n_atoms, 3) array."""
    def __init__(self, types, velocities, trajectory):
        self.types = np.array(types)
        self._vel = velocities  # (n_frames, n_atoms, 3)
        self._traj = trajectory
        self._atoms = [_VelAtom(i, t) for i, t in enumerate(types)]
        self.n_atoms = len(self._atoms)

    @property
    def velocities(self):
        """Return velocities for the current trajectory frame."""
        frm = self._traj.frame
        return self._vel[frm]

    def select_atoms(self, sel_str):
        """Support 'type N' selection string."""
        indices = []
        # Parse "type N"
        parts = sel_str.strip().split()
        if len(parts) == 2 and parts[0] == 'type':
            tid = int(parts[1])
            for a in self._atoms:
                if a.type == tid:
                    indices.append(a.index)
        return _VelAtomGroup(indices)

    def __getitem__(self, idx):
        return self._atoms[idx]

    def __len__(self):
        return self.n_atoms


class _VelUniverse:
    """Mimics MDAnalysis.Universe interface for velocity-only dumps.

    Supports frame iteration: u.trajectory[frm] → u.atoms.velocities.
    """
    def __init__(self, per_atom_types, atom_types, n_frames, dt, velocities):
        self.trajectory = _VelTrajectory(n_frames, dt)
        self.atoms = _VelAtoms(
            per_atom_types, velocities, self.trajectory,
        )

    def select_atoms(self, sel_str):
        return self.atoms.select_atoms(sel_str)


def _parse_velocity_dump(filename):
    """Parse a LAMMPS dump with only id type vx vy vz (no positions).

    Returns (_VelUniverse, atom_types, n_frames, error).
    """
    with open(filename, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()

    frames = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith('ITEM: TIMESTEP'):
            i += 1
            if i >= len(lines): break
            i += 1  # skip timestep value
            if i >= len(lines): break
            # ITEM: NUMBER OF ATOMS
            i += 1
            if i >= len(lines): break
            natoms = int(lines[i].strip())
            i += 1
            # ITEM: BOX BOUNDS header + 3 values
            for _ in range(4):
                i += 1
                if i >= len(lines): break
            if i >= len(lines): break
            # ITEM: ATOMS header
            header = lines[i].strip()
            i += 1
            if i >= len(lines): break

            headers = header.split()[2:]  # skip "ITEM: ATOMS"
            try:
                idx_id = headers.index('id')
                idx_type = headers.index('type')
                idx_vx = headers.index('vx')
                idx_vy = headers.index('vy')
                idx_vz = headers.index('vz')
            except ValueError:
                break  # missing required columns

            # Default positions to zeros if x/y/z not present
            has_pos = 'x' in headers and 'y' in headers and 'z' in headers

            atoms = []
            for _ in range(natoms):
                if i >= len(lines):
                    break
                al = lines[i].strip()
                i += 1
                if not al or al.startswith('ITEM:'):
                    break
                parts = al.split()
                if len(parts) < max(idx_vx, idx_vy, idx_vz) + 1:
                    continue
                tid = int(parts[idx_type])
                vx = float(parts[idx_vx])
                vy = float(parts[idx_vy])
                vz = float(parts[idx_vz])
                atoms.append((tid, vx, vy, vz))
            if len(atoms) == natoms:
                frames.append(atoms)
        else:
            i += 1

    if not frames:
        return None, [], 0, "No frames found in velocity dump"

    n_frames = len(frames)
    n_atoms = len(frames[0])
    # Extract types from first frame
    types_list = [a[0] for a in frames[0]]
    unique_types = sorted(set(types_list))
    atom_types = [(t, types_list.count(t)) for t in unique_types]

    # Build velocity array: (n_frames, n_atoms, 3)
    vel_arr = np.zeros((n_frames, n_atoms, 3), dtype=np.float64)
    for fi, fatoms in enumerate(frames):
        for ai, (tid, vx, vy, vz) in enumerate(fatoms):
            vel_arr[fi, ai, 0] = vx
            vel_arr[fi, ai, 1] = vy
            vel_arr[fi, ai, 2] = vz

    # Build per-atom type array (from first frame)
    per_atom_types = np.array([a[0] for a in frames[0]], dtype=int)
    u = _VelUniverse(per_atom_types, atom_types, n_frames, dt=0.001, velocities=vel_arr)
    return u, atom_types, n_frames, None


def load_velocity_trajectory(data_path, traj_path, timestep=0.001):
    """Load a LAMMPS dump with velocity columns for VDOS/PPR.

    Tries MDAnalysis first (requires x,y,z columns). Falls back to
    custom parser for dumps with only id, type, vx, vy, vz.

    Returns (universe, atom_types, n_frames, error).
    """
    # Attempt 1: MDAnalysis
    try:
        import MDAnalysis as mda
        u = mda.Universe(data_path, traj_path, format="LAMMPSDUMP")
        types = sorted(set(u.atoms.types), key=int)
        atom_types = [(int(t), len(u.select_atoms(f"type {t}"))) for t in types]
        n_frames = len(u.trajectory)
        if n_frames > 0:
            # Check if velocities are available
            u.trajectory[0]
            try:
                _ = u.atoms.velocities
                return u, atom_types, n_frames, None
            except Exception:
                pass  # MDAnalysis loaded but no velocities; fall back to custom parser
    except Exception:
        pass

    # Attempt 2: custom parser (handles id type vx vy vz without positions)
    u, atom_types, n_frames, err = _parse_velocity_dump(traj_path)
    if err:
        return None, [], 0, err
    # Override timestep
    u.trajectory.dt = timestep
    return u, atom_types, n_frames, None
