"""VDOS engine: VACF from MDAnalysis trajectory → FFT → VDOS."""
from __future__ import annotations
import numpy as np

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
    """Compute VDOS for all groups from loaded trajectory."""
    u = state.universe
    if u is None:
        return {"_error": {"error": "No trajectory loaded", "label": "error"}}
    groups = state.vdos.get("groups", {})
    if not groups:
        return {"_error": {"error": "No groups defined", "label": "error"}}

    window = state.vdos.get("window", "hamming")
    max_freq = state.vdos.get("max_freq", 50.0)
    smooth_method = state.vdos.get("smooth_method", "savgol")
    smooth_w = state.vdos.get("smooth_window", 1.0)
    region = _read_region(state.vdos)

    # Get timestep from trajectory
    dt = u.trajectory.dt  # ps
    if dt <= 0:
        dt = 0.001  # fallback
    nyquist = 1.0 / (2.0 * dt)
    eff_freq = min(max_freq, nyquist * 0.99)

    vel_data, n_frames = _get_velocities(u, groups, region, progress_cb)

    results = {}
    for gname, gd in vel_data.items():
        if progress_cb:
            progress_cb(0, 1, f"VDOS: {gname}")
        v = gd["v"]  # (n_frames, n_atoms, 3)
        masses = gd["m"]
        if v.shape[1] == 0: continue

        # Center-of-mass velocity subtraction
        total_mass = np.sum(masses)
        if total_mass > 0:
            v_com = np.sum(v * masses[np.newaxis, :, np.newaxis], axis=1) / total_mass
            v = v - v_com[:, np.newaxis, :]

        # VACF: <v(0)·v(τ)>
        n = n_frames
        vacf = np.zeros(n)
        # Direct computation (simpler, avoids padding issues)
        for lag in range(min(n, n // 2 + 1)):
            if lag == 0:
                corr = np.sum(v[0] * v[0] * masses[:, np.newaxis])
            else:
                corr = 0.0
                for d in range(3):
                    c = np.sum(np.mean(v[:n - lag, :, d] * v[lag:, :, d], axis=1))
                    corr += c
                corr /= 3.0
            vacf[lag] = corr
        # Normalize
        if abs(vacf[0]) > 1e-12:
            vacf /= vacf[0]

        # Window + FFT
        if window == 'hamming':
            w = np.hamming(n)
        elif window == 'hanning':
            w = np.hanning(n)
        elif window == 'blackman':
            w = np.blackman(n)
        else:
            w = np.ones(n)
        fft = np.fft.rfft(vacf * w)
        vdos_raw = np.abs(fft) * dt
        freq = np.fft.rfftfreq(n, d=dt)
        mask = (freq > 0) & (freq <= eff_freq)
        f, r = freq[mask], vdos_raw[mask]
        s = _smooth(f, r, smooth_method, smooth_w)

        results[gname] = {"freq": f, "vdos_raw": r, "vdos_smooth": s,
                           "n_atoms": v.shape[1], "label": gname, "error": None}

    results["_info"] = f"Nyquist={nyquist:.1f} THz, frames={n_frames}"
    return results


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
