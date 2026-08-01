"""PPR engine: per-atom VDOS → Participation Ratio."""
from __future__ import annotations
import numpy as np
from analyzers.vdos.engine import _get_velocities, _smooth, _read_region


def compute_ppr(state, progress_cb=None):
    """Compute PPR for all groups from loaded trajectory."""
    u = state.universe
    if u is None:
        return {"_error": {"error": "No trajectory loaded", "label": "error"}}
    groups = state.ppr.get("groups", {})
    if not groups:
        return {"_error": {"error": "No groups defined", "label": "error"}}

    window = state.ppr.get("window", "hamming")
    max_freq = state.ppr.get("max_freq", 50.0)
    smooth_method = state.ppr.get("smooth_method", "savgol")
    smooth_w = state.ppr.get("smooth_window", 1.0)
    exclude_frozen = state.ppr.get("exclude_frozen", True)
    region = _read_region(state.ppr)

    dt = u.trajectory.dt
    if dt <= 0: dt = 0.001
    nyquist = 1.0 / (2.0 * dt)
    eff_freq = min(max_freq, nyquist * 0.99)

    mass_map = {1:47.867, 2:15.999, 3:15.999, 4:1.008, 5:39.098, 6:15.999, 7:1.008}

    # Get velocities
    vel_data, n_frames = _get_velocities(u, groups, region, progress_cb)

    results = {}
    for gname, gd in vel_data.items():
        if progress_cb:
            progress_cb(0, 1, f"PPR: {gname}")
        v = gd["v"]  # (n_frames, n_atoms, 3)
        masses = gd["m"]
        n_atoms = v.shape[1]
        if n_atoms < 2:
            results[gname] = {"error": f"Too few atoms ({n_atoms})", "label": gname}
            continue

        # Exclude frozen atoms
        if exclude_frozen:
            active = []
            for j in range(n_atoms):
                if np.any(np.std(v[:, j, :], axis=0) > 1e-8):
                    active.append(j)
            if len(active) < 2:
                results[gname] = {"error": "All atoms frozen", "label": gname}
                continue
            v = v[:, active, :]
            masses = masses[active] if len(masses) > 0 and len(active) < len(masses) else masses
            n_atoms = len(active)

        # Center-of-mass subtraction
        total_m = np.sum(masses)
        if total_m > 0:
            v_com = np.sum(v * masses[np.newaxis, :, np.newaxis], axis=1) / total_m
            v = v - v_com[:, np.newaxis, :]

        # Wiener-Khinchin: per-atom VACF via FFT
        n_fft = 2 ** int(np.ceil(np.log2(2 * n_frames - 1)))
        pdos_all = np.zeros((n_atoms, n_frames // 2 + 1))
        for d in range(3):
            vel = v[:, :, d]  # (n_frames, n_atoms)
            V = np.fft.rfft(vel, n=n_fft, axis=0)
            P = V.real**2 + V.imag**2
            corr = np.fft.irfft(P, n=n_fft, axis=0)[:n_frames]
            norm = np.arange(n_frames, 0, -1).reshape(-1, 1)
            corr /= norm
            corr /= 3.0
            # Mass-weighted VACF → correct for PDOS
            for j in range(n_atoms):
                corr[:, j] *= masses[j] if j < len(masses) else 1.0
            # FFT → PDOS
            if window == 'hamming':
                w = np.hamming(n_frames)
            elif window == 'hanning':
                w = np.hanning(n_frames)
            elif window == 'blackman':
                w = np.blackman(n_frames)
            else:
                w = np.ones(n_frames)
            fft = np.fft.rfft(corr * w[:, np.newaxis], axis=0)
            pdos_all += np.abs(fft) * dt

        # Frequency axis
        freq_full = np.fft.rfftfreq(n_frames, d=dt)
        mask = (freq_full > 0) & (freq_full <= eff_freq)
        f_out = freq_full[mask]
        g = pdos_all[:, mask]  # (n_atoms, n_freq)

        # PPR = (1/N) * (Σ g_i²)² / Σ g_i⁴
        sum_sq = np.sum(g**2, axis=0)
        sum_4 = np.sum(g**4, axis=0)
        ppr = np.zeros_like(sum_sq)
        nz = sum_4 > 1e-12
        ppr[nz] = (1.0 / n_atoms) * (sum_sq[nz]**2) / sum_4[nz]

        s = _smooth(f_out, ppr, smooth_method, smooth_w)

        results[gname] = {"freq": f_out, "ppr_raw": ppr, "ppr_smooth": s,
                           "n_atoms": n_atoms, "label": gname, "error": None}

    results["_info"] = f"Nyquist={nyquist:.1f} THz, frames={n_frames}"
    return results
