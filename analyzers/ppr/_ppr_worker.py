"""PPR worker: runs in subprocess to isolate MKL/numpy from tkinter main thread."""
import sys, os, json, argparse
import numpy as np

for _key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"


def _smooth(freq, y, method="savgol", w_thz=1.0, sigma_thz=0.3, order=3):
    try:
        from scipy.signal import savgol_filter
        from scipy.ndimage import gaussian_filter1d
    except Exception:
        return y.copy()
    if method == "none" or len(y) < 5:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workdir")
    args = parser.parse_args()
    wd = args.workdir

    with open(os.path.join(wd, "params.json"), "r") as f:
        params = json.load(f)

    dt = params["dt"]
    window = params["window"]
    max_freq = params["max_freq"]
    smooth_method = params["smooth_method"]
    smooth_w = params["smooth_window"]
    exclude_frozen = params["exclude_frozen"]
    group_names = params["groups"]

    nyquist = 1.0 / (2.0 * dt)
    eff_freq = min(max_freq, nyquist * 0.99)

    results = {}
    for gname in group_names:
        v = np.load(os.path.join(wd, f"v_{gname}.npy"))  # (n_frames, n_atoms, 3)
        masses = np.load(os.path.join(wd, f"m_{gname}.npy"))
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
            if len(active) < len(masses):
                masses = masses[active]
            n_atoms = len(active)

        # Center-of-mass subtraction
        total_m = np.sum(masses)
        if total_m > 0:
            v_com = np.sum(v * masses[np.newaxis, :, np.newaxis], axis=1) / total_m
            v = v - v_com[:, np.newaxis, :]

        # Wiener-Khinchin: per-atom VACF via FFT
        n_frames = v.shape[0]
        n_fft = 2 ** int(np.ceil(np.log2(2 * n_frames - 1)))
        pdos_all = np.zeros((n_atoms, n_frames // 2 + 1))
        for d in range(3):
            vel = v[:, :, d]
            V = np.fft.rfft(vel, n=n_fft, axis=0)
            P = V.real**2 + V.imag**2
            corr = np.fft.irfft(P, n=n_fft, axis=0)[:n_frames]
            norm = np.arange(n_frames, 0, -1).reshape(-1, 1)
            corr /= norm
            corr /= 3.0
            for j in range(n_atoms):
                corr[:, j] *= masses[j] if j < len(masses) else 1.0
            if window == 'hamming':
                w = np.hamming(n_frames)
            elif window == 'hanning':
                w = np.hanning(n_frames)
            elif window == 'blackman':
                w = np.blackman(n_frames)
            else:
                w = np.ones(n_frames)
            fft = np.fft.rfft(corr * w[:, np.newaxis], axis=0)
            pdos_all += np.abs(fft).T * dt

        freq_full = np.fft.rfftfreq(n_frames, d=dt)
        mask = (freq_full > 0) & (freq_full <= eff_freq)
        f_out = freq_full[mask]
        g = pdos_all[:, mask]

        # PPR = (1/N) * (sum g_i^2)^2 / sum g_i^4
        sum_sq = np.sum(g**2, axis=0)
        sum_4 = np.sum(g**4, axis=0)
        ppr = np.zeros_like(sum_sq)
        nz = sum_4 > 1e-12
        ppr[nz] = (1.0 / n_atoms) * (sum_sq[nz]**2) / sum_4[nz]

        s = _smooth(f_out, ppr, smooth_method, smooth_w)

        np.save(os.path.join(wd, f"freq_{gname}.npy"), f_out)
        np.save(os.path.join(wd, f"ppr_raw_{gname}.npy"), ppr)
        np.save(os.path.join(wd, f"ppr_smooth_{gname}.npy"), s)

        results[gname] = {"n_atoms": n_atoms, "label": gname}

    results["_info"] = f"Nyquist={nyquist:.1f} THz, frames={n_frames}"
    with open(os.path.join(wd, "results.json"), "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
