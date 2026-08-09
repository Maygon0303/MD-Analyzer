"""VDOS worker: runs in subprocess to isolate MKL/numpy from tkinter main thread."""
import sys, os, json, argparse, traceback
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

    log = open(os.path.join(wd, "worker.log"), "w")
    try:
        log.write(f"Worker started, wd={wd}\nPython: {sys.executable}\n")
        log.flush()

        with open(os.path.join(wd, "params.json"), "r") as f:
            params = json.load(f)

        dt = params["dt"]
        window = params["window"]
        max_freq = params["max_freq"]
        smooth_method = params["smooth_method"]
        smooth_w = params["smooth_window"]
        vacf_files = params["vacf_files"]  # {label: filepath}

        nyquist = 1.0 / (2.0 * dt)
        eff_freq = min(max_freq, nyquist * 0.99)
        n_frames_total = 0

        results = {}
        for label, fpath in vacf_files.items():
            log.write(f"Processing {label}: {fpath}\n"); log.flush()
            if not os.path.exists(fpath):
                results[label] = {"error": "File not found", "label": label}
                continue

            vacf = []
            with open(fpath, 'r') as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith('#'):
                        continue
                    parts = s.split()
                    if len(parts) >= 2:
                        try:
                            vacf.append(float(parts[1]))
                        except ValueError:
                            continue
            if len(vacf) < 4:
                results[label] = {"error": "VACF too short", "label": label}
                continue

            vacf = np.array(vacf, dtype=np.float64)
            n = len(vacf)
            n_frames_total = max(n_frames_total, n)

            if abs(vacf[0]) > 1e-12:
                vacf = vacf / vacf[0]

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

            np.save(os.path.join(wd, f"freq_{label}.npy"), f)
            np.save(os.path.join(wd, f"vdos_raw_{label}.npy"), r)
            np.save(os.path.join(wd, f"vdos_smooth_{label}.npy"), s)
            results[label] = {"n_atoms": 0}

        results["_info"] = f"VACF | Nyquist={nyquist:.1f} THz, steps={n_frames_total}"
        with open(os.path.join(wd, "results.json"), "w") as f:
            json.dump(results, f)
        log.write("DONE\n")
    except Exception as e:
        log.write(f"ERROR: {e}\n")
        traceback.print_exc(file=log)
        sys.exit(2)
    finally:
        log.close()


if __name__ == "__main__":
    main()
