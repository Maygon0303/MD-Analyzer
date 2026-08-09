"""FFT worker: runs in a subprocess to isolate MKL/numpy from tkinter main thread.

On Windows, numpy+MKL operations in a Python background thread cause hard
crashes (access violations). Running FFT in a subprocess avoids this entirely.
"""
import sys, os, json, argparse
import numpy as np

# Ensure single-threaded BLAS in the subprocess
for _key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"


def smooth_spectrum(freq, y, method="savgol", window_thz=0.5):
    try:
        from scipy.signal import savgol_filter
    except Exception:
        return y.copy()
    if method == "none" or len(y) < 10:
        return y.copy()
    df = freq[1] - freq[0]
    win = int(round(window_thz / df))
    if win % 2 == 0:
        win += 1
    win = max(5, min(win, len(y) - 2))
    if win % 2 == 0:
        win -= 1
    if win < 5:
        return y.copy()
    order = min(3, win - 1)
    return savgol_filter(y, win, order)


def compute_spectrum(Ft_L, Ft_R, vt_L, vt_R, frame_count, dt_frame, interface_area,
                     n_seg_target=256, overlap=0.5, min_segments=20,
                     min_freq=0.3, max_freq=25.0, window_name="hamming",
                     smooth_method="savgol", smooth_window=0.5,
                     low_freq_reg=1.5):
    """FFT + cross-spectrum (same as engine.compute_spectrum)."""
    Ft_L = Ft_L - Ft_L.mean(axis=0, keepdims=True)
    Ft_R = Ft_R - Ft_R.mean(axis=0, keepdims=True)
    vt_L = vt_L - vt_L.mean(axis=0, keepdims=True)
    vt_R = vt_R - vt_R.mean(axis=0, keepdims=True)

    seg_len = n_seg_target
    hop = max(1, int(seg_len * (1 - overlap)))
    n_seg = 1 + (frame_count - seg_len) // hop
    while n_seg < min_segments and seg_len > 64:
        seg_len //= 2
        hop = max(1, int(seg_len * (1 - overlap)))
        n_seg = 1 + (frame_count - seg_len) // hop

    freq = np.fft.rfftfreq(seg_len, d=dt_frame)
    mask = (freq >= min_freq) & (freq <= max_freq)
    freq_out = freq[mask]
    nf = len(freq_out)

    if window_name == 'hamming':
        w = np.hamming(seg_len)
    elif window_name == 'hanning':
        w = np.hanning(seg_len)
    else:
        w = np.ones(seg_len)
    wp = np.sum(w ** 2)
    norm_f = dt_frame / wp
    omega = 2 * np.pi * freq_out
    omega_reg = 2 * np.pi * low_freq_reg
    EV2GW = 1.602176634e4

    q_seg = np.zeros((n_seg, nf))
    for si in range(n_seg):
        s0 = si * hop
        s1 = s0 + seg_len
        C = np.zeros(seg_len // 2 + 1, dtype=np.complex128)
        for d in range(3):
            fL = Ft_L[s0:s1, d]; fR = Ft_R[s0:s1, d]
            vL = vt_L[s0:s1, d]; vR = vt_R[s0:s1, d]
            fL -= fL.mean(); fR -= fR.mean()
            vL -= vL.mean(); vR -= vR.mean()
            fL *= w; fR *= w; vL *= w; vR *= w
            FfL = np.fft.rfft(fL); FfR = np.fft.rfft(fR)
            VfL = np.fft.rfft(vL); VfR = np.fft.rfft(vR)
            C += (FfL * np.conj(VfR) - FfR * np.conj(VfL)) / 2.0
        C *= norm_f
        for i in range(nf):
            if freq_out[i] > 0:
                soft_inv = np.tanh(omega[i] / omega_reg) / omega[i]
                q_seg[si, i] = (2.0 / interface_area) * soft_inv * C[mask][i].imag

    q_seg *= EV2GW
    q_mean = q_seg.mean(axis=0)
    q_rms = np.sqrt(np.mean(q_seg ** 2, axis=0))
    if smooth_method != "none":
        q_smooth = smooth_spectrum(freq_out, q_rms, smooth_method, smooth_window)
    else:
        q_smooth = q_rms.copy()
    conv = np.mean(np.abs(q_mean)) / (np.mean(q_rms) + 1e-12)
    return freq_out, q_rms, q_smooth, q_mean, n_seg, conv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workdir")
    args = parser.parse_args()
    wd = args.workdir

    log = open(os.path.join(wd, "worker.log"), "w")
    try:
        log.write(f"Worker started, wd={wd}\nPython: {sys.executable}\n")
        log.flush()

        Ft_L = np.load(os.path.join(wd, "Ft_L.npy"))
        vt_L = np.load(os.path.join(wd, "vt_L.npy"))
        log.write(f"Loaded Ft_L: {Ft_L.shape}, vt_L: {vt_L.shape}\n")
        log.flush()

        with open(os.path.join(wd, "params.json"), "r") as f:
            params = json.load(f)
        log.write(f"Params: {list(params.keys())}\n")
        log.flush()

        results = {}
        for ch_name in params["channels"]:
            log.write(f"Processing channel: {ch_name}\n"); log.flush()
            Ft_R = np.load(os.path.join(wd, f"Ft_R_{ch_name}.npy"))
            vt_R = np.load(os.path.join(wd, f"vt_R_{ch_name}.npy"))
            log.write(f"  Ft_R: {Ft_R.shape}, vt_R: {vt_R.shape}\n"); log.flush()

            freq, rms, smooth, mean, nseg, conv = compute_spectrum(
                Ft_L, Ft_R, vt_L, vt_R,
                params["frame_count"], params["dt_frame"], params["area"],
                params["n_seg"], params["overlap"], params["min_seg"],
                params["min_f"], params["max_f"],
                params["win"], params["sm"], params["sw"],
            )
            log.write(f"  Done: n_seg={nseg}, conv={conv:.4f}\n"); log.flush()

            np.save(os.path.join(wd, f"freq_{ch_name}.npy"), freq)
            np.save(os.path.join(wd, f"rms_{ch_name}.npy"), rms)
            np.save(os.path.join(wd, f"smooth_{ch_name}.npy"), smooth)
            np.save(os.path.join(wd, f"mean_{ch_name}.npy"), mean)
            results[ch_name] = {"n_seg": nseg, "conv": conv}

        with open(os.path.join(wd, "results.json"), "w") as f:
            json.dump(results, f)
        log.write("DONE\n")
    except Exception as e:
        import traceback
        log.write(f"ERROR: {e}\n")
        traceback.print_exc(file=log)
        sys.exit(2)
    finally:
        log.close()


if __name__ == "__main__":
    main()
