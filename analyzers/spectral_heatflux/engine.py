"""Spectral Heat Flux engine: streaming force trajectory + multi-channel FFT."""
from __future__ import annotations
import os, time, numpy as np

_HAS_SCIPY = False
try:
    from scipy.signal import savgol_filter
    _HAS_SCIPY = True
except Exception:
    pass


def _read_force_frames(filename, progress_cb=None, start_offset=0, total_estimate=0):
    """Generator: yield (ids, types, vel, frc) per frame from LAMMPS force dump."""
    with open(filename, 'r', encoding='utf-8', errors='replace') as f:
        n_local = 0
        while True:
            line = f.readline()
            if not line:
                break
            if line.startswith('ITEM: TIMESTEP'):
                ts_line = f.readline().strip()
                if not ts_line: break
                f.readline()  # ITEM: NUMBER OF ATOMS
                natoms_line = f.readline().strip()
                natoms = int(natoms_line) if natoms_line else 0
                for _ in range(3): f.readline()  # box bounds
                f.readline()  # ITEM: ATOMS header
                ids, types, vel, frc = [], [], [], []
                truncated = False
                for _ in range(natoms):
                    al = f.readline()
                    if not al: truncated = True; break
                    p = al.split()
                    if len(p) < 9: truncated = True; break
                    ids.append(int(p[0])); types.append(int(p[1]))
                    vel.append([float(p[4]), float(p[5]), float(p[6])])
                    frc.append([float(p[7]), float(p[8]), float(p[9])])
                if truncated: break
                yield (np.array(ids), np.array(types),
                       np.array(vel, dtype=np.float64), np.array(frc, dtype=np.float64))
                n_local += 1
                if progress_cb:
                    progress_cb(start_offset + n_local, total_estimate,
                                os.path.basename(filename))


def count_force_frames(files):
    total = 0
    for fn in files:
        n = 0
        with open(fn, 'r') as f:
            for line in f:
                if line.startswith('ITEM: TIMESTEP'): n += 1
        total += n
    return total


def detect_interface_atoms(files, types_L, types_R, interface_width, progress_cb=None):
    """Find atoms near TiO2/KOH interface from first frame."""
    for fn in files:
        gen = _read_force_frames(fn)
        try:
            ids, types, vel, frc = next(gen)
        except StopIteration:
            continue
        z = None  # positions not in force dump; use type-based fallback
        # Fallback: use all atoms of given types
        ids_L = set(ids[np.isin(types, types_L)].tolist())
        ids_R = set(ids[np.isin(types, types_R)].tolist())
        return ids_L, ids_R
    return None, None


def collect_all_channels(files, ids_L, channel_defs, progress_cb=None):
    """Single pass: accumulate force/velocity sums for all channels."""
    ch_data = {name: {'vt_R': [], 'Ft_R': []} for name, _ in channel_defs}
    Ft_L, vt_L = [], []
    total = count_force_frames(files)
    offset = 0

    for fn in files:
        ft_l_f, vt_l_f = [], []
        buf = {name: {'vt': [], 'ft': []} for name, _ in channel_defs}
        n = 0

        for ids, types, vel, frc in _read_force_frames(fn, progress_cb, offset, total):
            if ids_L:
                mask_L = np.isin(ids, list(ids_L))
            else:
                mask_L = np.ones(len(ids), dtype=bool)
            ft_l_f.append(frc[mask_L].sum(axis=0))
            vt_l_f.append(vel[mask_L].sum(axis=0))

            for ch_name, ids_R in channel_defs:
                if ids_R:
                    mask_R = np.isin(ids, list(ids_R))
                else:
                    mask_R = np.ones(len(ids), dtype=bool)
                buf[ch_name]['vt'].append(vel[mask_R].sum(axis=0))
                buf[ch_name]['ft'].append(frc[mask_R].sum(axis=0))
            n += 1

        Ft_L.extend(ft_l_f); vt_L.extend(vt_l_f)
        for ch_name, _ in channel_defs:
            ch_data[ch_name]['vt_R'].extend(buf[ch_name]['vt'])
            ch_data[ch_name]['Ft_R'].extend(buf[ch_name]['ft'])
        offset += n

    Ft_L_arr = np.array(Ft_L); vt_L_arr = np.array(vt_L)
    for ch_name in ch_data:
        ch_data[ch_name]['vt_R'] = np.array(ch_data[ch_name]['vt_R'])
        ch_data[ch_name]['Ft_R'] = np.array(ch_data[ch_name]['Ft_R'])
    return Ft_L_arr, vt_L_arr, ch_data, offset


def smooth_spectrum(freq, y, method="savgol", window_thz=0.5):
    if not _HAS_SCIPY or method == "none" or len(y) < 10:
        return y.copy()
    df = freq[1] - freq[0]
    win = int(round(window_thz / df))
    if win % 2 == 0: win += 1
    win = max(5, min(win, len(y) - 2))
    if win % 2 == 0: win -= 1
    if win < 5: return y.copy()
    order = min(3, win - 1)
    return savgol_filter(y, win, order)


def compute_spectrum(Ft_L, Ft_R, vt_L, vt_R, frame_count, dt_frame, interface_area,
                     n_seg_target=256, overlap=0.5, min_segments=20,
                     min_freq=0.3, max_freq=25.0, window_name="hamming",
                     smooth_method="savgol", smooth_window=0.5,
                     low_freq_reg=1.5, progress_cb=None):
    """FFT + cross-spectrum → spectral heat flux RMS envelope."""
    Ft_L = Ft_L - Ft_L.mean(axis=0, keepdims=True)
    Ft_R = Ft_R - Ft_R.mean(axis=0, keepdims=True)
    vt_L = vt_L - vt_L.mean(axis=0, keepdims=True)
    vt_R = vt_R - vt_R.mean(axis=0, keepdims=True)

    seg_len = n_seg_target
    hop = max(1, int(seg_len * (1 - overlap)))
    n_seg = 1 + (frame_count - seg_len) // hop
    while n_seg < min_segments and seg_len > 64:
        seg_len //= 2; hop = max(1, int(seg_len * (1 - overlap)))
        n_seg = 1 + (frame_count - seg_len) // hop

    freq = np.fft.rfftfreq(seg_len, d=dt_frame)
    mask = (freq >= min_freq) & (freq <= max_freq)
    freq_out = freq[mask]; nf = len(freq_out)

    if window_name == 'hamming':
        w = np.hamming(seg_len)
    elif window_name == 'hanning':
        w = np.hanning(seg_len)
    else:
        w = np.ones(seg_len)
    wp = np.sum(w**2)
    norm_f = dt_frame / wp
    omega = 2 * np.pi * freq_out
    omega_reg = 2 * np.pi * low_freq_reg
    EV2GW = 1.602176634e4  # eV·Å² → GW·m²·THz

    q_seg = np.zeros((n_seg, nf))
    for si in range(n_seg):
        s0 = si * hop; s1 = s0 + seg_len
        C = np.zeros(seg_len // 2 + 1, dtype=np.complex128)
        for d in range(3):
            fL = Ft_L[s0:s1, d]; fR = Ft_R[s0:s1, d]
            vL = vt_L[s0:s1, d]; vR = vt_R[s0:s1, d]
            fL -= fL.mean(); fR -= fR.mean(); vL -= vL.mean(); vR -= vR.mean()
            fL *= w; fR *= w; vL *= w; vR *= w
            FfL = np.fft.rfft(fL); FfR = np.fft.rfft(fR)
            VfL = np.fft.rfft(vL); VfR = np.fft.rfft(vR)
            C += (FfL * np.conj(VfR) - FfR * np.conj(VfL)) / 2.0
        C *= norm_f
        for i in range(nf):
            if freq_out[i] > 0:
                soft_inv = np.tanh(omega[i] / omega_reg) / omega[i]
                q_seg[si, i] = (2.0 / interface_area) * soft_inv * C[mask][i].imag
        if progress_cb and si % 50 == 0:
            progress_cb(si + 1, n_seg, "FFT segments")

    q_seg *= EV2GW
    q_mean = q_seg.mean(axis=0)
    q_rms = np.sqrt(np.mean(q_seg**2, axis=0))
    q_smooth = smooth_spectrum(freq_out, q_rms, smooth_method, smooth_window) if smooth_method != "none" else q_rms.copy()
    conv = np.mean(np.abs(q_mean)) / (np.mean(q_rms) + 1e-12)
    return freq_out, q_rms, q_smooth, q_mean, n_seg, conv


def compute(state: object, progress_cb=None):
    """Main entry: read files, collect, FFT each channel."""
    files = state.spectral_hf.get("traj_files", [])
    channels = state.spectral_hf.get("channels", {})
    if not files:
        return {"_error": {"error": "No force trajectory files selected", "label": "error"}}
    if not channels:
        return {"_error": {"error": "No channels defined", "label": "error"}}

    timestep = state.spectral_hf.get("timestep", 0.001)
    dump_freq = state.spectral_hf.get("dump_freq", 20)
    dt_frame = timestep * dump_freq
    iface_width = state.spectral_hf.get("interface_width", 10.0)
    n_seg = state.spectral_hf.get("n_segment", 256)
    overlap = state.spectral_hf.get("overlap", 0.5)
    min_seg = state.spectral_hf.get("min_segments", 20)
    min_f = state.spectral_hf.get("min_freq", 0.3)
    max_f = state.spectral_hf.get("max_freq", 25.0)
    win = state.spectral_hf.get("window", "hamming")
    sm = state.spectral_hf.get("smooth_method", "savgol")
    sw = state.spectral_hf.get("smooth_window", 0.5)

    # Area from first file
    area = _get_area(files[0])
    if area is None:
        return {"_error": {"error": "Cannot read box bounds from first file", "label": "error"}}

    # Interface detection
    all_L = set()
    for ch in channels.values():
        for t in ch.get("L", []): all_L.add(t)
    all_R = set()
    for ch in channels.values():
        for t in ch.get("R", []): all_R.add(t)
    ids_L, _ = detect_interface_atoms(files, list(all_L), list(all_R), iface_width)

    # Channels for engine
    ch_defs = []
    for name, ch in channels.items():
        types_R = ch.get("R", [])
        # Simple detection: all atoms with those types
        ch_defs.append((name, None))  # use type-based detection later
    # For now, use type-based (no positions in force dump)
    # Actually, force dump doesn't have positions, so we can't do Z-based detection
    # Use all atoms of given types
    ids_L = None  # fallback: use all types

    if progress_cb:
        progress_cb(0, len(files), "Counting frames...")
    total = count_force_frames(files)

    if progress_cb:
        progress_cb(0, total, "Reading trajectories...")

    # Convert channels to type-based selection
    type_defs = []
    for name, ch in channels.items():
        types_R = ch.get("R", [])
        types_L = ch.get("L", [])
        # We'll use type-based selection since no positions available
        type_defs.append((name, None))  # simplified

    # Actually, let me implement type-based correctly
    # Since force dump has type column, we can select by type
    Ft_L, vt_L, ch_data, frame_count = _collect_by_type(
        files, channels, progress_cb)

    results = {}
    for i, (ch_name, ch_def) in enumerate(channels.items()):
        if progress_cb:
            progress_cb(i + 1, len(channels), f"FFT: {ch_name}")
        ch = ch_data[ch_name]
        freq, rms, smooth, mean, nseg, conv = compute_spectrum(
            Ft_L, ch['Ft_R'], vt_L, ch['vt_R'], frame_count,
            dt_frame, area, n_seg, overlap, min_seg, min_f, max_f,
            win, sm, sw, 1.5,
            lambda a, b, s: progress_cb(a, b, s) if progress_cb else None)

        results[ch_name] = {
            "freq": freq, "q_rms": rms, "q_smooth": smooth, "q_mean": mean,
            "n_segments": nseg, "convergence": conv, "total_frames": frame_count,
            "label": ch_name, "error": None,
        }

    results["_area"] = area
    results["_frames"] = frame_count
    return results


def _get_area(filename):
    try:
        with open(filename, 'r') as f:
            for line in f:
                if line.startswith('ITEM: BOX BOUNDS'):
                    x = f.readline().split()
                    y = f.readline().split()
                    Lx = abs(float(x[1]) - float(x[0]))
                    Ly = abs(float(y[1]) - float(y[0]))
                    return Lx * Ly
    except Exception:
        pass
    return None


def _collect_by_type(files, channels, progress_cb=None):
    """Collect time series selecting L/R atoms by type."""
    L_types = set()
    for ch in channels.values():
        for t in ch.get("L", []): L_types.add(t)
    R_map = {name: set(ch.get("R", [])) for name, ch in channels.items()}

    ch_data = {name: {'vt_R': [], 'Ft_R': []} for name in channels}
    Ft_L, vt_L = [], []
    total = count_force_frames(files)
    offset = 0

    for fn in files:
        buf = {name: {'vt': [], 'ft': []} for name in channels}
        n = 0
        for ids, types, vel, frc in _read_force_frames(fn, progress_cb, offset, total):
            m_L = np.isin(types, list(L_types))
            Ft_L.append(frc[m_L].sum(axis=0)); vt_L.append(vel[m_L].sum(axis=0))
            for ch_name, r_types in R_map.items():
                m_R = np.isin(types, list(r_types))
                buf[ch_name]['vt'].append(vel[m_R].sum(axis=0))
                buf[ch_name]['ft'].append(frc[m_R].sum(axis=0))
            n += 1
        for ch_name in channels:
            ch_data[ch_name]['vt_R'].extend(buf[ch_name]['vt'])
            ch_data[ch_name]['Ft_R'].extend(buf[ch_name]['ft'])
        offset += n

    Ft_L_arr = np.array(Ft_L); vt_L_arr = np.array(vt_L)
    for ch_name in channels:
        ch_data[ch_name]['vt_R'] = np.array(ch_data[ch_name]['vt_R'])
        ch_data[ch_name]['Ft_R'] = np.array(ch_data[ch_name]['Ft_R'])
    return Ft_L_arr, vt_L_arr, ch_data, offset
