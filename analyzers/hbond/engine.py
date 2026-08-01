"""H-Bond analysis engine: MDAnalysis HBA + C(t) + exponential lifetime fitting."""
from __future__ import annotations
import time, numpy as np
from collections import defaultdict


def compute(state: object) -> dict:
    """Run H-bond analysis for all pairs. Returns {pair_key: result_dict}."""
    u = state.universe
    pairs = state.hbond.get("pairs", [])
    d_a_cutoff = state.hbond.get("d_a_cutoff", 3.5)
    d_h_a_angle = state.hbond.get("d_h_a_angle_cutoff", 150)
    timestep_fs = state.hbond.get("timestep_fs", 0.5)
    dump_every = state.hbond.get("dump_every", 1000)
    fit_bi = state.hbond.get("fit_biexponential", True)
    interface_mode = state.hbond.get("interface_mode", False)

    frame_interval_ps = timestep_fs * dump_every / 1000.0
    n_frames = len(u.trajectory)
    t_ps = np.arange(n_frames) * frame_interval_ps

    from MDAnalysis.analysis import hydrogenbonds

    # ── Region setup ──
    u.trajectory[0]
    if interface_mode:
        regions_data = _setup_interface_regions(u, state)
    else:
        regions_data = None

    hb_kwargs = {"d_a_cutoff": d_a_cutoff, "d_h_a_angle_cutoff": d_h_a_angle,
                 "update_selections": False}

    results = {}
    t_start = time.time()
    n_pairs = len(pairs)

    for pi, (don_type, hyd_type, acc_type, label) in enumerate(pairs):
        state.hbond["progress"] = {
            "phase": f"Running HBA: {label}", "pair_idx": pi, "n_pairs": n_pairs,
            "frame": 0, "n_frames": n_frames,
        }
        pair_key = f"{don_type}_{hyd_type}_{acc_type}"

        try:
            sel_d = f"type {don_type}"; sel_h = f"type {hyd_type}"; sel_a = f"type {acc_type}"
            hb = hydrogenbonds.HydrogenBondAnalysis(
                u, donors_sel=sel_d, hydrogens_sel=sel_h, acceptors_sel=sel_a,
                **hb_kwargs)
            hb.run(start=0, stop=n_frames, step=1, verbose=False)
            arr = hb.results.hbonds
        except Exception as e:
            results[pair_key] = _empty(t_ps, label, f"HBA failed: {e}")
            continue

        n_events = len(arr)
        if n_events == 0:
            results[pair_key] = _empty(t_ps, label, "No hydrogen bonds found")
            continue

        # ── Region classification ──
        state.hbond["progress"]["phase"] = f"Classifying: {label}"
        if interface_mode and regions_data:
            my_regions = _classify_events(u, arr, regions_data, n_frames, pair_key, state)
        else:
            my_regions = {"full": np.ones(n_events, dtype=bool)}

        # ── Per-region analysis ──
        for region_name, region_mask in my_regions.items():
            sub_arr = arr[region_mask]
            sub_n = len(sub_arr)
            if sub_n < 10:
                results[f"{pair_key}_{region_name}"] = _empty(t_ps, f"{label} ({region_name})",
                                                               f"Too few events ({sub_n})")
                continue

            rkey = f"{pair_key}_{region_name}"
            state.hbond["progress"]["phase"] = f"C(t): {label} {region_name}"

            # Frame counts
            counts = np.zeros(n_frames, dtype=int)
            frames = sub_arr[:, 0].astype(int)
            for f in frames:
                counts[f] += 1

            # C(t): pair-based continuous runs
            ct, n_runs = _compute_ct(sub_arr, n_frames)

            # Fit
            fit = _fit_lifetime(t_ps, ct, fit_bi)

            results[rkey] = {
                "t": t_ps, "ct": ct, "counts": counts,
                "n_events": int(sub_n), "n_runs": int(n_runs),
                "label": f"{label} ({region_name})",
                "error": None,
                **fit,
            }

    elapsed = time.time() - t_start
    state.hbond["elapsed"] = elapsed
    state.hbond["progress"]["phase"] = "done"
    return results


def _setup_interface_regions(u, state):
    """Detect TiO2 surfaces and return region zone dict."""
    marker_type = state.hbond.get("surface_marker_type")
    if marker_type is None:
        return None
    u.trajectory[0]
    marker_ag = u.select_atoms(f"type {marker_type}")
    if len(marker_ag) < 100:
        return None
    ot_z = marker_ag.positions[:, 2]
    z_mid = (ot_z.min() + ot_z.max()) / 2.0
    lower = ot_z[ot_z < z_mid]
    upper = ot_z[ot_z > z_mid]
    if len(lower) < 3 or len(upper) < 3:
        return None
    cutoff = state.hbond.get("interface_cutoff", 5.0)
    margin = state.hbond.get("bulk_margin", 2.0)
    surf_lo = lower.max()
    surf_hi = upper.min()
    return {
        "lo_lo": surf_lo - cutoff, "lo_hi": surf_lo + cutoff,
        "up_lo": surf_hi - cutoff, "up_hi": surf_hi + cutoff,
        "bulk_lo": surf_lo + cutoff + margin,
        "bulk_hi": surf_hi - cutoff - margin,
        "bulk_valid": (surf_hi - cutoff - margin) > (surf_lo + cutoff + margin),
    }


def _z_region(z, rd):
    in_int = (z >= rd["lo_lo"] and z <= rd["lo_hi"]) or \
             (z >= rd["up_lo"] and z <= rd["up_hi"])
    if in_int:
        return "interface"
    if rd["bulk_valid"] and z >= rd["bulk_lo"] and z <= rd["bulk_hi"]:
        return "bulk"
    return "transition"


def _classify_events(u, arr, rd, n_frames, pair_key, state):
    """Classify each H-bond event to interface/bulk."""
    n = len(arr)
    regions = np.empty(n, dtype=object)
    sort_idx = np.argsort(arr[:, 0].astype(int))
    arr_s = arr[sort_idx]
    uframes = np.unique(arr_s[:, 0].astype(int))
    for fi, frame in enumerate(uframes):
        mask = arr_s[:, 0].astype(int) == frame
        idxs = np.where(mask)[0]
        for idx in idxs:
            dz = u.atoms[int(arr_s[idx, 1])].position[2]
            az = u.atoms[int(arr_s[idx, 3])].position[2]
            dr = _z_region(dz, rd)
            ar = _z_region(az, rd)
            if dr == "interface" and ar == "interface":
                regions[idx] = "interface"
            elif dr == "bulk" and ar == "bulk":
                regions[idx] = "bulk"
            else:
                regions[idx] = "transition"
        if (fi + 1) % 500 == 0 and state.hbond.get("progress"):
            state.hbond["progress"]["frame"] = fi + 1
    regions_orig = np.empty(n, dtype=object)
    regions_orig[sort_idx] = regions
    result = {}
    for r in ["interface", "bulk"]:
        mask = regions_orig == r
        if np.sum(mask) > 0:
            result[r] = mask
    if not result:
        result["full"] = np.ones(n, dtype=bool)
    return result


def _extract_runs(frames):
    if not frames:
        return []
    runs = []
    start = frames[0]
    prev = start
    for f in frames[1:]:
        if f != prev + 1:
            runs.append(prev - start + 1)
            start = f
        prev = f
    runs.append(prev - start + 1)
    return runs


def _compute_ct(arr, n_frames):
    """Compute continuous C(t) from H-bond array."""
    pair_events = defaultdict(list)
    for i in range(len(arr)):
        d, a = int(arr[i, 1]), int(arr[i, 3])
        pair_events[(d, a)].append(int(arr[i, 0]))
    all_runs = []
    for frames in pair_events.values():
        frames.sort()
        all_runs.extend(_extract_runs(frames))
    total_runs = len(all_runs)
    if not all_runs:
        return np.zeros(n_frames), 0
    surv = np.zeros(n_frames, dtype=float)
    total = 0.0
    for L in all_runs:
        L = min(int(L), n_frames)
        surv[:L] += np.arange(L, 0, -1, dtype=float)
        total += L
    return surv / total if total > 0 else np.zeros(n_frames), total_runs


def _fit_lifetime(t_ps, ct, fit_bi):
    """Single-exponential + optional bi-exponential fit of C(t)."""
    mask = (ct > 0.01) & (ct <= 1.0)
    if np.sum(mask) < 4:
        return {"tau": None, "r2": None}
    tf, cf = t_ps[mask], ct[mask]
    result = {}
    # Single-exp: log-linear
    try:
        xm, ym = np.mean(tf), np.mean(np.log(cf))
        b = np.sum((tf - xm) * (np.log(cf) - ym)) / np.sum((tf - xm) ** 2)
        a = ym - b * xm
        y_pred = np.exp(a + b * tf)
        ssr, sst = np.sum((cf - y_pred)**2), np.sum((cf - np.mean(cf))**2)
        result["tau"] = -1.0 / b if b < 0 else None
        result["r2"] = 1 - ssr / sst if sst > 1e-10 else 0
    except Exception:
        result["tau"] = None; result["r2"] = None

    if fit_bi and result["tau"] is not None:
        try:
            from scipy.optimize import curve_fit
            def exp2(t, A1, t1, A2, t2):
                return A1 * np.exp(-t / t1) + A2 * np.exp(-t / t2)
            p0 = [0.7, result["tau"] * 0.3, 0.3, result["tau"] * 3]
            bounds = ([0.01, 0.01, 0.01, 0.1], [1.5, 500, 1.5, 1000])
            p2, _ = curve_fit(exp2, tf, cf, p0=p0, bounds=bounds, maxfev=10000)
            if p2[1] > p2[3]:
                p2 = [p2[2], p2[3], p2[0], p2[1]]
            yp = exp2(tf, *p2)
            ssr_bi = np.sum((cf - yp)**2)
            sst = np.sum((cf - np.mean(cf))**2)
            result["tau1"] = p2[1]; result["tau2"] = p2[3]
            result["A1"] = p2[0]; result["A2"] = p2[2]
            result["r2_bi"] = 1 - ssr_bi / sst if sst > 1e-10 else 0
            result["tau_avg"] = (p2[0] * p2[1] + p2[2] * p2[3]) / (p2[0] + p2[2])
        except Exception:
            pass
    return result


def _empty(t, label, error):
    return {"t": t, "ct": np.full(len(t), np.nan), "counts": np.zeros(len(t), dtype=int),
            "tau": None, "r2": None, "tau1": None, "tau2": None, "tau_avg": None,
            "A1": None, "A2": None, "r2_bi": None,
            "n_events": 0, "n_runs": 0,
            "label": label, "error": error}
