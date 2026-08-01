"""RDF and CN calculation engine using MDAnalysis."""
from __future__ import annotations
import time
import numpy as np
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.lib.distances import distance_array
from core.selector import filter_atoms_spatial


def compute(state: object) -> dict:
    """Run RDF + CN for all selected pairs. Returns {pair_key: result_dict}.

    Writes progress info into state.rdf["progress"] as it runs.
    """
    pairs = state.rdf.get("pairs", [])
    r_max = state.rdf.get("r_max", 12.0)
    dr = state.rdf.get("dr", 0.05)
    n_sample = state.rdf.get("n_sample_frames", 100)
    nbins = int(r_max / dr)
    r_bins = (np.arange(nbins) + 0.5) * dr

    u = state.universe
    n_total = len(u.trajectory)
    step = max(1, n_total // n_sample)
    frames_to_run = list(range(0, n_total, step))[:n_sample]
    n_frames = len(frames_to_run)

    results = {}
    t_start = time.time()

    for pi, (ref_type, tgt_type) in enumerate(pairs):
        pair_key = f"{ref_type}_{tgt_type}"
        state.rdf["progress"] = {
            "pair_idx": pi, "n_pairs": len(pairs),
            "frame": 0, "n_frames": n_frames,
            "elapsed": 0.0,
            "phase": "setup",
        }

        # Select atoms (frame 0 for region filtering)
        u.trajectory[0]
        ref_ag = u.select_atoms(f"type {ref_type}")
        tgt_ag = u.select_atoms(f"type {tgt_type}")

        # Use RDF's own region settings
        rdf_rp = state.rdf
        ref_sel = filter_atoms_spatial(ref_ag, rdf_rp, "ref")
        tgt_sel = filter_atoms_spatial(tgt_ag, rdf_rp, "tgt")

        n_ref = len(ref_sel)
        n_tgt = len(tgt_sel)

        if n_ref == 0 or n_tgt == 0:
            results[pair_key] = {
                "r": r_bins, "g": np.full(nbins, np.nan),
                "cn": np.full(nbins, np.nan),
                "n_ref": n_ref, "n_tgt": n_tgt,
                "peaks": None,
                "error": f"No atoms in selected region (ref={n_ref}, tgt={n_tgt})",
            }
            continue

        # g(r) via MDAnalysis InterRDF
        rdf_calc = InterRDF(ref_sel, tgt_sel, nbins=nbins, range=(0.0, r_max))

        g_accum = np.zeros(nbins)
        cn_accum = np.zeros(nbins)

        for fi, frame_num in enumerate(frames_to_run):
            # ── Check kill / pause signals ──
            kill_evt = state.rdf.get("_kill_event")
            if kill_evt and kill_evt.is_set():
                state.rdf["progress"]["phase"] = "killed"
                break

            pause_evt = state.rdf.get("_pause_event")
            if pause_evt:
                pause_evt.wait()  # blocks until resume() is called

            u.trajectory[frame_num]
            rdf_calc.run(start=frame_num, stop=frame_num + 1, step=1, verbose=False)
            g_accum += rdf_calc.results.rdf

            # CN via direct distance counting on this frame
            dists = distance_array(ref_sel.positions, tgt_sel.positions,
                                   box=u.dimensions)
            for b in range(nbins):
                cn_accum[b] += np.sum(dists < (b + 1) * dr)

            state.rdf["progress"]["frame"] = fi + 1
            state.rdf["progress"]["elapsed"] = time.time() - t_start
            state.rdf["progress"]["phase"] = f"pair {pi + 1}/{len(pairs)}"

        g_r = g_accum / n_frames
        cn_r = cn_accum / (n_frames * n_ref)

        # Peak detection
        peaks = _find_peaks(r_bins, g_r, cn_r)

        results[pair_key] = {
            "r": r_bins, "g": g_r, "cn": cn_r,
            "n_ref": n_ref, "n_tgt": n_tgt,
            "peaks": peaks, "error": None,
        }

    state.rdf["progress"]["phase"] = "done"
    state.rdf["progress"]["frame"] = n_frames
    state.rdf["elapsed"] = time.time() - t_start
    return results


def _find_peaks(r: np.ndarray, g: np.ndarray,
                cn: np.ndarray) -> dict | None:
    """Detect first peak and first minimum in g(r)."""
    try:
        mask = (r >= 1.5) & (r <= 5.0)
        if mask.sum() == 0:
            return None
        pk_idx = np.argmax(g[mask])
        r_pk = r[mask][pk_idx]
        g_pk = g[mask][pk_idx]

        # First minimum after the peak
        min_mask = (r >= r_pk + 0.3) & (r <= r_pk + 1.5)
        if min_mask.sum() > 0:
            mi_idx = np.argmin(g[min_mask])
            r_min = r[min_mask][mi_idx]
            cn_min = cn[min_mask][mi_idx]
        else:
            r_min = float("nan")
            cn_min = float("nan")

        return {
            "r_peak": float(r_pk), "g_peak": float(g_pk),
            "r_min": float(r_min), "cn_min": float(cn_min),
        }
    except (ValueError, IndexError):
        return None
