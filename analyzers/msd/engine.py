"""MSD computation engine — Mean Square Displacement + Diffusion Coefficient."""
from __future__ import annotations
import time
import numpy as np
from core.selector import filter_atoms_spatial


def compute(state: object) -> dict:
    """Run MSD for all selections. Returns {selection_key: result_dict}.

    Writes progress info into state.msd["progress"] as it runs.
    """
    u = state.universe
    selections = state.msd.get("selections", [])
    timestep = state.msd.get("timestep", 0.0005)
    fit_start = state.msd.get("fit_start", 9)
    com_subtract = state.msd.get("com_subtract", True)

    total_frames = len(u.trajectory)
    frames = list(range(total_frames))
    n_frames = len(frames)
    time_axis = np.arange(n_frames) * timestep

    auto_zones = {}  # cached zone data for auto_interface / auto_bulk

    results = {}
    t_start = time.time()

    for si, item in enumerate(selections):
        # Support old format (type_ids, region, label) and new (type_ids, label)
        if len(item) == 3:
            type_ids_or_one, region_source_or_none, label = item[0], item[1], item[2]
        elif len(item) == 2:
            type_ids_or_one, label = item[0], item[1]
            region_source_or_none = "ref"  # default to ref
        else:
            continue
        if isinstance(type_ids_or_one, (list, tuple)):
            type_ids = list(type_ids_or_one)
        else:
            type_ids = [type_ids_or_one]

        type_key = "_".join(str(t) for t in type_ids)
        sel_key = f"{type_key}_{si}"
        state.msd["progress"] = {
            "sel_idx": si, "n_sel": len(selections),
            "frame": 0, "n_frames": n_frames,
            "elapsed": 0.0,
            "phase": f"准备: {label}",
        }

        # ── Atom selection (combine all specified types) ──
        u.trajectory[0]
        all_indices = []
        msd_rp = state.msd
        use_auto = (msd_rp.get("region_type") == "interface")
        for tid in type_ids:
            ag = u.select_atoms(f"type {tid}")
            if len(ag) == 0:
                continue
            if use_auto:
                # Use auto-detect for interface/bulk
                mask_int = _build_auto_mask(u, ag, "auto_interface", state, auto_zones)
                mask_blk = _build_auto_mask(u, ag, "auto_bulk", state, auto_zones)
                if mask_int is not None:
                    all_indices.extend(ag.indices[mask_int].tolist())
                if mask_blk is not None:
                    all_indices.extend(ag.indices[mask_blk].tolist())
                if mask_int is None and mask_blk is None:
                    # Fall back to full box
                    all_indices.extend(ag.indices.tolist())
            elif msd_rp.get("region_mode", "full") == "full":
                all_indices.extend(ag.indices.tolist())
            else:
                # Use box/spherical region (applies same filter to all selections)
                which = "ref" if si % 2 == 0 else "tgt"
                filtered = filter_atoms_spatial(ag, msd_rp, which)
                if len(filtered) > 0:
                    all_indices.extend(filtered.indices.tolist())

        if not all_indices:
            type_str = "+".join(str(t) for t in type_ids)
            results[sel_key] = _empty_result(time_axis, 0, label,
                                             f"区域内没有 type {type_str} 的原子")
            continue

        indices = np.array(sorted(set(all_indices)))
        n_atoms = len(indices)

        if n_atoms < 10:
            results[sel_key] = _empty_result(
                time_axis, n_atoms, label,
                f"区域内原子数不足 ({n_atoms} < 10)，请扩大区域",
            )
            continue

        # ── Extract unwrapped positions ──
        state.msd["progress"]["phase"] = f"坐标展开: {label}"
        positions = _unwrap_positions(u, indices, frames, state)

        if positions is None:
            results[sel_key] = _empty_result(time_axis, 0, label, "坐标展开失败")
            continue

        # ── Compute MSD ──
        state.msd["progress"]["phase"] = f"计算 MSD: {label}"
        msd = _compute_msd(positions, com_subtract)

        # ── Fit diffusion coefficient ──
        state.msd["progress"]["phase"] = f"拟合扩散系数: {label}"
        D, slope, r2 = _fit_diffusion(time_axis, msd, fit_start)

        results[sel_key] = {
            "t": time_axis,
            "msd": msd,
            "D": D,
            "R2": r2,
            "slope": slope,
            "n_atoms": n_atoms,
            "label": label,
            "error": None,
        }

        state.msd["progress"]["frame"] = n_frames
        state.msd["progress"]["elapsed"] = time.time() - t_start

    state.msd["progress"]["phase"] = "完成"
    state.msd["elapsed"] = time.time() - t_start
    return results


# ═══════════════════════════════════════════
# Region mask building
# ═══════════════════════════════════════════

def _build_auto_mask(u, ag, region_source: str, state: object,
                     auto_zones: dict):
    """Return boolean mask for auto-detected interface/bulk regions."""
    z = ag.positions[:, 2]
    cache_key = (region_source, state.msd.get("surface_marker_type"),
                 state.msd.get("interface_cutoff"), state.msd.get("bulk_margin"))
    if cache_key in auto_zones:
        zone_data = auto_zones[cache_key]
    else:
        zone_data = _detect_zones(u, state)
        if zone_data is None:
            return None
        auto_zones[cache_key] = zone_data

    ztype = zone_data[0]
    if ztype == "interface":
        _, lo1, hi1, lo2, hi2 = zone_data
        return ((z >= lo1) & (z <= hi1)) | ((z >= lo2) & (z <= hi2))
    elif ztype == "bulk":
        _, lo, hi, _, _ = zone_data
        return (z >= lo) & (z <= hi)
    return None


def _region_error_msg(region_source: str, state: object) -> str:
    if region_source in ("auto_interface", "auto_bulk"):
        marker = state.msd.get("surface_marker_type")
        if marker is None:
            return "自动检测需要指定表面标记原子类型"
        return f"未检测到明确界面（type {marker} 无双峰分布），建议切换为全盒或自定义区域"
    return f"无法解析区域来源: {region_source}"


# ═══════════════════════════════════════════
# Auto interface / bulk detection
# ═══════════════════════════════════════════

def _detect_zones(u, state: object):
    """Detect interface or bulk Z-ranges based on surface marker atoms.

    Returns a tuple, or None if detection fails:
      ("interface", lo1, hi1, lo2, hi2) for dual-surface interface zones
      ("bulk", lo, hi, None, None) for bulk zone
    """
    marker_type = state.msd.get("surface_marker_type")
    cutoff = state.msd.get("interface_cutoff", 5.0)
    margin = state.msd.get("bulk_margin", 2.0)

    # Determine which auto mode is being used
    region_source = None
    for sel in state.msd.get("selections", []):
        if sel[1] in ("auto_interface", "auto_bulk"):
            region_source = sel[1]
            break

    if marker_type is None:
        return None

    u.trajectory[0]
    marker_ag = u.select_atoms(f"type {marker_type}")
    if len(marker_ag) == 0:
        return None

    marker_z = marker_ag.positions[:, 2]
    z_min, z_max = marker_z.min(), marker_z.max()
    z_mid = (z_min + z_max) / 2.0

    # Split into lower and upper groups
    lower = marker_z[marker_z < z_mid]
    upper = marker_z[marker_z > z_mid]

    if len(lower) < 3 or len(upper) < 3:
        return None  # not a clear two-surface system

    surf_lower = lower.max()  # top of lower surface
    surf_upper = upper.min()  # bottom of upper surface

    # Check gap between surfaces
    gap = surf_upper - surf_lower
    if gap < 0 or gap > 100:
        return None

    if region_source == "auto_interface":
        lo_low = surf_lower - cutoff
        lo_high = surf_lower + cutoff
        up_low = surf_upper - cutoff
        up_high = surf_upper + cutoff
        return ("interface", lo_low, lo_high, up_low, up_high)

    elif region_source == "auto_bulk":
        bulk_lo = surf_lower + cutoff + margin
        bulk_hi = surf_upper - cutoff - margin
        if bulk_lo >= bulk_hi:
            return None
        return ("bulk", bulk_lo, bulk_hi, None, None)

    return None


# ═══════════════════════════════════════════
# Coordinate unwrapping
# ═══════════════════════════════════════════

def _unwrap_positions(u, atom_indices: np.ndarray, frames: list,
                      state: object) -> np.ndarray | None:
    """Extract unwrapped positions for selected atoms across frames.

    Returns (n_frames, n_atoms, 3) array, or None if too few atoms.
    """
    n_frames = len(frames)
    n_atoms = len(atom_indices)
    if n_atoms == 0:
        return None

    box = u.dimensions[:3]
    positions = np.zeros((n_frames, n_atoms, 3))

    for i, ts_idx in enumerate(frames):
        # Check kill/pause
        kill_evt = state.msd.get("_kill_event")
        if kill_evt and kill_evt.is_set():
            break
        pause_evt = state.msd.get("_pause_event")
        if pause_evt:
            pause_evt.wait()

        u.trajectory[ts_idx]
        for j, atom_idx in enumerate(atom_indices):
            positions[i, j] = u.atoms[atom_idx].position

        state.msd["progress"]["frame"] = i + 1

    # Simple unwrap: detect jumps larger than half box
    for j in range(n_atoms):
        for i in range(1, n_frames):
            delta = positions[i, j] - positions[i - 1, j]
            for d in range(3):
                if delta[d] > box[d] / 2:
                    positions[i:, j, d] -= box[d]
                elif delta[d] < -box[d] / 2:
                    positions[i:, j, d] += box[d]

    return positions


# ═══════════════════════════════════════════
# MSD computation
# ═══════════════════════════════════════════

def _compute_msd(positions: np.ndarray, com_subtract: bool) -> np.ndarray:
    """Compute MSD(t) from trajectory positions.

    positions: (n_frames, n_atoms, 3)
    Returns: (n_frames,) MSD in Å²
    """
    n_frames = positions.shape[0]
    ref = positions[0]
    msd = np.zeros(n_frames)

    for t in range(n_frames):
        pos = positions[t]
        if com_subtract:
            pos_cm = pos - pos.mean(axis=0)
            ref_cm = ref - ref.mean(axis=0)
        else:
            pos_cm = pos
            ref_cm = ref
        disp = pos_cm - ref_cm
        msd[t] = np.mean(np.sum(disp ** 2, axis=1))

    return msd


# ═══════════════════════════════════════════
# Diffusion coefficient fitting
# ═══════════════════════════════════════════

def _fit_diffusion(t: np.ndarray, msd: np.ndarray, fit_start: int):
    """Linear fit MSD = 6Dt + C from fit_start.

    Returns (D, slope, R²):
      D     — diffusion coefficient in ×10⁻⁹ m²/s
      slope — raw slope in Å²/ps
      R²    — goodness of fit
    Returns (None, None, None) if too few points.
    """
    t_fit = t[fit_start:]
    msd_fit = msd[fit_start:]

    if len(t_fit) < 3:
        return None, None, None

    slope, intercept = np.polyfit(t_fit, msd_fit, 1)
    y_pred = slope * t_fit + intercept
    ss_res = np.sum((msd_fit - y_pred) ** 2)
    ss_tot = np.sum((msd_fit - np.mean(msd_fit)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0

    # D = slope / 6 × 10  →  ×10⁻⁹ m²/s
    # (1 Å²/ps = 1e-8 m²/s; ×10 converts to ×10⁻⁹ m²/s)
    D = slope / 6.0 * 10.0

    return D, slope, r2


# ═══════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════

def _empty_result(t: np.ndarray, n_atoms: int, label: str, error: str) -> dict:
    return {
        "t": t,
        "msd": np.full(len(t), np.nan),
        "D": None,
        "R2": None,
        "slope": None,
        "n_atoms": n_atoms,
        "label": label,
        "error": error,
    }
