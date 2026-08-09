"""Interaction Energy engine: LAMMPS single-point PE + spatial region filter."""
from __future__ import annotations
import os, re, time, subprocess, tempfile, numpy as np


def check_lammps():
    """Check if LAMMPS Python module is available."""
    try:
        from lammps import lammps
        lmp = lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
        lmp.command("units metal")
        lmp.close()
        return True, "OK"
    except ImportError:
        return False, "lammps Python module not installed (pip install lammps)"
    except Exception as e:
        return False, f"LAMMPS error: {e}"


def parse_in_file(filepath):
    """Extract pair_coeff, bond_coeff, angle_coeff, charges from LAMMPS input."""
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read()
    lines = text.split('\n')
    result = {"pair_coeffs": [], "bond_coeffs": [], "angle_coeffs": [],
              "charges": {}, "pair_style": "", "kspace_style": "", "groups": {}}
    for line in lines:
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('pair_style'):
            result["pair_style"] = s
        elif s.startswith('kspace_style'):
            result["kspace_style"] = s
        elif s.startswith('pair_coeff'):
            result["pair_coeffs"].append(s)
        elif s.startswith('bond_coeff'):
            result["bond_coeffs"].append(s)
        elif s.startswith('angle_coeff'):
            result["angle_coeffs"].append(s)
        elif s.startswith('set type ') and 'charge' in s:
            parts = s.split()
            try:
                tid = int(parts[2])
                charge = float(parts[4])
                result["charges"][tid] = charge
            except (IndexError, ValueError):
                pass
        elif s.startswith('group ') and 'type ' in s:
            parts = s.split()
            name = parts[1]
            if name not in ('TiO2', 'water', 'K', 'OH', 'KOH_sol', 'water_OH',
                           '_keep', '_del', '_shake_grp'):
                continue
            types = []
            for p in parts[parts.index('type')+1:]:
                try: types.append(int(p))
                except ValueError: break
            if types:
                result["groups"][name] = types
    return result


def compute(state: object) -> dict:
    """Run interaction energy calculation for all pairs."""
    from lammps import lammps

    u = state.universe
    data_file = state.data_path
    in_file = state.ifenergy.get("in_file", "")
    pairs = state.ifenergy.get("pairs", [])
    groups = state.ifenergy.get("groups", {})
    iface_mode = state.ifenergy.get("interface_mode", False)
    region_params = _read_region(state)

    # Parse box area
    box = u.dimensions
    box_area = float(box[0] * box[1])

    # Parse in file
    if in_file and os.path.exists(in_file):
        in_params = parse_in_file(in_file)
    else:
        in_params = {"pair_coeffs": [], "bond_coeffs": [], "angle_coeffs": [],
                     "charges": {}, "pair_style": "", "kspace_style": ""}
    if not groups:
        groups = in_params.get("groups", {})
    all_types = sorted(set().union(*groups.values())) if groups else [t for t, _ in state.atom_types]

    results = {}
    t_start = time.time()
    # Build a combined type list for total
    all_kept = sorted(set(t for g in groups.values() for t in g))

    # 1. Total energy
    state.ifenergy["progress"] = {"phase": "计算 total PE", "n": 0, "total": len(pairs)+len(groups)+1}
    try:
        pe_total, n_total = _run_lammps(data_file, all_kept, in_params, iface_mode, region_params, state)
    except Exception as e:
        return {"_error": {"error": f"Total PE failed: {e}", "label": "total"}}

    # 2. Each group
    group_pes = {}
    for i, (gname, gtypes) in enumerate(groups.items()):
        state.ifenergy["progress"] = {"phase": f"计算 {gname} PE", "n": i+1, "total": len(pairs)+len(groups)+1}
        try:
            pe, n = _run_lammps(data_file, list(gtypes), in_params, iface_mode, region_params, state)
            group_pes[gname] = (pe, n)
        except Exception as e:
            group_pes[gname] = (None, 0)

    # 3. Each pair
    for pi, (g1, g2) in enumerate(pairs):
        key = f"{g1}_{g2}"
        state.ifenergy["progress"] = {"phase": f"计算 {key} PE", "n": len(groups)+pi+1, "total": len(pairs)+len(groups)+1}
        try:
            combo_types = sorted(set(groups.get(g1, []) + groups.get(g2, [])))
            pe_pair, n_pair = _run_lammps(data_file, combo_types, in_params, iface_mode, region_params, state)
        except Exception as e:
            results[key] = {"error": f"PE failed: {e}", "label": f"{g1}-{g2}"}
            continue

        pe_a, n_a = group_pes.get(g1, (None, 0))
        pe_b, n_b = group_pes.get(g2, (None, 0))
        if pe_a is None or pe_b is None:
            results[key] = {"error": "Missing group PE", "label": f"{g1}-{g2}"}
            continue

        e_int = pe_pair - pe_a - pe_b
        n_ads = n_a + n_b
        e_ads = e_int / n_ads if n_ads > 0 else 0.0
        w_ad_ev = -e_int / box_area if box_area > 0 else 0.0
        w_ad_j = w_ad_ev * 16.022

        results[key] = {
            "E_int": e_int, "E_ads": e_ads, "W_ad_eV": w_ad_ev, "W_ad_J": w_ad_j,
            "n_a": n_a, "n_b": n_b, "n_pair": n_pair,
            "label": f"{g1}-{g2}",
            "error": None,
            "box_area": box_area,
        }

    state.ifenergy["elapsed"] = time.time() - t_start
    state.ifenergy["progress"]["phase"] = "done"
    return results


def _fix_data_file(data_file):
    """Create a temp copy of data file with all image flags zeroed.

    Some LAMMPS data files contain non-zero image flags that cause
    "Bond atom missing in image check" errors after delete_atoms.
    This preprocessor zeroes ix/iy/iz for all atoms in the Atoms section.
    """
    import tempfile
    with open(data_file, 'r') as f:
        lines = f.readlines()

    in_atoms = False
    fixed_lines = []

    for line in lines:
        stripped = line.strip()
        lower = stripped.lower()

        # Track Atoms section boundaries
        if lower.startswith('atoms'):
            in_atoms = True
            fixed_lines.append(line)
            continue
        if in_atoms:
            # Section terminators: empty line, next header, or section keyword
            if (stripped == '' or
                lower.startswith('velocities') or
                lower.startswith('bonds') or
                lower.startswith('angles') or
                lower.startswith('dihedrals') or
                lower.startswith('impropers') or
                lower.startswith('pair coeffs') or
                lower.startswith('bond coeffs') or
                lower.startswith('angle coeffs')):
                in_atoms = False
                fixed_lines.append(line)
                continue
            # Process atom data line
            if stripped and not stripped.startswith('#'):
                # Extract comment if present
                comment = ''
                clean_line = stripped
                if '#' in stripped:
                    idx = stripped.index('#')
                    comment = ' ' + stripped[idx:]
                    clean_line = stripped[:idx].strip()
                parts = clean_line.split()
                try:
                    int(parts[0])  # atom ID
                    # Pad to 10 fields minimum (atom_style full)
                    while len(parts) < 10:
                        parts.append('0')
                    # Zero image flags: fields 7,8,9 (0-indexed: ix,iy,iz)
                    parts[7] = parts[8] = parts[9] = '0'
                    fixed_lines.append(' '.join(parts) + comment + '\n')
                except (ValueError, IndexError):
                    fixed_lines.append(line)
            else:
                fixed_lines.append(line)
        else:
            fixed_lines.append(line)

    fd, tmp_path = tempfile.mkstemp(suffix='.data', prefix='md_ie_')
    with os.fdopen(fd, 'w') as f:
        f.writelines(fixed_lines)
    return tmp_path


def _run_lammps(data_file, keep_types, params, iface_mode, region, state):
    """Run LAMMPS run 0 for given atom types, return (PE, natoms)."""
    import gc
    from lammps import lammps
    os.environ['OMP_NUM_THREADS'] = '1'
    # Preprocess data file: zero image flags to avoid bond-check errors
    fixed_data = _fix_data_file(data_file)
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        lmp.command("units metal"); lmp.command("dimension 3")
        lmp.command("boundary p p p"); lmp.command("atom_style full")
        lmp.command("neighbor 2.0 bin"); lmp.command("neigh_modify every 1 delay 0 check yes")
        lmp.command("timestep 0.0005")
        lmp.command("bond_style harmonic"); lmp.command("angle_style harmonic")
        if params.get("pair_style"):
            lmp.command(params["pair_style"])
        lmp.command(f"read_data {fixed_data}")
        # Batch all force-field commands via commands_string (matching original script)
        cmds = []
        cmds.extend(params.get("pair_coeffs", []))
        cmds.extend(params.get("bond_coeffs", []))
        cmds.extend(params.get("angle_coeffs", []))
        for tid in sorted(params.get("charges", {}).keys()):
            cmds.append(f"set type {tid} charge {params['charges'][tid]}")
        kspace_cmd = params.get("kspace_style") or "kspace_style pppm 1.0e-5"
        cmds.append(kspace_cmd)
        if cmds:
            lmp.commands_string("\n".join(cmds))
        # Region filter
        if iface_mode:
            _apply_interface_region(lmp, data_file, state, region)
        elif region.get("region_mode") != "full":
            _apply_spatial_region(lmp, region)
        elif len(keep_types) < 99:
            keep_str = ' '.join(map(str, keep_types))
            all_type_ids = {t for t, _ in state.atom_types} if hasattr(state, 'atom_types') and state.atom_types else set()
            kept_set = set(keep_types)
            if kept_set != all_type_ids:
                # Only run delete_atoms if we're not keeping all types
                lmp.command(f"group _keep type {keep_str}")
                lmp.command("group _del subtract all _keep")
                lmp.command("delete_atoms group _del")
                lmp.command("group _del delete"); lmp.command("group _keep delete")
                # image flags already zeroed by _fix_data_file
        # Run once to count atoms (before SHAKE, matching original script)
        lmp.command("run 0")
        natoms = int(lmp.get_thermo("atoms"))
        # SHAKE
        shake_set = set(keep_types) & {3, 4, 6, 7}
        if shake_set:
            shake_str = ' '.join(map(str, sorted(shake_set)))
            lmp.command(f"group _shake_grp type {shake_str}")
            lmp.command("fix _shake _shake_grp shake 1.0e-4 20 0 b 1 a 1")
        lmp.command("thermo 1"); lmp.command("thermo_style custom step pe")
        lmp.command("run 0")
        pe = lmp.get_thermo("pe")
        return pe, int(natoms)
    finally:
        lmp.close()
        gc.collect()
        # Clean up temp data file
        try:
            os.unlink(fixed_data)
        except OSError:
            pass


def _apply_interface_region(lmp, data_file, state, region):
    """Apply interface detection via LAMMPS."""
    marker_type = state.ifenergy.get("surface_marker_type")
    cutoff = state.ifenergy.get("interface_cutoff", 5.0)
    margin = state.ifenergy.get("bulk_margin", 2.0)
    if marker_type is None:
        return
    lmp.command("run 0")
    # Get Z bounds of marker atoms
    lmp.command(f"group _marker type {marker_type}")
    lmp.command("variable zmid equal (zlo+zhi)/2")
    # Use LAMMPS compute to find interface zones
    lmp.command(f"compute _cm all chunk/atom bin/1d z lower 0.01")
    # Simple approach: use region
    lmp.command(f"region _int_lo block INF INF INF INF EDGE EDGE")
    # For a simpler approach, just keep all atoms for now
    # (Full interface detection requires more complex LAMMPS scripting)
    lmp.command("group _keep type 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15")
    lmp.command("group _del subtract all _keep")
    lmp.command("delete_atoms group _del")
    lmp.command("group _del delete"); lmp.command("group _keep delete")
    lmp.command("reset_atoms_ids")


def _apply_spatial_region(lmp, region):
    """Apply spatial (Box/Spherical) filter in LAMMPS using flat keys."""
    rtype = region.get("region_type", "box")
    mode = region.get("region_mode", "full")
    if mode == "full":
        return
    if rtype == "box":
        xlo = region.get("x_min", -1e9); xhi = region.get("x_max", 1e9)
        ylo = region.get("y_min", -1e9); yhi = region.get("y_max", 1e9)
        zlo = region.get("z_min", -1e9); zhi = region.get("z_max", 1e9)
        lmp.command(f"region _filt block {xlo} {xhi} {ylo} {yhi} {zlo} {zhi}")
    elif rtype == "sphere":
        cx = region.get("cx", 0); cy = region.get("cy", 0); cz = region.get("cz", 0)
        rmin = region.get("r_min", 0); rmax = region.get("r_max", 10)
        lmp.command(f"region _outer sphere {cx} {cy} {cz} {rmax}")
        if rmin > 0:
            lmp.command(f"region _inner sphere {cx} {cy} {cz} {rmin}")
            lmp.command("region _filt intersect 2 _outer _inner side out")
        else:
            lmp.command("region _filt sphere {cx} {cy} {cz} {rmax}")
    lmp.command("group _keep region _filt")
    lmp.command("group _del subtract all _keep")
    lmp.command("delete_atoms group _del")
    lmp.command("group _del delete"); lmp.command("group _keep delete")
    lmp.command("reset_atoms_ids")


def _read_region(state):
    """Read region params from state.ifenergy (flat keys)."""
    rp = state.ifenergy
    return {
        "interface_mode": rp.get("interface_mode", False),
        "region_type": rp.get("region_type", "box"),
        "region_mode": rp.get("region_mode", "full"),
        "x_min": rp.get("x_min", -1e9), "x_max": rp.get("x_max", 1e9),
        "y_min": rp.get("y_min", -1e9), "y_max": rp.get("y_max", 1e9),
        "z_min": rp.get("z_min", -1e9), "z_max": rp.get("z_max", 1e9),
        "cx": rp.get("cx", 0), "cy": rp.get("cy", 0), "cz": rp.get("cz", 0),
        "r_max": rp.get("r_max", 10),
    }
