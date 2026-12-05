#!/usr/bin/env python3
"""Analyze collected VASP 6.5.1 PBE electronic structure (PDOS, band gaps, local spin moments),
planar-averaged Hartree electrostatic potentials (LOCPOT work functions / interfacial dipoles),
and matched GRACE-3L relaxations across:
  - R1 spacer pocket series: case_c1 (unpruned) -> case_c2 (2-core pruned) -> case_c3 (-H passivated)
  - Periodic beta-Si3N4(0001) series: bulk_s0 -> slab_s1 (unconditioned) -> slab_s2 (pruned) -> slab_s3 (-H passivated)
  - Coherent metallic contact interface: elec_b2_tin001_w001 (TiN(001)/W(001))
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def receipt(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def parse_contcar(path: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    lines = path.read_text().splitlines()
    scale = float(lines[1].split()[0])
    A = np.asarray([[scale * float(x) for x in lines[2 + k].split()] for k in range(3)], dtype=float)
    sp_names = lines[5].split()
    sp_counts = [int(x) for x in lines[6].split()]
    species = [s for s, cnt in zip(sp_names, sp_counts) for _ in range(cnt)]
    idx = 8 if lines[7].strip().lower().startswith("s") else 7
    mode = lines[idx].strip().lower()[0]
    coords = []
    for k in range(len(species)):
        vals = np.asarray([float(x) for x in lines[idx + 1 + k].split()[:3]], dtype=float)
        coords.append((vals @ A) if mode == "d" else vals)
    return A, species, np.asarray(coords, dtype=float)


def parse_lammps_dump(path: Path, species_order: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    lines = path.read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("ITEM: ATOMS"))
    rows = []
    for ln in lines[start + 1 :]:
        toks = ln.split()
        if len(toks) >= 8:
            rows.append((int(toks[0]), int(toks[1]), [float(x) for x in toks[2:5]], [float(x) for x in toks[5:8]]))
    rows.sort(key=lambda r: r[0])
    species = [species_order[r[1] - 1] for r in rows]
    xyz = np.asarray([r[2] for r in rows], dtype=float)
    forces = np.asarray([r[3] for r in rows], dtype=float)
    return species, xyz, forces


def pbc_min_dist(xi: np.ndarray, xj: np.ndarray, A: np.ndarray) -> float:
    best = math.inf
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                shift = dx * A[0] + dy * A[1] + dz * A[2]
                d = float(np.linalg.norm(xi - (xj + shift)))
                if d < best:
                    best = d
    return best


def pair_bond_metrics(A: np.ndarray, species: list[str], xyz: np.ndarray) -> dict[str, object]:
    n = len(species)
    pair_mins: dict[str, float] = {}
    sin_bonds, nh_bonds, sih_bonds = [], [], []
    for i in range(n):
        for j in range(i, n):
            if i == j:
                # image self distance
                d = min(
                    float(np.linalg.norm(dx * A[0] + dy * A[1] + dz * A[2]))
                    for dx in (-1, 0, 1)
                    for dy in (-1, 0, 1)
                    for dz in (-1, 0, 1)
                    if (dx, dy, dz) != (0, 0, 0)
                )
            else:
                d = pbc_min_dist(xyz[i], xyz[j], A)
            key = "-".join(sorted([species[i], species[j]]))
            pair_mins[key] = min(pair_mins.get(key, math.inf), d)
            if i != j:
                if key == "N-Si" and d <= 2.15:
                    sin_bonds.append(d)
                elif key == "H-N" and d <= 1.35:
                    nh_bonds.append(d)
                elif key == "H-Si" and d <= 1.85:
                    sih_bonds.append(d)

    def summarize(arr: list[float]) -> dict[str, float] | None:
        if not arr:
            return None
        a = np.asarray(arr, dtype=float)
        return {
            "count": int(a.size),
            "mean_A": float(a.mean()),
            "std_A": float(a.std()),
            "min_A": float(a.min()),
            "max_A": float(a.max()),
        }

    return {
        "pair_minimums_A": {k: float(v) for k, v in sorted(pair_mins.items())},
        "Si_N_bonds": summarize(sin_bonds),
        "N_H_bonds": summarize(nh_bonds),
        "Si_H_bonds": summarize(sih_bonds),
    }


def parse_outcar_spin_and_energy(outcar_path: Path) -> dict[str, object]:
    txt = outcar_path.read_text(errors="replace")
    toten_matches = re.findall(r"free\s+energy\s+TOTEN\s*=\s*([0-9.eE+-]+)", txt)
    e0_matches = re.findall(r"energy\(sigma->0\)\s*=\s*([0-9.eE+-]+)", txt)
    efermi_matches = re.findall(r"E-fermi\s*:\s*([0-9.eE+-]+)", txt)

    # Parse last magnetization (x) table if present
    mag_blocks = txt.split("magnetization (x)")
    ion_mags = []
    tot_mag = 0.0
    if len(mag_blocks) > 1:
        last_blk = mag_blocks[-1].splitlines()
        for ln in last_blk[4:]:
            toks = ln.split()
            if not toks:
                continue
            if toks[0].startswith("---"):
                continue
            if toks[0] == "tot":
                tot_mag = float(toks[-1])
                break
            if toks[0].isdigit() and len(toks) >= 5:
                ion_mags.append(float(toks[-1]))

    dip_matches = re.findall(
        r"dipolmoment\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+electrons\s+x\s+Angstroem",
        txt,
    )
    dip_z = float(dip_matches[-1][2]) if dip_matches else None

    return {
        "free_energy_TOTEN_eV": float(toten_matches[-1]) if toten_matches else None,
        "energy_sigma0_eV": float(e0_matches[-1]) if e0_matches else None,
        "efermi_outcar_eV": float(efermi_matches[-1]) if efermi_matches else None,
        "dipolmoment_z_eA": dip_z,
        "ion_magnetizations_muB": ion_mags,
        "sum_abs_ion_mag_muB": float(sum(abs(m) for m in ion_mags)),
        "max_abs_ion_mag_muB": float(max((abs(m) for m in ion_mags), default=0.0)),
        "net_cell_mag_muB": tot_mag,
    }


def parse_doscar_ispin2_lorbit11(doscar_path: Path, species: list[str]) -> dict[str, object]:
    """Parse VASP DOSCAR with ISPIN=2, LORBIT=11 (s, py, pz, px, dxy, dyz, dz2, dxz, dx2-y2 up/down)."""
    lines = doscar_path.read_text().splitlines()
    n_ions = int(lines[0].split()[0])
    hdr = lines[5].split()
    nedos = int(hdr[2])
    efermi = float(hdr[3])

    tot_rows = [[float(x) for x in lines[6 + k].split()] for k in range(nedos)]
    tot_arr = np.asarray(tot_rows, dtype=float)
    energy_rel = tot_arr[:, 0] - efermi
    dos_up = tot_arr[:, 1]
    dos_dn = tot_arr[:, 2]

    # Parse site-projected blocks
    ptr = 6 + nedos
    # Orbital columns in LORBIT=11 ISPIN=2: E, s_up, s_dn, py_up, py_dn, pz_up, pz_dn, px_up, px_dn,
    # dxy_up, dxy_dn, dyz_up, dyz_dn, dz2_up, dz2_dn, dxz_up, dxz_dn, dx2_up, dx2_dn (19 cols total)
    sp_pdos: dict[str, dict[str, np.ndarray]] = {}
    for s in sorted(set(species)):
        sp_pdos[s] = {
            "s_up": np.zeros(nedos),
            "s_dn": np.zeros(nedos),
            "p_up": np.zeros(nedos),
            "p_dn": np.zeros(nedos),
            "d_up": np.zeros(nedos),
            "d_dn": np.zeros(nedos),
            "tot_up": np.zeros(nedos),
            "tot_dn": np.zeros(nedos),
        }

    atom_pdos_tot = []
    for ia in range(n_ions):
        if ptr >= len(lines):
            break
        ptr += 1  # skip per-ion header line
        blk = np.asarray([[float(x) for x in lines[ptr + k].split()] for k in range(nedos)], dtype=float)
        ptr += nedos
        sp = species[ia]
        s_u, s_d = blk[:, 1], blk[:, 2]
        p_u = blk[:, 3] + blk[:, 5] + blk[:, 7]
        p_d = blk[:, 4] + blk[:, 6] + blk[:, 8]
        if blk.shape[1] >= 19:
            d_u = blk[:, 9] + blk[:, 11] + blk[:, 13] + blk[:, 15] + blk[:, 17]
            d_d = blk[:, 10] + blk[:, 12] + blk[:, 14] + blk[:, 16] + blk[:, 18]
        else:
            d_u = np.zeros(nedos)
            d_d = np.zeros(nedos)
        sp_pdos[sp]["s_up"] += s_u
        sp_pdos[sp]["s_dn"] += s_d
        sp_pdos[sp]["p_up"] += p_u
        sp_pdos[sp]["p_dn"] += p_d
        sp_pdos[sp]["d_up"] += d_u
        sp_pdos[sp]["d_dn"] += d_d
        sp_pdos[sp]["tot_up"] += s_u + p_u + d_u
        sp_pdos[sp]["tot_dn"] += s_d + p_d + d_d
        atom_pdos_tot.append((s_u + p_u + d_u, s_d + p_d + d_d))

    # Measure Kohn-Sham gap around E - E_F = 0 (threshold 0.02 states/eV to reject Gaussian smearing tails)
    thr = 0.02

    def channel_gap(dos_ch: np.ndarray) -> dict[str, float]:
        occ_idx = np.flatnonzero((energy_rel <= 0.05) & (dos_ch > thr))
        unocc_idx = np.flatnonzero((energy_rel > 0.05) & (dos_ch > thr))
        # Check if DOS at E_F itself exceeds thr (metallic or half-metallic / pinned radical state)
        ef_idx = int(np.argmin(np.abs(energy_rel)))
        dos_at_ef = float(dos_ch[ef_idx])
        if dos_at_ef > 0.15 or len(occ_idx) == 0 or len(unocc_idx) == 0:
            return {"vbm_rel_eV": 0.0, "cbm_rel_eV": 0.0, "gap_eV": 0.0, "dos_at_ef": dos_at_ef}
        vbm = float(energy_rel[occ_idx[-1]])
        cbm = float(energy_rel[unocc_idx[0]])
        return {"vbm_rel_eV": vbm, "cbm_rel_eV": cbm, "gap_eV": max(0.0, cbm - vbm), "dos_at_ef": dos_at_ef}

    gap_up = channel_gap(dos_up)
    gap_dn = channel_gap(dos_dn)
    gap_tot = channel_gap(dos_up + dos_dn)

    # Save decimated/windowed [-10, +8] eV curve for compact plotting JSON
    mask = (energy_rel >= -10.0) & (energy_rel <= 8.0)
    curves = {
        "energy_minus_ef_eV": [round(float(x), 5) for x in energy_rel[mask]],
        "total_up": [round(float(x), 5) for x in dos_up[mask]],
        "total_dn": [round(float(x), 5) for x in dos_dn[mask]],
        "species": {
            s: {k: [round(float(x), 5) for x in arr[mask]] for k, arr in d.items()}
            for s, d in sp_pdos.items()
        },
    }
    return {
        "efermi_eV": efermi,
        "nedos": nedos,
        "gap_spin_up": gap_up,
        "gap_spin_down": gap_dn,
        "gap_combined": gap_tot,
        "total_dos_at_ef_states_per_eV": float(gap_up["dos_at_ef"] + gap_dn["dos_at_ef"]),
        "curves": curves,
    }


def analyze_locpot(
    locpot_json_path: Path,
    efermi_eV: float,
    area_xy_A2: float | None = None,
    dipolmoment_z_eA: float | None = None,
) -> dict[str, object]:
    prof = json.loads(locpot_json_path.read_text())
    z = np.asarray(prof["z_A"], dtype=float)
    v = np.asarray(prof["v_planar_mean_eV"], dtype=float)
    lz = float(prof["lz_A"])
    ngz = len(z)
    dz = lz / ngz
    atom_z = np.asarray(prof["atom_z_A"], dtype=float)
    z_min_atom, z_max_atom = float(atom_z.min()), float(atom_z.max())

    # Build contiguous vacuum index sequence starting above z_max_atom + 2.0 A and wrapping modulo ngz
    # to z_min_atom - 2.0 A (+ lz). This handles both wide symmetric vacuums (slab_s1..s3) and compact
    # asymmetric vacuums (elec_b2) where VASP places the LDIPOL sawtooth step inside the vacuum gap.
    vac_margin = min(2.2, 0.28 * (lz - (z_max_atom - z_min_atom)))
    i_start = int(round(((z_max_atom + vac_margin) % lz) / dz)) % ngz
    vac_len = max(6, int(round((lz - (z_max_atom - z_min_atom) - 2.0 * vac_margin) / dz)))
    vac_idxs = [(i_start + k) % ngz for k in range(vac_len)]
    vac_v = np.asarray([v[idx] for idx in vac_idxs], dtype=float)

    dv_vac = np.abs(np.diff(vac_v))
    if len(dv_vac) >= 4 and float(np.max(dv_vac)) > 0.005:
        step_pos = int(np.argmax(dv_vac))
        # Left of step_pos faces z_max_atom (+z top surface); right of step_pos faces z_min_atom (-z bottom surface)
        top_seg = vac_v[max(0, step_pos - 4) : step_pos + 1]
        bot_seg = vac_v[step_pos + 1 : min(len(vac_v), step_pos + 6)]
        v_vac_top = float(np.max(top_seg)) if len(top_seg) else float(vac_v[0])
        # After a downward dipole step, the plateau settles at the local minimum/flat tail of bot_seg
        if vac_v[min(len(vac_v) - 1, step_pos + 1)] < vac_v[step_pos]:
            v_vac_bot = float(np.min(bot_seg)) if len(bot_seg) else float(vac_v[-1])
        else:
            v_vac_bot = float(np.max(bot_seg)) if len(bot_seg) else float(vac_v[-1])
    else:
        mid = len(vac_v) // 2
        v_vac_top = float(np.mean(vac_v[: max(1, mid // 2)]))
        v_vac_bot = float(np.mean(vac_v[len(vac_v) - max(1, mid // 2) :]))

    phi_bot = v_vac_bot - efermi_eV
    phi_top = v_vac_top - efermi_eV
    helmholtz_dv = (
        float(180.95128 * dipolmoment_z_eA / area_xy_A2)
        if (dipolmoment_z_eA is not None and area_xy_A2 is not None and area_xy_A2 > 0)
        else None
    )

    return {
        "locpot_receipt": prof["locpot_receipt"],
        "lz_A": lz,
        "atom_z_span_A": [z_min_atom, z_max_atom],
        "v_vacuum_bottom_eV": v_vac_bot,
        "v_vacuum_top_eV": v_vac_top,
        "vacuum_step_delta_V_eV": v_vac_top - v_vac_bot,
        "helmholtz_delta_V_from_outcar_eV": helmholtz_dv,
        "work_function_bottom_eV": phi_bot,
        "work_function_top_eV": phi_top,
        "min_planar_V_eV": float(v.min()),
        "max_planar_V_eV": float(v.max()),
        "z_A": [round(float(x), 5) for x in z],
        "v_planar_mean_minus_ef_eV": [round(float(x - efermi_eV), 5) for x in v],
    }


def main() -> int:
    manifest = json.loads((HERE / "manifest.json").read_text())
    coll = HERE / "collection/response"
    gcoll = HERE / "collection-grace"

    # Also pull prior C1 and C2 from matched-surface-termination-dft-v1 for complete C1->C2->C3 comparison
    prior_summary = json.loads(
        (REPO / "deliverables/parallel-research/physical-reference/matched-surface-termination-dft-v1/benchmark-comparison-summary.json").read_text()
    )

    summary: dict[str, object] = {
        "schema": "bravais-bridge/electronic-pdos-dipole-summary@1",
        "prior_c1_c2_reference": {
            k: prior_summary["cases"][k]
            for k in ("case_c1_r1_spacer_unpruned_v1", "case_c2_r1_spacer_pruned_v1")
            if k in prior_summary.get("cases", {})
        },
        "cases": {},
    }

    for case in manifest["cases"]:
        cid = case["case_id"]
        entry: dict[str, object] = {
            "description": case["description"],
            "atom_count": case["atom_count"],
            "species_counts": case["species_counts"],
        }

        A_vasp = None
        sp_vasp = None
        xyz_vasp = None

        if case["has_vasp_relax"]:
            rel_dir = coll / "cases" / cid / "vasp_relax"
            A_vasp, sp_vasp, xyz_vasp = parse_contcar(rel_dir / "CONTCAR")
            v_geom = pair_bond_metrics(A_vasp, sp_vasp, xyz_vasp)
            entry["vasp_relax"] = {
                "spin_and_energy": parse_outcar_spin_and_energy(rel_dir / "OUTCAR"),
                "geometry": v_geom,
                "pair_minimums_A": v_geom["pair_minimums_A"],
                "Si_N_bonds": v_geom["Si_N_bonds"],
                "N_H_bonds": v_geom["N_H_bonds"],
                "Si_H_bonds": v_geom["Si_H_bonds"],
                "contcar_receipt": receipt(rel_dir / "CONTCAR"),
                "outcar_receipt": receipt(rel_dir / "OUTCAR"),
            }

        if case["has_vasp_static_elec"]:
            repair_el_dir = HERE / "collection-elec-scf-repair/response/cases" / cid / "vasp_elec"
            orig_el_dir = coll / "cases" / cid / "vasp_elec"
            el_dir = repair_el_dir if (repair_el_dir / "DOSCAR").is_file() else orig_el_dir
            if sp_vasp is None:
                A_vasp, sp_vasp, xyz_vasp = parse_contcar(HERE / "cases" / cid / "POSCAR")
            sp_info = parse_outcar_spin_and_energy(el_dir / "OUTCAR")
            dos_info = parse_doscar_ispin2_lorbit11(el_dir / "DOSCAR", sp_vasp)
            loc_info = None
            if case["has_locpot"] and (el_dir / "locpot_planar_z.json").is_file():
                area_xy = float(np.linalg.norm(np.cross(A_vasp[0], A_vasp[1])))
                loc_info = analyze_locpot(
                    el_dir / "locpot_planar_z.json",
                    dos_info["efermi_eV"],
                    area_xy_A2=area_xy,
                    dipolmoment_z_eA=sp_info["dipolmoment_z_eA"],
                )
            osz_lines = [ln for ln in (el_dir / "OSZICAR").read_text(errors="replace").splitlines() if re.match(r"^\s*(DAV|RMM|CG|CGA|SDA|DMP):\s*\d+", ln)]
            last_scf_step = int(osz_lines[-1].split()[1]) if osz_lines else 0
            last_scf_de = float(osz_lines[-1].split()[3]) if osz_lines else None
            entry["vasp_elec"] = {
                "scf_repair_used": el_dir == repair_el_dir,
                "electronic_scf_steps": last_scf_step,
                "electronic_last_dE_eV": last_scf_de,
                "electronic_scf_converged": (last_scf_de is not None) and (abs(last_scf_de) <= 1e-5),
                "spin_and_energy": sp_info,
                "sum_abs_ion_mag_muB": sp_info["sum_abs_ion_mag_muB"],
                "max_abs_ion_mag_muB": sp_info["max_abs_ion_mag_muB"],
                "net_cell_mag_muB": sp_info["net_cell_mag_muB"],
                "dos": {k: v for k, v in dos_info.items() if k != "curves"},
                "gap_combined": dos_info["gap_combined"],
                "gap_spin_up": dos_info["gap_spin_up"],
                "gap_spin_down": dos_info["gap_spin_down"],
                "total_dos_at_ef_states_per_eV": dos_info["total_dos_at_ef_states_per_eV"],
                "locpot": {k: v for k, v in loc_info.items() if k not in ("z_A", "v_planar_mean_minus_ef_eV")} if loc_info else None,
                "doscar_receipt": receipt(el_dir / "DOSCAR"),
                "outcar_receipt": receipt(el_dir / "OUTCAR"),
                "preserved_attempt002_outcar_receipt": receipt(orig_el_dir / "OUTCAR") if (orig_el_dir / "OUTCAR").is_file() else None,
            }
            # Save full plotting curves into a separate clean JSON per case so summary stays readable
            plot_dir = HERE / "parsed_curves"
            plot_dir.mkdir(exist_ok=True)
            loc_payload = {
                "z_A": loc_info["z_A"],
                "v_planar_mean_minus_ef_eV": loc_info["v_planar_mean_minus_ef_eV"],
                "atom_z_span_A": loc_info["atom_z_span_A"],
                "work_function_bottom_eV": loc_info["work_function_bottom_eV"],
                "work_function_top_eV": loc_info["work_function_top_eV"],
            } if loc_info else None
            (plot_dir / f"{cid}.json").write_text(
                json.dumps({
                    "case_id": cid,
                    "dos": dos_info["curves"],
                    "dos_curves": dos_info["curves"],
                    "locpot": loc_payload,
                    "locpot_curve": loc_payload,
                }, indent=2, sort_keys=True) + "\n"
            )

        if case["run_grace"] and (gcoll / cid / "final.raw").is_file():
            A_cell = np.asarray(case["cell_rows_A"], dtype=float)
            sp_g, xyz_g, f_g = parse_lammps_dump(gcoll / cid / "final.raw", case["species_order"])
            g_geom = pair_bond_metrics(A_cell, sp_g, xyz_g)
            rmsd_vs_vasp = None
            if xyz_vasp is not None and len(xyz_g) == len(xyz_vasp):
                diffs = [pbc_min_dist(xyz_g[k], xyz_vasp[k], A_cell) for k in range(len(xyz_g))]
                rmsd_vs_vasp = math.sqrt(sum(d * d for d in diffs) / len(diffs))
            entry["grace_relax"] = {
                "geometry": g_geom,
                "pair_minimums_A": g_geom["pair_minimums_A"],
                "Si_N_bonds": g_geom["Si_N_bonds"],
                "N_H_bonds": g_geom["N_H_bonds"],
                "Si_H_bonds": g_geom["Si_H_bonds"],
                "max_force_eV_per_A": float(np.max(np.linalg.norm(f_g, axis=1))),
                "pbc_coordinate_rmsd_vs_vasp_A": rmsd_vs_vasp,
                "final_raw_receipt": receipt(gcoll / cid / "final.raw"),
            }

        summary["cases"][cid] = entry

    (HERE / "electronic-dipole-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        cid: {
            "relax_E": (c.get("vasp_relax") or {}).get("spin_and_energy", {}).get("free_energy_TOTEN_eV"),
            "sum_abs_mag_muB": ((c.get("vasp_elec") or c.get("vasp_relax") or {}).get("spin_and_energy", {})).get("sum_abs_ion_mag_muB"),
            "gap_combined_eV": (c.get("vasp_elec") or {}).get("dos", {}).get("gap_combined", {}).get("gap_eV"),
            "gap_up_eV": (c.get("vasp_elec") or {}).get("dos", {}).get("gap_spin_up", {}).get("gap_eV"),
            "gap_dn_eV": (c.get("vasp_elec") or {}).get("dos", {}).get("gap_spin_down", {}).get("gap_eV"),
            "dos_at_ef": (c.get("vasp_elec") or {}).get("dos", {}).get("total_dos_at_ef_states_per_eV"),
            "grace_rmsd_A": (c.get("grace_relax") or {}).get("pbc_coordinate_rmsd_vs_vasp_A"),
        }
        for cid, c in summary["cases"].items()
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
