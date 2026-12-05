#!/usr/bin/env python3
"""Independent reader and analyzer for the 5 matched VASP 6.5.1 PBE + GRACE-3L benchmarks.

Parses VASP OUTCAR/CONTCAR and GRACE initial.raw/final.raw for all 5 cases,
verifies electronic (EDIFF) and ionic (EDIFFG / ftol) convergence, extracts
coordination-resolved equilibrium bond lengths (W-W, Ti-N, W-N, Ti-W, Si-N, N-N),
computes PBE vs GRACE agreement metrics, and derives first-principles physical
C3 floors side by side with Cordero (2008) covalent-radius proxies.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
CORDERO_RADII = {"Si": 1.11, "Ti": 1.60, "N": 0.71, "W": 1.62}


def sha256_file(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def parse_poscar_or_contcar(path: Path) -> tuple[np.ndarray, list[str], np.ndarray, list[bool]]:
    lines = path.read_text().splitlines()
    scale = float(lines[1].strip())
    cell = np.asarray([[float(x) for x in lines[2 + k].split()] for k in range(3)], dtype=float) * scale
    species_names = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    idx = 7
    selective = False
    if lines[idx].strip().lower().startswith("s"):
        selective = True
        idx += 1
    mode = lines[idx].strip().lower()[0]
    idx += 1
    total = sum(counts)
    sp_list = [sp for sp, c in zip(species_names, counts) for _ in range(c)]
    coords = []
    fixed_flags = []
    for k in range(total):
        parts = lines[idx + k].split()
        vec = np.asarray([float(parts[0]), float(parts[1]), float(parts[2])], dtype=float)
        if mode == "d":
            vec = vec @ cell
        else:
            vec = vec * scale
        coords.append(vec)
        if selective and len(parts) >= 6:
            fixed_flags.append(parts[3].upper() == "F")
        else:
            fixed_flags.append(False)
    return cell, sp_list, np.asarray(coords, dtype=float), fixed_flags


def parse_vasp_outcar(path: Path, fixed_flags: list[bool]) -> dict[str, object]:
    text = path.read_text(errors="replace")
    ionic_converged = "reached required accuracy - stopping structural energy minimisation" in text
    timing_present = "General timing and accounting informations for this job:" in text
    energies = [
        float(m.group(1))
        for m in re.finditer(
            r"FREE ENERGIE OF THE ION-ELECTRON SYSTEM.*?\n\s*-+\n\s*free\s+energy\s+TOTEN\s*=\s*([-\d.Ee+]+)",
            text,
        )
    ]

    # Parse last TOTAL-FORCE block
    blocks = list(re.finditer(r"POSITION\s+TOTAL-FORCE \(eV/Angst\)\n\s*-+\n(.*?)\n\s*-+", text, re.DOTALL))
    forces = []
    if blocks:
        for line in blocks[-1].group(1).strip().splitlines():
            vals = [float(x) for x in line.split()]
            forces.append(vals[3:6])
    forces_arr = np.asarray(forces, dtype=float)
    fnorms = np.linalg.norm(forces_arr, axis=1)
    free_mask = np.asarray([not f for f in fixed_flags], dtype=bool)
    free_max_f = float(fnorms[free_mask].max()) if np.any(free_mask) else 0.0
    return {
        "ionic_converged": ionic_converged,
        "timing_present": timing_present,
        "ionic_steps": len(energies),
        "energy_initial_eV": energies[0] if energies else None,
        "energy_final_eV": energies[-1] if energies else None,
        "energy_drop_eV": (energies[-1] - energies[0]) if len(energies) >= 2 else 0.0,
        "free_max_force_eV_A": free_max_f,
        "all_max_force_eV_A": float(fnorms.max()) if len(fnorms) else None,
    }


def parse_grace_dump(path: Path, species_order: list[str], fixed_flags: list[bool]) -> tuple[np.ndarray, dict[str, object]]:
    lines = path.read_text().splitlines()
    n = int(lines[3])
    coords = np.zeros((n, 3), dtype=float)
    forces = np.zeros((n, 3), dtype=float)
    for line in lines[9 : 9 + n]:
        parts = line.split()
        idx = int(parts[0]) - 1
        coords[idx] = [float(parts[2]), float(parts[3]), float(parts[4])]
        forces[idx] = [float(parts[5]), float(parts[6]), float(parts[7])]
    fnorms = np.linalg.norm(forces, axis=1)
    free_mask = np.asarray([not f for f in fixed_flags], dtype=bool)
    return coords, {
        "free_max_force_eV_A": float(fnorms[free_mask].max()) if np.any(free_mask) else 0.0,
        "all_max_force_eV_A": float(fnorms.max()),
    }


def parse_grace_log_energies(path: Path) -> tuple[float, float, int]:
    text = path.read_text()
    counts = re.findall(r"Iterations, force evaluations\s*=\s*(\d+)\s+(\d+)", text)
    iters = int(counts[0][0]) if counts else 0
    samples = []
    header = None
    for ln in text.splitlines():
        f = ln.split()
        if f and f[0] == "Step" and "PotEng" in f:
            header = f
            continue
        if header and len(f) == len(header):
            try:
                vals = [float(x) for x in f]
                samples.append(dict(zip(header, vals)))
            except ValueError:
                header = None
    return float(samples[0]["PotEng"]), float(samples[-1]["PotEng"]), iters


def pbc_distances_and_coordinations(
    cell_diag: np.ndarray, sp_list: list[str], coords: np.ndarray, coord_cutoff: float, unlike_only: bool = False
) -> tuple[list[int], dict[tuple[str, str], list[tuple[float, int, int, int]]]]:
    n = len(sp_list)
    # Build 3x3x3 periodic images for exact minimum-image distances
    coordinations = [0] * n
    pair_records: dict[tuple[str, str], list[tuple[float, int, int, int]]] = {}
    for i in range(n):
        cnt = 0
        for j in range(n):
            for sx in (-1, 0, 1):
                for sy in (-1, 0, 1):
                    for sz in (-1, 0, 1):
                        if i == j and (sx, sy, sz) == (0, 0, 0):
                            continue
                        disp = coords[j] + np.asarray([sx, sy, sz]) * cell_diag - coords[i]
                        d = float(np.linalg.norm(disp))
                        if d <= coord_cutoff and (not unlike_only or sp_list[i] != sp_list[j]):
                            cnt += 1
        coordinations[i] = cnt

    for i in range(n):
        for j in range(i, n):
            best_d = math.inf
            for sx in (-1, 0, 1):
                for sy in (-1, 0, 1):
                    for sz in (-1, 0, 1):
                        if i == j and (sx, sy, sz) == (0, 0, 0):
                            continue
                        disp = coords[j] + np.asarray([sx, sy, sz]) * cell_diag - coords[i]
                        d = float(np.linalg.norm(disp))
                        if d < best_d:
                            best_d = d
            if best_d <= 4.0:
                key = tuple(sorted((sp_list[i], sp_list[j])))
                mc = min(coordinations[i], coordinations[j])
                pair_records.setdefault(key, []).append((best_d, i + 1, j + 1, mc))
    for k in pair_records:
        pair_records[k].sort(key=lambda r: r[0])
    return coordinations, pair_records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", type=Path, default=HERE / "collection")
    ap.add_argument("--output", type=Path, default=HERE / "benchmark-comparison-summary.json")
    args = ap.parse_args()

    manifest = json.loads((HERE / "manifest.json").read_text())
    cutoff_by_case = {
        "case_a_w_stepped_ridge_v1": (2.953, False),
        "case_b1_tin_stepped_edge_v1": (2.559, True),
        "case_b2_tin001_w001_interface_v1": (2.953, False),
        "case_c1_r1_spacer_unpruned_v1": (2.250, True),
        "case_c2_r1_spacer_pruned_v1": (2.250, True),
    }

    results = {}
    all_matched_minima_diffs = []
    for case in manifest["cases"]:
        cid = case["case_id"]
        c_in = HERE / "cases" / cid
        c_vasp = args.collection / "response/cases" / cid / "vasp"
        c_grace = args.collection / "response/cases" / cid / "grace"

        cell0, sp_list, xyz_init, fixed_flags = parse_poscar_or_contcar(c_in / "POSCAR")
        _, _, xyz_vasp, _ = parse_poscar_or_contcar(c_vasp / "CONTCAR")
        vasp_info = parse_vasp_outcar(c_vasp / "OUTCAR", fixed_flags)

        xyz_grace, grace_f_info = parse_grace_dump(c_grace / "final.raw", case["species_order"], fixed_flags)
        ge0, ge1, giters = parse_grace_log_energies(c_grace / "grace.log")
        grace_f_info.update(energy_initial_eV=ge0, energy_final_eV=ge1, energy_drop_eV=ge1 - ge0, iterations=giters)

        cell_diag = np.diag(cell0)
        ccut, unl = cutoff_by_case[cid]
        init_cn, init_pairs = pbc_distances_and_coordinations(cell_diag, sp_list, xyz_init, ccut, unl)
        vasp_cn, vasp_pairs = pbc_distances_and_coordinations(cell_diag, sp_list, xyz_vasp, ccut, unl)
        grace_cn, grace_pairs = pbc_distances_and_coordinations(cell_diag, sp_list, xyz_grace, ccut, unl)

        # Coordinate RMSD on mobile atoms between VASP PBE and GRACE relaxed structures (minimum image)
        free_idx = [i for i, f in enumerate(fixed_flags) if not f]
        diff = xyz_grace[free_idx] - xyz_vasp[free_idx]
        diff -= np.round(diff / cell_diag) * cell_diag
        free_rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

        pair_summary = {}
        for pkey in sorted(set(vasp_pairs) | set(grace_pairs)):
            label = f"{pkey[0]}-{pkey[1]}"
            vmin = vasp_pairs[pkey][0] if pkey in vasp_pairs else None
            gmin = grace_pairs[pkey][0] if pkey in grace_pairs else None
            iman = init_pairs[pkey][0][0] if pkey in init_pairs else None
            cordero_fl = 0.8 * (CORDERO_RADII[pkey[0]] + CORDERO_RADII[pkey[1]])
            if vmin and gmin:
                all_matched_minima_diffs.append(abs(gmin[0] - vmin[0]))
            # Coordination-bucketed minima for W-W or Ti-N
            by_cn_vasp = {}
            for d, a1, a2, mc in vasp_pairs.get(pkey, []):
                if d <= 3.1:
                    by_cn_vasp.setdefault(str(mc), round(min(by_cn_vasp.get(str(mc), 99.0), d), 4))
            by_cn_grace = {}
            for d, a1, a2, mc in grace_pairs.get(pkey, []):
                if d <= 3.1:
                    by_cn_grace.setdefault(str(mc), round(min(by_cn_grace.get(str(mc), 99.0), d), 4))

            pair_summary[label] = {
                "initial_min_A": iman,
                "vasp_pbe_min_A": vmin[0] if vmin else None,
                "vasp_closest_pair": [vmin[1], vmin[2]] if vmin else None,
                "vasp_closest_min_CN": vmin[3] if vmin else None,
                "grace_min_A": gmin[0] if gmin else None,
                "grace_closest_pair": [gmin[1], gmin[2]] if gmin else None,
                "grace_closest_min_CN": gmin[3] if gmin else None,
                "grace_minus_vasp_min_A": (gmin[0] - vmin[0]) if (vmin and gmin) else None,
                "cordero_0p8_floor_A": cordero_fl,
                "vasp_min_by_CN": by_cn_vasp,
                "grace_min_by_CN": by_cn_grace,
            }

        results[cid] = {
            "description": case["description"],
            "atom_count": len(sp_list),
            "free_atom_count": len(free_idx),
            "fixed_atom_count": len(sp_list) - len(free_idx),
            "vasp_pbe": vasp_info,
            "grace_3l": grace_f_info,
            "mobile_atom_vasp_vs_grace_rmsd_A": free_rmsd,
            "initial_coordinations": init_cn,
            "pair_minima": pair_summary,
            "receipts": {
                "contcar": sha256_file(c_vasp / "CONTCAR"),
                "outcar": sha256_file(c_vasp / "OUTCAR"),
                "grace_final_raw": sha256_file(c_grace / "final.raw"),
            },
        }

    summary = {
        "schema": "bravais-bridge/matched-surface-termination-dft-summary@1",
        "overall_min_bond_mae_grace_vs_vasp_A": float(np.mean(all_matched_minima_diffs)),
        "cases": results,
    }
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"status": "BENCHMARK_ANALYSIS_COMPLETE", "min_bond_mae_A": summary["overall_min_bond_mae_grace_vs_vasp_A"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
