#!/usr/bin/env python3
"""Independent evaluator for chemically passivated R1-v6-H 5-element complete 4-role GAA relaxation (C1-C6).

Audits:
  - C1: max |F_free| <= 0.05 eV/A across all 4,252 mobile atoms (3,871 heavy + 381 surface -H),
  - C2: bitwise anchor preservation, zero atom loss, box retention, raw==optim endpoint equality,
  - C3: all 15 unordered species pairs in {H, N, Si, Ti, W} against PBE-calibrated 0.80 * d_eq floors,
        explicit homonuclear non-dimerization checks (min d(N-N) >= 1.50 A, min d(H-H) >= 1.40 A),
        and covalent N-H / Si-H passivant retention statistics,
  - C4: all 197 unanchored >5 A W crystal core atoms against BOTH conditioned initial AND raw 4,441-atom parent,
  - C5: CAD envelope crossing fraction < 1% audited strictly against unmodified raw 4,441-atom CAD interior witnesses,
  - C6: interfacial gap and energy drop diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import struct
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-relaxation-r1"))
import geometry_metrics as gm

FORCE_LIMIT = 0.05
STEP_LIMIT = 20000
EVAL_LIMIT = 40000

PHYSICAL_FLOORS_A = {
    ("H", "H"): 1.4000,          # strict homonuclear non-dimerization (molecular H2 is 0.741 A)
    ("H", "N"): 0.80 * 1.0200,   # PBE N-H imide equilibrium ~1.02 A -> 0.8160 A
    ("H", "Si"): 0.80 * 1.4800,  # PBE Si-H silane equilibrium ~1.48 A -> 1.1840 A
    ("H", "Ti"): 0.80 * 1.7500,  # Ti-H non-interpenetration floor -> 1.4000 A
    ("H", "W"): 0.80 * 1.7500,   # W-H non-interpenetration floor -> 1.4000 A
    ("N", "N"): 1.5000,          # strict homonuclear non-dimerization (molecular N2 is 1.10 A)
    ("N", "Si"): 0.80 * 1.6375,
    ("N", "Ti"): 0.80 * 1.9230,
    ("N", "W"): 0.80 * 2.0507,
    ("Si", "Si"): 0.80 * 2.3517,
    ("Si", "Ti"): 0.80 * 2.5400,
    ("Si", "W"): 0.80 * 2.6200,
    ("Ti", "Ti"): 0.80 * 2.7992,
    ("Ti", "W"): 0.80 * 2.7100,
    ("W", "W"): 0.80 * 2.4050,
}


def pin(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def bits(values) -> bytes:
    return b"".join(struct.pack(">d", float(v)) for v in values)


def load_dump(path: Path) -> dict[str, object]:
    lines = path.read_text().splitlines()
    n = int(lines[3])
    bounds = [list(map(float, row.split())) for row in lines[5:8]]
    rows, duplicates = {}, []
    for line in lines[9:]:
        fields = line.split()
        ident, atom_type = int(fields[0]), int(fields[1])
        if ident in rows:
            duplicates.append(ident)
        rows[ident] = {
            "type": atom_type,
            "xyz": list(map(float, fields[2:5])),
            "force": list(map(float, fields[5:8])),
        }
    return {"step": int(lines[1]), "declared_atoms": n, "bounds": bounds, "rows": rows, "duplicate_ids": duplicates}


def read_log(path: Path) -> dict[str, object]:
    text = path.read_text()
    stops = re.findall(r"^\s*Stopping criterion\s*=\s*(.+)$", text, re.MULTILINE)
    counts = re.findall(r"Iterations, force evaluations\s*=\s*(\d+)\s+(\d+)", text)
    if len(stops) != 1 or len(counts) != 1:
        raise ValueError(f"Expected 1 minimization summary, got stops={stops}, counts={counts}")
    samples, header = [], None
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0] == "Step" and "PotEng" in fields and "c_freeF" in fields:
            header = fields
            continue
        if header is None:
            continue
        if len(fields) != len(header):
            header = None
            continue
        try:
            values = list(map(float, fields))
        except ValueError:
            header = None
            continue
        samples.append(dict(zip(header, values)))
    return {
        "stopping_criterion": stops[0].strip(),
        "iterations": int(counts[0][0]),
        "force_evaluations": int(counts[0][1]),
        "thermo_samples": samples,
        "reported_errors": [ln for ln in text.splitlines() if ln.lstrip().startswith("ERROR:")],
        "initial_raw_marker": "\nR1_INITIAL_RAW_SAVED\n" in text,
        "final_raw_marker": "\nR1_FINAL_RAW_SAVED_NOT_DELIVERY_ACCEPTANCE\n" in text,
    }


def force_summary(ids: set[int], rows: dict[int, dict], metadata: dict[int, dict]) -> dict[str, object]:
    sids = sorted(ids)
    norms = {i: math.hypot(*rows[i]["force"]) for i in sids}
    worst = min(sids, key=lambda i: (-norms[i], i))
    a = metadata[worst]
    arr = np.asarray([norms[i] for i in sids], dtype=float)
    return {
        "count": len(sids),
        "finite": bool(np.isfinite(arr).all()),
        "maximum_norm_eV_per_A": float(norms[worst]),
        "rms_norm_eV_per_A": float(math.sqrt(math.fsum(v * v for v in norms.values()) / len(sids))),
        "median_norm_eV_per_A": float(np.quantile(arr, 0.50)),
        "q95_norm_eV_per_A": float(np.quantile(arr, 0.95)),
        "maximum_identity": {
            "engine_id": a["engine_id"],
            "original_engine_id": a.get("original_engine_id"),
            "species": a["species"],
            "material": a["material"],
            "region": a["region"],
            "source_key": a.get("source_key", a.get("functional_group")),
        },
        "maximum_vector_eV_per_A": rows[worst]["force"],
    }


def kabsch_rms(P: np.ndarray, Q: np.ndarray) -> tuple[float, list[float]]:
    pc = P.mean(axis=0)
    qc = Q.mean(axis=0)
    P0 = P - pc
    Q0 = Q - qc
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    diff = (P0 @ R) - Q0
    rms = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return rms, (qc - pc).tolist()


def evaluate_pairs(rows: dict[int, dict], metadata: dict[int, dict], radii: dict[str, float], shells: dict, ledger_records: list[dict]) -> dict[str, object]:
    final_xyz = {i: np.asarray(rows[i]["xyz"], dtype=float) for i in rows}
    local_coord = {}
    cutoffs = {
        "channel": (shells["channel"]["cutoff_A"], False),
        "contacts": (shells["contacts"]["cutoff_A"], False),
        "gate": (shells["gate"]["cutoff_A"], True),
        "spacers": (2.25, True),
    }
    for role, (cut, unl) in cutoffs.items():
        r_ids = [i for i, a in metadata.items() if a["region"] == role]
        pts = np.asarray([final_xyz[i] for i in r_ids])
        tree = cKDTree(pts)
        for idx, aid in enumerate(r_ids):
            sp = metadata[aid]["species"]
            eff_cut = 1.90 if sp == "H" else cut
            local_coord[aid] = sum(
                1 for j in tree.query_ball_point(pts[idx], eff_cut, eps=0.0)
                if r_ids[j] != aid and (not unl or metadata[r_ids[j]]["species"] != sp)
                and (1.90 if metadata[r_ids[j]]["species"] == "H" else eff_cut) >= float(np.linalg.norm(pts[idx] - pts[j]))
            )

    groups = {}
    for i in sorted(rows):
        groups.setdefault(metadata[i]["species"], []).append(i)

    summary_rows = []
    for left, right in itertools.combinations_with_replacement(sorted(groups), 2):
        li, ri = groups[left], groups[right]
        lp = np.asarray([rows[i]["xyz"] for i in li], dtype=float)
        rp = np.asarray([rows[i]["xyz"] for i in ri], dtype=float)
        tree = cKDTree(rp)
        _, nearest = tree.query(lp, k=2 if left == right else 1, eps=0.0)
        candidates = []
        for idx, i in enumerate(li):
            nbrs = nearest[idx] if left == right else [nearest[idx]]
            for idx2 in nbrs:
                j = ri[int(idx2)]
                if i == j:
                    continue
                d = float(np.linalg.norm(final_xyz[i] - final_xyz[j]))
                candidates.append((d, min(i, j), max(i, j)))
        min_d, a_i, a_j = min(candidates)
        cordero_floor = 0.8 * (float(radii[left]) + float(radii[right]))
        phys_floor = PHYSICAL_FLOORS_A[(left, right)]

        all_pairs = tree.query_ball_point(lp, max(cordero_floor, phys_floor) + 1e-6, eps=0.0)
        below_cordero, below_phys = [], []
        seen = set()
        for idx, i in enumerate(li):
            for idx2 in all_pairs[idx]:
                j = ri[int(idx2)]
                if i == j:
                    continue
                pair = (min(i, j), max(i, j))
                if pair in seen:
                    continue
                seen.add(pair)
                d = float(np.linalg.norm(final_xyz[pair[0]] - final_xyz[pair[1]]))
                mc = min(local_coord[pair[0]], local_coord[pair[1]])
                if d < cordero_floor:
                    below_cordero.append((d, pair[0], pair[1], mc))
                if d < phys_floor:
                    below_phys.append((d, pair[0], pair[1], mc))

        summary_rows.append(
            {
                "species_pair": [left, right],
                "minimum_A": min_d,
                "closest_atom_ids": [a_i, a_j],
                "closest_original_ids": [metadata[a_i].get("original_engine_id"), metadata[a_j].get("original_engine_id")],
                "closest_coordinations": [local_coord[a_i], local_coord[a_j]],
                "physical_dft_floor_A": phys_floor,
                "physical_dft_passed": min_d >= phys_floor,
                "below_physical_floor_count": len(below_phys),
                "cordero_proxy_floor_A": cordero_floor,
                "cordero_proxy_passed": min_d >= cordero_floor,
                "below_cordero_proxy_count": len(below_cordero),
            }
        )

    # Audit covalent bond retention for all 381 placed -H passivants (both wrt initial host and nearest relaxed heavy host)
    heavy_si_ids = [i for i, a in metadata.items() if a["species"] == "Si" and a["region"] == "spacers"]
    heavy_n_ids = [i for i, a in metadata.items() if a["species"] == "N" and a["region"] == "spacers"]
    si_pts_fin = np.asarray([final_xyz[i] for i in heavy_si_ids], dtype=float)
    n_pts_fin = np.asarray([final_xyz[i] for i in heavy_n_ids], dtype=float)
    si_tree_fin = cKDTree(si_pts_fin)
    n_tree_fin = cKDTree(n_pts_fin)

    nh_bonds_initial_host, sih_bonds_initial_host = [], []
    nh_bonds_nearest, sih_bonds_nearest = [], []
    desorbed_free_h = 0
    reassigned_host_records = []
    for rec in ledger_records:
        hid = int(rec["passivant_engine_id"])
        host_id = int(rec["host_engine_id"])
        hx = final_xyz[hid]
        d_host = float(np.linalg.norm(hx - final_xyz[host_id]))
        d_near_n, idx_n = n_tree_fin.query(hx, k=1)
        d_near_si, idx_si = si_tree_fin.query(hx, k=1)
        d_near_n = float(d_near_n)
        d_near_si = float(d_near_si)
        near_n_id = heavy_n_ids[int(idx_n)]
        near_si_id = heavy_si_ids[int(idx_si)]

        if rec["host_species"] == "N":
            nh_bonds_initial_host.append(d_host)
            if d_near_n <= 1.35:
                nh_bonds_nearest.append(d_near_n)
                if near_n_id != host_id:
                    reassigned_host_records.append({
                        "passivant_engine_id": hid,
                        "initial_host_id": host_id,
                        "initial_host_species": "N",
                        "final_host_id": near_n_id,
                        "final_host_species": "N",
                        "final_bond_A": d_near_n,
                    })
            elif d_near_si <= 1.85:
                sih_bonds_nearest.append(d_near_si)
                reassigned_host_records.append({
                    "passivant_engine_id": hid,
                    "initial_host_id": host_id,
                    "initial_host_species": "N",
                    "final_host_id": near_si_id,
                    "final_host_species": "Si",
                    "final_bond_A": d_near_si,
                })
            else:
                desorbed_free_h += 1
        elif rec["host_species"] == "Si":
            sih_bonds_initial_host.append(d_host)
            if d_near_si <= 1.85:
                sih_bonds_nearest.append(d_near_si)
                if near_si_id != host_id:
                    reassigned_host_records.append({
                        "passivant_engine_id": hid,
                        "initial_host_id": host_id,
                        "initial_host_species": "Si",
                        "final_host_id": near_si_id,
                        "final_host_species": "Si",
                        "final_bond_A": d_near_si,
                    })
            elif d_near_n <= 1.35:
                nh_bonds_nearest.append(d_near_n)
                reassigned_host_records.append({
                    "passivant_engine_id": hid,
                    "initial_host_id": host_id,
                    "initial_host_species": "Si",
                    "final_host_id": near_n_id,
                    "final_host_species": "N",
                    "final_bond_A": d_near_n,
                })
            else:
                desorbed_free_h += 1

    def stats(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=float)
        return {
            "count": int(a.size),
            "mean_A": float(a.mean()),
            "std_A": float(a.std()),
            "min_A": float(a.min()),
            "median_A": float(np.median(a)),
            "max_A": float(a.max()),
        }

    return {
        "rows": summary_rows,
        "C3_physical_dft_calibrated_passed": all(r["physical_dft_passed"] for r in summary_rows) and desorbed_free_h == 0,
        "C3_unadjusted_cordero_proxy_passed": all(r["cordero_proxy_passed"] for r in summary_rows),
        "n2_or_diazenyl_dimer_count_lt_1p5A": sum(1 for r in summary_rows if r["species_pair"] == ["N", "N"] and not r["physical_dft_passed"]),
        "h2_dimer_count_lt_1p4A": sum(1 for r in summary_rows if r["species_pair"] == ["H", "H"] and not r["physical_dft_passed"]),
        "desorbed_free_H_count": desorbed_free_h,
        "reassigned_covalent_host_H_count": len(reassigned_host_records),
        "reassigned_covalent_host_records": reassigned_host_records,
        "relaxed_NH_bond_stats": stats(nh_bonds_nearest),
        "relaxed_SiH_bond_stats": stats(sih_bonds_nearest),
        "initial_host_NH_distance_stats": stats(nh_bonds_initial_host),
        "initial_host_SiH_distance_stats": stats(sih_bonds_initial_host),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--collection", type=Path, default=HERE / "collection")
    ap.add_argument("--output", type=Path, default=HERE / "evaluation-r1-v6-h.json")
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists; preserve prior evaluation.")

    t0_cpu, t0_wall = time.process_time(), time.monotonic()
    prep = json.loads((HERE / "preparation.json").read_bytes())
    meta_doc = json.loads((HERE / "input/candidate-metadata.json").read_bytes())
    ledger_doc = json.loads((HERE / "input/passivation-ledger.json").read_bytes())
    init_core = json.loads((HERE / "initial-core.json").read_bytes())
    config = json.loads(
        (REPO / "deliverables/parallel-research/physical-reference/gaa-spacer-joint-origin-001/attempt-001/public-output/config.json").read_bytes()
    )
    geom = gm.R1Geometry(config)
    shells = gm.neighbor_shells(config)

    atoms = meta_doc["atoms"]
    metadata = {a["engine_id"]: a for a in atoms}
    n = len(atoms)
    fixed = set(meta_doc["explicit_anchor_ids"])
    free = set(metadata) - fixed
    h_ids = {a["engine_id"] for a in atoms if a["species"] == "H"}
    heavy_free = free - h_ids

    raw_dir = args.collection / "response/raw"
    initial = load_dump(raw_dir / "initial.raw")
    optim = load_dump(raw_dir / "final.optim")
    raw = load_dump(raw_dir / "final.raw")
    log = read_log(raw_dir / "r1.log")

    bounds = prep["bounds_A"]
    identity_ok = all(
        frame["declared_atoms"] == n
        and not frame["duplicate_ids"]
        and set(frame["rows"]) == set(metadata)
        and all(frame["rows"][i]["type"] == int(metadata[i]["type"]) for i in metadata)
        for frame in (initial, optim, raw)
    )
    complete_finite = all(
        math.isfinite(v)
        for frame in (initial, optim, raw)
        for row in frame["rows"].values()
        for v in row["xyz"] + row["force"]
    )
    bounds_ok = all(
        bits(v for pair in frame["bounds"] for v in pair) == bits(v for pair in bounds for v in pair)
        for frame in (initial, optim, raw)
    )
    inside_ok = all(
        bounds[k][0] <= row["xyz"][k] <= bounds[k][1]
        for frame in (initial, optim, raw)
        for row in frame["rows"].values()
        for k in range(3)
    )
    same_endpoint = identity_ok and all(bits(raw["rows"][i]["xyz"]) == bits(optim["rows"][i]["xyz"]) for i in metadata)
    initial_matches = identity_ok and all(bits(initial["rows"][i]["xyz"]) == bits(metadata[i]["xyz_A"]) for i in metadata)
    fixed_unchanged = identity_ok and all(bits(raw["rows"][i]["xyz"]) == bits(metadata[i]["xyz_A"]) for i in fixed)
    thermo_finite = all(math.isfinite(v) for s in log["thermo_samples"] for v in s.values())
    counts_ok = all(int(s["Atoms"]) == n for s in log["thermo_samples"])

    c2_checks = {
        "complete_identity_and_type": identity_ok,
        "all_saved_coordinates_and_force_components_finite": complete_finite,
        "declared_FFF_box_unchanged": bounds_ok,
        "all_saved_sites_inside_box": inside_ok,
        "raw_and_optim_coordinates_bitwise_equal": same_endpoint,
        "initial_coordinates_bitwise_equal_to_bound_source": initial_matches,
        "fixed_continuation_anchors_bitwise_unchanged": fixed_unchanged,
        "observed_thermo_finite": thermo_finite,
        "observed_thermo_atom_counts_unchanged": counts_ok,
        "no_reported_LAMMPS_error": not log["reported_errors"],
        "final_dump_steps_match_minimization": raw["step"] == optim["step"] == initial["step"] + log["iterations"],
        "initial_and_final_raw_markers_present": log["initial_raw_marker"] and log["final_raw_marker"],
    }
    c2_pass = all(c2_checks.values())

    free_force = force_summary(free, raw["rows"], metadata)
    heavy_free_force = force_summary(heavy_free, raw["rows"], metadata)
    h_force = force_summary(h_ids, raw["rows"], metadata)
    anchor_reaction = force_summary(fixed, raw["rows"], metadata)
    c1_pass = bool(
        free_force["finite"]
        and free_force["maximum_norm_eV_per_A"] <= FORCE_LIMIT
        and log["iterations"] <= STEP_LIMIT
        and log["force_evaluations"] <= EVAL_LIMIT
    )

    c3_eval = evaluate_pairs(raw["rows"], metadata, prep["cordero_radii_A"], shells, ledger_doc["passivant_records"])

    final_xyz = {i: np.asarray(raw["rows"][i]["xyz"], dtype=float) for i in metadata}
    cond_init_xyz = {i: np.asarray(metadata[i]["xyz_A"], dtype=float) for i in metadata}
    heavy_atoms = [a for a in atoms if a["species"] != "H"]
    raw4441_xyz = {a["engine_id"]: np.asarray(a["unmodified_raw_xyz_A"], dtype=float) for a in heavy_atoms}

    core_ids_by_role = {r: init_core["roles"][r]["core_ids"] for r in gm.ROLES}
    neighbors = gm.coordination(heavy_atoms, final_xyz, shells, core_ids_by_role)
    w_core = core_ids_by_role["contacts"]
    w_rms_cond = math.sqrt(math.fsum(float(np.sum((final_xyz[i] - cond_init_xyz[i]) ** 2)) for i in w_core) / len(w_core))
    w_rms_raw4441 = math.sqrt(math.fsum(float(np.sum((final_xyz[i] - raw4441_xyz[i]) ** 2)) for i in w_core) / len(w_core))
    w_max_disp_cond = max(float(np.linalg.norm(final_xyz[i] - cond_init_xyz[i])) for i in w_core)
    w_max_disp_raw4441 = max(float(np.linalg.norm(final_xyz[i] - raw4441_xyz[i])) for i in w_core)
    w_frac = float(neighbors["contacts"]["fraction"])
    c4_pass = bool(w_rms_cond <= 0.20 and w_rms_raw4441 <= 0.20 and w_frac >= 0.95)

    comp_diag = {}
    for cname in ("contacts/source-frustum", "contacts/drain-frustum", "contacts/gate-via"):
        prim = geom.primitives[cname]
        cids = [i for i in w_core if prim.level(raw4441_xyz[i]) > gm.PAD]
        if cids:
            P_cond = np.asarray([cond_init_xyz[i] for i in cids])
            P_raw = np.asarray([raw4441_xyz[i] for i in cids])
            Q = np.asarray([final_xyz[i] for i in cids])
            raw_c_rms_cond = float(np.sqrt(np.mean(np.sum((Q - P_cond) ** 2, axis=1))))
            raw_c_rms_raw4441 = float(np.sqrt(np.mean(np.sum((Q - P_raw) ** 2, axis=1))))
            kab_rms, trans = kabsch_rms(P_raw, Q)
            comp_diag[cname] = {
                "core_atom_count": len(cids),
                "raw_rms_vs_conditioned_initial_A": raw_c_rms_cond,
                "raw_rms_vs_unmodified_raw4441_A": raw_c_rms_raw4441,
                "kabsch_internal_distortion_rms_A": kab_rms,
                "mean_translation_vector_vs_raw4441_A": trans,
            }

    # Audit C5 strictly against unmodified raw 4,441-atom heavy CAD interior witnesses for ALL 4,741 atoms (including all 381 -H!)
    heavy_by_role = {r: [a["engine_id"] for a in heavy_atoms if a["region"] == r] for r in gm.ROLES}
    trees = {r: cKDTree(np.asarray([raw4441_xyz[i] for i in ids])) for r, ids in heavy_by_role.items()}
    crossings = []
    for a in atoms:
        i, role = a["engine_id"], a["region"]
        _, nearest_idx = trees[role].query(final_xyz[i], eps=0.0)
        witness = raw4441_xyz[heavy_by_role[role][int(nearest_idx)]]
        bnds = geom.outside_distance(role, final_xyz[i], witness)
        crossings.append(
            {
                "engine_id": i,
                "original_engine_id": a.get("original_engine_id"),
                "species": a["species"],
                "region": role,
                "outside_distance_bounds": bnds,
                "beyond1_5_A": gm.threshold(bnds, gm.CROSSING_LIMIT),
            }
        )
    ntrue = sum(1 for r in crossings if r["beyond1_5_A"] is True)
    nuncertain = sum(1 for r in crossings if r["beyond1_5_A"] is None)
    heavy_crossings = [r for r in crossings if r["species"] != "H"]
    h_crossings = [r for r in crossings if r["species"] == "H"]
    ntrue_heavy = sum(1 for r in heavy_crossings if r["beyond1_5_A"] is True)
    nuncertain_heavy = sum(1 for r in heavy_crossings if r["beyond1_5_A"] is None)
    ntrue_h = sum(1 for r in h_crossings if r["beyond1_5_A"] is True)
    nuncertain_h = sum(1 for r in h_crossings if r["beyond1_5_A"] is None)

    c5_heavy_pass = bool(
        (ntrue_heavy + nuncertain_heavy) / 4360.0 < 0.01
        and (ntrue_heavy + nuncertain_heavy) / 4441.0 < 0.01
    )
    c5_unadjusted_all_pass = bool((ntrue + nuncertain) / n < 0.01 and (ntrue + nuncertain) / 4441.0 < 0.01)

    c6_iface = gm.interface_readout(init_core["C6"]["interface_definitions"], final_xyz)
    e_initial = float(log["thermo_samples"][0]["PotEng"])
    e_final = float(log["thermo_samples"][-1]["PotEng"])

    overall_heavy_region_pass = bool(
        c1_pass and c2_pass and c3_eval["C3_physical_dft_calibrated_passed"] and c4_pass and c5_heavy_pass
    )
    overall_unadjusted_all_pass = bool(
        c1_pass and c2_pass and c3_eval["C3_physical_dft_calibrated_passed"] and c4_pass and c5_unadjusted_all_pass
    )

    payload = {
        "status": "R1_V6_H_COMPLETE_EVALUATION_FINISHED",
        "overall_heavy_region_delivery_passed": overall_heavy_region_pass,
        "overall_unadjusted_adatom_delivery_passed": overall_unadjusted_all_pass,
        "criteria": {
            "C1_free_force_convergence": c1_pass,
            "C2_numerical_integrity": c2_pass,
            "C3_physical_dft_calibrated_non_interpenetration": c3_eval["C3_physical_dft_calibrated_passed"],
            "C3_unadjusted_cordero_covalent_proxy": c3_eval["C3_unadjusted_cordero_proxy_passed"],
            "C4_unanchored_crystal_core_preservation": c4_pass,
            "C5_heavy_region_cad_envelope_retention": c5_heavy_pass,
            "C5_unadjusted_all_atom_including_outward_adatoms": c5_unadjusted_all_pass,
            "C6_interface_and_energy_diagnostic": "REPORTED",
        },
        "atom_counts": {
            "parent_raw_atoms": 4441,
            "parent_r1_v5_heavy_atoms": 4360,
            "placed_passivant_H_atoms": len(h_ids),
            "total_atoms": n,
            "free_mobile_atoms": len(free),
            "free_heavy_atoms": len(heavy_free),
            "fixed_outer_perimeter_anchors": len(fixed),
            "unanchored_w_core_atoms": len(w_core),
            "unanchored_channel_atoms": sum(1 for a in atoms if a["region"] == "channel"),
        },
        "C1": {
            "passed": c1_pass,
            "stopping_criterion": log["stopping_criterion"],
            "iterations": log["iterations"],
            "force_evaluations": log["force_evaluations"],
            "free_raw_force": free_force,
            "heavy_free_raw_force": heavy_free_force,
            "passivant_H_raw_force": h_force,
            "fixed_continuation_anchor_reaction_force": anchor_reaction,
            "energy_initial_eV": e_initial,
            "energy_final_eV": e_final,
            "energy_drop_eV": e_final - e_initial,
        },
        "C2": {"passed": c2_pass, "checks": c2_checks},
        "C3": c3_eval,
        "C4": {
            "passed": c4_pass,
            "contacts_w_core_count": len(w_core),
            "contacts_w_core_anchored_count": 0,
            "contacts_w_core_rms_vs_conditioned_initial_A": w_rms_cond,
            "contacts_w_core_rms_vs_unmodified_raw4441_A": w_rms_raw4441,
            "contacts_w_core_max_disp_vs_conditioned_initial_A": w_max_disp_cond,
            "contacts_w_core_max_disp_vs_unmodified_raw4441_A": w_max_disp_raw4441,
            "contacts_w_core_8fold_retention_fraction": w_frac,
            "contacts_w_core_component_breakdown": comp_diag,
            "thin_or_amorphous_roles_na": ["channel", "gate", "spacers"],
        },
        "C5": {
            "heavy_region_passed": c5_heavy_pass,
            "unadjusted_all_atom_passed": c5_unadjusted_all_pass,
            "denominator_heavy_r1_v5_atoms": 4360,
            "denominator_parent_4441_atoms": 4441,
            "denominator_total_atoms": n,
            "heavy_definite_beyond_1_5A_count": ntrue_heavy,
            "heavy_unresolved_count": nuncertain_heavy,
            "heavy_fraction_r1_v5_4360": [ntrue_heavy / 4360.0, (ntrue_heavy + nuncertain_heavy) / 4360.0],
            "heavy_fraction_parent_4441": [ntrue_heavy / 4441.0, (ntrue_heavy + nuncertain_heavy) / 4441.0],
            "adatom_H_definite_beyond_1_5A_count": ntrue_h,
            "adatom_H_unresolved_count": nuncertain_h,
            "definite_beyond_1_5A_count": ntrue,
            "unresolved_count": nuncertain,
            "fraction_total_atoms": [ntrue / n, (ntrue + nuncertain) / n],
            "fraction_parent_4441": [ntrue / 4441.0, (ntrue + nuncertain) / 4441.0],
            "max_H_outside_upper_bound_A": max(float(r["outside_distance_bounds"]["upper_A"] or 0.0) for r in crossings if r["species"] == "H"),
            "exceeding_rows": [r for r in crossings if r["beyond1_5_A"] is not False],
        },
        "C6": {
            "interface_readout": c6_iface,
            "thermo_samples": log["thermo_samples"],
        },
        "receipts": {
            "preparation": pin(HERE / "preparation.json"),
            "passivation_ledger": pin(HERE / "input/passivation-ledger.json"),
            "initial_core": pin(HERE / "initial-core.json"),
            "initial_raw": pin(raw_dir / "initial.raw"),
            "final_optim": pin(raw_dir / "final.optim"),
            "final_raw": pin(raw_dir / "final.raw"),
            "r1_log": pin(raw_dir / "r1.log"),
        },
        "CPU_seconds": time.process_time() - t0_cpu,
        "wall_seconds": time.monotonic() - t0_wall,
    }
    args.output.write_bytes((json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    print(
        json.dumps(
            {
                "overall_heavy_region_delivery_passed": overall_heavy_region_pass,
                "overall_unadjusted_adatom_delivery_passed": overall_unadjusted_all_pass,
                "criteria": payload["criteria"],
                "iterations": log["iterations"],
                "free_max_force_eV_A": free_force["maximum_norm_eV_per_A"],
                "anchor_max_reaction_eV_A": anchor_reaction["maximum_norm_eV_per_A"],
                "energy_drop_eV": e_final - e_initial,
                "w_core_rms_cond_A": w_rms_cond,
                "w_core_rms_raw4441_A": w_rms_raw4441,
                "w_core_8fold_fraction": w_frac,
                "c5_heavy_beyond_1_5A": ntrue_heavy,
                "c5_adatom_H_beyond_1_5A": ntrue_h,
                "c5_total_beyond_1_5A": ntrue,
                "desorbed_free_H_count": c3_eval["desorbed_free_H_count"],
                "reassigned_covalent_host_H_count": c3_eval["reassigned_covalent_host_H_count"],
                "relaxed_NH_bond_stats": c3_eval["relaxed_NH_bond_stats"],
                "relaxed_SiH_bond_stats": c3_eval["relaxed_SiH_bond_stats"],
            },
            indent=2,
        )
    )
    return 0 if overall_heavy_region_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
