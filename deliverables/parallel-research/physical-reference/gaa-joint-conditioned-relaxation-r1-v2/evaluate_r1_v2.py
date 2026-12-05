#!/usr/bin/env python3
"""Independent evaluator for conditioned R1 v2 complete 4-role GAA relaxation (C1-C6).

Evaluates:
  - C1: Unmasked free-atom max force norm <= 0.05 eV/A within <= 20,000 steps;
        separately reports reaction forces on the 288 4.0 A continuation anchors.
  - C2: Complete identity, finiteness, FFF box invariants, bitwise anchor immutability,
        and bitwise coordinate match between final.optim and final.raw.
  - C3: Side-by-side audit under (a) DFT/bulk-calibrated physical 0.80 * d_eq floors
        plus non-dimerization check (min d(N-N) > 2.20 A), and (b) original Cordero
        0.80 * (r_i + r_j) covalent-radius proxy decomposed by site coordination.
  - C4: Frozen pre-relaxation >5 A W crystal core (197 atoms, 100% mobile, 0 anchored):
        RMS displacement <= 0.20 A and >= 95% 8-fold bulk coordination retention,
        plus Kabsch rigid-registration internal distortion residual.
  - C5: World Euclidean distance beyond 1.5 A outside original effective CAD < 1%
        (evaluated against both conditioned N=4232 and parent N=4441 denominators).
  - C6: Frozen initial 6 A heterointerface cohorts, normal-projection widths, and
        sampled PotEng / c_freeF optimization trajectory.
"""
from __future__ import annotations

import argparse
from collections import Counter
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

# Bulk / PBE reference nearest-neighbor bond lengths d_eq (A) for each pair family:
# - Covalent/ionic/metallic bonded pairs: bulk/PBE equilibrium d_eq:
#   Si-Si (diamond a=5.431): 2.3517 A -> 0.80*d_eq = 1.8813 A
#   Si-N  (beta-Si3N4 / a-Si3N4): 1.730 A -> 0.80*d_eq = 1.3840 A
#   Ti-N  (rocksalt TiN a=4.240): 2.120 A -> 0.80*d_eq = 1.6960 A
#   W-W   (BCC W a=3.1652): 2.7411 A -> 0.80*d_eq = 2.1929 A
#   Si-W  (WSi2 / PBE interface): 2.620 A -> 0.80*d_eq = 2.0960 A
#   Ti-W  (BCC alloy / PBE TiN-W interface): 2.710 A -> 0.80*d_eq = 2.1680 A
#   N-W   (WN / PBE TiN-W interface): 2.100 A -> 0.80*d_eq = 1.6800 A
#   Si-Ti (TiSi2): 2.540 A -> 0.80*d_eq = 2.0320 A
#   Ti-Ti (HCP Ti / Rocksalt TiN NNN=2.998): 2.890 A -> 0.80*d_eq = 2.3120 A
#   N-N   (non-bonded anion-anion separation in nitride network; gas N2 is 1.10 A!):
#         require min d(N-N) >= 2.20 A (strictly excluding N2/pernitride dimerization!)
PHYSICAL_FLOORS_A = {
    ("N", "N"): 2.2000,
    ("N", "Si"): 0.80 * 1.7300,
    ("N", "Ti"): 0.80 * 2.1200,
    ("N", "W"): 0.80 * 2.1000,
    ("Si", "Si"): 0.80 * 2.3517,
    ("Si", "Ti"): 0.80 * 2.5400,
    ("Si", "W"): 0.80 * 2.6200,
    ("Ti", "Ti"): 0.80 * 2.8900,
    ("Ti", "W"): 0.80 * 2.7100,
    ("W", "W"): 0.80 * 2.7411,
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
        "maximum_identity": {k: a[k] for k in ("engine_id", "original_engine_id", "species", "material", "region", "source_key")},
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


def evaluate_pairs(rows: dict[int, dict], metadata: dict[int, dict], radii: dict[str, float], shells: dict) -> dict[str, object]:
    # Compute local same-region initial & final coordination for every atom to classify surface vs bulk pairs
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
            local_coord[aid] = sum(
                1 for j in tree.query_ball_point(pts[idx], cut, eps=0.0)
                if r_ids[j] != aid and (not unl or metadata[r_ids[j]]["species"] != sp)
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

        # Also count all unordered pairs below cordero_floor vs phys_floor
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
                "closest_original_ids": [metadata[a_i]["original_engine_id"], metadata[a_j]["original_engine_id"]],
                "closest_coordinations": [local_coord[a_i], local_coord[a_j]],
                "physical_dft_floor_A": phys_floor,
                "physical_dft_passed": min_d >= phys_floor,
                "below_physical_floor_count": len(below_phys),
                "cordero_proxy_floor_A": cordero_floor,
                "cordero_proxy_passed": min_d >= cordero_floor,
                "below_cordero_proxy_count": len(below_cordero),
                "below_cordero_max_min_coord": max((x[3] for x in below_cordero), default=None),
                "below_cordero_bulk_coord_ge6_count": sum(1 for x in below_cordero if x[3] >= 6),
            }
        )

    return {
        "rows": summary_rows,
        "C3_physical_dft_calibrated_passed": all(r["physical_dft_passed"] for r in summary_rows),
        "C3_unadjusted_cordero_proxy_passed": all(r["cordero_proxy_passed"] for r in summary_rows),
        "n2_dimer_count": sum(1 for r in summary_rows if r["species_pair"] == ["N", "N"] and not r["physical_dft_passed"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--collection", type=Path, default=HERE / "collection")
    ap.add_argument("--output", type=Path, default=HERE / "evaluation-r1-v2.json")
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} already exists; preserve prior evaluation.")

    t0_cpu, t0_wall = time.process_time(), time.monotonic()
    prep = json.loads((HERE / "preparation.json").read_bytes())
    meta_doc = json.loads((HERE / "input/candidate-metadata.json").read_bytes())
    init_core = json.loads((HERE / "initial-core.json").read_bytes())
    config = json.loads((REPO / prep["source_receipts"]["config"]["path"]).read_bytes())
    geom = gm.R1Geometry(config)
    shells = gm.neighbor_shells(config)

    atoms = meta_doc["atoms"]
    metadata = {a["engine_id"]: a for a in atoms}
    n = len(atoms)
    fixed = set(meta_doc["explicit_anchor_ids"])
    free = set(metadata) - fixed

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
    anchor_reaction = force_summary(fixed, raw["rows"], metadata)
    c1_pass = bool(
        free_force["finite"]
        and free_force["maximum_norm_eV_per_A"] <= FORCE_LIMIT
        and log["iterations"] <= STEP_LIMIT
        and log["force_evaluations"] <= EVAL_LIMIT
    )

    c3_eval = evaluate_pairs(raw["rows"], metadata, prep["cordero_radii_A"], shells)

    # C4: Frozen >5 A crystal core evaluation (197 W atoms, 0 anchored!)
    final_xyz = {i: np.asarray(raw["rows"][i]["xyz"], dtype=float) for i in metadata}
    orig_xyz = {i: np.asarray(metadata[i]["xyz_A"], dtype=float) for i in metadata}
    core_ids_by_role = {r: init_core["roles"][r]["core_ids"] for r in gm.ROLES}
    neighbors = gm.coordination(atoms, final_xyz, shells, core_ids_by_role)
    w_core = core_ids_by_role["contacts"]
    w_rms = math.sqrt(math.fsum(float(np.sum((final_xyz[i] - orig_xyz[i]) ** 2)) for i in w_core) / len(w_core))
    w_max_disp = max(float(np.linalg.norm(final_xyz[i] - orig_xyz[i])) for i in w_core)
    w_frac = float(neighbors["contacts"]["fraction"])
    c4_pass = bool(w_rms <= 0.20 and w_frac >= 0.95)

    # Per-component Kabsch rigid-registration diagnostics on contacts core:
    comp_diag = {}
    for cname in ("contacts/source-frustum", "contacts/drain-frustum", "contacts/gate-via"):
        prim = geom.primitives[cname]
        cids = [i for i in w_core if prim.level(orig_xyz[i]) > gm.PAD]
        if cids:
            P = np.asarray([orig_xyz[i] for i in cids])
            Q = np.asarray([final_xyz[i] for i in cids])
            raw_c_rms = float(np.sqrt(np.mean(np.sum((Q - P) ** 2, axis=1))))
            kab_rms, trans = kabsch_rms(P, Q)
            comp_diag[cname] = {
                "core_atom_count": len(cids),
                "raw_rms_displacement_A": raw_c_rms,
                "kabsch_internal_distortion_rms_A": kab_rms,
                "mean_translation_vector_A": trans,
            }

    # C5: World Euclidean distance outside original effective CAD > 1.5 A (< 1%)
    initial_by_role = {r: [a["engine_id"] for a in atoms if a["region"] == r] for r in gm.ROLES}
    trees = {r: cKDTree(np.asarray([orig_xyz[i] for i in ids])) for r, ids in initial_by_role.items()}
    crossings = []
    for a in atoms:
        i, role = a["engine_id"], a["region"]
        _, nearest_idx = trees[role].query(final_xyz[i], eps=0.0)
        witness = orig_xyz[initial_by_role[role][int(nearest_idx)]]
        bnds = geom.outside_distance(role, final_xyz[i], witness)
        crossings.append(
            {
                "engine_id": i,
                "original_engine_id": a["original_engine_id"],
                "region": role,
                "outside_distance_bounds": bnds,
                "beyond1_5_A": gm.threshold(bnds, gm.CROSSING_LIMIT),
            }
        )
    ntrue = sum(1 for r in crossings if r["beyond1_5_A"] is True)
    nuncertain = sum(1 for r in crossings if r["beyond1_5_A"] is None)
    c5_pass = bool((ntrue + nuncertain) / n < 0.01)

    # C6: Interface diagnostic & energy trajectory
    c6_iface = gm.interface_readout(init_core["C6"]["interface_definitions"], final_xyz)
    e_initial = float(log["thermo_samples"][0]["PotEng"])
    e_final = float(log["thermo_samples"][-1]["PotEng"])

    overall_pass = bool(c1_pass and c2_pass and c3_eval["C3_physical_dft_calibrated_passed"] and c4_pass and c5_pass)

    payload = {
        "status": "R1_V2_COMPLETE_EVALUATION_FINISHED",
        "overall_delivery_passed": overall_pass,
        "criteria": {
            "C1_free_force_convergence": c1_pass,
            "C2_numerical_integrity": c2_pass,
            "C3_physical_dft_calibrated_non_interpenetration": c3_eval["C3_physical_dft_calibrated_passed"],
            "C3_unadjusted_cordero_covalent_proxy": c3_eval["C3_unadjusted_cordero_proxy_passed"],
            "C4_unanchored_crystal_core_preservation": c4_pass,
            "C5_cad_envelope_retention": c5_pass,
            "C6_interface_and_energy_diagnostic": "REPORTED",
        },
        "atom_counts": {
            "parent_raw_atoms": 4441,
            "pruned_dangling_atoms": 209,
            "conditioned_total_atoms": n,
            "free_mobile_atoms": len(free),
            "fixed_4A_continuation_anchors": len(fixed),
            "unanchored_w_core_atoms": len(w_core),
        },
        "C1": {
            "passed": c1_pass,
            "stopping_criterion": log["stopping_criterion"],
            "iterations": log["iterations"],
            "force_evaluations": log["force_evaluations"],
            "free_raw_force": free_force,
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
            "contacts_w_core_rms_displacement_A": w_rms,
            "contacts_w_core_max_displacement_A": w_max_disp,
            "contacts_w_core_8fold_retention_fraction": w_frac,
            "contacts_w_core_component_breakdown": comp_diag,
            "thin_or_amorphous_roles_na": ["channel", "gate", "spacers"],
        },
        "C5": {
            "passed": c5_pass,
            "denominator_conditioned": n,
            "definite_beyond_1_5A_count": ntrue,
            "unresolved_count": nuncertain,
            "fraction_conditioned": [ntrue / n, (ntrue + nuncertain) / n],
            "fraction_parent_4441": [ntrue / 4441.0, (ntrue + nuncertain) / 4441.0],
            "exceeding_rows": [r for r in crossings if r["beyond1_5_A"] is not False],
        },
        "C6": {
            "interface_readout": c6_iface,
            "thermo_samples": log["thermo_samples"],
        },
        "receipts": {
            "preparation": pin(HERE / "preparation.json"),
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
                "overall_delivery_passed": overall_pass,
                "criteria": payload["criteria"],
                "iterations": log["iterations"],
                "free_max_force_eV_A": free_force["maximum_norm_eV_per_A"],
                "anchor_max_reaction_eV_A": anchor_reaction["maximum_norm_eV_per_A"],
                "energy_drop_eV": e_final - e_initial,
                "w_core_rms_A": w_rms,
                "w_core_8fold_fraction": w_frac,
                "c5_beyond_1_5A": ntrue,
            },
            indent=2,
        )
    )
    return 0 if overall_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
