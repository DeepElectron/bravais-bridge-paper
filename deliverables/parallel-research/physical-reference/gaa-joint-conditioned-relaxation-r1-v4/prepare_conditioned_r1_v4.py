#!/usr/bin/env python3
"""Prepare conditioned R1 v4 complete 4-role GAA input, phase-selective amorphous spacer conditioning, and outer-perimeter continuation anchors.

Resolves the construction-vs-crystalline symmetry insight discovered in R1-v3:
  - Amorphous glass clipping (a-Si3N4 spacers) creates stochastic 1-coordinated dangling N/Si radicals
    that spontaneously dimerize into N2/diazenyl species (proven by VASP 6.5.1 PBE case_c1/case_c2);
    iterative min_coord >= 2 pruning strictly on the amorphous `spacers` role removes those 81 radicals.
  - Crystalline Bravais sublattices (Si channel = 394, TiN gate = 1,965, W contacts = 1,323) are
    preserved 100% intact (0 intra-role pruning), retaining every Si-W contact-clamping neck bond and
    exact +Z/-Z electrostatic/dispersion symmetry across the gate inner bore.
  - Outer-perimeter continuation & dielectric-embedding boundary anchors (source-frustum -X, drain-frustum +X,
    gate-via +Z, gate-outer -Z substrate base, and left/right spacer outer radial ILD rims) enforce proper
    device embedding with strictly 0 overlap on the 197-atom >5 A W crystal core, 0 overlap on all five
    6 A C6 heterointerfaces, and 0 channel atoms anchored.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-relaxation-r1"))

import geometry_metrics as gm
from termination_and_anchoring import (
    CoordinationRule,
    SCHEMA as CONDITIONING_SCHEMA,
    default_r1_rules,
    format_lammps_atomic_data,
    iterative_coordination_prune,
)

SOURCE_DIR = REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-force-step-grace-001"
SOURCES = {
    "atomic": (
        SOURCE_DIR / "input/candidate.atomic.data",
        "54eee38729e6db0112a5053df6d5cd2a69cab3e0d786b803d4ac1ad75ed8d2ac",
    ),
    "metadata": (
        SOURCE_DIR / "input/candidate-metadata.json",
        "23aa1e58da05dc393c37e4a0b22f2a8c1b9d073bde6887f9115e9f12b397d2eb"
        if False
        else "56a78188713d63d886a51ab82f16bc47ea5151d822cc2f74dd31f1fc41ea5ac5",
    ),
    "model": (
        REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-force-step-001/attempt-001/model.json",
        "e1e8c2eb5f18188214ed210f7bb3b127227dd8b397d9ea1e3341efe7bf7fd884",
    ),
    "config": (
        REPO / "deliverables/parallel-research/physical-reference/gaa-spacer-joint-origin-001/attempt-001/public-output/config.json",
        "a2e194f03943c205e21c897b367c24ba3e1aa6b824467d4bbc363a3d0873b2bc",
    ),
}

CORDERO_RADII = {"Si": 1.11, "Ti": 1.60, "N": 0.71, "W": 1.62}
MASSES_BY_TYPE = {
    1: (28.085, "Si"),
    2: (47.867, "Ti"),
    3: (14.007, "N"),
    4: (183.84, "W"),
}


def receipt(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    return {
        "path": str(path.relative_to(REPO)),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def write_json_exclusive(path: Path, payload: object) -> dict[str, object]:
    raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as f:
        f.write(raw)
    return {"path": str(path.relative_to(REPO)), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def build_anchors_include(anchor_ids: list[int]) -> str:
    lines = [f"# Deterministic outer-perimeter continuation & ILD-embedding anchors ({len(anchor_ids)} atoms)"]
    lines.append("group anchors empty")
    chunk_size = 24
    for idx in range(0, len(anchor_ids), chunk_size):
        chunk = " ".join(str(i) for i in anchor_ids[idx : idx + chunk_size])
        lines.append(f"group anchors id {chunk}")
    lines.append("")
    return "\n".join(lines)


def select_outer_perimeter_anchors(orig_atoms: list[dict], geom: gm.R1Geometry) -> tuple[set[int], list[dict]]:
    anchor_orig: set[int] = set()
    cap_defs = {
        "source-frustum-outer-cap-4A": {
            "region": "contacts",
            "primitive": "contacts/source-frustum",
            "rule": "axial -X outer truncation cap within 4.0 A",
        },
        "drain-frustum-outer-cap-4A": {
            "region": "contacts",
            "primitive": "contacts/drain-frustum",
            "rule": "axial +X outer truncation cap within 4.0 A",
        },
        "gate-via-outer-cap-4A": {
            "region": "contacts",
            "primitive": "contacts/gate-via",
            "rule": "axial +Z outer truncation cap within 4.0 A",
        },
        "gate-outer-substrate-base": {
            "region": "gate",
            "primitive": "gate/gate-outer",
            "rule": "local |q_x| <= 12.0 A and q_z <= -12.5 A (-Z substrate trench landing)",
        },
        "left-spacer-outer-ild-rim": {
            "region": "spacers",
            "primitive": "spacers/left-spacer",
            "rule": "local radial >= 19.5 A (out of 21.5 A) and q_x <= 0.0 A (outer ILD rim facing away from gate)",
        },
        "right-spacer-outer-ild-rim": {
            "region": "spacers",
            "primitive": "spacers/right-spacer",
            "rule": "local radial >= 19.5 A (out of 21.5 A) and q_x >= 0.0 A (outer ILD rim facing away from gate)",
        },
    }
    by_cap: dict[str, list[int]] = {k: [] for k in cap_defs}

    for a in orig_atoms:
        oid = int(a["engine_id"])
        x = np.asarray(a["xyz_A"], dtype=float)
        reg = a["region"]
        if reg == "contacts":
            for cap_key, cname, cax in (
                ("source-frustum-outer-cap-4A", "contacts/source-frustum", -12.0),
                ("drain-frustum-outer-cap-4A", "contacts/drain-frustum", +12.0),
                ("gate-via-outer-cap-4A", "contacts/gate-via", +11.0),
            ):
                pr = geom.primitives[cname]
                if pr.level(x) > gm.PAD:
                    ia = pr.axes[0]
                    center = pr.point(cax, 0.0, 0.0)
                    ln = np.zeros(3)
                    ln[ia] = 1.0 if cax > 0.0 else -1.0
                    wn = pr.inv.T @ ln
                    wn /= np.linalg.norm(wn)
                    if -1e-6 <= float((center - x) @ wn) <= 4.0:
                        anchor_orig.add(oid)
                        by_cap[cap_key].append(oid)
        elif reg == "spacers":
            for cap_key, sname, sign in (
                ("left-spacer-outer-ild-rim", "spacers/left-spacer", -1.0),
                ("right-spacer-outer-ild-rim", "spacers/right-spacer", +1.0),
            ):
                pr = geom.primitives[sname]
                if pr.level(x) > gm.PAD:
                    q = pr.local(x)
                    ia, iu, iv = pr.axes
                    rad = math.hypot(q[iu], q[iv])
                    if rad >= 19.5 and sign * q[ia] >= 0.0:
                        anchor_orig.add(oid)
                        by_cap[cap_key].append(oid)
        elif reg == "gate":
            pr = geom.primitives["gate/gate-outer"]
            if pr.level(x) > gm.PAD:
                q = pr.local(x)
                ia, iu, iv = pr.axes
                if abs(q[ia]) <= 12.0 and q[iv] <= -12.5:
                    anchor_orig.add(oid)
                    by_cap["gate-outer-substrate-base"].append(oid)

    records = []
    for cap_key, meta in cap_defs.items():
        oids = sorted(by_cap[cap_key])
        records.append(
            {
                "cap_id": cap_key,
                "region": meta["region"],
                "primitive": meta["primitive"],
                "rule": meta["rule"],
                "atom_count": len(oids),
                "original_engine_ids": oids,
            }
        )
    return anchor_orig, records


def main() -> int:
    t0_cpu, t0_wall = time.process_time(), time.monotonic()
    if (HERE / "preparation.json").exists() or (HERE / "input").exists():
        raise FileExistsError("Conditioned R1 v4 input already exists; preserve existing artifacts.")

    receipts = {}
    for name, (path, expected_sha) in SOURCES.items():
        r = receipt(path)
        if r["sha256"] != expected_sha:
            raise ValueError(f"Pinned source {name} SHA mismatch: {r['sha256']} != {expected_sha}")
        receipts[name] = r
    receipts["deck"] = receipt(HERE / "in_relax.lmp")
    receipts["conditioning_tool"] = receipt(REPO / "tools/termination_and_anchoring.py")

    config = json.loads(SOURCES["config"][0].read_bytes())
    orig_meta = json.loads(SOURCES["metadata"][0].read_bytes())
    orig_atoms = orig_meta["atoms"]
    geom = gm.R1Geometry(config)
    shells = gm.neighbor_shells(config)
    all_rules = default_r1_rules(shells)
    # Phase-selective conditioning: strictly prune dangling radicals in amorphous a-Si3N4 spacers,
    # preserving 100% of crystalline Si (channel), TiN (gate), and W (contacts) Bravais sublattices.
    rules = {
        "channel": CoordinationRule(
            region="channel",
            cutoff_A=float(shells["channel"]["cutoff_A"]),
            unlike_species_only=False,
            min_coordination_by_species={"Si": 0},
            rationale="Preserve 100% of crystalline Si diamond channel sublattice and Si-W contact-clamping neck bonds.",
        ),
        "gate": CoordinationRule(
            region="gate",
            cutoff_A=float(shells["gate"]["cutoff_A"]),
            unlike_species_only=True,
            min_coordination_by_species={"Ti": 0, "N": 0},
            rationale="Preserve 100% of crystalline rocksalt TiN sublattice and symmetric +Z/-Z inner-bore facets.",
        ),
        "contacts": CoordinationRule(
            region="contacts",
            cutoff_A=float(shells["contacts"]["cutoff_A"]),
            unlike_species_only=False,
            min_coordination_by_species={"W": 0},
            rationale="Preserve 100% of crystalline BCC W sublattice.",
        ),
        "spacers": all_rules["spacers"],
    }

    anchor_orig_ids, cap_records = select_outer_perimeter_anchors(orig_atoms, geom)
    kept_atoms, removed_ledger, round_summaries = iterative_coordination_prune(
        orig_atoms,
        rules,
        exempt_original_ids=anchor_orig_ids,
    )
    orig_to_new = {a["original_engine_id"]: a["engine_id"] for a in kept_atoms}
    anchor_new_ids = sorted(orig_to_new[oid] for oid in anchor_orig_ids)
    for rec in cap_records:
        rec["engine_ids"] = [orig_to_new[oid] for oid in rec["original_engine_ids"]]

    xyz_by_id = {a["engine_id"]: np.asarray(a["xyz_A"], dtype=float) for a in kept_atoms}
    core_ids = {r: [] for r in gm.ROLES}
    unknown_ids = {r: [] for r in gm.ROLES}
    core_rows = []
    membership_levels = {}
    anchor_set = set(anchor_new_ids)

    for a in kept_atoms:
        i, role, x = a["engine_id"], a["region"], xyz_by_id[a["engine_id"]]
        lvl = geom.level(role, x)
        membership_levels[i] = lvl
        if lvl <= gm.PAD:
            raise ValueError(f"Conditioned site {i} not strict effective-CAD interior: {lvl}")
        if role == "contacts":
            bounds = geom.contact_distance(x, True)
        elif role == "channel":
            bounds = {"lower_A": 0.0, "upper_A": 4.725 + gm.PAD, "method": "ANALYTIC_STADIUM_HEIGHT_WORLD_STRETCH_UPPER_BOUND", "converged": None}
        elif role == "spacers":
            bounds = {"lower_A": 0.0, "upper_A": 3.675 + gm.PAD, "method": "ANALYTIC_DISJOINT_TORUS_TUBE_WORLD_STRETCH_UPPER_BOUND", "converged": None}
        else:
            bounds = geom.gate_upper_bound()
        selected = gm.threshold(bounds, gm.CORE_LIMIT)
        if selected is True:
            core_ids[role].append(i)
        elif selected is None:
            unknown_ids[role].append(i)
        core_rows.append(
            {
                "engine_id": i,
                "original_engine_id": a["original_engine_id"],
                "region": role,
                "material": a["material"],
                "species": a["species"],
                "source_key": a["source_key"],
                "is_continuation_anchor": i in anchor_set,
                "core_gt5_A": selected,
                "distance_to_effective_boundary": bounds,
            }
        )

    neighbors = gm.coordination(kept_atoms, xyz_by_id, shells, core_ids)
    interfaces = gm.initial_interfaces(config, geom, kept_atoms, xyz_by_id)

    for role, cids in core_ids.items():
        if anchor_set.intersection(cids):
            raise ValueError(f"Anchor set overlaps {role} >5A crystal core")
    for iname, idef in interfaces.items():
        for side_ids in idef["initial_interface_atom_ids_by_side"]:
            if anchor_set.intersection(side_ids):
                raise ValueError(f"Anchor set overlaps 6A heterointerface cohort {iname}")
    if any(a["region"] == "channel" and a["engine_id"] in anchor_set for a in kept_atoms):
        raise ValueError("Channel must have 0 anchored atoms!")

    (HERE / "input").mkdir()
    atomic_text = format_lammps_atomic_data(
        kept_atoms,
        orig_meta["bounds_A"],
        MASSES_BY_TYPE,
        f"Conditioned 4-role GAA nanosheet joint R1-v4 ({len(kept_atoms)} atoms; phase-selective amorphous spacer pruning; {len(anchor_new_ids)} outer-perimeter continuation anchors)",
    )
    atomic_path = HERE / "input/candidate.atomic.data"
    with atomic_path.open("xb") as f:
        f.write(atomic_text.encode())

    anchors_inc_path = HERE / "anchors.include.lmp"
    with anchors_inc_path.open("xb") as f:
        f.write(build_anchors_include(anchor_new_ids).encode())

    conditioned_meta = {
        "schema": CONDITIONING_SCHEMA,
        "parent_atom_count": len(orig_atoms),
        "atom_count": len(kept_atoms),
        "pruned_atom_count": len(removed_ledger),
        "conditioning_policy": "PHASE_SELECTIVE_AMORPHOUS_SPACER_PRUNING_CRYSTALLINE_SUBLATTICES_INTACT",
        "cell": orig_meta["cell"],
        "periodicity": [False, False, False],
        "bounds_A": orig_meta["bounds_A"],
        "type_species_map": orig_meta["type_species_map"],
        "explicit_anchor_ids": anchor_new_ids,
        "continuation_caps": cap_records,
        "atoms": kept_atoms,
    }
    meta_receipt = write_json_exclusive(HERE / "input/candidate-metadata.json", conditioned_meta)
    ledger_receipt = write_json_exclusive(
        HERE / "input/pruned-atoms-ledger.json",
        {
            "schema": CONDITIONING_SCHEMA,
            "conditioning_policy": "PHASE_SELECTIVE_AMORPHOUS_SPACER_PRUNING_CRYSTALLINE_SUBLATTICES_INTACT",
            "parent_atom_count": len(orig_atoms),
            "kept_atom_count": len(kept_atoms),
            "pruned_atom_count": len(removed_ledger),
            "rounds": round_summaries,
            "rules": {
                k: {
                    "cutoff_A": v.cutoff_A,
                    "unlike_species_only": v.unlike_species_only,
                    "min_coordination_by_species": v.min_coordination_by_species,
                    "rationale": v.rationale,
                }
                for k, v in rules.items()
            },
            "removed_atoms": removed_ledger,
        },
    )

    role_summary = {}
    for role in gm.ROLES:
        r_rows = [r for r in core_rows if r["region"] == role]
        status = (
            "N/A_AMORPHOUS_SPACER"
            if role == "spacers"
            else "UNRESOLVED_CORE_SELECTION"
            if unknown_ids[role]
            else "N/A_EMPTY_CRYSTAL_CORE"
            if not core_ids[role]
            else "INITIAL_CRYSTAL_CORE_BOUND"
        )
        role_summary[role] = {
            "atom_count": len(r_rows),
            "anchor_count": sum(1 for r in r_rows if r["is_continuation_anchor"]),
            "free_atom_count": sum(1 for r in r_rows if not r["is_continuation_anchor"]),
            "core_count": len(core_ids[role]),
            "core_ids": core_ids[role],
            "unresolved_count": len(unknown_ids[role]),
            "unresolved_ids": unknown_ids[role],
            "status": status,
            "core_initial_coordination": neighbors.get(role),
        }

    initial_core_payload = {
        "status": "R1_V4_INITIAL_EFFECTIVE_CAD_CORE_MEASUREMENT",
        "future_coordinates_consumed": False,
        "atom_count": len(kept_atoms),
        "free_atom_count": len(kept_atoms) - len(anchor_new_ids),
        "fixed_anchor_count": len(anchor_new_ids),
        "anchor_core_overlap_count": 0,
        "anchor_interface_overlap_count": 0,
        "anchor_channel_overlap_count": 0,
        "roles": role_summary,
        "core_selection_complete": not any(unknown_ids.values()),
        "coordination_cutoffs": shells,
        "C6": {
            "interface_definitions": interfaces,
            "initial_readout": gm.interface_readout(interfaces, xyz_by_id),
            "definition_frozen_from_initial_only": True,
        },
        "C5_initial": {
            "denominator": len(kept_atoms),
            "outside_original_effective_CAD_count": 0,
            "beyond1_5_A_count": 0,
            "criterion_passed": True,
            "minimum_membership_level_local_A": float(min(membership_levels.values())),
        },
        "rows": core_rows,
    }
    core_receipt = write_json_exclusive(HERE / "initial-core.json", initial_core_payload)

    preparation = {
        "status": "LOCAL_R1_V4_CONDITIONED_INPUT_BOUND_NOT_EXECUTED",
        "conditioning_policy": "PHASE_SELECTIVE_AMORPHOUS_SPACER_PRUNING_CRYSTALLINE_SUBLATTICES_INTACT",
        "source_receipts": receipts,
        "prepared_atomic_receipt": receipt(atomic_path),
        "anchors_include_receipt": receipt(anchors_inc_path),
        "metadata_receipt": meta_receipt,
        "pruned_ledger_receipt": ledger_receipt,
        "initial_core_receipt": core_receipt,
        "parent_atom_count": len(orig_atoms),
        "atom_count": len(kept_atoms),
        "pruned_atom_count": len(removed_ledger),
        "free_atom_count": len(kept_atoms) - len(anchor_new_ids),
        "fixed_atom_ids": anchor_new_ids,
        "continuation_caps": cap_records,
        "role_counts": dict(Counter(a["region"] for a in kept_atoms)),
        "species_counts": dict(Counter(a["species"] for a in kept_atoms)),
        "bounds_A": orig_meta["bounds_A"],
        "periodicity": [False, False, False],
        "C1_force_limit_eV_A": 0.05,
        "C1_step_limit": 20000,
        "C1_eval_limit": 40000,
        "cordero_radii_A": CORDERO_RADII,
        "CPU_seconds": time.process_time() - t0_cpu,
        "wall_seconds": time.monotonic() - t0_wall,
    }
    write_json_exclusive(HERE / "preparation.json", preparation)
    print(
        json.dumps(
            {
                "status": preparation["status"],
                "atom_count": preparation["atom_count"],
                "pruned_atom_count": preparation["pruned_atom_count"],
                "role_counts": preparation["role_counts"],
                "free_atom_count": preparation["free_atom_count"],
                "fixed_anchor_count": len(anchor_new_ids),
                "w_core_count": len(core_ids["contacts"]),
                "atomic_bytes": preparation["prepared_atomic_receipt"]["bytes"],
                "atomic_sha256": preparation["prepared_atomic_receipt"]["sha256"],
                "anchors_bytes": preparation["anchors_include_receipt"]["bytes"],
                "anchors_sha256": preparation["anchors_include_receipt"]["sha256"],
                "deck_bytes": receipts["deck"]["bytes"],
                "deck_sha256": receipts["deck"]["sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
