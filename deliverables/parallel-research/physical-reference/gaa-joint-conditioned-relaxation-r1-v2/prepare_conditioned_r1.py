#!/usr/bin/env python3
"""Prepare conditioned R1 v2 input, continuation anchors, and frozen pre-relaxation cores.

Applies tools/termination_and_anchoring.py to the pinned 4,441-atom R1 model:
  1. Explicit 4.0 A continuation cut-plane anchors on outer caps of
     contacts/source-frustum (-X), contacts/drain-frustum (+X), and
     contacts/gate-via (+Z) -> 288 W atoms (0 overlap with >5 A crystal core
     or any 6 A heterointerface cohort).
  2. Iterative post-clipping coordination pruning (channel Si>=2, spacers Si>=2
     and N>=2, gate Ti>=3 and N>=3, contacts W>=3 outside continuation plugs)
     -> 4,232 conditioned atoms (3,944 mobile + 288 anchored), 209 dangling/tip
     atoms audited in input/pruned-atoms-ledger.json.
  3. Freezes pre-relaxation effective-CAD core IDs (>5 A) and C6 interface cohorts
     in initial-core.json BEFORE any engine invocation.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-relaxation-r1"))

import geometry_metrics as gm
from termination_and_anchoring import (
    ContinuationCapSpec,
    SCHEMA as CONDITIONING_SCHEMA,
    default_r1_rules,
    format_lammps_atomic_data,
    iterative_coordination_prune,
    select_continuation_anchors,
)

SOURCE_DIR = REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-force-step-grace-001"
SOURCES = {
    "atomic": (
        SOURCE_DIR / "input/candidate.atomic.data",
        "54eee38729e6db0112a5053df6d5cd2a69cab3e0d786b803d4ac1ad75ed8d2ac",
    ),
    "metadata": (
        SOURCE_DIR / "input/candidate-metadata.json",
        "56a78188713d63d886a51ab82f16bc47ea5151d822cc2f74dd31f1fc41ea5ac5",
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
    lines = ["# Deterministic 4.0 A continuation cut-plane anchors (288 W atoms)"]
    lines.append("group anchors empty")
    chunk_size = 24
    for idx in range(0, len(anchor_ids), chunk_size):
        chunk = " ".join(str(i) for i in anchor_ids[idx : idx + chunk_size])
        lines.append(f"group anchors id {chunk}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    t0_cpu, t0_wall = time.process_time(), time.monotonic()
    if (HERE / "preparation.json").exists() or (HERE / "input").exists():
        raise FileExistsError("Conditioned R1 v2 input already exists; preserve existing artifacts.")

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
    rules = default_r1_rules(shells)

    caps: list[ContinuationCapSpec] = []
    for cname, cax in (
        ("contacts/source-frustum", -12.0),
        ("contacts/drain-frustum", +12.0),
        ("contacts/gate-via", +11.0),
    ):
        prim = geom.primitives[cname]
        ia = prim.axes[0]
        center = prim.point(cax, 0.0, 0.0)
        ln = np.zeros(3)
        ln[ia] = 1.0 if cax > 0.0 else -1.0
        wn = prim.inv.T @ ln
        wn /= np.linalg.norm(wn)
        caps.append(
            ContinuationCapSpec(
                cap_id=cname.split("/")[-1] + "-outer-cap-4A",
                region="contacts",
                primitive_name=cname,
                plane_origin_world_A=tuple(float(v) for v in center),
                outward_unit_normal_world=tuple(float(v) for v in wn),
                anchor_depth_A=4.0,
            )
        )

    anchor_orig_ids, cap_records = select_continuation_anchors(
        orig_atoms,
        caps,
        lambda pname, xyz: geom.primitives[pname].level(xyz) > gm.PAD,
    )
    kept_atoms, removed_ledger, round_summaries = iterative_coordination_prune(
        orig_atoms,
        rules,
        exempt_original_ids=anchor_orig_ids,
    )
    orig_to_new = {a["original_engine_id"]: a["engine_id"] for a in kept_atoms}
    anchor_new_ids = sorted(orig_to_new[oid] for oid in anchor_orig_ids)
    for rec in cap_records:
        rec["engine_ids"] = [orig_to_new[oid] for oid in rec["original_engine_ids"]]

    # Pre-compute and freeze effective-CAD crystal cores (>5 A) and C6 interfaces BEFORE engine execution.
    xyz_by_id = {a["engine_id"]: np.asarray(a["xyz_A"], dtype=float) for a in kept_atoms}
    core_ids = {r: [] for r in gm.ROLES}
    unknown_ids = {r: [] for r in gm.ROLES}
    core_rows = []
    membership_levels = {}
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
                "is_continuation_anchor": i in set(anchor_new_ids),
                "core_gt5_A": selected,
                "distance_to_effective_boundary": bounds,
            }
        )

    neighbors = gm.coordination(kept_atoms, xyz_by_id, shells, core_ids)
    interfaces = gm.initial_interfaces(config, geom, kept_atoms, xyz_by_id)

    # Hard scientific invariants: 0 core atoms anchored, 0 interface cohort atoms anchored!
    anchor_set = set(anchor_new_ids)
    for role, cids in core_ids.items():
        if anchor_set.intersection(cids):
            raise ValueError(f"Anchor set overlaps {role} >5A crystal core")
    for iname, idef in interfaces.items():
        for side_ids in idef["initial_interface_atom_ids_by_side"]:
            if anchor_set.intersection(side_ids):
                raise ValueError(f"Anchor set overlaps 6A heterointerface cohort {iname}")

    (HERE / "input").mkdir()
    atomic_text = format_lammps_atomic_data(
        kept_atoms,
        orig_meta["bounds_A"],
        MASSES_BY_TYPE,
        "Conditioned 4-role GAA nanosheet joint R1-v2 (4232 atoms; post-clipping coordination pruned; 288 4A continuation anchors)",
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
        "status": "R1_V2_INITIAL_EFFECTIVE_CAD_CORE_MEASUREMENT",
        "future_coordinates_consumed": False,
        "atom_count": len(kept_atoms),
        "free_atom_count": len(kept_atoms) - len(anchor_new_ids),
        "fixed_anchor_count": len(anchor_new_ids),
        "anchor_core_overlap_count": 0,
        "anchor_interface_overlap_count": 0,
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
        "status": "LOCAL_R1_V2_CONDITIONED_INPUT_BOUND_NOT_EXECUTED",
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
    prep_receipt = write_json_exclusive(HERE / "preparation.json", preparation)
    print(
        json.dumps(
            {
                "status": preparation["status"],
                "atom_count": preparation["atom_count"],
                "free_atom_count": preparation["free_atom_count"],
                "fixed_anchor_count": len(anchor_new_ids),
                "w_core_count": len(core_ids["contacts"]),
                "atomic_sha256": preparation["prepared_atomic_receipt"]["sha256"],
                "anchors_sha256": preparation["anchors_include_receipt"]["sha256"],
                "deck_sha256": receipts["deck"]["sha256"],
                "preparation_sha256": prep_receipt["sha256"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
