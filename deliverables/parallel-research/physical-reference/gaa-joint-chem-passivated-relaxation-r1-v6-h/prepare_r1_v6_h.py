#!/usr/bin/env python3
"""Prepare chemically passivated 5-element complete 4-role GAA input (R1-v6-H).

Builds directly on the verified R1-v5 heavy-atom conditioned geometry (4,360 atoms,
489 outer continuation anchors, 0.168 A smooth contact-frustum registration) and
applies deterministic outward bond-cone chemical surface passivation (`-H`: `N-H` imide
1.020 A and `Si-H` silane 1.480 A) on CSG-cleaved a-Si3N4 spacer surfaces via
`tools/chemical_passivation.py`.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-relaxation-r1"))

import geometry_metrics as gm
from chemical_passivation import (
    DEFAULT_ASI3N4_PASSIVATION_POLICY,
    SCHEMA as PASSIVATION_SCHEMA,
    passivate_cleaved_surface,
)
from termination_and_anchoring import format_lammps_atomic_data

R1_V5_DIR = REPO / "deliverables/parallel-research/physical-reference/gaa-joint-conditioned-relaxation-r1-v5"

CORDERO_RADII = {"Si": 1.11, "Ti": 1.60, "N": 0.71, "W": 1.62, "H": 0.31}
MASSES_BY_TYPE = {
    1: (28.085, "Si"),
    2: (47.867, "Ti"),
    3: (14.007, "N"),
    4: (183.84, "W"),
    5: (1.0080, "H"),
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


def make_spacer_surface_helpers(geom: gm.R1Geometry):
    left_pr = geom.primitives["spacers/left-spacer"]
    right_pr = geom.primitives["spacers/right-spacer"]
    eps = 1.0e-4

    def surface_depth_and_outward_normal(x: np.ndarray) -> tuple[float, np.ndarray]:
        pr = left_pr if left_pr.level(x) >= right_pr.level(x) else right_pr
        lv = float(pr.level(x))
        grad = np.array(
            [
                (pr.level(x + eps * np.eye(3)[k]) - pr.level(x - eps * np.eye(3)[k])) / (2.0 * eps)
                for k in range(3)
            ],
            dtype=float,
        )
        gn = float(np.linalg.norm(grad))
        if gn < 1.0e-12:
            return 999.0, np.array([1.0, 0.0, 0.0], dtype=float)
        return max(0.0, lv / gn), -grad / gn

    def outside_cad_distance_A(x: np.ndarray) -> float:
        pr = left_pr if left_pr.level(x) >= right_pr.level(x) else right_pr
        lv = float(pr.level(x))
        if lv >= 0.0:
            return 0.0
        grad = np.array(
            [
                (pr.level(x + eps * np.eye(3)[k]) - pr.level(x - eps * np.eye(3)[k])) / (2.0 * eps)
                for k in range(3)
            ],
            dtype=float,
        )
        gn = float(np.linalg.norm(grad))
        return abs(lv) / max(gn, 1.0e-12)

    return surface_depth_and_outward_normal, outside_cad_distance_A


def main() -> int:
    t0_cpu, t0_wall = time.process_time(), time.monotonic()
    if (HERE / "preparation.json").exists() or (HERE / "input").exists():
        raise FileExistsError("R1-v6-H input already exists; preserve existing artifacts.")

    v5_prep = json.loads((R1_V5_DIR / "preparation.json").read_bytes())
    v5_meta = json.loads((R1_V5_DIR / "input/candidate-metadata.json").read_bytes())
    v5_core = json.loads((R1_V5_DIR / "initial-core.json").read_bytes())
    config = json.loads(
        (
            REPO
            / "deliverables/parallel-research/physical-reference/gaa-spacer-joint-origin-001/attempt-001/public-output/config.json"
        ).read_bytes()
    )

    geom = gm.R1Geometry(config)
    heavy_atoms = v5_meta["atoms"]
    anchor_ids = [int(i) for i in v5_prep["fixed_atom_ids"]]
    anchor_set = set(anchor_ids)

    depth_fn, out_fn = make_spacer_surface_helpers(geom)
    combined_atoms, pass_ledger, pass_summary = passivate_cleaved_surface(
        heavy_atoms,
        DEFAULT_ASI3N4_PASSIVATION_POLICY,
        passivant_lammps_type=5,
        exempt_engine_ids=anchor_set,
        surface_depth_and_outward_normal_fn=depth_fn,
        max_outside_cad_A=1.35,
        outside_cad_distance_A=out_fn if False else None,  # wait: pass via outside_cad_distance_fn below
    ) if False else passivate_cleaved_surface(
        heavy_atoms,
        DEFAULT_ASI3N4_PASSIVATION_POLICY,
        passivant_lammps_type=5,
        exempt_engine_ids=anchor_set,
        surface_depth_and_outward_normal_fn=depth_fn,
        max_outside_cad_A=1.35,
        outside_cad_distance_fn=out_fn,
    )

    # Expand FFF box by 2.0 A margin if needed so every H atom has >= 5 A margin from box walls
    all_xyz = np.asarray([a["xyz_A"] for a in combined_atoms], dtype=float)
    bounds_A = [list(map(float, row)) for row in v5_meta["bounds_A"]]
    for k in range(3):
        bounds_A[k][0] = min(bounds_A[k][0], float(np.floor(all_xyz[:, k].min() - 6.0)))
        bounds_A[k][1] = max(bounds_A[k][1], float(np.ceil(all_xyz[:, k].max() + 6.0)))

    (HERE / "input").mkdir()
    atomic_text = format_lammps_atomic_data(
        combined_atoms,
        bounds_A,
        MASSES_BY_TYPE,
        f"Chemically passivated 5-element 4-role GAA nanosheet joint R1-v6-H ({len(combined_atoms)} atoms: 4360 R1-v5 heavy + {pass_summary['placed_passivant_count']} surface -H; {len(anchor_ids)} outer anchors)",
    )
    atomic_path = HERE / "input/candidate.atomic.data"
    with atomic_path.open("xb") as f:
        f.write(atomic_text.encode())

    anchors_inc_path = HERE / "anchors.include.lmp"
    anchors_inc_path.write_bytes((R1_V5_DIR / "anchors.include.lmp").read_bytes())

    type_species_map = dict(v5_meta["type_species_map"])
    type_species_map["5"] = "H"

    meta_payload = {
        "schema": PASSIVATION_SCHEMA,
        "parent_r1_v5_atom_count": len(heavy_atoms),
        "raw_parent_atom_count": v5_meta["parent_atom_count"],
        "atom_count": len(combined_atoms),
        "placed_passivant_count": pass_summary["placed_passivant_count"],
        "conditioning_policy": "PHASE_SELECTIVE_PRUNING_PLUS_EXPLICIT_SIH_NH_SURFACE_PASSIVATION",
        "contact_registration": v5_meta["contact_registration"],
        "cell": v5_meta["cell"],
        "periodicity": [False, False, False],
        "bounds_A": bounds_A,
        "type_species_map": type_species_map,
        "explicit_anchor_ids": anchor_ids,
        "continuation_caps": v5_meta["continuation_caps"],
        "passivation_summary": pass_summary,
        "atoms": combined_atoms,
    }
    meta_receipt = write_json_exclusive(HERE / "input/candidate-metadata.json", meta_payload)
    ledger_receipt = write_json_exclusive(
        HERE / "input/passivation-ledger.json",
        {
            "schema": PASSIVATION_SCHEMA,
            "summary": pass_summary,
            "passivant_records": pass_ledger,
        },
    )

    # Carry forward initial-core.json with updated spacer counts so C4 & C6 use exact same frozen heavy cohorts
    core_payload = dict(v5_core)
    core_payload["status"] = "R1_V6_H_INITIAL_EFFECTIVE_CAD_CORE_MEASUREMENT"
    core_payload["atom_count"] = len(combined_atoms)
    core_payload["free_atom_count"] = len(combined_atoms) - len(anchor_ids)
    core_payload["roles"] = dict(v5_core["roles"])
    sp_role = dict(v5_core["roles"]["spacers"])
    sp_role["atom_count"] += pass_summary["placed_passivant_count"]
    sp_role["free_atom_count"] += pass_summary["placed_passivant_count"]
    core_payload["roles"]["spacers"] = sp_role
    core_receipt = write_json_exclusive(HERE / "initial-core.json", core_payload)

    source_receipts = {
        "r1_v5_preparation": receipt(R1_V5_DIR / "preparation.json"),
        "r1_v5_metadata": receipt(R1_V5_DIR / "input/candidate-metadata.json"),
        "r1_v5_initial_core": receipt(R1_V5_DIR / "initial-core.json"),
        "passivation_tool": receipt(REPO / "tools/chemical_passivation.py"),
        "deck": receipt(HERE / "in_relax.lmp"),
    }

    preparation = {
        "status": "LOCAL_R1_V6_H_CHEM_PASSIVATED_INPUT_BOUND_NOT_EXECUTED",
        "conditioning_policy": meta_payload["conditioning_policy"],
        "source_receipts": source_receipts,
        "prepared_atomic_receipt": receipt(atomic_path),
        "anchors_include_receipt": receipt(anchors_inc_path),
        "metadata_receipt": meta_receipt,
        "passivation_ledger_receipt": ledger_receipt,
        "initial_core_receipt": core_receipt,
        "parent_r1_v5_atom_count": len(heavy_atoms),
        "placed_passivant_count": pass_summary["placed_passivant_count"],
        "atom_count": len(combined_atoms),
        "free_atom_count": len(combined_atoms) - len(anchor_ids),
        "fixed_atom_ids": anchor_ids,
        "role_counts": dict(Counter(a["region"] for a in combined_atoms)),
        "species_counts": dict(Counter(a["species"] for a in combined_atoms)),
        "passivation_summary": pass_summary,
        "bounds_A": bounds_A,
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
                "placed_H": preparation["placed_passivant_count"],
                "species_counts": preparation["species_counts"],
                "free_atom_count": preparation["free_atom_count"],
                "atomic_receipt": preparation["prepared_atomic_receipt"],
                "anchors_receipt": preparation["anchors_include_receipt"],
                "deck_receipt": source_receipts["deck"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
