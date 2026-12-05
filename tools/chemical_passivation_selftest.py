#!/usr/bin/env python3
"""Deterministic regression self-test for tools/chemical_passivation.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-relaxation-r1"))

import geometry_metrics as gm
from chemical_passivation import (
    DEFAULT_ASI3N4_PASSIVATION_POLICY,
    passivate_cleaved_surface,
)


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
        # pr.level(x) > 0 inside primitive, so -grad/||grad|| points outward
        depth_A = max(0.0, lv / gn)
        outward = -grad / gn
        return depth_A, outward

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
    config = json.loads(
        (
            REPO
            / "deliverables/parallel-research/physical-reference/gaa-spacer-joint-origin-001/attempt-001/public-output/config.json"
        ).read_text()
    )
    geom = gm.R1Geometry(config)
    prep = json.loads(
        (
            REPO
            / "deliverables/parallel-research/physical-reference/gaa-joint-conditioned-relaxation-r1-v5/preparation.json"
        ).read_text()
    )
    meta = json.loads(
        (
            REPO
            / "deliverables/parallel-research/physical-reference/gaa-joint-conditioned-relaxation-r1-v5/input/candidate-metadata.json"
        ).read_text()
    )
    atoms = meta["atoms"]
    anchors = set(prep["fixed_atom_ids"])

    depth_fn, out_fn = make_spacer_surface_helpers(geom)
    combined1, ledger1, summary1 = passivate_cleaved_surface(
        atoms,
        DEFAULT_ASI3N4_PASSIVATION_POLICY,
        passivant_lammps_type=5,
        exempt_engine_ids=anchors,
        surface_depth_and_outward_normal_fn=depth_fn,
        max_outside_cad_A=1.35,
        outside_cad_distance_fn=out_fn,
    )
    combined2, ledger2, summary2 = passivate_cleaved_surface(
        atoms,
        DEFAULT_ASI3N4_PASSIVATION_POLICY,
        passivant_lammps_type=5,
        exempt_engine_ids=anchors,
        surface_depth_and_outward_normal_fn=depth_fn,
        max_outside_cad_A=1.35,
        outside_cad_distance_fn=out_fn,
    )

    assert combined1 == combined2 and ledger1 == ledger2 and summary1 == summary2, "Non-deterministic placement!"
    assert summary1["placed_passivant_count"] >= 280, f"Unexpectedly few passivants: {summary1}"
    assert summary1["min_hh_distance_A"] >= 1.65, f"H-H steric violation: {summary1}"
    assert summary1["min_h_nonhost_heavy_distance_A"] >= 1.85, f"H-heavy steric violation: {summary1}"
    assert summary1["max_passivant_outside_cad_A"] <= 1.35 + 1e-9, f"CAD envelope violation: {summary1}"
    assert [a["engine_id"] for a in combined1] == list(range(1, len(combined1) + 1))

    print(json.dumps({"status": "CHEMICAL_PASSIVATION_SELFTEST_PASSED", "summary": summary1}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
