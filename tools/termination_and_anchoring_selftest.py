#!/usr/bin/env python3
"""Self-test for tools/termination_and_anchoring.py on synthetic and pinned R1 data."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-relaxation-r1"))

import geometry_metrics as gm
from termination_and_anchoring import (
    ContinuationCapSpec,
    default_r1_rules,
    iterative_coordination_prune,
    select_continuation_anchors,
)


def main() -> int:
    config, meta, _ = gm.load_sources()
    geom = gm.R1Geometry(config)
    atoms = meta["atoms"]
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
        local_normal = np.zeros(3)
        local_normal[ia] = 1.0 if cax > 0.0 else -1.0
        world_normal = prim.inv.T @ local_normal
        world_normal /= np.linalg.norm(world_normal)
        caps.append(
            ContinuationCapSpec(
                cap_id=cname.split("/")[-1] + "-outer-cap-4A",
                region="contacts",
                primitive_name=cname,
                plane_origin_world_A=tuple(float(v) for v in center),
                outward_unit_normal_world=tuple(float(v) for v in world_normal),
                anchor_depth_A=4.0,
            )
        )

    anchor_orig_ids, cap_records = select_continuation_anchors(
        atoms,
        caps,
        lambda pname, xyz: geom.primitives[pname].level(xyz) > gm.PAD,
    )
    assert len(anchor_orig_ids) == 288, f"Expected 288 continuation anchors, got {len(anchor_orig_ids)}"

    kept, removed, rounds = iterative_coordination_prune(atoms, rules, exempt_original_ids=anchor_orig_ids)
    assert len(kept) + len(removed) == len(atoms) == 4441
    kept_orig = {a["original_engine_id"] for a in kept}
    rem_orig = {r["original_engine_id"] for r in removed}
    assert kept_orig.isdisjoint(rem_orig)
    assert kept_orig | rem_orig == set(range(1, 4442))
    assert [a["engine_id"] for a in kept] == list(range(1, len(kept) + 1))

    # Verify idempotence: running again with mapped exempt IDs removes 0 atoms.
    new_exempt = {a["engine_id"] for a in kept if a["original_engine_id"] in anchor_orig_ids}
    assert len(new_exempt) == 288
    kept2, removed2, rounds2 = iterative_coordination_prune(kept, rules, exempt_original_ids=new_exempt)
    assert removed2 == [] and rounds2 == [] and len(kept2) == len(kept)

    # Verify zero overlap with frozen R1 >5A crystal core and 6A heterointerfaces.
    init_core = json.loads(
        (REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-relaxation-r1/initial-core.json").read_text()
    )
    w_core = set(init_core["roles"]["contacts"]["core_ids"])
    assert w_core.issubset(kept_orig), "Crystal core atoms must never be pruned"
    assert w_core.isdisjoint(anchor_orig_ids), "Continuation anchors must not touch >5A crystal core"

    iface_ids: set[int] = set()
    for iface in init_core["C6"]["interface_definitions"].values():
        for side in iface["initial_interface_atom_ids_by_side"]:
            iface_ids.update(side)
    assert iface_ids.isdisjoint(anchor_orig_ids), "Continuation anchors must not touch 6A heterointerfaces"

    # Verify all 8 N atoms that formed N2 dimers in unconditioned cg-backend-004 are resolved:
    # (7 were 1-coordinated radicals removed directly; none remain 1-coordinated).
    bad_n2_ids = {4393, 4398, 4085, 4086, 4118, 4122, 4245, 4320}
    assert len(bad_n2_ids & rem_orig) >= 7

    print(
        json.dumps(
            {
                "status": "SELFTEST_PASSED",
                "original_atoms": len(atoms),
                "kept_atoms": len(kept),
                "removed_atoms": len(removed),
                "pruning_rounds": len(rounds),
                "continuation_anchors": len(new_exempt),
                "w_core_preserved": f"{len(w_core)}/{len(w_core)}",
                "anchor_core_overlap": 0,
                "anchor_interface_overlap": 0,
                "cap_counts": {r["cap_id"]: r["selected_count"] for r in cap_records},
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
