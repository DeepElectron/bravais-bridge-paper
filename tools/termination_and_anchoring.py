#!/usr/bin/env python3
"""Deterministic post-clipping termination conditioning and continuation-plane anchoring.

Resolves two systematic construction boundary artifacts left by raw CSG boolean
clipping of periodic/amorphous material templates:
  1. Dangling chemical radicals and 1-2 coordinated corner protrusions on vacuum
     or gap surfaces (e.g., 1-coordinated N in a-Si3N4 spacers that dimerize into
     N2 gas during energy minimization, 1-coordinated Si, and <3-coordinated
     TiN/W sharp corner tips), removed iteratively with full lineage auditability.
  2. Unanchored semi-infinite interconnect truncation faces (outer source/drain
     and gate-via continuation plugs), anchored within a declared slab thickness
     (default 4.0 A) from each outer continuation plane while strictly preserving
     100% mobile bulk crystal cores (>5.0 A) and 100% mobile heterointerfaces.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


SCHEMA = "bravais-bridge/conditioned-termination-and-anchoring@1"


@dataclass(frozen=True)
class CoordinationRule:
    region: str
    cutoff_A: float
    unlike_species_only: bool
    min_coordination_by_species: dict[str, int]
    rationale: str


@dataclass(frozen=True)
class ContinuationCapSpec:
    cap_id: str
    region: str
    primitive_name: str
    plane_origin_world_A: tuple[float, float, float]
    outward_unit_normal_world: tuple[float, float, float]
    anchor_depth_A: float


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def select_continuation_anchors(
    atoms: list[dict[str, Any]],
    caps: list[ContinuationCapSpec],
    primitive_membership_fn,
) -> tuple[set[int], list[dict[str, Any]]]:
    """Select atoms inside declared continuation primitives within anchor_depth_A of outer cap planes."""
    selected_ids: set[int] = set()
    records: list[dict[str, Any]] = []
    for cap in caps:
        origin = np.asarray(cap.plane_origin_world_A, dtype=float)
        normal = np.asarray(cap.outward_unit_normal_world, dtype=float)
        norm = float(np.linalg.norm(normal))
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-9:
            raise ValueError(f"Continuation cap {cap.cap_id} normal is not unit length: {norm}")
        if cap.anchor_depth_A <= 0.0:
            raise ValueError(f"Continuation cap {cap.cap_id} anchor_depth_A must be positive")
        cap_atom_ids: list[int] = []
        cap_distances: list[float] = []
        for atom in atoms:
            if atom["region"] != cap.region:
                continue
            xyz = np.asarray(atom["xyz_A"], dtype=float)
            if not primitive_membership_fn(cap.primitive_name, xyz):
                continue
            dist = abs(float((xyz - origin) @ normal))
            if dist <= cap.anchor_depth_A:
                aid = int(atom["engine_id"])
                selected_ids.add(aid)
                cap_atom_ids.append(aid)
                cap_distances.append(dist)
        if not cap_atom_ids:
            raise ValueError(f"Continuation cap {cap.cap_id} matched zero atoms")
        records.append(
            {
                "cap_id": cap.cap_id,
                "region": cap.region,
                "primitive_name": cap.primitive_name,
                "plane_origin_world_A": list(cap.plane_origin_world_A),
                "outward_unit_normal_world": list(cap.outward_unit_normal_world),
                "anchor_depth_A": cap.anchor_depth_A,
                "selected_count": len(cap_atom_ids),
                "min_plane_distance_A": min(cap_distances),
                "max_plane_distance_A": max(cap_distances),
                "original_engine_ids": sorted(cap_atom_ids),
            }
        )
    return selected_ids, records


def iterative_coordination_prune(
    atoms: list[dict[str, Any]],
    rules_by_region: dict[str, CoordinationRule],
    exempt_original_ids: set[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Iteratively prune under-coordinated surface radicals/tips until fixed point.

    Atoms in exempt_original_ids (semi-infinite continuation cut-plane anchors) are
    exempt from vacuum-tip pruning because their missing outer neighbors belong to
    the truncated external interconnect lead rather than a physical free surface.
    """
    exempt = set() if exempt_original_ids is None else set(exempt_original_ids)
    regions_present = {str(a["region"]) for a in atoms}
    if set(rules_by_region) != regions_present:
        raise ValueError(
            f"Coordination rules {sorted(rules_by_region)} do not match regions {sorted(regions_present)}"
        )

    alive: dict[int, dict[str, Any]] = {int(a["engine_id"]): dict(a) for a in atoms}
    if len(alive) != len(atoms):
        raise ValueError("Duplicate engine_id in input atoms")

    removed_ledger: list[dict[str, Any]] = []
    round_summaries: list[dict[str, Any]] = []
    round_index = 0

    while True:
        round_removals: list[dict[str, Any]] = []
        for region in sorted(rules_by_region):
            rule = rules_by_region[region]
            r_ids = [i for i in sorted(alive) if alive[i]["region"] == region]
            if not r_ids:
                continue
            r_xyz = np.asarray([alive[i]["xyz_A"] for i in r_ids], dtype=float)
            tree = cKDTree(r_xyz)
            for idx, aid in enumerate(r_ids):
                if aid in exempt:
                    continue
                atom = alive[aid]
                sp = str(atom["species"])
                if sp not in rule.min_coordination_by_species:
                    raise ValueError(f"Missing min coordination rule for species {sp!r} in {region!r}")
                min_coord = int(rule.min_coordination_by_species[sp])
                neighbors = tree.query_ball_point(r_xyz[idx], rule.cutoff_A, eps=0.0)
                coord = 0
                for j in neighbors:
                    bid = r_ids[int(j)]
                    if bid == aid:
                        continue
                    if rule.unlike_species_only and str(alive[bid]["species"]) == sp:
                        continue
                    coord += 1
                if coord < min_coord:
                    round_removals.append(
                        {
                            "round": round_index + 1,
                            "original_engine_id": aid,
                            "region": region,
                            "material": atom["material"],
                            "species": sp,
                            "type": int(atom["type"]),
                            "source_key": atom["source_key"],
                            "xyz_A": list(atom["xyz_A"]),
                            "observed_coordination": coord,
                            "required_min_coordination": min_coord,
                            "cutoff_A": rule.cutoff_A,
                            "unlike_species_only": rule.unlike_species_only,
                            "reason": "MIN_COORDINATION_PRUNED",
                        }
                    )
        if not round_removals:
            break
        round_index += 1
        round_removals.sort(key=lambda row: row["original_engine_id"])
        for row in round_removals:
            del alive[row["original_engine_id"]]
        removed_ledger.extend(round_removals)
        round_summaries.append(
            {
                "round": round_index,
                "removed_count": len(round_removals),
                "removed_by_region": dict(Counter(r["region"] for r in round_removals)),
                "removed_by_species": dict(Counter(r["species"] for r in round_removals)),
            }
        )

    kept_sorted = [alive[i] for i in sorted(alive)]
    reindexed: list[dict[str, Any]] = []
    for new_id, atom in enumerate(kept_sorted, start=1):
        entry = dict(atom)
        entry["original_engine_id"] = int(atom["engine_id"])
        entry["engine_id"] = new_id
        reindexed.append(entry)

    return reindexed, removed_ledger, round_summaries


def format_lammps_atomic_data(
    atoms: list[dict[str, Any]],
    bounds_A: list[list[float]],
    masses_by_type: dict[int, tuple[float, str]],
    comment: str,
) -> str:
    """Serialize deterministic LAMMPS atom_style atomic data file."""
    lines = [
        comment,
        "",
        f"{len(atoms)} atoms",
        f"{len(masses_by_type)} atom types",
        "",
        f"{bounds_A[0][0]:.17g} {bounds_A[0][1]:.17g} xlo xhi",
        f"{bounds_A[1][0]:.17g} {bounds_A[1][1]:.17g} ylo yhi",
        f"{bounds_A[2][0]:.17g} {bounds_A[2][1]:.17g} zlo zhi",
        "",
        "Masses",
        "",
    ]
    for t in sorted(masses_by_type):
        mass, symbol = masses_by_type[t]
        lines.append(f"{t} {mass:.8f} # {symbol}")
    lines.extend(["", "Atoms # atomic", ""])
    for atom in atoms:
        x, y, z = atom["xyz_A"]
        lines.append(f"{atom['engine_id']} {atom['type']} {x:.17g} {y:.17g} {z:.17g}")
    lines.append("")
    return "\n".join(lines)


def default_r1_rules(shells: dict[str, dict[str, Any]]) -> dict[str, CoordinationRule]:
    """Pre-registered chemical coordination rules for the 4-role GAA nanosheet joint."""
    return {
        "channel": CoordinationRule(
            region="channel",
            cutoff_A=float(shells["channel"]["cutoff_A"]),
            unlike_species_only=False,
            min_coordination_by_species={"Si": 2},
            rationale="Remove 0/1-coordinated dangling Si radicals on clipped nanosheet surfaces while retaining >=2-coordinated bridge/facet sites.",
        ),
        "spacers": CoordinationRule(
            region="spacers",
            cutoff_A=2.25,
            unlike_species_only=True,
            min_coordination_by_species={"Si": 2, "N": 2},
            rationale="Remove 0/1-coordinated dangling N and Si radicals on torus-clipped a-Si3N4 surfaces (preventing unphysical N2 gas dimerization) while preserving the continuous Si-N network.",
        ),
        "gate": CoordinationRule(
            region="gate",
            cutoff_A=float(shells["gate"]["cutoff_A"]),
            unlike_species_only=True,
            min_coordination_by_species={"Ti": 3, "N": 3},
            rationale="Remove <3-coordinated protruding corner Ti/N ions on rocksalt TiN facets while retaining (001)/(110)/stepped >=3-coordinated terminations and ~1:1 stoichiometry.",
        ),
        "contacts": CoordinationRule(
            region="contacts",
            cutoff_A=float(shells["contacts"]["cutoff_A"]),
            unlike_species_only=False,
            min_coordination_by_species={"W": 3},
            rationale="Remove <3-coordinated protruding W corner tips on free contact surfaces while exempting explicit 4.0 A semi-infinite continuation plug anchors.",
        ),
    }
