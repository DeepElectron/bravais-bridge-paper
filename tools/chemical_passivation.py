#!/usr/bin/env python3
"""Deterministic outward bond-cone chemical surface passivation (-H: Si-H / N-H / O-H).

Complements `tools/termination_and_anchoring.py` (topological k-core radical pruning)
with explicit chemical functional-group termination of CSG-cleaved amorphous dielectric
surfaces (e.g. a-Si3N4 spacers or a-SiO2 gate oxides).

Mathematical & physical guarantees:
  1. Cleavage-skin locality: Only mobile atoms in declared passivated regions within
     `max_surface_depth_A` (default 3.0 A >= r_cut(Si-N) = 2.25 A) of the cleaved CAD
     surface are eligible, preserving intrinsic bulk amorphous topology untouched.
  2. Deterministic Fibonacci outward bond-cone placement: Missing covalent valences
     (target CN = 4 for Si at d(Si-H) = 1.480 A, target CN = 3 for N at d(N-H) = 1.020 A,
     target CN = 2 for O at d(O-H) = 0.970 A) are placed by deterministic optimization over
     a 360-ray Fibonacci sphere subject to:
       - Minimum bond-angle cosine bound `d . b_k <= max_bond_dot` (default -0.08, i.e. >= 94.6 deg)
         against all existing host covalent bonds and already-placed H bonds on the same host;
       - Strict multi-region steric clearance `d(H, X_heavy) >= min_other_heavy_clearance_A`
         (default 1.85 A) across ALL device regions (channel, gate, contacts, spacers);
       - Strict homonuclear clearance `d(H, H') >= min_hh_clearance_A` (default 1.65 A >> 0.74 A H2),
         preventing spurious H2 recombination during minimization or 300 K MD.
  3. Full lineage auditability: Produces a deterministic passivation ledger recording every
     placed H atom's host engine_id, host coordination transition, bond vector, outward
     surface normal alignment, and minimum steric clearances.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree


SCHEMA = "bravais-bridge/chemical-surface-passivation@1"


@dataclass(frozen=True)
class SpeciesPassivationSpec:
    host_species: str
    target_coordination: int
    min_host_coordination: int
    bond_length_A: float
    passivant_species: str = "H"


@dataclass(frozen=True)
class RegionPassivationPolicy:
    region: str
    host_bond_cutoff_A: float
    unlike_species_only: bool
    max_surface_depth_A: float
    min_other_heavy_clearance_A: float
    min_hh_clearance_A: float
    max_bond_dot: float
    species_specs: dict[str, SpeciesPassivationSpec]
    passivated_material_label: str


DEFAULT_ASI3N4_PASSIVATION_POLICY = RegionPassivationPolicy(
    region="spacers",
    host_bond_cutoff_A=2.25,
    unlike_species_only=True,
    max_surface_depth_A=3.0,
    min_other_heavy_clearance_A=1.85,
    min_hh_clearance_A=1.65,
    max_bond_dot=-0.08,
    species_specs={
        "N": SpeciesPassivationSpec(
            host_species="N",
            target_coordination=3,
            min_host_coordination=2,
            bond_length_A=1.020,
            passivant_species="H",
        ),
        "Si": SpeciesPassivationSpec(
            host_species="Si",
            target_coordination=4,
            min_host_coordination=2,
            bond_length_A=1.480,
            passivant_species="H",
        ),
    },
    passivated_material_label="aSi3N4:H",
)


def fibonacci_sphere_rays(n_rays: int = 360) -> np.ndarray:
    """Deterministic quasi-uniform unit vectors on S^2."""
    if n_rays < 32:
        raise ValueError("n_rays must be >= 32")
    idx = np.arange(n_rays, dtype=float)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - 2.0 * (idx + 0.5) / float(n_rays)
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden_angle * idx
    rays = np.column_stack([np.cos(theta) * r, y, np.sin(theta) * r])
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    return rays / norms


def passivate_cleaved_surface(
    atoms: list[dict[str, Any]],
    policy: RegionPassivationPolicy,
    passivant_lammps_type: int,
    exempt_engine_ids: set[int] | None = None,
    surface_depth_and_outward_normal_fn: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    max_outside_cad_A: float | None = 1.48,
    outside_cad_distance_fn: Callable[[np.ndarray], float] | None = None,
    n_rays: int = 360,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deterministically terminate undercoordinated cleaved-surface sites with -H atoms.

    Returns:
      - combined_atoms: original atoms (unchanged engine_ids 1..N) followed by newly placed
        passivant atoms (engine_ids N+1..N+M).
      - ledger: per-passivant audit records.
      - summary: aggregate counts, clearances, and coordination recovery statistics.
    """
    exempt = set() if exempt_engine_ids is None else set(exempt_engine_ids)
    rays = fibonacci_sphere_rays(n_rays)

    n_orig = len(atoms)
    if [int(a["engine_id"]) for a in atoms] != list(range(1, n_orig + 1)):
        raise ValueError("Input atoms must have contiguous 1-based engine_id ordering 1..N")

    all_heavy_xyz = np.asarray([a["xyz_A"] for a in atoms], dtype=float)
    heavy_tree = cKDTree(all_heavy_xyz)

    region_indices = [i for i, a in enumerate(atoms) if str(a["region"]) == policy.region]
    if not region_indices:
        raise ValueError(f"No atoms found in region {policy.region!r}")
    reg_xyz = all_heavy_xyz[region_indices]
    reg_tree = cKDTree(reg_xyz)

    placed_atoms: list[dict[str, Any]] = []
    placed_xyz_list: list[np.ndarray] = []
    ledger: list[dict[str, Any]] = []
    steric_skipped_by_species: Counter[str] = Counter()
    depth_skipped_by_species: Counter[str] = Counter()
    eligible_hosts_by_species: Counter[str] = Counter()
    passivated_hosts_by_species: Counter[str] = Counter()

    # Order hosts deterministically: N first (shorter 1.02 A N-H imide bonds), then Si (1.48 A Si-H),
    # then ascending engine_id.
    species_priority = {"N": 0, "O": 1, "Si": 2}
    ordered_local = sorted(
        range(len(region_indices)),
        key=lambda li: (
            species_priority.get(str(atoms[region_indices[li]]["species"]), 99),
            int(atoms[region_indices[li]]["engine_id"]),
        ),
    )

    for local_i in ordered_local:
        global_i = region_indices[local_i]
        host = atoms[global_i]
        host_id = int(host["engine_id"])
        if host_id in exempt:
            continue
        sp = str(host["species"])
        if sp not in policy.species_specs:
            continue
        spec = policy.species_specs[sp]
        host_xyz = reg_xyz[local_i]

        nbr_locals = [
            j
            for j in reg_tree.query_ball_point(host_xyz, policy.host_bond_cutoff_A, eps=0.0)
            if j != local_i and (not policy.unlike_species_only or str(atoms[region_indices[j]]["species"]) != sp)
        ]
        cn = len(nbr_locals)
        if cn < spec.min_host_coordination or cn >= spec.target_coordination:
            continue

        surf_depth_A = 0.0
        outward_normal = np.zeros(3, dtype=float)
        if surface_depth_and_outward_normal_fn is not None:
            surf_depth_A, outward_normal = surface_depth_and_outward_normal_fn(host_xyz)
            if surf_depth_A > policy.max_surface_depth_A:
                depth_skipped_by_species[sp] += 1
                continue

        eligible_hosts_by_species[sp] += 1
        needed = spec.target_coordination - cn
        cur_bond_dirs: list[np.ndarray] = []
        for j in nbr_locals:
            vec = reg_xyz[j] - host_xyz
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-12:
                cur_bond_dirs.append(vec / nrm)

        ideal_dot = -1.0 / 3.0 if spec.target_coordination == 4 else -0.42
        host_added = 0
        for slot_idx in range(needed):
            best_score = -1.0e18
            best_pos: np.ndarray | None = None
            best_dir: np.ndarray | None = None
            best_heavy_clear = 0.0
            best_hh_clear = 999.0
            best_out_dist = 0.0

            for d in rays:
                if cur_bond_dirs:
                    dots = [float(np.dot(d, b)) for b in cur_bond_dirs]
                    if max(dots) > policy.max_bond_dot:
                        continue
                else:
                    dots = []

                pos = host_xyz + spec.bond_length_A * d
                if outside_cad_distance_fn is not None and max_outside_cad_A is not None:
                    out_dist = float(outside_cad_distance_fn(pos))
                    if out_dist > max_outside_cad_A:
                        continue
                else:
                    out_dist = 0.0

                # Query nearby heavy atoms within 3.5 A via KDTree for speed and exactness
                near_heavy = heavy_tree.query_ball_point(pos, 3.5, eps=0.0)
                other_heavy_min = 99.0
                for hi in near_heavy:
                    if hi == global_i:
                        continue
                    dist = float(np.linalg.norm(all_heavy_xyz[hi] - pos))
                    if dist < other_heavy_min:
                        other_heavy_min = dist
                if other_heavy_min < policy.min_other_heavy_clearance_A:
                    continue

                if placed_xyz_list:
                    hh_dists = np.linalg.norm(np.asarray(placed_xyz_list) - pos, axis=1)
                    hh_min = float(np.min(hh_dists))
                    if hh_min < policy.min_hh_clearance_A:
                        continue
                else:
                    hh_min = 99.0

                angle_pen = (
                    sum((dt - ideal_dot) ** 2 for dt in dots) / float(len(dots))
                    if dots
                    else 0.0
                )
                outward_align = float(np.dot(d, outward_normal)) if np.linalg.norm(outward_normal) > 0.5 else 0.0
                clearance_term = min(other_heavy_min, hh_min, 2.8)
                score = clearance_term - 1.6 * angle_pen + 0.25 * outward_align
                if score > best_score:
                    best_score = score
                    best_pos = pos
                    best_dir = d.copy()
                    best_heavy_clear = other_heavy_min
                    best_hh_clear = hh_min
                    best_out_dist = out_dist

            if best_pos is None or best_dir is None:
                steric_skipped_by_species[sp] += 1
                continue

            new_eid = n_orig + len(placed_atoms) + 1
            cur_bond_dirs.append(best_dir)
            placed_xyz_list.append(best_pos)
            host_added += 1

            h_atom = {
                "engine_id": new_eid,
                "original_engine_id": None,
                "passivated_host_engine_id": host_id,
                "passivated_host_original_engine_id": host.get("original_engine_id", host_id),
                "region": policy.region,
                "material": policy.passivated_material_label,
                "species": spec.passivant_species,
                "type": int(passivant_lammps_type),
                "source_key": [
                    policy.passivated_material_label,
                    "chemical-passivation-v1",
                    f"host-{host_id}-{sp}-slot-{slot_idx + 1}",
                    0,
                    0,
                    0,
                ],
                "xyz_A": [float(best_pos[0]), float(best_pos[1]), float(best_pos[2])],
            }
            placed_atoms.append(h_atom)
            ledger.append(
                {
                    "passivant_engine_id": new_eid,
                    "passivant_species": spec.passivant_species,
                    "host_engine_id": host_id,
                    "host_original_engine_id": host.get("original_engine_id", host_id),
                    "host_species": sp,
                    "host_initial_coordination": cn,
                    "host_new_coordination": cn + host_added,
                    "host_target_coordination": spec.target_coordination,
                    "host_surface_depth_A": round(float(surf_depth_A), 6),
                    "bond_length_A": spec.bond_length_A,
                    "unit_bond_vector": [float(v) for v in best_dir],
                    "xyz_A": [float(v) for v in best_pos],
                    "min_nonhost_heavy_distance_A": float(best_heavy_clear),
                    "min_prior_passivant_distance_A": None if best_hh_clear > 90.0 else float(best_hh_clear),
                    "outside_cad_distance_A": float(best_out_dist),
                }
            )

        if host_added > 0:
            passivated_hosts_by_species[sp] += 1

    # Global post-placement minimum clearance audit
    combined = [dict(a) for a in atoms] + placed_atoms
    min_hh_global = None
    min_h_nonhost_heavy_global = None
    max_outside_global = None
    if placed_xyz_list:
        h_arr = np.asarray(placed_xyz_list, dtype=float)
        if len(h_arr) >= 2:
            ht = cKDTree(h_arr)
            d2, _ = ht.query(h_arr, k=2)
            min_hh_global = float(np.min(d2[:, 1]))
        d_heavy, _ = heavy_tree.query(h_arr, k=2)
        min_h_nonhost_heavy_global = float(np.min(d_heavy[:, 1]))
        max_outside_global = float(max(r["outside_cad_distance_A"] for r in ledger))

    summary = {
        "schema": SCHEMA,
        "region": policy.region,
        "input_atom_count": n_orig,
        "placed_passivant_count": len(placed_atoms),
        "output_atom_count": len(combined),
        "placed_by_host_species": dict(Counter(r["host_species"] for r in ledger)),
        "eligible_hosts_by_species": dict(eligible_hosts_by_species),
        "passivated_hosts_by_species": dict(passivated_hosts_by_species),
        "steric_skipped_slots_by_species": dict(steric_skipped_by_species),
        "depth_skipped_hosts_by_species": dict(depth_skipped_by_species),
        "min_hh_distance_A": min_hh_global,
        "min_h_nonhost_heavy_distance_A": min_h_nonhost_heavy_global,
        "max_passivant_outside_cad_A": max_outside_global,
        "policy": {
            "host_bond_cutoff_A": policy.host_bond_cutoff_A,
            "unlike_species_only": policy.unlike_species_only,
            "max_surface_depth_A": policy.max_surface_depth_A,
            "min_other_heavy_clearance_A": policy.min_other_heavy_clearance_A,
            "min_hh_clearance_A": policy.min_hh_clearance_A,
            "max_bond_dot": policy.max_bond_dot,
            "max_outside_cad_A": max_outside_cad_A,
            "n_rays": n_rays,
        },
    }
    return combined, ledger, summary


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
