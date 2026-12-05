#!/usr/bin/env python3
"""Setting-aware bounded 2D coincidence search for NiSi/Si branches."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[4]
PLAN = HERE / "plan.json"
OUT = HERE / "evaluation.json"
NISI = ROOT / "benchmarks/nanosheet/spacer_contact_source_v2/sources/nisi-cod-1532040-modern.cif"
SI_SOURCE = ROOT / "benchmarks/nanosheet/si_sige_grace_boundary_v1/batch-recipe.json"
ADMISSION = ROOT / "benchmarks/nanosheet/spacer_contact_source_v2/nisi-bulk-source-admission.json"

MAX_DET_NISI = 24
MAX_DET_SI = 64
SEARCH_MAX_STRAIN = 0.15


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hnf_matrices(maximum_determinant: int) -> dict[int, list[np.ndarray]]:
    result: dict[int, list[np.ndarray]] = defaultdict(list)
    for determinant in range(1, maximum_determinant + 1):
        for diagonal_a in range(1, determinant + 1):
            if determinant % diagonal_a:
                continue
            diagonal_d = determinant // diagonal_a
            for upper_b in range(diagonal_a):
                result[determinant].append(
                    np.array([[diagonal_a, upper_b], [0, diagonal_d]], dtype=np.int64)
                )
    return dict(result)


def gauss_reduce(cell: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reduced = cell @ matrix.astype(float)
    transform = np.eye(2, dtype=np.int64)
    for _ in range(256):
        if np.dot(reduced[:, 1], reduced[:, 1]) + 1.0e-14 < np.dot(
            reduced[:, 0], reduced[:, 0]
        ):
            swap = np.array([[0, 1], [1, 0]], dtype=np.int64)
            reduced = reduced @ swap
            transform = transform @ swap
        denominator = float(np.dot(reduced[:, 0], reduced[:, 0]))
        ratio = float(np.dot(reduced[:, 0], reduced[:, 1])) / denominator
        if abs(ratio) <= 0.5 + 1.0e-12:
            break
        coefficient = int(math.floor(ratio + 0.5))
        if coefficient:
            update = np.array([[1, -coefficient], [0, 1]], dtype=np.int64)
            reduced = reduced @ update
            transform = transform @ update
            continue
        raise RuntimeError("nonzero Gauss ratio produced a zero reduction coefficient")
    else:
        raise RuntimeError("Gauss reduction did not terminate")
    if np.linalg.det(reduced) < 0.0:
        orient = np.array([[1, 0], [0, -1]], dtype=np.int64)
        reduced = reduced @ orient
        transform = transform @ orient
    if round(np.linalg.det(transform)) not in (-1, 1):
        raise RuntimeError("Gauss transform lost unimodularity")
    return reduced, matrix @ transform


def embedded_surface(
    lattice_A: tuple[float, float, float],
    direction_1: tuple[int, int, int],
    direction_2: tuple[int, int, int],
    plane: tuple[int, int, int],
    scale: float = 1.0,
) -> np.ndarray:
    lattice = np.diag(lattice_A)
    vector_1 = scale * lattice @ np.array(direction_1, dtype=float)
    vector_2 = scale * lattice @ np.array(direction_2, dtype=float)
    normal = np.linalg.inv(lattice).T @ np.array(plane, dtype=float)
    normal /= np.linalg.norm(normal)
    if np.dot(np.cross(vector_1, vector_2), normal) < 0.0:
        raise RuntimeError("surface basis is not right-handed for declared plane")
    e1 = vector_1 / np.linalg.norm(vector_1)
    e2 = np.cross(normal, e1)
    result = np.array(
        [
            [float(np.dot(vector_1, e1)), float(np.dot(vector_2, e1))],
            [float(np.dot(vector_1, e2)), float(np.dot(vector_2, e2))],
        ]
    )
    if np.linalg.det(result) <= 0.0:
        raise RuntimeError("projected surface basis is not proper")
    return result


def branch_bases() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ni = (5.1752, 3.3321, 5.6094)
    si = 5.431
    nisi_planar = np.diag([ni[0], ni[2]])
    si_p0 = np.array([[si / 2.0, -si / 2.0], [si / 2.0, si / 2.0]])
    si_p1 = np.array([[si / 2.0, si / 2.0], [-si / 2.0, si / 2.0]])
    si_111 = embedded_surface(
        (si, si, si), (1, -1, 0), (0, 1, -1), (1, 1, 1), scale=0.5
    )
    literal = embedded_surface(ni, (-1, 2, 1), (-1, -1, 0), (1, -1, 3))
    spacing = embedded_surface(ni, (-1, 2, 1), (0, -1, 1), (3, 1, 1))
    return {
        "planar_P0": (nisi_planar, si_p0),
        "planar_P1": (nisi_planar, si_p1),
        "lu_literal_or": (literal, si_111),
        "lu_spacing_facet": (spacing, si_111),
    }


def integer_vectors_with_length_bound(cell: np.ndarray, limit: float) -> list[np.ndarray]:
    smallest_singular = float(np.min(np.linalg.svd(cell, compute_uv=False)))
    coefficient_bound = int(math.ceil(limit / smallest_singular)) + 1
    vectors: list[np.ndarray] = []
    for first in range(-coefficient_bound, coefficient_bound + 1):
        for second in range(-coefficient_bound, coefficient_bound + 1):
            if first == 0 and second == 0:
                continue
            vector = np.array([first, second], dtype=np.int64)
            if np.linalg.norm(cell @ vector) <= limit * (1.0 + 2.0e-12):
                vectors.append(vector)
    return vectors


def correspondences(
    nisi_cell: np.ndarray, si_cell: np.ndarray, maximum_stretch: float
) -> Iterator[np.ndarray]:
    first_vectors = integer_vectors_with_length_bound(
        si_cell, maximum_stretch * float(np.linalg.norm(nisi_cell[:, 0]))
    )
    second_vectors = integer_vectors_with_length_bound(
        si_cell, maximum_stretch * float(np.linalg.norm(nisi_cell[:, 1]))
    )
    for first in first_vectors:
        for second in second_vectors:
            if int(first[0] * second[1] - first[1] * second[0]) == 1:
                yield np.column_stack((first, second))


def candidate_metrics(
    branch: str,
    hnf_nisi: np.ndarray,
    reduced_nisi_matrix: np.ndarray,
    nisi_cell: np.ndarray,
    hnf_si: np.ndarray,
    reduced_si_matrix: np.ndarray,
    si_cell: np.ndarray,
    relative_u: np.ndarray,
) -> dict[str, Any] | None:
    deformation = si_cell @ relative_u @ np.linalg.inv(nisi_cell)
    if np.linalg.det(deformation) <= 0.0:
        return None
    left_rotation, stretches, right_rotation = np.linalg.svd(deformation)
    principal_strains = stretches - 1.0
    maximum_strain = float(np.max(np.abs(principal_strains)))
    if maximum_strain > SEARCH_MAX_STRAIN + 1.0e-12:
        return None
    proper_rotation = left_rotation @ right_rotation
    if np.linalg.det(proper_rotation) < 0.0:
        return None
    twist_deg = math.degrees(math.atan2(proper_rotation[1, 0], proper_rotation[0, 0]))
    stretch_tensor = right_rotation.T @ np.diag(stretches) @ right_rotation
    log_tensor = right_rotation.T @ np.diag(np.log(stretches)) @ right_rotation
    determinant_nisi = int(round(abs(np.linalg.det(reduced_nisi_matrix))))
    determinant_si = int(round(abs(np.linalg.det(reduced_si_matrix))))
    atom_proxy = 32 * determinant_nisi + 24 * determinant_si
    result = {
        "branch": branch,
        "det_NiSi": determinant_nisi,
        "det_Si": determinant_si,
        "minimum_slab_atom_proxy": atom_proxy,
        "HNF_NiSi": hnf_nisi.tolist(),
        "HNF_Si": hnf_si.tolist(),
        "reduced_supercell_matrix_NiSi": reduced_nisi_matrix.tolist(),
        "reduced_supercell_matrix_Si_before_correspondence": reduced_si_matrix.tolist(),
        "relative_SL2Z_correspondence": relative_u.tolist(),
        "effective_supercell_matrix_Si": (reduced_si_matrix @ relative_u).tolist(),
        "singular_stretches": sorted((float(value) for value in stretches)),
        "principal_engineering_strains": sorted((float(value) for value in principal_strains)),
        "maximum_absolute_principal_strain": maximum_strain,
        "stretch_shear": abs(float(stretch_tensor[0, 1])),
        "log_strain_offdiagonal": abs(float(log_tensor[0, 1])),
        "residual_twist_deg": twist_deg,
        "area_strain": float(np.linalg.det(deformation) - 1.0),
        "deformation_2x2": deformation.tolist(),
    }
    return result


def rank_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
    return (
        candidate["maximum_absolute_principal_strain"],
        candidate["stretch_shear"],
        abs(candidate["residual_twist_deg"]),
        candidate["minimum_slab_atom_proxy"],
        candidate["det_NiSi"] + candidate["det_Si"],
        candidate["reduced_supercell_matrix_NiSi"],
        candidate["effective_supercell_matrix_Si"],
    )


def search_branch(
    branch: str,
    base_nisi: np.ndarray,
    base_si: np.ndarray,
    hnfs_nisi: dict[int, list[np.ndarray]],
    hnfs_si: dict[int, list[np.ndarray]],
) -> dict[str, Any]:
    reduced_nisi: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    reduced_si: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    for determinant, matrices in hnfs_nisi.items():
        for hnf in matrices:
            cell, matrix = gauss_reduce(base_nisi, hnf)
            reduced_nisi[determinant].append((hnf, matrix, cell))
    for determinant, matrices in hnfs_si.items():
        for hnf in matrices:
            cell, matrix = gauss_reduce(base_si, hnf)
            reduced_si[determinant].append((hnf, matrix, cell))

    stats = {
        "HNF_NiSi": sum(len(value) for value in reduced_nisi.values()),
        "HNF_Si": sum(len(value) for value in reduced_si.values()),
        "determinant_pairs_after_area_prefilter": 0,
        "HNF_cell_pairs": 0,
        "SL2Z_correspondences_tested": 0,
        "candidates_in_15pct_envelope": 0,
    }
    all_candidates: list[dict[str, Any]] = []
    lower_area = (1.0 - SEARCH_MAX_STRAIN) ** 2
    upper_area = (1.0 + SEARCH_MAX_STRAIN) ** 2
    base_area_nisi = abs(float(np.linalg.det(base_nisi)))
    base_area_si = abs(float(np.linalg.det(base_si)))
    for det_nisi, cells_nisi in reduced_nisi.items():
        for det_si, cells_si in reduced_si.items():
            area_ratio = det_si * base_area_si / (det_nisi * base_area_nisi)
            if not (lower_area - 1.0e-12 <= area_ratio <= upper_area + 1.0e-12):
                continue
            stats["determinant_pairs_after_area_prefilter"] += 1
            for hnf_nisi, matrix_nisi, cell_nisi in cells_nisi:
                for hnf_si, matrix_si, cell_si in cells_si:
                    stats["HNF_cell_pairs"] += 1
                    for relative_u in correspondences(
                        cell_nisi, cell_si, 1.0 + SEARCH_MAX_STRAIN
                    ):
                        stats["SL2Z_correspondences_tested"] += 1
                        candidate = candidate_metrics(
                            branch,
                            hnf_nisi,
                            matrix_nisi,
                            cell_nisi,
                            hnf_si,
                            matrix_si,
                            cell_si,
                            relative_u,
                        )
                        if candidate is not None:
                            all_candidates.append(candidate)
    stats["candidates_in_15pct_envelope"] = len(all_candidates)
    all_candidates.sort(key=rank_key)

    preferred = [
        candidate
        for candidate in all_candidates
        if candidate["det_NiSi"] <= 24
        and candidate["det_Si"] <= 24
        and candidate["maximum_absolute_principal_strain"] <= 0.03 + 1.0e-12
        and candidate["stretch_shear"] <= 0.03 + 1.0e-12
        and abs(candidate["residual_twist_deg"]) <= 0.5 + 1.0e-12
    ]
    hard = [
        candidate
        for candidate in all_candidates
        if candidate["det_NiSi"] <= 12
        and candidate["det_Si"] <= 64
        and candidate["maximum_absolute_principal_strain"] <= 0.05 + 1.0e-12
        and candidate["stretch_shear"] <= 0.03 + 1.0e-12
        and abs(candidate["residual_twist_deg"]) <= 0.5 + 1.0e-12
        and candidate["minimum_slab_atom_proxy"] <= 512
    ]
    hard_preferred = [
        candidate
        for candidate in hard
        if candidate["maximum_absolute_principal_strain"] <= 0.03 + 1.0e-12
    ]
    if hard_preferred:
        conclusive_status = "PREFERRED_LOW_STRAIN_BOUNDED_GEOMETRY_FOUND"
    elif hard:
        conclusive_status = "HARD_CEILING_BOUNDED_GEOMETRY_FOUND_ONLY"
    else:
        conclusive_status = "NO_BOUNDED_COHERENT_CELL_FOUND_WITHIN_DECLARED_GEOMETRY_BUDGET"
    return {
        "base_surface_cells_A": {"NiSi": base_nisi.tolist(), "Si": base_si.tolist()},
        "search_statistics": stats,
        "best_descriptive_candidate_within_15pct": all_candidates[0] if all_candidates else None,
        "preferred_tiny_cell": {
            "status": "PREFERRED_TINY_COHERENT_CELL_FOUND"
            if preferred
            else "NO_TINY_COHERENT_CELL_FOUND_WITHIN_EQUAL_DET24_BUDGET",
            "pass_count": len(preferred),
            "best": preferred[0] if preferred else None,
        },
        "conclusive_bounded_feasibility": {
            "status": conclusive_status,
            "hard_pass_count": len(hard),
            "preferred_strain_pass_count": len(hard_preferred),
            "best_hard": hard[0] if hard else None,
            "best_preferred": hard_preferred[0] if hard_preferred else None,
        },
    }


def build() -> dict[str, Any]:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    expected_sources = {
        NISI: plan["sources"]["NiSi"]["sha256"],
        SI_SOURCE: plan["sources"]["Si"]["bound_source_sha256"],
        ADMISSION: plan["sources"]["source_admission"]["sha256"],
    }
    identity = {str(path.relative_to(ROOT)): sha256(path) == expected for path, expected in expected_sources.items()}
    if not all(identity.values()):
        raise RuntimeError("source identity drift")
    hnfs_nisi = hnf_matrices(MAX_DET_NISI)
    hnfs_si = hnf_matrices(MAX_DET_SI)
    branch_results = {
        name: search_branch(name, bases[0], bases[1], hnfs_nisi, hnfs_si)
        for name, bases in branch_bases().items()
    }
    p0 = branch_results["planar_P0"]
    p1 = branch_results["planar_P1"]
    p0_best = p0["best_descriptive_candidate_within_15pct"]
    p1_best = p1["best_descriptive_candidate_within_15pct"]
    swap_metric_delta = None
    if p0_best and p1_best:
        swap_metric_delta = {
            key: abs(p0_best[key] - p1_best[key])
            for key in (
                "maximum_absolute_principal_strain",
                "stretch_shear",
                "area_strain",
            )
        }
    feasible = [
        name
        for name, result in branch_results.items()
        if result["conclusive_bounded_feasibility"]["hard_pass_count"] > 0
    ]
    return {
        "schema": "bravais-bridge/nisi-si-2d-coincidence-feasibility-evaluation@1",
        "evaluated_at_utc": "2026-08-22T12:30:00Z",
        "status": "BOUNDED_GEOMETRY_SEARCH_COMPLETE_NO_INTERFACE_ADMISSION",
        "identity_checks": identity,
        "plan_sha256": sha256(PLAN),
        "branch_results": branch_results,
        "planar_swap_metric_selfcheck": {
            "metric_delta": swap_metric_delta,
            "pass": swap_metric_delta is not None and max(swap_metric_delta.values()) <= 1.0e-12,
            "credit": "self-check only; P0/P1 are not independent scientific samples",
        },
        "bounded_feasible_branches": feasible,
        "decision": {
            "exact_interface_admitted": False,
            "termination_or_registry_enumeration_allowed_for": feasible,
            "reason": "A geometry branch may proceed only to explicit termination and lateral-registry enumeration. Literature ambiguity, morphology transfer and interface chemistry remain unresolved.",
            "no_go_scope": "A branch with no hard candidate is rejected only within the frozen determinant, strain, shear, twist and atom-proxy budget."
        },
        "four_layer_progress": {
            "L1_construction_accuracy": {
                "observed_evidence": "All four setting-correct 2D orientation branches were searched over explicit sublattice and strain budgets.",
                "status": "GEOMETRY_BRANCH_FEASIBILITY_MEASURED_INTERFACE_NOT_CONSTRUCTED",
                "largest_uncertainty": "Termination, lateral registry, interface distance, Si reconstruction and real planar-versus-nanowire morphology remain unspecified.",
                "next_action": "Only for a passing branch, enumerate symmetry-inequivalent terminations and translations without yet running DFT."
            },
            "L2_numerical_executability": {
                "observed_evidence": "The local integer-lattice search completed; no atomistic engine was invoked.",
                "status": "NOT_APPLICABLE_TO_INTERFACE_ENGINE_EXECUTION",
                "largest_uncertainty": "No NiSi/Si atomistic candidate has been executed.",
                "next_action": "Defer engine work until one full L1 interface candidate exists."
            },
            "L3_physical_credibility": {
                "observed_evidence": "The branches are tied to experimental bulk cells and published orientation hypotheses, including the preserved Lu plane ambiguity.",
                "status": "GEOMETRIC_LITERATURE_CONSISTENCY_ONLY",
                "largest_uncertainty": "No interface force, energy, structure or contact measurement is attached to any candidate.",
                "next_action": "Do not rank physical interfaces from strain alone."
            },
            "L4_decision_usability": {
                "observed_evidence": "The search can reject oversized/high-strain coherent branches before registry construction and DFT spending.",
                "status": "USABLE_FOR_BRANCH_PRUNING_ONLY",
                "largest_uncertainty": "No contact, bend, process or device decision is supported.",
                "next_action": "Carry only bounded-feasible branches into a separate construction contract."
            }
        }
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    expected = (json.dumps(build(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.check:
        if not OUT.exists() or OUT.read_bytes() != expected:
            raise SystemExit("evaluation.json drift")
        print("PASS NiSi/Si coincidence evaluation byte replay")
        return 0
    OUT.write_bytes(expected)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
