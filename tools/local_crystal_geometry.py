#!/usr/bin/env python3
"""Local geometry descriptors with explicit reference and rank assumptions.

These functions do not infer bonds, choose neighbors, assign a crystal phase,
or apply physical acceptance thresholds. A caller must identify the same
neighbors in each state and handle periodic images before calling them.
Coordinates and returned lengths use Angstrom; angles use degrees. Numerical
rank uses ``rank_rtol * largest_singular_value``. This is a numerical
identifiability convention, not an allowed physical distortion.
"""
from itertools import combinations

import numpy as np


def _vectors(value, name, expected_count=None):
    array = np.asarray(value, dtype=float)
    if array.shape == (0,):
        array = array.reshape((0, 3))
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n, 3), with n >= 0")
    if expected_count is not None and len(array) != expected_count:
        raise ValueError(f"{name} must contain exactly {expected_count} neighbors")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite coordinates")
    lengths = np.linalg.norm(array, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError(f"{name} must contain finite nonzero neighbor vectors")
    return array, lengths


def _rank(matrix, rank_rtol):
    singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = rank_rtol * singular[0] if len(singular) else 0.0
    return int(np.count_nonzero(singular > threshold))


def _tolerance(value):
    value = float(value)
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("rank_rtol must be finite and strictly between 0 and 1")
    return value


def _angles(vectors, lengths):
    unit = vectors / lengths[:, None]
    pairs = list(combinations(range(len(vectors)), 2))
    cosines = np.array([unit[i] @ unit[j] for i, j in pairs], dtype=float)
    cosines = np.clip(cosines, -1.0, 1.0)
    return pairs, cosines, np.degrees(np.arccos(cosines))


def paired_neighborhood(reference_vectors, current_vectors, rank_rtol=1e-10):
    """Measure a neighborhood with fixed, caller-supplied neighbor identities.

    Rows of X and Y must correspond to the same neighbors relative to their
    respective central atom. For rank(X)=3, solve X B approximately Y and return
    F=B.T, so each column-vector displacement obeys y approximately F @ x.
    ``Dmin2_mean_A2`` is sum_i ||y_i-F x_i||^2 / n; ``residual_rms_A`` is its
    square root. No affine translation is fitted to relative neighbor vectors.
    If rank(X)<3, no unique 3D deformation can be recovered: all deformation
    values are null, while distances and angles remain available. With zero
    neighbors, both ranks are zero and all distance/angle arrays are empty;
    no shape or deformation is inferred from the absent neighborhood.

    Reference singular values, condition number and inverse smallest singular
    value expose sensitivity of the fitted F. Rank three alone does not imply
    a well-conditioned fit. The residual has 3 * (n - rank(X)) scalar degrees
    of freedom: exactly three independent neighbors interpolate every Y with
    zero residual, even for a badly distorted current neighborhood.

    No species-dependent ideal geometry is assumed. In particular, a defective
    initial neighborhood compared with itself has zero change; callers need an
    independent template or separate initial-geometry check to detect it.
    """
    rank_rtol = _tolerance(rank_rtol)
    reference, reference_lengths = _vectors(reference_vectors, "reference_vectors")
    current, current_lengths = _vectors(current_vectors, "current_vectors")
    if reference.shape != current.shape:
        raise ValueError("reference_vectors and current_vectors must have identical shape")
    reference_rank, current_rank = _rank(reference, rank_rtol), _rank(current, rank_rtol)
    reference_singular = np.linalg.svd(reference, compute_uv=False)
    current_singular = np.linalg.svd(current, compute_uv=False)
    smallest_reference = float(reference_singular[-1]) if reference_rank == 3 else None
    pairs, reference_cosines, reference_angles = _angles(reference, reference_lengths)
    _, current_cosines, current_angles = _angles(current, current_lengths)
    changes = current_angles - reference_angles
    ratios = current_lengths / reference_lengths
    deformation = {
        "status": "NOT_IDENTIFIABLE",
        "F": None,
        "determinant": None,
        "singular_values": None,
        "residual_sum_squares_A2": None,
        "Dmin2_mean_A2": None,
        "residual_rms_A": None,
    }
    if reference_rank == 3:
        fitted, _, solved_rank, _ = np.linalg.lstsq(reference, current, rcond=rank_rtol)
        if solved_rank != 3:
            raise ArithmeticError("SVD rank and least-squares identifiability disagree")
        residual = current - reference @ fitted
        sum_squares = float(np.sum(residual * residual))
        mean_squares = sum_squares / len(reference)
        deformation.update(
            status="IDENTIFIABLE_3D", F=fitted.T.tolist(),
            determinant=float(np.linalg.det(fitted)),
            singular_values=np.linalg.svd(fitted, compute_uv=False).tolist(),
            residual_sum_squares_A2=sum_squares,
            Dmin2_mean_A2=mean_squares,
            residual_rms_A=float(np.sqrt(mean_squares)),
        )
    return {
        "neighbor_count": len(reference), "rank_rtol": rank_rtol,
        "reference_rank": reference_rank, "current_rank": current_rank,
        "reference_singular_values_A": reference_singular.tolist(),
        "current_singular_values_A": current_singular.tolist(),
        "reference_condition_number": float(reference_singular[0] / smallest_reference) if reference_rank == 3 else None,
        "reference_smallest_singular_value_A": smallest_reference,
        "inverse_reference_gain_per_A": float(1.0 / smallest_reference) if reference_rank == 3 else None,
        "residual_degrees_of_freedom": 3 * (len(reference) - reference_rank),
        "reference_lengths_A": reference_lengths.tolist(),
        "current_lengths_A": current_lengths.tolist(),
        "length_ratios": ratios.tolist(), "relative_length_changes": (ratios - 1).tolist(),
        "angle_pairs_zero_based": [list(pair) for pair in pairs],
        "reference_angles_degrees": reference_angles.tolist(),
        "current_angles_degrees": current_angles.tolist(),
        "angle_changes_degrees": changes.tolist(),
        "maximum_absolute_angle_change_degrees": float(np.max(np.abs(changes))) if len(changes) else None,
        "normalized_gram_rms_change": float(np.sqrt(np.mean((current_cosines - reference_cosines)**2))) if len(pairs) else None,
        "deformation": deformation,
        "physical_acceptance": "NOT_ASSESSED",
    }


def tetrahedral_geometry(vectors, rank_rtol=1e-10):
    """Describe exactly four neighbors only when caller requests this template.

    q = 1 - 3/8 sum_{i<j}(cos(theta_ij) + 1/3)^2. Volume and affine rank refer
    to the tetrahedron of neighbor positions, not vectors plus the central atom.
    With affine rank 3, barycentric weights w solve V.T @ w = 0, sum(w)=1.
    These signed coordinates are reported without an inside/outside tolerance.
    With lower affine rank the center's barycentric coordinates are not uniquely
    identifiable and are null. q is a descriptor, not a chemical decision.
    """
    rank_rtol = _tolerance(rank_rtol)
    vectors, lengths = _vectors(vectors, "vectors", expected_count=4)
    pairs, cosines, angles = _angles(vectors, lengths)
    affine = vectors[:3] - vectors[3]
    affine_rank = _rank(affine, rank_rtol)
    barycentric = None
    if affine_rank == 3:
        barycentric = np.linalg.solve(np.vstack((vectors.T, np.ones(4))),
                                      np.array([0., 0., 0., 1.])).tolist()
    return {
        "neighbor_count": 4, "rank_rtol": rank_rtol,
        "vector_rank": _rank(vectors, rank_rtol), "affine_rank": affine_rank,
        "distances_A": lengths.tolist(),
        "angle_pairs_zero_based": [list(pair) for pair in pairs],
        "angles_degrees": angles.tolist(),
        "angular_order_q": float(1.0 - 3.0 / 8.0 * np.sum((cosines + 1.0 / 3.0)**2)),
        "neighbor_tetrahedron_volume_A3": float(abs(np.linalg.det(affine)) / 6.0),
        "geometry_status": "FULL_3D_TETRAHEDRON" if affine_rank == 3 else "COPLANAR_OR_LOWER_DIMENSION",
        "center_barycentric_coordinates": barycentric,
        "physical_acceptance": "NOT_ASSESSED",
    }
