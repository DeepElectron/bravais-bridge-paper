"""Finite 2-D surface-lattice matching; no atom generation or engine calls.

Bases contain Cartesian column vectors in the same oriented 2-D frame.
The caller must establish that these are chemical surface translations.
All scientific limits are explicit arguments to ``search_surface_matches``.
The search reports every strain-envelope record, including shear/twist rejects.
See benchmarks/nanosheet/surface_match_replay_v1/README.md for the finite-domain
argument, archived-case replay and floating-point limits.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np


def determinant_int(matrix: np.ndarray) -> int:
    a, b, c, d = map(int, np.asarray(matrix).reshape(4))
    return a * d - b * c


def relation_key(film_matrix: np.ndarray, substrate_matrix: np.ndarray) -> tuple:
    """Exact substrate_matrix @ inverse(film_matrix), independent of basis ties."""
    a, b, c, d = map(int, np.asarray(film_matrix).reshape(4))
    denominator = a * d - b * c
    if denominator == 0:
        raise ValueError("singular integer film matrix")
    numerators = np.asarray(substrate_matrix, dtype=object) @ np.array([[d, -b], [-c, a]], dtype=object)
    return tuple((value.numerator, value.denominator)
                 for value in (Fraction(int(x), denominator) for x in numerators.flat))


def hnf_matrices(maximum_index: int) -> dict[int, list[np.ndarray]]:
    """Unique column-HNF representatives of all sublattices up to the index."""
    if type(maximum_index) is not int or maximum_index < 1:
        raise ValueError("maximum index must be a positive integer")
    return {index: [np.array([[a, b], [0, index // a]], dtype=np.int64)
                    for a in range(1, index + 1) if index % a == 0
                    for b in range(a)] for index in range(1, maximum_index + 1)}


def reduced_basis(base: np.ndarray, hnf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lattice-preserving Gauss reduction, retaining an integer witness."""
    matrix = hnf.copy()
    for _ in range(256):
        physical = base @ matrix
        left, right = physical.T
        if float(left @ left) > float(right @ right) + 1e-14:
            matrix = matrix[:, [1, 0]]
            continue
        ratio = float(left @ right) / float(left @ left)
        if abs(ratio) <= 0.5 + 1e-12:
            break
        coefficient = math.floor(ratio + 0.5)
        if coefficient == 0:
            raise ArithmeticError("nonzero reduction ratio has zero coefficient")
        matrix[:, 1] -= coefficient * matrix[:, 0]
    else:
        raise ArithmeticError("Gauss reduction did not terminate")
    if determinant_int(matrix) < 0:
        matrix[:, 1] *= -1
    if determinant_int(matrix) != determinant_int(hnf):
        raise ArithmeticError("integer lattice index changed during reduction")
    return base @ matrix, matrix


def deformation_metrics(deformation: np.ndarray) -> dict[str, Any]:
    """Compute analytic 2x2 polar metrics, with NO hidden strain rejection."""
    f = np.asarray(deformation, dtype=float)
    if f.shape != (2, 2) or not np.isfinite(f).all():
        raise ValueError("finite 2x2 deformation required")
    det = float(np.linalg.det(f))
    if det <= 0:
        raise ValueError("proper nonsingular deformation required")
    c = f.T @ f
    center = float(np.trace(c)) / 2
    radius = math.hypot(float(c[0, 0] - c[1, 1]) / 2, float(c[0, 1]))
    maximum = math.sqrt(center + radius)
    stretches = [det / maximum, maximum]
    stretch = (c + det * np.eye(2)) / math.sqrt(float(np.trace(c)) + 2 * det)
    rotation = f @ np.linalg.inv(stretch)
    strains = [value - 1 for value in stretches]
    return {"singular_stretches": stretches, "principal_engineering_strains": strains,
            "maximum_absolute_principal_strain": max(map(abs, strains)),
            "stretch_shear": abs(float(stretch[0, 1])),
            "twist_deg": math.degrees(math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))),
            "area_strain": det - 1, "deformation_2x2": f.tolist()}


def _bounded_vectors(base: np.ndarray, length: float, relative_padding: float) -> tuple[list[np.ndarray], dict]:
    # u = B^-1 (Bu): each component has its own Cauchy--Schwarz bound.
    # This enumeration does not use the archived producers' sigma_min box.
    effective_length = length * (1 + relative_padding)
    inverse_row_norms = np.linalg.norm(np.linalg.inv(base), axis=1)
    limits = [math.ceil(effective_length * value) + 1 for value in inverse_row_norms]
    vectors = []
    for x in range(-limits[0], limits[0] + 1):
        for y in range(-limits[1], limits[1] + 1):
            if x == y == 0:
                continue
            vector = np.array([x, y], dtype=np.int64)
            if float(np.linalg.norm(base @ vector)) <= effective_length:
                vectors.append(vector)
    outer = min((limit + 1) / norm for limit, norm in zip(limits, inverse_row_norms))
    return vectors, {"coefficient_limits": limits, "effective_length_A": effective_length,
                     "omitted_vector_length_lower_bound_A": outer,
                     "outer_guard_margin_A": outer - effective_length}


def search_surface_matches(
    film_basis: np.ndarray, substrate_basis: np.ndarray, *,
    max_film_index: int, max_substrate_index: int,
    max_principal_strain: float, max_twist_deg: float, max_stretch_shear: float,
    atom_proxy_weights: tuple[int, int], atom_proxy_limit: int,
    max_basis_length_A: float | None = None,
    arithmetic_tolerance: float = 1e-12,
    vector_relative_padding: float = 2e-12,
    source_metadata: dict | None = None,
    maximum_correspondences: int | None = None,
) -> dict[str, Any]:
    """Enumerate all proper matches within the explicitly declared finite domain.

    ``max_basis_length_A`` restricts both columns of the canonical reduced film
    basis and its mapped substrate basis. It is NOT a bound on every possible
    equivalent basis of a sublattice. All strain-envelope records are returned;
    ``hard_pass`` additionally requires the declared shear, twist and length.
    ``maximum_correspondences`` is an execution guard: exhaustion raises, never
    returns a truncated result labelled complete. Atom proxy is not emitted N.
    """
    film = np.asarray(film_basis, dtype=float)
    substrate = np.asarray(substrate_basis, dtype=float)
    for name, base in (("film", film), ("substrate", substrate)):
        if base.shape != (2, 2) or not np.isfinite(base).all() or np.linalg.det(base) <= 0:
            raise ValueError(name + " must be a finite proper nonsingular 2x2 column basis")
    for value in (max_principal_strain, max_twist_deg, max_stretch_shear,
                  arithmetic_tolerance, vector_relative_padding):
        if not math.isfinite(value) or value < 0:
            raise ValueError("limits and arithmetic allowances must be finite and nonnegative")
    if max_principal_strain + arithmetic_tolerance >= 1:
        raise ValueError("finite relative-strain domain requires strain+tolerance < 1")
    if len(atom_proxy_weights) != 2 or any(type(x) is not int or x <= 0 for x in atom_proxy_weights):
        raise ValueError("two positive integer atom-proxy weights required")
    if type(atom_proxy_limit) is not int or atom_proxy_limit < 1:
        raise ValueError("positive atom-proxy limit required")
    if max_basis_length_A is not None and (not math.isfinite(max_basis_length_A) or max_basis_length_A <= 0):
        raise ValueError("basis length limit must be finite and positive")
    if maximum_correspondences is not None and (type(maximum_correspondences) is not int or maximum_correspondences < 1):
        raise ValueError("correspondence execution budget must be positive")
    hf, hs = hnf_matrices(max_film_index), hnf_matrices(max_substrate_index)
    rf = {index: [(h, *reduced_basis(film, h)) for h in rows] for index, rows in hf.items()}
    rs = {index: [(h, *reduced_basis(substrate, h)) for h in rows] for index, rows in hs.items()}
    eps = max_principal_strain + arithmetic_tolerance
    area_lower, area_upper = (1 - eps) ** 2, (1 + eps) ** 2
    stats = {"film_HNF": sum(map(len, hf.values())), "substrate_HNF": sum(map(len, hs.values())),
             "determinant_pairs_after_proxy": 0, "determinant_pairs_after_area_and_proxy": 0,
             "HNF_cell_pairs": 0, "SL2Z_correspondences_tested": 0,
             "principal_strain_pass": 0, "stretch_shear_pass": 0, "twist_pass": 0, "raw_hard_pass": 0}
    records, guards = [], []
    for df, films in rf.items():
        for ds, substrates in rs.items():
            proxy = atom_proxy_weights[0] * df + atom_proxy_weights[1] * ds
            if proxy > atom_proxy_limit:
                continue
            stats["determinant_pairs_after_proxy"] += 1
            area_ratio = ds * float(np.linalg.det(substrate)) / (df * float(np.linalg.det(film)))
            if not area_lower - arithmetic_tolerance <= area_ratio <= area_upper + arithmetic_tolerance:
                continue
            stats["determinant_pairs_after_area_and_proxy"] += 1
            for hfilm, a, mfilm in films:
                for hsub, b, msub in substrates:
                    stats["HNF_cell_pairs"] += 1
                    left, gl = _bounded_vectors(b, (1 + eps) * float(np.linalg.norm(a[:, 0])), vector_relative_padding)
                    right, gr = _bounded_vectors(b, (1 + eps) * float(np.linalg.norm(a[:, 1])), vector_relative_padding)
                    guards.extend((gl, gr))
                    for v1 in left:
                        for v2 in right:
                            u = np.column_stack((v1, v2))
                            if determinant_int(u) != 1:
                                continue
                            stats["SL2Z_correspondences_tested"] += 1
                            if maximum_correspondences is not None and stats["SL2Z_correspondences_tested"] > maximum_correspondences:
                                raise RuntimeError("correspondence execution budget exhausted; no complete result")
                            f = b @ u @ np.linalg.inv(a)
                            metrics = deformation_metrics(f)
                            if metrics["maximum_absolute_principal_strain"] > eps:
                                continue
                            stats["principal_strain_pass"] += 1
                            shear_pass = metrics["stretch_shear"] <= max_stretch_shear + arithmetic_tolerance
                            twist_pass = abs(metrics["twist_deg"]) <= max_twist_deg + arithmetic_tolerance
                            lengths = np.r_[np.linalg.norm(a, axis=0), np.linalg.norm(b @ u, axis=0)]
                            length_pass = max_basis_length_A is None or float(max(lengths)) <= max_basis_length_A + arithmetic_tolerance
                            stats["stretch_shear_pass"] += int(shear_pass)
                            stats["twist_pass"] += int(shear_pass and twist_pass)
                            passed = shear_pass and twist_pass and length_pass
                            stats["raw_hard_pass"] += int(passed)
                            effective_sub = msub @ u
                            records.append({"film_HNF": hfilm.tolist(), "substrate_HNF": hsub.tolist(),
                                            "film_matrix": mfilm.tolist(), "substrate_matrix": effective_sub.tolist(),
                                            "relative_SL2Z": u.tolist(), "film_index": df, "substrate_index": ds,
                                            "atom_proxy": proxy, "relation_key": relation_key(mfilm, effective_sub),
                                            "basis_lengths_A": lengths.tolist(), **metrics,
                                            "passes_shear": bool(shear_pass), "passes_twist": bool(twist_pass),
                                            "passes_length": bool(length_pass), "hard_pass": bool(passed)})
    return {"status": "COMPLETE_DECLARED_FINITE_SURFACE_SEARCH", "surface_bases_A": {"film": film.tolist(), "substrate": substrate.tolist()},
            "parameters": {"max_film_index": max_film_index, "max_substrate_index": max_substrate_index,
                           "max_principal_strain": max_principal_strain, "max_twist_deg": max_twist_deg,
                           "max_stretch_shear": max_stretch_shear, "atom_proxy_weights": list(atom_proxy_weights),
                           "atom_proxy_limit": atom_proxy_limit, "max_basis_length_A": max_basis_length_A,
                           "arithmetic_tolerance": arithmetic_tolerance, "vector_relative_padding": vector_relative_padding,
                           "maximum_correspondences": maximum_correspondences},
            "source_metadata": source_metadata or {}, "statistics": stats, "records": records,
            "vector_bound_checks": {"count": len(guards), "all_outer_guards_positive": all(g["outer_guard_margin_A"] > 0 for g in guards),
                                    "minimum_outer_guard_margin_A": min((g["outer_guard_margin_A"] for g in guards), default=None)},
            "limits": ["Finite index, strain, shear, twist and declared canonical-basis length domain only.",
                       "Analytic real-arithmetic coverage argument; floating implementation is not an interval-arithmetic proof.",
                       "Source chemical translation, termination, gap, curved geometry, chemistry and engine convergence require separate evidence.",
                       "Equivalent metric relations are retained; no atomic or chemical symmetry quotient is assumed."]}
