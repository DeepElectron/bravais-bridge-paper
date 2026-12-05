#!/usr/bin/env python3
"""Chemical primitive surface periods and a proper rigid Miller alignment.

The algebraic witnesses are exact integers/rationals. Recognition of a coloured
periodic motif from Cartesian floating point source data is explicitly qualified
by ``chemical_tolerance`` in fractional coordinates. No atom, basis, species or
source cell is snapped, edited, permuted or relaxed by this module.

Completeness is relative to the supplied finite chemical motif and its declared
cell: any motif-preserving translation maps its first site to a site of the same
species. Its finite translation group acts freely on the N sites, so its order
divides N and each rational component has denominator at most N. Ambiguous
numeric recognition raises SurfacePlaneError rather than claiming a primitive
period. This is a construction witness, not evidence of interface chemistry.
"""
from __future__ import annotations

from fractions import Fraction
from functools import reduce
import math
from numbers import Integral

import numpy as np


class SurfacePlaneError(ValueError):
    """An invalid input or an explicitly unresolved chemical-period witness."""


def _require(ok, reason):
    if not ok:
        raise SurfacePlaneError(reason)


def _integer_vector(value, name):
    _require(len(value) == 3 and all(isinstance(x, Integral) and not isinstance(x, bool) for x in value),
             f"{name}: three integers required")
    return tuple(int(x) for x in value)


def _egcd(a, b):
    """Return g>=0 and x,y with a*x+b*y=g, including signed arguments."""
    old_r, r, old_x, x, old_y, y = abs(a), abs(b), 1, 0, 0, 1
    while r:
        q = old_r // r
        old_r, r = r, old_r - q*r
        old_x, x = x, old_x - q*x
        old_y, y = y, old_y - q*y
    return old_r, old_x*(1 if a >= 0 else -1), old_y*(1 if b >= 0 else -1)


def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _columns(vectors):
    return [list(row) for row in zip(*vectors)]


def _fraction_record(value):
    if isinstance(value, (list, tuple)):
        return [_fraction_record(x) for x in value]
    f = Fraction(value)
    return [f.numerator, f.denominator]


def _integer_plane(h):
    """A positively oriented saturated kernel, with det[K,w]=h.w=1."""
    a, b, c = h
    if a == 0 and b == 0:
        # Primitive h means c is +1 or -1 here.
        k1, k2, w = [1, 0, 0], [0, c, 0], [0, 0, c]
    else:
        g, u, v = _egcd(a, b)
        one, s, t = _egcd(g, c)
        _require(one == 1, "Internal primitive-Miller Bezout failure")
        k1, k2, w = [-b//g, a//g, 0], [-u*c, -v*c, g], [u*s, v*s, t]
    inverse = [_cross(k2, w), _cross(w, k1), _cross(k1, k2)]
    _require(_cross(k1, k2) == list(h) and _dot(h, w) == 1,
             "Internal saturated-plane witness failure")
    completion = _columns([k1, k2, w])
    product = [[_dot(row, column) for column in [k1, k2, w]] for row in inverse]
    _require(product == [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
             "Internal unimodular-completion inverse failure")
    return [k1, k2], w, completion, inverse


def _motif_permutation(frac, species, shift, tolerance, guard):
    """Full coloured permutation, with explicit near-threshold ambiguity."""
    permutation, maximum = [], 0.0
    for i, p in enumerate(frac):
        delta = frac - (p + shift)
        delta -= np.rint(delta)
        distances = np.max(np.abs(delta), axis=1)
        same = np.asarray([s == species[i] for s in species])
        near = np.nonzero(same & (np.abs(distances - tolerance) <= guard))[0]
        _require(not len(near), f"UNRESOLVED_MOTIF_THRESHOLD: source row {i+1}")
        matches = np.nonzero(same & (distances < tolerance))[0]
        if not len(matches):
            return None, float(np.min(distances[same]))
        _require(len(matches) == 1, f"AMBIGUOUS_COLOURED_SITE: source row {i+1}")
        j = int(matches[0])
        permutation.append(j)
        maximum = max(maximum, float(distances[j]))
    _require(len(set(permutation)) == len(frac), "UNRESOLVED_NONBIJECTIVE_MOTIF_MAP")
    return permutation, maximum


def _recognize_fraction(value, bound, tolerance, guard):
    """Recognize, rather than snap, a unique bounded rational modulo one."""
    value = float(value) % 1.0
    candidates, near = set(), set()
    for denominator in range(1, bound+1):
        midpoint = math.floor(value*denominator)
        for numerator in range(midpoint-1, midpoint+3):
            f = Fraction(numerator % denominator, denominator)
            delta = abs(float(f) - value)
            distance = min(delta, 1.0-delta)
            if abs(distance-tolerance) <= guard:
                near.add(f)
            if distance < tolerance:
                candidates.add(f)
    _require(not near, "UNRESOLVED_RATIONAL_THRESHOLD")
    _require(len(candidates) == 1,
             "UNRESOLVED_RATIONAL_PERIOD: unique denominator<=basis-count fraction required")
    return next(iter(candidates))


def _chemical_group(frac, species, tolerance, guard):
    n = len(frac)
    group, diagnostics, maximum = {}, [], 0.0
    for row, s in enumerate(species):
        if s != species[0]:
            continue
        shift = (frac[row] - frac[0]) % 1.0
        permutation, residual = _motif_permutation(frac, species, shift, tolerance, guard)
        if permutation is None:
            diagnostics.append({"target_basis_row": row+1, "classification": "NOT_CHEMICAL_TRANSLATION",
                                "failed_row_minimum_fractional_residual": residual})
            continue
        exact = tuple(_recognize_fraction(x, n, tolerance, guard) for x in shift)
        rational_shift = np.asarray([float(x) for x in exact])
        rechecked, rational_residual = _motif_permutation(frac, species, rational_shift, tolerance, guard)
        _require(rechecked is not None and rechecked == permutation,
                 "UNRESOLVED_RATIONAL_MOTIF_MAP")
        _require(exact not in group, "AMBIGUOUS_DUPLICATE_TRANSLATION_CLASS")
        group[exact] = {"permutation_1based": [j+1 for j in permutation],
                        "raw_candidate_max_fractional_residual": residual,
                        "rational_shift_max_fractional_residual": rational_residual}
        maximum = max(maximum, residual, rational_residual)
        diagnostics.append({"target_basis_row": row+1, "classification": "CHEMICAL_TRANSLATION",
                            "rational_class": _fraction_record(exact)})
    zero = (Fraction(0),)*3
    _require(zero in group and n % len(group) == 0, "UNRESOLVED_CHEMICAL_GROUP_ORDER")
    for a in group:
        _require(tuple((-x) % 1 for x in a) in group, "UNRESOLVED_CHEMICAL_GROUP_INVERSE")
        for b in group:
            c = tuple((x+y) % 1 for x, y in zip(a, b))
            _require(c in group, "UNRESOLVED_CHEMICAL_GROUP_CLOSURE")
            # The rational group also has the same exact action on source rows.
            pa, pb, pc = [group[z]["permutation_1based"] for z in (a, b, c)]
            _require([pb[j-1] for j in pa] == pc, "UNRESOLVED_COLOURED_GROUP_ACTION")
    classes = sorted(group)
    return classes, {
        "basis_count": n, "order": len(classes), "denominator_bound": n,
        "rational_classes": _fraction_record(classes),
        "motif_permutations": [group[c] for c in classes],
        "candidate_diagnostics": diagnostics, "group_closed": True,
        "group_order_divides_basis_count": True,
        "maximum_fractional_motif_residual": maximum,
    }


def _bezout_list(values):
    gcd_value, coefficients = 0, [0]*len(values)
    for index, value in enumerate(values):
        gcd_value, old_scale, new_scale = _egcd(gcd_value, value)
        coefficients = [old_scale*x for x in coefficients]
        coefficients[index] += new_scale
    _require(_dot(coefficients, values) == gcd_value, "Internal Bezout-list failure")
    return gcd_value, coefficients


def _rational_plane_hnf(alphas):
    """Generated rational 2D lattice, including certificates both directions."""
    d = reduce(math.lcm, (x.denominator for alpha in alphas for x in alpha), 1)
    generators = [[d, 0], [0, d]] + [[int(d*x) for x in alpha] for alpha in alphas]
    xs, ys = [g[0] for g in generators], [g[1] for g in generators]
    c, p = _bezout_list(ys)
    _require(c > 0, "Internal nonpositive plane-HNF y period")
    x0 = _dot(p, xs)
    horizontal = [x - (y//c)*x0 for x, y in zip(xs, ys)]
    a, q = _bezout_list(horizontal)
    _require(a > 0, "Internal nonpositive plane-HNF x period")
    first_coefficients = [q[j] - sum(q[i]*(ys[i]//c) for i in range(len(q)))*p[j]
                          for j in range(len(q))]
    b = x0 % a
    adjustment = (x0-b)//a
    second_coefficients = [p[j]-adjustment*first_coefficients[j] for j in range(len(p))]
    hnf = [[a, b], [0, c]]
    coefficients = _columns([first_coefficients, second_coefficients])
    coordinates = []
    for x, y in generators:
        _require(y % c == 0 and (x-b*(y//c)) % a == 0, "Internal plane-HNF generator membership")
        coordinates.append([(x-b*(y//c))//a, y//c])
    for column, witness in zip([[a, 0], [b, c]], [first_coefficients, second_coefficients]):
        _require([_dot(xs, witness), _dot(ys, witness)] == column,
                 "Internal plane-HNF basis generation witness")
    return d, hnf, _columns(generators), coefficients, _columns(coordinates)


def build_surface_plane(source, hkl, *, target_frame_columns,
                        native_inplane_direction=None, chemical_tolerance=1e-10):
    """Return a primitive chemical plane and proper native-to-world rotation.

    ``hkl`` is expressed in the unchanged declared source cell. Its gcd is
    removed, retaining the requested normal sign. ``target_frame_columns`` is
    a proper orthonormal Cartesian frame; its third column is the world normal.
    Optional roll direction is a nonzero integer source-cell direction with
    h.dot(direction)==0. Otherwise the deterministic first primitive surface
    vector sets the tangent. The source dict is never mutated.
    """
    h_input = _integer_vector(hkl, "Miller index")
    divisor = reduce(math.gcd, (abs(x) for x in h_input))
    _require(divisor > 0, "Nonzero Miller index required")
    h = tuple(x//divisor for x in h_input)
    cell = np.asarray(source["cell_columns_A"], dtype=float)
    basis = np.asarray(source["basis_cartesian_A"], dtype=float)
    species = list(source["basis_species"])
    _require(cell.shape == (3, 3) and np.isfinite(cell).all() and np.linalg.det(cell) > 0,
             "Proper finite source cell required")
    _require(len(species) > 0 and basis.shape == (len(species), 3) and np.isfinite(basis).all(),
             "Finite chemical basis and species required")
    _require(all(isinstance(s, str) and s for s in species), "Nonempty species names required")
    _require(math.isfinite(chemical_tolerance) and chemical_tolerance > 0,
             "Positive finite chemical tolerance required")
    frame = np.asarray(target_frame_columns, dtype=float)
    _require(frame.shape == (3, 3) and np.isfinite(frame).all() and
             np.max(np.abs(frame.T@frame-np.eye(3))) <= 1e-10 and
             abs(np.linalg.det(frame)-1) <= 1e-10, "Proper orthonormal target frame required")
    inverse_cell = np.linalg.inv(cell)
    raw_frac = basis @ inverse_cell.T
    frac = raw_frac % 1.0
    # Diagnostic uncertainty buffer for decisions at the tolerance boundary.
    # This does not enlarge the chemical acceptance threshold.
    guard = 64*np.finfo(float).eps*max(1.0, float(np.max(np.abs(raw_frac))))*float(np.linalg.cond(cell))
    _require(guard < chemical_tolerance/4, "UNRESOLVED_SOURCE_NUMERIC_CONDITIONING")
    classes, group = _chemical_group(frac, species, chemical_tolerance, guard)
    kernel, complement, completion, completion_inverse = _integer_plane(h)
    plane_classes, alphas = [], []
    for translation in classes:
        level = _dot(h, translation)
        if level.denominator != 1:
            continue
        representative = tuple(x-level*w for x, w in zip(translation, complement))
        coords = [_dot(row, representative) for row in completion_inverse]
        _require(coords[2] == 0, "Internal chemical plane-class normal coordinate")
        plane_classes.append(translation)
        alphas.append(tuple(x % 1 for x in coords[:2]))
    _require(len(set(alphas)) == len(alphas), "Internal nonbijective plane-class coordinates")
    d, hnf, generators, hnf_coefficients, generator_coordinates = _rational_plane_hnf(alphas)
    determinant = Fraction(hnf[0][0]*hnf[1][1], d*d)
    _require(determinant == Fraction(1, len(plane_classes)),
             "Internal chemical primitive-plane index witness failure")
    fractional_columns = [[sum(Fraction(kernel[j][row])*Fraction(hnf[j][column], d) for j in range(2))
                           for column in range(2)] for row in range(3)]
    _require(all(_dot(h, [fractional_columns[row][column] for row in range(3)]) == 0
                 for column in range(2)), "Internal exact surface normal failure")
    native_columns = cell @ np.asarray([[float(x) for x in row] for row in fractional_columns])
    period_permutations = []
    for column in range(2):
        shift = np.asarray([float(row[column] % 1) for row in fractional_columns])
        permutation, residual = _motif_permutation(frac, species, shift, chemical_tolerance, guard)
        _require(permutation is not None, "UNRESOLVED_PRIMITIVE_SURFACE_MOTIF")
        period_permutations.append({"permutation_1based": [j+1 for j in permutation],
                                    "maximum_fractional_residual": residual})
    reciprocal = inverse_cell.T @ np.asarray(h, dtype=float)
    normal = reciprocal / np.linalg.norm(reciprocal)
    direction = None
    if native_inplane_direction is not None:
        direction = _integer_vector(native_inplane_direction, "Native in-plane direction")
        _require(any(direction) and _dot(h, direction) == 0, "Roll direction must be a nonzero in-plane integer direction")
        tangent = cell @ np.asarray(direction, dtype=float)
    else:
        tangent = native_columns[:, 0].copy()
    tangent = tangent - normal*np.dot(normal, tangent)
    _require(np.linalg.norm(tangent) > 0, "Unresolved native tangent")
    tangent /= np.linalg.norm(tangent)
    native_frame = np.column_stack([tangent, np.cross(normal, tangent), normal])
    rotation = frame @ native_frame.T
    _require(np.max(np.abs(rotation.T@rotation-np.eye(3))) <= 1e-10 and
             abs(np.linalg.det(rotation)-1) <= 1e-10, "Unresolved proper rigid alignment")
    return {
        "status": "EXACT_RATIONAL_CHEMICAL_PLANE_WITH_FLOAT_MOTIF_WITNESS",
        "source_id": source.get("source_id"), "source_receipt": source.get("source_receipt"),
        "miller_input": list(h_input), "miller_primitive": list(h),
        "nativechemicalsurface_columns_A": native_columns.tolist(),
        "rotation_native_to_world": rotation.tolist(),
        "native_reciprocal_normal_Ainv": reciprocal.tolist(),
        "native_unit_normal": normal.tolist(), "native_frame_columns": native_frame.tolist(),
        "target_frame_columns": frame.tolist(),
        "native_inplane_direction": None if direction is None else list(direction),
        "chemical_translation_group": group,
        "plane_translation_lattice": {
            "integer_kernel_columns": _columns(kernel), "bezout_complement": complement,
            "unimodular_completion_columns": completion,
            "completion_inverse_integer": completion_inverse, "completion_determinant": 1,
            "plane_class_count": len(plane_classes),
            "plane_classes_rational": _fraction_record(plane_classes),
            "plane_class_coordinates_rational": _fraction_record(alphas),
            "common_denominator_D": d, "scaled_generator_columns": generators,
            "integer_hnf_columns": hnf, "hnf_basis_generator_coefficients": hnf_coefficients,
            "generator_hnf_integer_coordinates": generator_coordinates,
            "determinant_rational": _fraction_record(determinant),
            "fractional_surface_columns_rational": _fraction_record(fractional_columns),
            "primitive_period_motif_permutations": period_permutations,
            "primitive_index_relative_to_integer_plane": len(plane_classes),
        },
        "numeric_witnesses": {
            "chemical_tolerance_fractional": chemical_tolerance,
            "near_threshold_arithmetic_guard_fractional": guard,
            "source_cell_condition_number": float(np.linalg.cond(cell)),
            "normal_dot_native_periods": (reciprocal @ native_columns).tolist(),
            "rotation_orthogonality_max_error": float(np.max(np.abs(rotation.T@rotation-np.eye(3)))),
            "rotation_determinant": float(np.linalg.det(rotation)),
            "normal_world_alignment_max_error": float(np.max(np.abs(rotation@normal-frame[:, 2]))),
            "tangent_world_alignment_max_error": float(np.max(np.abs(rotation@tangent-frame[:, 0]))),
            "native_primitive_surface_area_A2": float(np.linalg.norm(np.cross(native_columns[:, 0], native_columns[:, 1]))),
        },
        "claim_scope": "Exact rational/integer primitive-plane algebra conditional on the declared finite coloured motif recognized at the reported fractional tolerance; rigid alignment only, with unchanged original source cell/basis/species. No interface registry, bonding, relaxation, electronic or physical-convergence guarantee.",
    }
