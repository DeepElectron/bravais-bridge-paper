"""Pure saved-source force proposals and exact affine-chord conditions.

No engine, optimizer, source construction or coordination template is used.
The caller supplies the current inventory, raw forces and CAD polynomials.
Source-slot positions remain source references, rather than moved coordinates.
"""
from copy import deepcopy
from fractions import Fraction as Q
import hashlib
import json
import math
import struct


def _require_finite_saved_domain(model):
    """Read existing legacy or canonical geometry, without adding model fields."""
    declarations = []
    if 'geometry' in model:
        declarations.append(model['geometry'].get('pbc'))
    geometry = model.get('construction', {}).get('geometry')
    if geometry is not None:
        declarations.append(geometry.get('pbc'))
    if (not declarations or any(pbc != [False] * 3 for pbc in declarations)
            or ('periodicity' in model and model['periodicity'] != [False] * 3)):
        raise ValueError('Consistent explicit finite FFF saved model required')


def propose_saved_force_step(model, raw_forces_by_id, movable_ids, *, h_A,
                             anchor_ids):
    """Propose h*F/max(|F|) on explicit unanchored IDs of a finite saved model.

    Force keys are public/source atom IDs, not engine IDs. Anchors have zero
    motion; scale uses only the declared unanchored movable set. All other
    coordinates and the input model/source slots are unchanged. A proposal is
    not a geometrically qualified endpoint or a measured energy difference.
    """
    atoms = {a['id']: a for a in model['atoms']}
    if len(atoms) != len(model['atoms']) or not atoms:
        raise ValueError('Distinct nonempty saved atom identities required')
    _require_finite_saved_domain(model)
    keys = [tuple(a['source_key']) for a in atoms.values()]
    if len(set(keys)) != len(keys):
        raise ValueError('Distinct saved source identities required')
    movable, anchors = set(movable_ids), set(anchor_ids)
    if not movable or not movable <= atoms.keys() or not anchors <= atoms.keys():
        raise ValueError('Explicit movable and anchor identities required')
    free = sorted(movable - anchors)
    if not free or not math.isfinite(h_A) or h_A <= 0:
        raise ValueError('Positive finite h and an unanchored movable site required')
    xyz = {i: list(a['xyz_A']) for i, a in atoms.items()}
    if any(len(p) != 3 or not all(math.isfinite(v) for v in p) for p in xyz.values()):
        raise ValueError('Finite three-dimensional saved coordinates required')
    forces = {i: list(raw_forces_by_id[i]) for i in free}
    if any(len(f) != 3 or not all(math.isfinite(v) for v in f) for f in forces.values()):
        raise ValueError('Finite three-dimensional raw movable forces required')
    # Operation order is the actually measured producer's norm and h*F/scale.
    scale = max(math.sqrt(math.fsum(v*v for v in f)) for f in forces.values())
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Positive finite raw force scale required')
    nominal, actual = {}, {}
    for i in free:
        nominal[i] = [h_A*v/scale for v in forces[i]]
        xyz[i] = [atoms[i]['xyz_A'][k] + nominal[i][k] for k in range(3)]
        actual[i] = [xyz[i][k] - atoms[i]['xyz_A'][k] for k in range(3)]
    prediction = -math.fsum(forces[i][k]*actual[i][k] for i in free for k in range(3))
    return {'status': 'PROPOSED_NOT_QUALIFIED', 'coordinates_A': xyz,
            'movable_ids': sorted(movable), 'unanchored_movable_ids': free,
            'explicit_anchor_ids': sorted(anchors), 'h_A': h_A,
            'force_scale_eV_per_A': scale, 'nominal_displacement_A': nominal,
            'actual_displacement_A': actual,
            'predicted_first_order_delta_E_eV': prediction,
            'prediction_is_measured_energy': False,
            'source_reference_policy': 'Input atoms/source keys/source slots are immutable references',
            'qualification': 'Requires declared chord conditions; no convergence or physical credit'}


def certify_affine_source_chord(model, end_coordinates_A, *, movable_ids,
                                floor_A, source_edges, material_cutoffs_A,
                                cad_residuals, fixed_pair_clearance_reference=None):
    """Certify declared quadratic conditions on p(t)=p0+t(p1-p0), t in [0,1].

    source_edges explicitly lists all retained source edges incident to a
    declared movable site, with arbitrary source coordination. Their actual
    slot/source-key identity is checked. CAD residual rows supply identity,
    condition, coefficients, strict and frozen_coefficient_authority: the
    residual must be >=0 (or >0). This certifies those caller predicates only,
    not an unspecified analytic CAD or a disjunction omitted by the caller.

    Every pair involving a declared movable ID is checked against the original
    floor. Constant fixed pairs are not recomputed. Their clearance can only
    inherit the explicit caller reference conditionally; no reference is a
    new independent verification of that evidence. No angle/chemical claim.
    """
    def q(value):
        if isinstance(value, Q):
            return value
        if isinstance(value, int):
            return Q(value)
        if not math.isfinite(value):
            raise ValueError('Finite frozen coefficients required')
        return Q.from_float(float(value))

    def rational(value):
        return [value.numerator, value.denominator]

    def evidence(value):
        return {'exact': rational(value), 'display': float(value)}

    def extrema(poly):
        if not 1 <= len(poly) <= 3:
            raise ValueError('Explicit degree-zero/one/two residual required')
        c = list(poly) + [Q(0)] * (3-len(poly))
        points = [(c[0], Q(0)), (sum(c), Q(1))]
        if c[2] != 0:
            t = -c[1] / (2*c[2])
            if 0 < t < 1:
                points.append((c[0]+c[1]*t+c[2]*t*t, t))
        return min(points), max(points)

    def row(condition, poly, *, strict, identity):
        low, high = extrema(poly)
        return {'condition': condition, 'identity': identity,
                'polynomial_coefficients': list(map(rational, poly)),
                'minimum': evidence(low[0]), 'minimum_t': rational(low[1]),
                'maximum': evidence(high[0]), 'maximum_t': rational(high[1]),
                'required': '> 0' if strict else '>= 0',
                'passed': low[0] > 0 if strict else low[0] >= 0}

    atoms = {a['id']: a for a in model['atoms']}
    if len(atoms) != len(model['atoms']) or not atoms:
        raise ValueError('Distinct nonempty saved atom identities required')
    _require_finite_saved_domain(model)
    ids, movable = sorted(atoms), set(movable_ids)
    if not movable or not movable <= atoms.keys() or set(end_coordinates_A) != set(atoms):
        raise ValueError('Complete same-inventory endpoint and explicit movable IDs required')
    if not math.isfinite(floor_A) or floor_A <= 0:
        raise ValueError('Positive finite original engineering floor required')
    if any(len(p) != 3 or not all(math.isfinite(v) for v in p)
           for p in [*(a['xyz_A'] for a in atoms.values()), *end_coordinates_A.values()]):
        raise ValueError('Finite three-dimensional start and end coordinates required')
    fixed = set(atoms) - movable
    if any(struct.pack('>3d', *atoms[i]['xyz_A']) != struct.pack('>3d', *end_coordinates_A[i]) for i in fixed):
        raise ValueError('Coordinates outside the explicit movable set changed')
    source_keys = {i: tuple(a['source_key']) for i, a in atoms.items()}
    if len(set(source_keys.values())) != len(atoms):
        raise ValueError('Distinct saved source keys required')
    slots = {int(i): rows for i, rows in model['source_slots'].items()}
    if set(slots) != set(atoms):
        raise ValueError('Complete current source-slot host inventory required')
    retained_edges = set()
    for i in ids:
        for s in slots[i]:
            j = s['present_id']
            if j is None:
                continue
            if (j not in atoms or j == i or tuple(s['neighbor_key']) != source_keys[j]
                    or atoms[i]['material'] != atoms[j]['material']):
                raise ValueError('Retained source-slot identity/material mismatch')
            if i in movable or j in movable:
                retained_edges.add(tuple(sorted((i, j))))
    declared = [tuple(sorted(pair)) for pair in source_edges]
    if (any(len(pair) != 2 for pair in declared) or len(set(declared)) != len(declared)
            or set(declared) != retained_edges):
        raise ValueError('Explicit edges must cover actual affected retained source graph exactly')
    for i, j in declared:
        if not (any(s['present_id'] == j and tuple(s['neighbor_key']) == source_keys[j] for s in slots[i])
                and any(s['present_id'] == i and tuple(s['neighbor_key']) == source_keys[i] for s in slots[j])):
            raise ValueError('Reciprocal retained source identity required')
    start = {i: list(map(q, atoms[i]['xyz_A'])) for i in ids}
    end = {i: list(map(q, end_coordinates_A[i])) for i in ids}
    delta = {i: [end[i][k]-start[i][k] for k in range(3)] for i in ids}

    def distance_poly(i, j):
        a = [start[i][k]-start[j][k] for k in range(3)]
        d = [delta[i][k]-delta[j][k] for k in range(3)]
        return [sum(v*v for v in a), 2*sum(x*y for x, y in zip(a, d)), sum(v*v for v in d)]

    floor2, count, failed, interior = q(floor_A)**2, 0, 0, 0
    worst, failure_rows, digest = None, [], hashlib.sha256()
    for i in sorted(movable):
        for j in ids:
            if i == j or (j in movable and j < i):
                continue
            poly = distance_poly(i, j)
            low, _ = extrema(poly)
            margin = low[0]-floor2
            count += 1
            interior += int(0 < low[1] < 1)
            pair = sorted((i, j))
            record = {'public_ids': pair, 'minimum_squared_distance_A2': evidence(low[0]),
                      'minimum_t': rational(low[1]), 'minimum_floor_squared_margin_A2': evidence(margin),
                      'distance_squared_coefficients': list(map(rational, poly))}
            digest.update((json.dumps([pair, list(map(rational, poly)), rational(low[0]), rational(low[1])],
                                      separators=(',', ':'))+'\n').encode())
            if worst is None or margin < worst[0]:
                worst = (margin, record)
            if margin < 0:
                failed += 1
                if len(failure_rows) < 16:
                    failure_rows.append(record)
    expected = len(movable)*len(ids)-len(movable)*(len(movable)+1)//2
    if count != expected:
        raise ValueError('Complete affected-pair coverage failed')
    source_rows = []
    for i, j in sorted(declared):
        material = atoms[i]['material']
        cutoff = material_cutoffs_A[material]
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError('Positive finite explicit material source cutoff required')
        poly = distance_poly(i, j)
        bound = [q(cutoff)**2-poly[0], -poly[1], -poly[2]]
        r = row('source distance squared < original material cutoff squared', bound,
                strict=True, identity=[i, j])
        r.update(material=material, cutoff_A=cutoff, chemical_bond_credit=False)
        source_rows.append(r)
    cad_rows = []
    for spec in cad_residuals:
        if type(spec['strict']) is not bool or not spec['frozen_coefficient_authority']:
            raise ValueError('Explicit CAD strictness and frozen coefficient authority required')
        r = row(spec['condition'], list(map(q, spec['coefficients'])),
                strict=spec['strict'], identity=deepcopy(spec['identity']))
        r['frozen_coefficient_authority'] = deepcopy(spec['frozen_coefficient_authority'])
        cad_rows.append(r)
    checks = {'same_inventory_source_identity': True, 'outside_movable_set_bitwise_fixed': True,
              'all_affected_pairs_original_floor': failed == 0,
              'all_affected_retained_source_edges_strict_cutoff': all(r['passed'] for r in source_rows),
              'all_caller_CAD_polynomial_conditions': all(r['passed'] for r in cad_rows)}
    return {'status': 'CERTIFIED_DECLARED_CONDITIONS' if all(checks.values()) else 'DECLARED_CONDITION_NOT_CERTIFIED',
            'passed': all(checks.values()), 'checks': checks,
            'atom_count': len(ids), 'movable_ids': sorted(movable), 'fixed_atom_count': len(fixed),
            'pair_chord_count': count, 'pair_expected_count': expected,
            'pair_interior_minimum_count': interior, 'pair_failure_count': failed,
            'pair_failure_rows': failure_rows, 'pair_failure_rows_omitted': max(0, failed-len(failure_rows)),
            'worst_pair': worst[1], 'complete_pair_polynomial_minimum_stream_SHA256': digest.hexdigest(),
            'source_edges': source_rows, 'CAD_polynomial_conditions': cad_rows,
            'fixed_pair_clearance_reference': deepcopy(fixed_pair_clearance_reference),
            'fixed_pair_clearance_credit': 'CONDITIONAL_ON_CALLER_EVIDENCE_AND_UNCHANGED_FIXED_COORDINATES' if fixed_pair_clearance_reference else 'NOT_CERTIFIED',
            'CAD_credit': 'Caller-declared polynomial conditions only; no unspecified geometry or omitted disjunction',
            'scope': 'Exact rational affine chord from saved binary64 endpoints; affected pair floor and actual source graph',
            'excluded_credit': ['full-chord angles', 'energy descent', 'physical validity', 'chemical bonds', 'independent fixed-pair verification']}
