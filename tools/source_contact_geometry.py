"""Exact fixed-coordinate FFF clearance and explicit source-edge geometry.

The 27-bucket arithmetic follows the executed source-aware selection's
Fraction proof. This pure function selects no mask, contact graph or bonds.
Its exact statements concern the represented binary64 coordinates/parameters.
"""
from collections import defaultdict
from fractions import Fraction
import itertools
import math


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _q(value, label):
    _require(type(value) in (int,float) and math.isfinite(value), 'Finite numeric '+label+' required')
    return Fraction.from_float(float(value))


def _exact(value):
    return [value.numerator,value.denominator]


def audit_fixed_source_geometry(model, *, floor_A, material_cutoffs_A, bucket_width_A):
    """Audit every possible floor conflict and every declared retained source edge.

    If ||p-q|| < floor <= width, each component differs by less than width,
    so its rational floor-bucket indices differ by at most one. Conversely an
    untested bucket-index gap >=2 implies a component separation >width.
    Therefore 27 buckets prove complete floor coverage; they prove the global
    minimum only when the measured minimum is strictly below width. Native
    source edges outside these buckets are checked directly, once per edge.
    The source-edge acceptance convention is strict distance < material cutoff;
    the hard floor is closed distance >=floor. No sqrt enters either decision.
    """
    _require(model.get('periodicity') == [False]*3 and
             model.get('construction',{}).get('geometry',{}).get('pbc') == [False]*3,
             'Matching explicit top-level and construction.geometry FFF declarations required')
    floor, width = _q(floor_A,'floor'), _q(bucket_width_A,'bucket width')
    _require(floor > 0 and width >= floor, 'Positive bucket width >= positive floor required')
    floor2, width2 = floor*floor, width*width
    atoms = model['atoms']; byid = {}; bykey = {}; positions = {}
    for atom in atoms:
        i = atom['id']; key = atom['source_key']
        _require(type(i) is int and i > 0 and i not in byid, 'Unique positive integer atom ID required')
        _require(len(key) == 6 and all(type(v) is str and v for v in key[:3]) and
                 all(type(v) is int for v in key[3:]) and key[0] == atom['material'], 'Complete material/source/basis/tile identity required')
        _require(tuple(key) not in bykey and type(atom['species']) is str and atom['species'], 'Unique source key and species required')
        for field,index in [('source_id',1),('basis_id',2)]:
            if field in atom:
                _require(atom[field] == key[index], 'Atom field differs from source key: '+field)
        if 'tile' in atom:
            _require(atom['tile'] == key[3:], 'Atom tile differs from source key')
        _require(len(atom['xyz_A']) == 3, 'Three world coordinates required')
        positions[i] = tuple(_q(v,'world coordinate') for v in atom['xyz_A'])
        byid[i] = atom; bykey[tuple(key)] = i
    _require(byid, 'Nonempty fixed inventory required')
    materials = {a['material'] for a in atoms}
    _require(set(material_cutoffs_A) == materials, 'Every material requires its explicit source cutoff')
    cutoffs = {m:_q(v,'source cutoff') for m,v in material_cutoffs_A.items()}
    _require(all(v > 0 for v in cutoffs.values()), 'Positive material source cutoffs required')
    slots = {}
    for key,rows in model['source_slots'].items():
        _require(type(key) in (int,str), 'Slot host ID must be integer or serialized integer')
        i = int(key)
        _require(i in byid and i not in slots, 'Complete unique slot host IDs required')
        slots[i] = rows
    _require(set(slots) == set(byid), 'All atoms require their full original source slot list')
    degrees = model.get('construction',{}).get('source_degrees_by_basis')
    directed = set(); source_pairs = set(); unresolved = []; slot_count = 0
    for i,rows in slots.items():
        host = byid[i]; seen_keys = set()
        if degrees is not None:
            _require(len(rows) == degrees[host['material']][host['source_key'][2]], 'Declared per-basis source degree differs from slots')
        if 'source_coordination_target' in host:
            _require(len(rows) == host['source_coordination_target'], 'Host source degree differs from full slots')
        for index,slot in enumerate(rows):
            slot_count += 1; key = slot['neighbor_key']; target = slot['present_id']
            _require(len(key) == 6 and key[:2] == host['source_key'][:2] and type(key[2]) is str and
                     all(type(v) is int for v in key[3:]), 'Original material-source ghost identity required')
            _require(tuple(key) not in seen_keys and tuple(key) != tuple(host['source_key']), 'Duplicate or zero source slot')
            seen_keys.add(tuple(key))
            _require(len(slot['position_A']) == 3 and all(math.isfinite(float(v)) for v in slot['position_A']), 'Finite complete ghost coordinates required')
            _require(type(slot['inside_regions']) is list and set(slot['inside_regions']) <= materials, 'Explicit known ghost region memberships required')
            actual = bykey.get(tuple(key))
            if target is None:
                _require(actual is None, 'Present source target incorrectly marked absent')
                if host['material'] in slot['inside_regions']:
                    unresolved.append(dict(host_atom_id=i,source_slot_zero_based=index,neighbor_key=list(key),
                        ghost_xyz_A=list(slot['position_A']),inside_regions=list(slot['inside_regions']),
                        reason='UNRESOLVED_OWNED_SOURCE_SLOT; not a CAD cut'))
            else:
                _require(type(target) is int and target != i and target in byid and actual == target,
                         'Present source target differs from complete retained identity')
                _require(byid[target]['material'] == host['material'], 'This explicit source graph is material-specific')
                directed.add((i,target)); source_pairs.add(tuple(sorted((i,target))))
    _require(all((j,i) in directed for i,j in directed) and len(directed) == 2*len(source_pairs),
             'Every retained source edge must preserve reciprocity')
    ids = sorted(byid)
    def identity(i):
        atom = byid[i]
        return dict(atom_id=i,material=atom['material'],species=atom['species'],source_key=list(atom['source_key']))
    def distance2(i,j):
        return sum((positions[i][k]-positions[j][k])**2 for k in range(3))
    def pair_row(i,j,squared):
        return dict(atom_ids=[i,j],identities=[identity(i),identity(j)],squared_distance_exact_A2=_exact(squared),
            squared_floor_margin_exact_A2=_exact(squared-floor2),retained_source_edge=(i,j) in source_pairs,
            chemical_bond_credit=False)
    cells = {i:tuple(v//width for v in positions[i]) for i in ids}
    buckets = defaultdict(list)
    for i in ids:
        buckets[cells[i]].append(i)
    offsets = tuple(itertools.product((-1,0,1),repeat=3))
    measured = {}; conflicts = []; cross_proximities = []; bucket_tests = 0
    for i in ids:
        for offset in offsets:
            target = tuple(cells[i][k]+offset[k] for k in range(3))
            for j in buckets.get(target,()):
                if j <= i:
                    continue
                squared = distance2(i,j); measured[(i,j)] = squared; bucket_tests += 1
                if squared < floor2:
                    conflicts.append(pair_row(i,j,squared))
                if byid[i]['material'] != byid[j]['material'] and squared < width2:
                    row = pair_row(i,j,squared)
                    row['classification'] = 'CROSS_MATERIAL_PROXIMITY_WITHIN_BUCKET_WIDTH; no contact/bond assignment'
                    cross_proximities.append(row)
    _require(len(measured) == bucket_tests, 'Duplicate near-bucket distance evaluation')
    retained = []; reused = 0; outside = 0
    for i,j in sorted(source_pairs):
        pair = (i,j)
        if pair in measured:
            squared = measured[pair]; reused += 1
        else:
            squared = distance2(i,j); measured[pair] = squared; outside += 1
        material = byid[i]['material']; cutoff2 = cutoffs[material]**2
        row = pair_row(i,j,squared)
        row.update(material=material,source_cutoff_A=float(cutoffs[material]),source_cutoff_exact_A=_exact(cutoffs[material]),
            squared_source_cutoff_margin_exact_A2=_exact(cutoff2-squared),strict_source_cutoff_passed=squared < cutoff2)
        retained.append(row)
    minimum = None
    if measured:
        pair,squared = min(measured.items(),key=lambda item:(item[1],item[0]))
        minimum = pair_row(*pair,squared)
        minimum.update(display_distance_A=math.sqrt(float(squared)),global_minimum_certified=squared < width2,
            scope='All measured 27-bucket pairs plus declared source edges; global minimum only if exact squared distance < width squared')
    source_failures = [r['atom_ids'] for r in retained if not r['strict_source_cutoff_passed']]
    passed = not conflicts and not source_failures and not unresolved
    return dict(status='FIXED_FFF_SOURCE_GEOMETRY_PASS' if passed else 'FIXED_FFF_SOURCE_GEOMETRY_FAIL',passed=passed,
        atoms=len(ids),source_slots=slot_count,retained_source_edges=len(source_pairs),
        exact_coordinate_definition='Fraction.from_float of serialized binary64 world coordinates; no origin shift or periodic images',
        floor_A=float(floor),floor_exact_A=_exact(floor),floor_squared_exact_A2=_exact(floor2),
        bucket_width_A=float(width),bucket_width_exact_A=_exact(width),material_cutoffs_A={m:float(v) for m,v in cutoffs.items()},
        floor_conflict_count=len(conflicts),floor_conflicts=conflicts,complete_floor_passed=not conflicts,
        retained_source_edge_checks=retained,retained_source_cutoff_failure_count=len(source_failures),
        retained_source_cutoff_failed_atom_pairs=source_failures,all_retained_source_cutoffs_passed=not source_failures,
        unresolved_owned_source_slot_count=len(unresolved),unresolved_owned_source_slots=unresolved,
        complete_owned_source_bookkeeping_passed=not unresolved,
        cross_material_proximities_within_bucket_width=cross_proximities,
        minimum_tested_distance=minimum,
        tests=dict(occupied_buckets=len(buckets),neighbor_bucket_offsets=27,exact_bucket_pair_tests=bucket_tests,
            source_edges_reusing_bucket_distance=reused,source_edges_computed_outside_neighbor_buckets=outside,
            unique_exact_pair_distance_evaluations=len(measured),retained_source_edge_tests=len(retained),
            total_possible_FFF_pairs=len(ids)*(len(ids)-1)//2,full_pair_enumeration_performed=False),
        coverage=dict(all_ID_source_key_slot_present_reciprocity_checks_passed=True,explicit_two_FFF_declarations_agree=True,
            complete_floor_conflict_enumeration=True,
            proof='Distance < floor <= width implies each axis difference < width, hence bucket-index gap <=1. Any omitted pair has at least one gap >=2 and axis separation strictly > width. Rational // uses true floor also for negative coordinates.',
            retained_source_edges_all_checked_once=True,
            global_minimum_proof='A measured distance strictly < width is smaller than every omitted pair. Without that strict condition, no global-minimum claim is made.'),
        chemical_bond_credit='NONE; preserved source edges are source-distance references, cross-material near pairs are proximities only',
        CAD_credit='No CAD recomputation; caller must bind inherited construction ownership evidence',
        quality_engine_physical_admission='NONE; fixed geometry conditions only',
        input_coordinates_and_inventory_modified=False,new_atoms_or_edges_assigned=False)
