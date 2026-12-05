"""One analytic source-site restoration proposal; no chemical qualification.

The raw model supplies each material's actual source slots.  This primitive
neither assumes a coordination number nor assigns new cross-material bonds.
It handles one absent site with one retained short-distance blocker only.
"""
from fractions import Fraction
import math


def _square_distance(a, b):
    return sum((Fraction.from_float(float(x))-Fraction.from_float(float(y)))**2
               for x, y in zip(a, b))


def propose_single_source_restore(raw_model, retained_ids, restore_id, blocker_id,
                                  *, material_cutoffs_A, regions_at, anchor_ids,
                                  displacement_weights=None, floor_A=1.4,
                                  proposal_margin_A=1e-8):
    """Return one minimum weighted squared-displacement line separation.

For distance d and target L, the required scalar separation is L-d.  With
free endpoint weights w_r,w_b, its unique line-constrained minimum is split
in inverse proportion to those weights.  An explicitly anchored endpoint
has zero mobility.  Equal free weights split the separation equally.  This
is a proposal, not a general CAD-constrained or network-constrained minimum.
Every unsupported case returns a reason; no recursive repair is attempted.

regions_at(xyz) must return actual material memberships.  anchor_ids is an
explicit caller policy, not inferred from boundaries or absent metadata.
material_cutoffs_A describes the supplied source-distance graph only.
"""
    result = dict(status='REJECTED_UNSUPPORTED', proposal_count=0,
                  physical_qualification='NOT_ASSESSED', source_graph_credit=
                  'Explicit source reference identities, not chemical bonds')
    def reject(reason):
        result['reason'] = reason
        return result
    atoms = {a['id']:a for a in raw_model['atoms']}
    kept = set(retained_ids); anchors = set(anchor_ids)
    if len(atoms) != len(raw_model['atoms']) or not kept <= atoms.keys():
        return reject('INVALID_RAW_OR_RETAINED_IDENTITIES')
    if restore_id not in atoms or restore_id in kept or blocker_id not in kept:
        return reject('RESTORE_MUST_BE_RAW_ABSENT_AND_BLOCKER_RETAINED')
    if not anchors <= atoms.keys():
        return reject('UNKNOWN_EXPLICIT_ANCHOR')
    if raw_model.get('geometry', {}).get('pbc') != [False]*3:
        return reject('ONLY_EXPLICIT_FINITE_FFF_MODE_SUPPORTED')
    if not all(math.isfinite(x) and x > 0 for x in
               [floor_A, proposal_margin_A, *material_cutoffs_A.values()]):
        return reject('NONPOSITIVE_OR_NONFINITE_DISTANCE_INPUT')
    if {a['material'] for a in atoms.values()} - material_cutoffs_A.keys():
        return reject('MISSING_MATERIAL_SOURCE_DISTANCE_SEMANTICS')
    endpoints = [restore_id, blocker_id]
    coordinates = {i:list(atoms[i]['xyz_A']) for i in endpoints}
    if any(len(x) != 3 or not all(math.isfinite(v) for v in x)
           for x in coordinates.values()):
        return reject('INVALID_ENDPOINT_COORDINATES')
    floor_sq = Fraction.from_float(float(floor_A))**2
    conflicts = sorted(i for i in kept if
                       _square_distance(coordinates[restore_id], atoms[i]['xyz_A']) < floor_sq)
    result['initial_restore_conflict_ids'] = conflicts
    if conflicts != [blocker_id]:
        return reject('RESTORE_REQUIRES_EXACTLY_THE_DECLARED_SINGLE_BLOCKER')
    slots = raw_model['source_slots']
    source_neighbors = {}
    for i in endpoints:
        host = atoms[i]; row = slots.get(str(i), slots.get(i))
        if row is None:
            return reject('MISSING_EXPLICIT_ENDPOINT_SOURCE_SLOTS')
        for slot in row:
            j = slot['present_id']
            if j is not None and (j not in atoms or
                    atoms[j]['source_key'] != slot['neighbor_key'] or
                    atoms[j]['material'] != host['material']):
                return reject('SOURCE_SLOT_IDENTITY_MISMATCH')
        source_neighbors[i] = sorted(s['present_id'] for s in row
                                    if s['present_id'] in kept)
    weights = displacement_weights or {}
    mobility = []
    for i in endpoints:
        w = float(weights.get(i, 1.0))
        if not math.isfinite(w) or w <= 0:
            return reject('INVALID_DISPLACEMENT_WEIGHT')
        mobility.append(0.0 if i in anchors else 1.0/w)
    if sum(mobility) == 0:
        return reject('BOTH_ENDPOINTS_EXPLICITLY_ANCHORED')
    vector = [coordinates[restore_id][k]-coordinates[blocker_id][k] for k in range(3)]
    distance = math.sqrt(sum(v*v for v in vector))
    if distance == 0 or not math.isfinite(distance):
        return reject('ZERO_OR_NONFINITE_LINE_DIRECTION')
    required = floor_A+proposal_margin_A-distance
    unit = [v/distance for v in vector]
    updates = {}
    displacements = {}
    for n, i in enumerate(endpoints):
        sign = 1 if n == 0 else -1
        delta = [sign*required*mobility[n]/sum(mobility)*v for v in unit]
        updates[i] = [coordinates[i][k]+delta[k] for k in range(3)]
        displacements[i] = [updates[i][k]-coordinates[i][k] for k in range(3)]
    cad = {i:atoms[i]['material'] in list(regions_at(updates[i])) for i in endpoints}
    result.update(status='PROPOSED_NOT_QUALIFIED' if all(cad.values()) else 'REJECTED_PROPOSAL_CAD',
        proposal_count=1, coordinate_updates_A=updates, displacements_A=displacements,
        restore_id=restore_id, blocker_id=blocker_id,
        source_neighbors_currently_retained=source_neighbors,
        floor_A=floor_A, proposal_margin_A=proposal_margin_A,
        material_cutoffs_A=dict(material_cutoffs_A), explicit_anchor_ids=sorted(anchors),
        endpoint_weights={i:float(weights.get(i, 1.0)) for i in endpoints},
        original_pair_distance_A=distance, target_pair_distance_A=floor_A+proposal_margin_A,
        required_line_separation_A=required, endpoint_CAD_membership=cad,
        weighted_squared_displacement_A2=sum(float(weights.get(i,1.0))*sum(v*v for v in displacements[i]) for i in endpoints),
        minimum_scope='Two-center line separation only; all other raw coordinates unchanged',
        qualification_required='Independent affected-pair exact clearance, CAD, explicit anchors and source-reference readback')
    return result
