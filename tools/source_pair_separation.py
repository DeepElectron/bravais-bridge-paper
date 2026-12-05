"""Disjoint retained-contact line proposals using explicit source-edge room.

This pure proposal does not crop, delete, optimize, assign bonds or qualify a
model. Full source slots remain native reference records, even when live atoms
move. An independent actual-coordinate audit must decide clearance and cutoffs.
"""
from fractions import Fraction
import math


def propose_disjoint_line_separations(model, pairs, *, material_cutoffs_A,
                                     anchor_ids, floor_A=1.4,
                                     proposal_margin_A=1e-8):
    """Split each line separation in proportion to retained-source cutoff room.

For free endpoints, m_i=min_j(cutoff_i-d_ij), w_i=1/m_i and the unique
    weighted squared-displacement minimum moves endpoint i by
Delta*m_i/(m_i+m_j). Explicit anchors have zero available room. This sufficient
triangle-bound proposal is admitted only when every incident retained source
edge has a fixed other endpoint and Delta is strictly below the free room sum.
    For two free endpoints, cost >= (w_i*w_j/(w_i+w_j))*||delta_i-delta_j||^2
    >= (w_i*w_j/(w_i+w_j))*(L-d)^2; the stated line split attains equality.
    This ideal pair optimum is not a network/CAD or binary64 exact optimum.
    Floating room and proposals are not exact geometric certificates.
"""
    result = dict(status='REJECTED_UNSUPPORTED', proposal_count=0,
                  qualified=False, physical_credit='NONE',
                  source_edge_scope='Retained material-specific source references, not chemical bonds',
                  ghost_semantics='Original native reference snapshot; no ghost coordinate or identity updates')
    def reject(reason):
        result['reason'] = reason
        return result
    atoms = {a['id']:a for a in model['atoms']}
    if len(atoms) != len(model['atoms']):
        return reject('DUPLICATE_ATOM_ID')
    if (model.get('periodicity') != [False]*3 or
            model.get('construction',{}).get('geometry',{}).get('pbc') != [False]*3):
        return reject('MATCHING_EXPLICIT_FFF_DECLARATIONS_REQUIRED')
    if not pairs or any(len(p) != 2 or any(type(i) is not int or i not in atoms for i in p) for p in pairs):
        return reject('RETAINED_PAIR_IDENTITIES_REQUIRED')
    endpoints = [i for pair in pairs for i in pair]
    if len(set(endpoints)) != len(endpoints):
        return reject('PAIRS_MUST_BE_DISJOINT')
    anchors = set(anchor_ids)
    if not anchors <= atoms.keys():
        return reject('UNKNOWN_EXPLICIT_ANCHOR')
    if set(material_cutoffs_A) != {a['material'] for a in atoms.values()}:
        return reject('EXPLICIT_MATERIAL_CUTOFFS_REQUIRED')
    if not all(math.isfinite(float(v)) and float(v) > 0 for v in
               [floor_A,proposal_margin_A,*material_cutoffs_A.values()]):
        return reject('POSITIVE_FINITE_DISTANCE_INPUTS_REQUIRED')
    target = floor_A+proposal_margin_A
    if not math.isfinite(target) or not target > floor_A:
        return reject('FINITE_TARGET_STRICTLY_ABOVE_FLOOR_REQUIRED')
    if any(len(atoms[i]['xyz_A']) != 3 or not all(math.isfinite(float(v)) for v in atoms[i]['xyz_A']) for i in endpoints):
        return reject('FINITE_ENDPOINT_COORDINATES_REQUIRED')
    slots = model['source_slots']; movable = set(endpoints)-anchors
    neighbor_ids, rooms, incident = {}, {}, {}
    for i in endpoints:
        rows = slots.get(str(i),slots.get(i))
        if rows is None:
            return reject('MISSING_FULL_SOURCE_SLOT_LIST')
        neighbors = []
        for slot in rows:
            j = slot['present_id']
            if j is None:
                continue
            if (j not in atoms or j == i or slot['neighbor_key'] != atoms[j]['source_key'] or
                    atoms[j]['material'] != atoms[i]['material']):
                return reject('SOURCE_IDENTITY_MISMATCH')
            reciprocal = slots.get(str(j),slots.get(j,[]))
            if not any(s['present_id'] == i and s['neighbor_key'] == atoms[i]['source_key'] for s in reciprocal):
                return reject('SOURCE_RECIPROCITY_MISMATCH')
            if j in movable:
                return reject('INCIDENT_RETAINED_SOURCE_OTHER_ENDPOINT_MUST_BE_FIXED')
            if j in neighbors:
                return reject('DUPLICATE_RETAINED_SOURCE_NEIGHBOR')
            neighbors.append(j)
        if not neighbors:
            return reject('RETAINED_SOURCE_ROOM_UNDEFINED_WITH_NO_NEIGHBORS')
        neighbor_ids[i] = sorted(neighbors)
        values = []
        for j in neighbor_ids[i]:
            a,b = atoms[i]['xyz_A'],atoms[j]['xyz_A']
            distance = math.sqrt(math.fsum((float(x)-float(y))**2 for x,y in zip(a,b)))
            room = float(material_cutoffs_A[atoms[i]['material']])-distance
            if not math.isfinite(room) or room <= 0:
                return reject('STRICT_POSITIVE_RETAINED_SOURCE_ROOM_REQUIRED')
            values.append(room)
            incident[(min(i,j),max(i,j))] = dict(atom_ids=[min(i,j),max(i,j)],
                original_display_distance_A=distance,source_cutoff_A=float(material_cutoffs_A[atoms[i]['material']]))
        rooms[i] = min(values)
    updates, actual_displacements, pair_rows = {}, {}, []
    floor2 = Fraction.from_float(float(floor_A))**2
    for i,j in pairs:
        a,b = atoms[i]['xyz_A'],atoms[j]['xyz_A']
        squared = sum((Fraction.from_float(float(x))-Fraction.from_float(float(y)))**2 for x,y in zip(a,b))
        if not 0 < squared < floor2:
            return reject('DECLARED_PAIR_MUST_BE_NONZERO_AND_EXACTLY_BELOW_FLOOR')
        vector = [float(x)-float(y) for x,y in zip(a,b)]
        distance = math.sqrt(math.fsum(v*v for v in vector))
        required = target-distance
        available = [0. if k in anchors else rooms[k] for k in (i,j)]
        room_sum = sum(available)
        if not 0 < required < room_sum:
            return reject('SEPARATION_MUST_BE_STRICTLY_BELOW_AVAILABLE_SOURCE_ROOM_SUM')
        unit = [v/distance for v in vector]
        for n,k in enumerate((i,j)):
            sign = 1. if n == 0 else -1.
            proposed = [sign*required*available[n]/room_sum*v for v in unit]
            updates[k] = [float(atoms[k]['xyz_A'][q])+proposed[q] for q in range(3)]
            actual_displacements[k] = [updates[k][q]-float(atoms[k]['xyz_A'][q]) for q in range(3)]
        pair_rows.append(dict(atom_ids=[i,j],source_keys=[atoms[i]['source_key'],atoms[j]['source_key']],
            original_squared_exact_A2=[squared.numerator,squared.denominator],
            original_display_distance_A=distance,target_distance_A=target,required_line_separation_A=required,
            retained_source_room_A={str(k):rooms[k] for k in (i,j)},
            available_unanchored_room_A={str(k):available[n] for n,k in enumerate((i,j))},
            triangle_upper_cutoff_sufficiency_scope='Ideal line displacement below each original retained-source room; floating actual output must be audited'))
    result.update(status='PROPOSED_NOT_QUALIFIED',proposal_count=1,pair_count=len(pairs),
        explicit_anchor_ids=sorted(anchors),coordinate_updates_A=updates,actual_displacements_A=actual_displacements,
        endpoint_weights={str(i):1./rooms[i] for i in endpoints},retained_source_room_A={str(i):rooms[i] for i in endpoints},
        retained_source_neighbor_ids={str(i):neighbor_ids[i] for i in endpoints},
        incident_retained_source_edges=[incident[k] for k in sorted(incident)],pairs=pair_rows,
        floor_A=float(floor_A),proposal_margin_A=float(proposal_margin_A),
        material_cutoffs_A=dict(material_cutoffs_A),
        minimum_scope='Independent weighted two-center line minima only; no CAD/network/angle/physical optimum',
        qualification_required='Actual-coordinate CAD, complete floor and retained-source exact audit; no automatic model admission')
    return result
