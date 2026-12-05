#!/usr/bin/env python3
"""Prepare exactly one external constrained DFT step; no engine or remote work.

Run only after root reviews this source. The sole candidate moves W706276 by
h=1/1000 A in the actual matched007 GRACE L1 force direction. There is no line
search, target substitution, threshold change, or remote-plan creation here.
"""
from collections import Counter
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import resource
import signal
import sys
import time
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
CASE, PARENT = HERE.parent, HERE.parent.parent
PREP, INPUT = CASE / 'preparation-001', CASE / 'input'
SIX = PARENT / 'scientific-long-reference-006'
SEVEN = PARENT / 'matched-grace-completion-007'
NINE = PARENT / 'force-dependency-environment-grace-009'
PHY = PARENT.parent
FULL = PHY.parent / 'construction-control/raw-gaa-full-body-contact-001'
PROBE = PHY / 'raw-gaa-complete-body-contact-hotspot-probe-001'
TWO = PHY / 'raw-gaa-complete-body-contact-force-step-002'
CENTER, H = 706276, F(1, 1000)
CAPS = {'CPU_seconds': 30, 'wall_seconds': 120,
        'RSS_bytes': 2147483648, 'output_bytes': 20000000}
CPU0, WALL0, PINS = time.process_time(), time.monotonic(), []


def need(ok, text):
    if not ok:
        raise ValueError(text)


def rational(x):
    x = F(x)
    return {'numerator': x.numerator, 'denominator': x.denominator,
            'approx': float(x)}


def exact(record):
    return F(record['numerator'], record['denominator'])


def vec(values):
    return [rational(x) for x in values]


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)


def output_bytes():
    return sum(p.stat().st_size for d in (HERE, PREP, INPUT) if d.exists()
               for p in d.rglob('*') if p.is_file())


def guard():
    need(time.process_time() - CPU0 < CAPS['CPU_seconds'] and
         time.monotonic() - WALL0 < CAPS['wall_seconds'] and
         rss() <= CAPS['RSS_bytes'] and output_bytes() + 65536 <= CAPS['output_bytes'],
         'Single candidate local preparation budget exceeded; preserve failure, no retry')


def read(path, sha=None, size=None):
    data = path.read_bytes()
    item = {'path': str(path.resolve()), 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest(), 'actual_full_read': True}
    need(sha is None or item['sha256'] == sha, 'Pinned SHA256 ' + str(path))
    need(size is None or item['bytes'] == size, 'Pinned bytes ' + str(path))
    PINS.append(item)
    return data


def load(path, sha=None, size=None):
    return json.loads(read(path, sha, size))


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, separators=(',', ':'), sort_keys=True, allow_nan=False)
        stream.write('\n')


def receipt(path):
    data = path.read_bytes()
    return {'path': str(path.resolve()), 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest()}


def sqrt_interval(q):
    """Exact outward enclosure, width 2**-96 A, without float sqrt claims."""
    need(q >= 0, 'Nonnegative square')
    if q == 0:
        return F(0), F(0)
    unit = 1 << 96
    n = math.isqrt((q.numerator * unit * unit) // q.denominator)
    lo, hi = F(n, unit), F(n + 1, unit)
    need(lo * lo <= q <= hi * hi, 'Exact square-root enclosure')
    return lo, hi


def path_minimum(v0, dv):
    vv = sum(x * x for x in dv)
    t = min(F(1), max(F(0), -sum(a * b for a, b in zip(v0, dv)) / vv)) if vv else F(0)
    return sum((a + t * b) ** 2 for a, b in zip(v0, dv)), t


def original_cad():
    cfg = load(FULL / 'config.json', '482cb024e33b9bd6b8e608dfdaaf89dbd84d872b79dcc739a2e6316afae2dcd2', 52518)
    auth = load(FULL / 'source-authority.json', 'a9b660e52aad961da500a3249557e452d37406be77a6e574e0aa7f9da4a083ce', 6883)
    old = load(Path(auth['original_config']['path']), auth['original_config']['sha256'], auth['original_config']['bytes'])
    base = cfg['base_config']
    need(auth['original_solids_and_source_poses_unchanged'] and auth['conditional_scale'] == '10183/45', 'Full original nominal CAD authority')
    need(base['sources_by_region'] == old['base_config']['sources_by_region'] and
         base['source_poses_by_region'] == old['base_config']['source_poses_by_region'], 'Unchanged original material/source poses')
    policy = base['recipe']['ownership_policy']
    need(policy['same_region_minimum_separation_A'] == 1.5 and
         policy['cross_region_minimum_separation_A'] == 1.8 and
         base['recipe']['numeric_policy']['geometry_boundary_guard_A'] == 1e-8, 'Original binary64 floors and guard')
    rules = policy['pair_overlap_rules']
    need(len(rules) == 1 and set(rules[0]['regions']) == {'body', 'contact'} and
         rules[0]['winner_region'] == 'body' and
         rules[0]['selectors'] == {'body': ['$direct'], 'contact': ['$direct']} and
         policy['default_overlap_action'] == policy['unlisted_overlap_action'] ==
         policy['unlisted_close_contact_action'] == 'reject', 'Original body-priority owner rule')
    oldpolicy = deepcopy(policy)
    oldpolicy['pair_overlap_rules'][0]['selectors'] = {'body': ['body-solid'], 'contact': ['contact-solid']}
    need(oldpolicy == old['base_config']['recipe']['ownership_policy'], 'Original owner semantics only relabelled direct primitive')
    nodes = {n['id']: n for n in base['scene']['nodes']}
    oldnodes = {n['id']: n for n in old['base_config']['scene']['nodes']}
    centers = {}
    def center(name):
        if name not in centers:
            n = nodes[name]; tr = n['transform']
            need(tr['rotation_rad'] == [0.0] * 3 and tr['scale'] == [1.0] * 3, 'Original translated-only full CAD')
            parent = [0.0] * 3 if n['parent'] is None else center(n['parent'])
            # Compose exactly as the saved original evaluator, then use its
            # represented binary64 center as an exact dyadic input.
            centers[name] = [a + b for a, b in zip(parent, tr['translation_A'])]
        return centers[name]
    solids = {}
    for role in ('body', 'contact'):
        node, before = nodes[role], oldnodes[role]
        need({k: v for k, v in node.items() if k != 'geometry'} ==
             {k: v for k, v in before.items() if k != 'geometry'}, 'Original scene transforms/materials')
        g = node['geometry']; oldg = before['geometry']
        need(g['kind'] == 'rounded_box' and oldg['kind'] == 'ordered_csg' and
             oldg['steps'][0]['operation'] == 'base' and
             oldg['steps'][0]['primitive'] == g and
             oldg['steps'][1] == auth['removed_computational_intersections'][role], 'Original full solid with numerical window removed')
        c = center(role)
        bounds = [[c[k] - g['size_A'][k] / 2 for k in range(3)],
                  [c[k] + g['size_A'][k] / 2 for k in range(3)]]
        need(bounds == auth['complete_original_solid_world_AABB_A'][role], 'Full original CAD world AABB')
        solids[role] = {'center': list(map(F, c)), 'half': [F(v) / 2 for v in g['size_A']], 'radius': F(g['radius_A'])}
    return base, solids, F(base['recipe']['numeric_policy']['geometry_boundary_guard_A'])


def signed_interval(p, solid):
    q = [abs(a - c) - h + solid['radius'] for a, c, h in zip(p, solid['center'], solid['half'])]
    square = sum(max(x, F(0)) ** 2 for x in q)
    lo, hi = sqrt_interval(square)
    shift = min(max(q), F(0)) - solid['radius']
    return lo + shift, hi + shift


def cad_checks(rows, start_world, end_world, delta, solids, margin, base):
    records = []
    length_bound = sum(map(abs, delta))
    for row in rows:
        gid, role = row['global_id'], row['canonical_identity'][0]
        p0 = start_world[gid]; p1 = end_world[gid]
        detail = {}
        for region in ('body', 'contact'):
            lo, hi = signed_interval(p0, solids[region])
            endlo, endhi = signed_interval(p1, solids[region])
            state = 'IN' if hi < -margin else 'OUT' if lo > margin else 'UNKNOWN'
            endstate = 'IN' if endhi < -margin else 'OUT' if endlo > margin else 'UNKNOWN'
            displacement = length_bound if gid == CENTER else F(0)
            safe = -hi - margin - displacement if state == 'IN' else lo - margin - displacement
            need(state != 'UNKNOWN' and endstate == state and safe > 0, 'Both original guarded CAD states retained along chord, ID %d' % gid)
            detail[region] = {'start_state': state, 'end_state': endstate,
                              'start_signed_distance_A_exact_interval': vec((lo, hi)),
                              'end_signed_distance_A_exact_interval': vec((endlo, endhi)),
                              'whole_chord_guarded_clearance_lower_A_exact': rational(safe)}
        need(detail[role]['start_state'] == 'IN' and
             (role == 'body' or detail['body']['start_state'] == 'OUT'), 'Original continuous owner and material assignment, ID %d' % gid)
        origin = list(map(F, base['recipe']['cell_origin_A']))
        length = [F(base['scene']['cell']['vectors_A'][k][k]) for k in range(3)]
        cell_gap = min(min(a - o, o + n - a) for p in (p0, p1) for a, o, n in zip(p, origin, length))
        need(cell_gap > 0, 'Inside original full FFF parent cell along chord')
        records.append({'global_id': gid, 'owner_region': role, 'both_regions': detail,
                        'full_parent_FFF_cell_chord_clearance_lower_A_exact': rational(cell_gap)})
    return {'passed': True, 'guard_A_exact_binary64': rational(margin), 'rows': records,
            'proof': 'Exact rounded-box signed-distance enclosures; 1-Lipschitz continuation minus actual L1 chord. Original body-priority continuous owner rule. Endpoint cell intervals are convex.',
            'local32A_vacuum_box_used_as_CAD': False}


def anchors():
    index = load(FULL / 'attempt-001/public-output/output-index.json', '4f6ef4abf7c204b8b21ba9b85b4db68f9291de748b291cc158cb7ccf8fef889f', 4144)
    name = 'h111-positive-p3-winner-body-model.json'
    record = next(v for v in index['files'] if Path(v['path']).name == name)
    need(record['bytes'] == 222524004 and record['sha256'] == 'c045990f924788147c9c0f688caf6ae338782e8df72338fe0b22cfdc600d4349', 'Indexed original full parent model')
    path = FULL / 'attempt-001/public-output' / name
    need(path.stat().st_size == record['bytes'], 'Original anchor container byte size')
    with path.open('rb') as stream:
        prefix = stream.read(512)
        stream.seek(-4096, 2); suffix = stream.read()
    need(hashlib.sha256(prefix).hexdigest() == '1841f06c72ba449d43fa06aede3df3fc010efddfc5d888bcec00ba7e448c2af6' and
         hashlib.sha256(suffix).hexdigest() == '4fbce751ff91e5457e5005def4d21706cfb7c9e5549e0b22e48aa217316de734', 'Bounded original anchor metadata byte pins')
    matches = re.findall(rb'"explicit_anchor_ids":(\[[^\]]*\])', suffix)
    need(len(matches) == 1, 'Original explicit anchor field read unambiguously')
    ids = json.loads(matches[0])
    need(CENTER not in ids, 'STOP: original anchor forbids moving W706276; do not change target or step')
    need(ids == [] and b'"anchors":"NONE_DECLARED"' in prefix, 'Current original anchor declaration; unexpected constraints stop')
    return {'explicit_anchor_ids': ids, 'center_is_original_anchor': False,
            'original_model_indexed_receipt': record,
            'actual_read': {'prefix_bytes': 512, 'suffix_bytes': 4096, 'full_model_inventory_streams': 0,
                           'prefix_sha256': hashlib.sha256(prefix).hexdigest(), 'suffix_sha256': hashlib.sha256(suffix).hexdigest()},
            'full_original_parent_stationary_except_center': True}


def periodic_pairs(rows, p0, delta, same, cross):
    records, minima = [], {}
    for i, a in enumerate(rows):
        guard()
        for b in rows[i + 1:]:
            g, j = a['global_id'], b['global_id']
            dv = delta if g == CENTER else [-v for v in delta] if j == CENTER else [F(0)] * 3
            nominal = [u - v for u, v in zip(p0[g], p0[j])]
            best = None
            for image in itertools.product((-1, 0, 1), repeat=3):
                square, t = path_minimum([v + 32 * k for v, k in zip(nominal, image)], dv)
                record = (square, t, image)
                if best is None or record < best:
                    best = record
            square, t, image = best
            species = '-'.join(sorted((a['canonical_identity'][1], b['canonical_identity'][1])))
            floor = same if a['canonical_identity'][0] == b['canonical_identity'][0] else cross
            need(square >= floor * floor, 'Original floor along entire periodic25 chord')
            r = {'global_ids': [g, j], 'species_pair': species, 'floor_A_exact': rational(floor),
                 'whole_chord_minimum_squared_A2_exact': rational(square), 'argmin_fraction_exact': rational(t),
                 'periodic_image_integer': list(image), 'distance_A_exact_interval': vec(sqrt_interval(square))}
            records.append(r)
            if species not in minima or square < exact(minima[species]['whole_chord_minimum_squared_A2_exact']):
                minima[species] = r
    need(len(records) == 300, 'Every unordered pair among same25')
    return {'passed': True, 'unordered_pairs': 300, 'images_per_pair': 27, 'cell_A': [[32, 0, 0], [0, 32, 0], [0, 0, 32]],
            'PBC': [True] * 3, 'minima_by_species_pair': minima, 'pairs': records,
            'image_completeness': 'All chord coordinates stay strictly in [0,32)^3. A nearest periodic image in each component is among -1,0,1; exact quadratic minimum on t in [0,1].'}


def parent_pairs(halo, p0, delta, nine_result, same, cross):
    records, minima = [], {}
    center = p0[CENTER]
    for count, row in enumerate(halo):
        if count % 256 == 0:
            guard()
        gid = row['global_id']
        if gid == CENTER:
            continue
        v0 = [a - F(b) for a, b in zip(center, row['world_xyz_A'])]
        square, t = path_minimum(v0, delta)
        floor = same if row['canonical_identity'][0] == 'contact' else cross
        need(square >= floor * floor, 'Original full-parent floor along center chord')
        r = {'global_id': gid, 'species': row['canonical_identity'][1], 'floor_A_exact': rational(floor),
             'whole_chord_minimum_squared_A2_exact': rational(square), 'argmin_fraction_exact': rational(t)}
        records.append(r)
        species = r['species']
        if species not in minima or square < exact(minima[species]['whole_chord_minimum_squared_A2_exact']):
            minima[species] = {**r, 'distance_A_exact_interval': vec(sqrt_interval(square))}
    graph = nine_result['graph']
    cutoff = exact(graph['conservative_cutoff_A_exact'])
    eps = exact(graph['twoop_component_representation_error_bound_A_exact'])
    omitted_lower = cutoff - 6 * eps - sum(map(abs, delta))
    need(omitted_lower > max(same, cross), 'All omitted parent pairs safe by complete core one-hop halo coverage')
    # Prior evidence binds the complete current parent geometry. This step
    # changes only CENTER, so every pair not touching CENTER is unchanged.
    prior = load(PROBE / 'qualification/independent.json', '9b46999316d9ad86b19af6af4686bebcafeba41cf28152de36a9ed2fcaa9cfb4', 15446)
    response = load(PROBE / 'independent-response-001/result.json', '116eb43f64a5d1e30aff41175b228c76561c6cc155d775bada5b993287e08885', 14485)
    endpoint = load(TWO / 'endpoint-001/prepare-result.json', 'd7f7b5b011711d20c614b73953cf8723863a2decd7b4cc196e02cf5672181a3d', 35526)
    need(prior['passed'] and prior['cases']['body']['all_new_moving_pair_paths_qualified'] and
         prior['cases']['body']['all_exported_rows_XYZ_bits_read_back'] and
         response['passed'] and response['cases']['body']['all_native_input_two_raw_rows_checked'] == 726752 and
         response['cases']['body']['changed_global_ids'] == [625082] and
         response['cases']['body']['canonical_identity_SHA256'] == nine_result['source_full_stream_provenance']['full_canonical_identity_SHA256'], 'Prior full parent qualification and static literal response')
    for name, proof in endpoint['populations']['body']['pair_continuation'].items():
        need(F(*proof['continuation_squared_gap_A2']) > 0 and
             F(*proof['floor_A']) == (same if name != 'body:contact' else cross), 'Inherited unchanged stationary parent pairs original floor')
    parent_raw = next(v for v in response['input_receipts'] if Path(v['path']).name == 'body-endpoint.dump' and v['sha256'] == '22c24e33a03752e40236718caffdc1128088fd3dc3152ca8dcde1d5ca87fc214')
    need(any(v['sha256'] == parent_raw['sha256'] and v['bytes'] == parent_raw['bytes'] for v in nine_result['input_receipts']), 'Same actual full parent raw geometry in009 and prior qualification')
    return {'passed': True, 'parent_atom_count': 726752, 'halo_atom_count': 4782,
            'actual_center_to_halo_pairs_scanned': len(records), 'parent_PBC': [False] * 3,
            'minima_by_other_species': minima, 'center_to_halo_pairs': records,
            'omitted_parent_pair_count': 726752 - 4782,
            'omitted_chord_distance_lower_A_exact': rational(omitted_lower),
            'omission_proof': '009 scanned full raw/native parent once, conservatively closed every depth0..5 neighbor under6.0001 A. CENTER is depth0. Outside halo every original local distance exceeds cutoff; subtract six component representation bounds and the actual world L1 chord. No full inventory reread here.',
            'unchanged_stationary_pairs_proof': 'All parent pairs not touching W706276 retain existing independently qualified HOTSPOT parent coordinates and floors; prior endpoint/qualification/static-response pins included.',
            'full_parent_coordinate_inventory_rereads': 0}


def main():
    need(not INPUT.exists() and not PREP.exists() and not (HERE / 'failure.json').exists(), 'Fresh single-candidate local outputs')
    poscar = read(SIX / 'input/POSCAR', '359a760064257fd98be089e8b35561813122d21c5cc2f4eb4c658e403fdbab73', 1515)
    mapping = load(SIX / 'input/mapping.json', '00f2cb278eec45ff577cfcb62a7ec992cc1b349caa0bec0c2a4b222e780d33cb', 40236)
    need(read(SEVEN / 'input/mapping.json') == (SIX / 'input/mapping.json').read_bytes(), '006/007 same25 ID mapping bytes')
    nine = load(NINE / 'preparation-001/mapping.json', '9e3a63410ab527b97d35ae9bcd2393c9e7b37f2ca5176fd4c54da4c1dbe8fc5d', 3984761)
    nine_result = load(NINE / 'preparation-001/result.json', '59b7a7b0dbea76a2e4ef551e15e85b00d0dd6170273c6c31544faf7471804d37', 9226)
    read(NINE / 'preparation-001/prepare_inputs.py', '38dddbaa33fed006873fe8032b23e968e0453e651b7f06001f5bf62f4f9d00f0', 24230)
    graph = nine_result['graph']
    need(nine_result['passed'] and graph['all_depth0_to5_neighbors_preserved'] and
         graph['candidate_bound_encloses_every_possible_six_hop_node'] and graph['depth_histogram']['0'] == 25 and
         graph['depth_histogram']['1'] == 182 and nine['method']['core_tokens_unchanged'] and
         nine['method']['physical_coordinate_changes'] == 0 and nine['method']['translation_A'] == [448, -8, 630] and
         nine['method']['positive_shift_A'] == [16, 16, 16], 'Actual009 core one-hop complete conservative coverage evidence')
    # The graph guarantee is checked against the exact source's pinned code;
    # this preparation neither rebuilds that graph nor restreams726752 rows.
    halo = nine['cases']['halo6_fff']['rows']
    need(len(halo) == len({r['global_id'] for r in halo}) == 4782, 'Complete unique4782 literal halo')
    by_halo = {r['global_id']: r for r in halo}
    rows = mapping['rows']; tokens = [line.split() for line in poscar.decode().splitlines()]
    need(len(rows) == 25 and len(tokens) == 33 and tokens[1:8] == [['1'], ['32', '0', '0'], ['0', '32', '0'], ['0', '0', '32'], ['Si', 'W'], ['9', '16'], ['Cartesian']], 'Exact original32A TTT same25 POSCAR')
    need(mapping['method']['common_PBC'] == [True] * 3 and mapping['method']['translation_A'] == [448, -8, 630], 'Original periodic mapping')
    original_tokens = {r['global_id']: tokens[8 + i] for i, r in enumerate(rows)}
    p0 = {gid: [F(float(t)) for t in xyz] for gid, xyz in original_tokens.items()}
    start_world = {r['global_id']: list(map(F, r['world_xyz_A'])) for r in rows}
    for i, r in enumerate(rows, 1):
        h = by_halo[r['global_id']]
        need(r['local_id'] == i and len(original_tokens[r['global_id']]) == 3 and
             h['canonical_identity'] == r['canonical_identity'] and h['world_xyz_A'] == r['world_xyz_A'] and
             h['old25_core_local_id'] == i and h['conservative_hop_depth'] == 0 and
             h['serialized_common_xyz_tokens'] == original_tokens[r['global_id']] and
             list(map(float, p0[r['global_id']])) == r['common_local_xyz_A'], 'All25 identity/material/world/local/tokens matches009 literal core')
    raw = read(SEVEN / 'collection/raw/grace/grace-endpoint.dump', '696b84b8b5404c2926769f2d55b249cce7315050fedb5d7c2af6e311fb001a17', 3257).decode().splitlines()
    need(raw[:5] == ['ITEM: TIMESTEP', '0', 'ITEM: NUMBER OF ATOMS', '25', 'ITEM: BOX BOUNDS pp pp pp'] and
         raw[8] == 'ITEM: ATOMS id type x y z fx fy fz' and len(raw) == 34, 'Actual007 matched static raw dump')
    need(all([F(t) for t in line.split()] == [0, 32] for line in raw[5:8]), 'Actual matched GRACE32A periodic box')
    force_tokens = None
    for i, (line, r) in enumerate(zip(raw[9:], rows), 1):
        fields = line.split()
        need(len(fields) == 8 and int(fields[0]) == i and int(fields[1]) == (1 if i <= 9 else 2) and
             fields[2:5] == original_tokens[r['global_id']], 'All25 actual007 same-state identity/order/coordinate tokens')
        if r['global_id'] == CENTER:
            force_tokens = fields[5:8]
    need(force_tokens is not None, 'Sole declared center exists')
    grace = [F(float(t)) for t in force_tokens]
    need(all(math.isfinite(float(v)) for v in grace) and sum(map(abs, grace)) > 0, 'Finite nonzero actual Gcrop')
    direction = [v / sum(map(abs, grace)) for v in grace]
    expected_delta = [H * u for u in direction]
    new_tokens = [format(float(a + d), '.17g') for a, d in zip(p0[CENTER], expected_delta)]
    endlocal = list(map(lambda t: F(float(t)), new_tokens))
    delta = [a - b for a, b in zip(endlocal, p0[CENTER])]
    errors = [a - b for a, b in zip(delta, expected_delta)]
    need(all(abs(e) <= F(math.ulp(float(v))) / 2 for e, v in zip(errors, endlocal)), 'Correctly rounded sole endpoint within half binary64 ulp')
    need(sum(map(abs, expected_delta)) == H and sum(map(abs, delta)) < F(1000001, 1000000000), 'Fixed0.001A L1 expected step, represented nearby actual')
    translate = nine['method']['translation_A']; shift = nine['method']['positive_shift_A']
    need(all(v + tr - sh == w for v, tr, sh, w in zip(p0[CENTER], translate, shift, start_world[CENTER])), 'Center exact rigid world restoration has zero baseline representation error')
    end_world = {g: p.copy() for g, p in start_world.items()}
    end_world[CENTER] = [v + tr - sh for v, tr, sh in zip(endlocal, translate, shift)]
    need(all(a - b == d for a, b, d in zip(end_world[CENTER], start_world[CENTER], delta)), 'Exact same physical world chord')
    newlocal = {g: p.copy() for g, p in p0.items()}; newlocal[CENTER] = endlocal
    need(all(0 < v < 32 for p in list(p0.values()) + list(newlocal.values()) for v in p), 'All25 chord coordinates within32A periodic box')
    base, solids, margin = original_cad()
    anchor_proof = anchors()
    same, cross = F(base['recipe']['ownership_policy']['same_region_minimum_separation_A']), F(base['recipe']['ownership_policy']['cross_region_minimum_separation_A'])
    cad = cad_checks(rows, start_world, end_world, delta, solids, margin, base)
    periodic = periodic_pairs(rows, p0, delta, same, cross)
    full_parent = parent_pairs(halo, start_world, delta, nine_result, same, cross)
    qualified = load(SIX / 'local-outcar-header-repair-001/dft-check-repaired.json', '1d9bf6382b9015a3d3a4d6e432829e45e4d9c8c303666557fc9a55aa209c6be8', 240057)
    need(qualified['passed'] and qualified['physical_label'] and len(qualified['forces_trace']) == 25, 'Existing qualified006 finite-domain DFT reference')
    xmlbytes = read(SIX / 'collection/raw/dft/vasprun.xml', 'db2accf9fb3f4713ce20a85758d63d26f118768ce819c7df67ab105646648bf9', 2403629)
    xroot = ET.fromstring(xmlbytes)
    blocks = xroot.findall('./calculation/varray[@name="forces"]')
    need(len(blocks) == 1 and len(blocks[0]) == 25, 'Original single static006 raw XML force array')
    centerrow = next(r for r in rows if r['global_id'] == CENTER)
    f_tokens = blocks[0][centerrow['local_id'] - 1].text.split()
    known = next(r for r in qualified['forces_trace'] if r['global_id'] == CENTER)
    need(f_tokens == known['XML_force_tokens'] and known['canonical_identity'] == centerrow['canonical_identity'], 'Original raw DFT center force tokens and identity')
    f = list(map(F, f_tokens))
    prediction = -sum(a * b for a, b in zip(f, delta))
    expected_prediction = -sum(a * b for a, b in zip(f, expected_delta))
    half_print = [F(Decimal(10) ** Decimal(Decimal(t).as_tuple().exponent)) / 2 for t in f_tokens]
    uncertainty = sum(abs(d) * e for d, e in zip(delta, half_print))
    need(prediction < 0, 'Predicted qualified DFT descent for sole declared step; no alternative search')
    prediction_proof = {'measured': False, 'actual_DFT_energy_response_available': False,
                        'formula': 'Delta E_first_order = -F_DFT006_center dot actual represented delta; electronic free-energy force, finite25 domain only',
                        'raw_DFT_force_tokens_eV_per_A': f_tokens, 'raw_DFT_force_exact_decimal': vec(f),
                        'first_order_delta_E_actual_chord_eV_exact': rational(prediction),
                        'first_order_delta_E_expected_chord_eV_exact': rational(expected_prediction),
                        'force_print_half_last_digit_bound_eV_per_A_exact': vec(half_print),
                        'prediction_force_print_bound_eV_exact_interval': vec((prediction - uncertainty, prediction + uncertainty)),
                        'higher_order_error_bound_available': False,
                        'GRACE007_first_order_delta_E_eV_exact': rational(-sum(a * b for a, b in zip(grace, delta)))}
    newmap = deepcopy(mapping)
    for r in newmap['rows']:
        gid = r['global_id']
        r['source_baseline_world_xyz_A'] = r['world_xyz_A']
        r['source_baseline_common_local_xyz_A'] = r['common_local_xyz_A']
        r['source_baseline_coordinate_tokens'] = original_tokens[gid]
        r['common_local_xyz_A'] = list(map(float, newlocal[gid]))
        r['world_xyz_A'] = list(map(float, end_world[gid]))
        r['candidate_world_xyz_A_exact'] = vec(end_world[gid])
        r['candidate_world_binary64_echo_error_A_exact'] = vec([F(v) - a for v, a in zip(r['world_xyz_A'], end_world[gid])])
        r['candidate_coordinate_tokens'] = new_tokens if gid == CENTER else original_tokens[gid]
        r['balanced_local_xyz_A'] = [float(v - sh) for v, sh in zip(newlocal[gid], shift)]
        r['world_reconstructed_from_common_local_xyz_A'] = [float(v + tr - sh) for v, tr, sh in zip(newlocal[gid], translate, shift)]
        r['world_inverse_roundtrip_equal'] = [a == b for a, b in zip(r['world_xyz_A'], r['world_reconstructed_from_common_local_xyz_A'])]
        r['theoretical_local_exact_dyadic'] = vec([v - tr + sh for v, tr, sh in zip(end_world[gid], translate, shift)])
        r['representation_error_exact_dyadic'] = vec([v - (w - tr + sh) for v, w, tr, sh in zip(newlocal[gid], end_world[gid], translate, shift)])
        r['physical_displacement_from_source_baseline_A_exact'] = vec(delta if gid == CENTER else [F(0)] * 3)
    newmap['method'].update(geometry_source_case='single-w706276-matched007-L1-step010', physical_label=False,
        resources_admitted=False, SCF_converged=False, force_response_available=False,
        step_kind='EXTERNALLY_DRIVEN_SINGLE_CONSTRAINED_DFT_MEASUREMENT_NOT_VASP_IONIC_OPTIMIZATION',
        requested_L1_step_A_exact=rational(H), moved_global_ids=[CENTER], stationary25_count=24,
        same25_identity_material_order_preserved=True,
        parent_world_exact_rule='Baseline world dyadic plus exact actual local represented delta; candidate_world_xyz_A_exact is authoritative; world_xyz_A is binary64 echo.',
        finite_domain_credit='One32A TTT25-atom electronic reference branch; no full-parent DFT force or geometry transfer')
    lines = poscar.decode().splitlines(keepends=True)
    lines[8 + centerrow['local_id'] - 1] = ' '.join(new_tokens) + '\n'
    newpos = ''.join(lines).encode()
    need(sum(a != b for a, b in zip(poscar.decode().splitlines(), newpos.decode().splitlines())) == 1, 'Exactly one POSCAR coordinate line changes')
    readback = [line.split() for line in newpos.decode().splitlines()[8:]]
    need(all(v == (new_tokens if r['global_id'] == CENTER else original_tokens[r['global_id']]) for v, r in zip(readback, rows)), 'Other24 original coordinate tokens byte exact')
    # No output directory or candidate is written until all checks above pass.
    guard(); INPUT.mkdir(mode=0o700); PREP.mkdir(mode=0o700)
    with (INPUT / 'POSCAR').open('xb') as stream:
        stream.write(newpos)
    write_json(INPUT / 'mapping.json', newmap)
    atomtext = 'Body25 W706276 one external constrained DFT step010\n\n25 atoms\n2 atom types\n\n0 32 xlo xhi\n0 32 ylo yhi\n0 32 zlo zhi\n\nMasses\n\n1 28.085 # Si\n2 183.84 # W\n\nAtoms # atomic\n\n'
    atomtext += ''.join('%d %d %s\n' % (r['local_id'], 1 if r['canonical_identity'][1] == 'Si' else 2, ' '.join(r['candidate_coordinate_tokens'])) for r in newmap['rows'])
    with (INPUT / 'atomic.data').open('x') as stream:
        stream.write(atomtext)
    for name in ('INCAR', 'KPOINTS', 'PAW.spec.json'):
        data = read(SIX / 'input' / name)
        with (INPUT / name).open('xb') as stream:
            stream.write(data)
        need((INPUT / name).read_bytes() == data, 'Byte-identical006 scientific control ' + name)
    need((INPUT / 'POSCAR').read_bytes() == newpos and json.loads((INPUT / 'mapping.json').read_text()) == newmap, 'Serialized geometry/map exact readback')
    afields = [line.split() for line in (INPUT / 'atomic.data').read_text().split('Atoms # atomic\n\n')[1].splitlines()]
    need(len(afields) == 25 and all(int(v[0]) == r['local_id'] and int(v[1]) == (1 if r['canonical_identity'][1] == 'Si' else 2) and v[2:5] == r['candidate_coordinate_tokens'] for v, r in zip(afields, newmap['rows'])), 'Complete candidate atomic/POSCAR/map same tokens and materials')
    proof = {'status': 'ONE_REAL_W706276_MATCHED_FORCE_STEP_GEOMETRY_PREPARED_NO_ENGINE', 'passed': True,
             'candidate_count': 1, 'moved_global_ids': [CENTER], 'unchanged25_coordinate_token_count': 24,
             'new_atoms': 0, 'same25_species_counts': dict(Counter(r['canonical_identity'][1] for r in rows)),
             'cell_A': [[32, 0, 0], [0, 32, 0], [0, 0, 32]], 'PBC': [True] * 3,
             'actual007_center_GRACE_force_tokens': force_tokens, 'actual007_center_GRACE_force_exact_binary64': vec(grace),
             'direction_u_exact': vec(direction), 'requested_h_A_exact': rational(H),
             'expected_delta_A_exact': vec(expected_delta), 'actual_delta_A_exact': vec(delta),
             'actual_minus_expected_delta_A_exact': vec(errors), 'actual_L1_step_A_exact': rational(sum(map(abs, delta))),
             'center_start_POSCAR_tokens': original_tokens[CENTER], 'center_end_POSCAR_tokens': new_tokens,
             'center_start_world_A_exact': vec(start_world[CENTER]), 'center_end_world_A_exact': vec(end_world[CENTER]),
             'original_full_CAD_owner_and_chord': cad, 'original_anchors': anchor_proof,
             'same25_periodic_pair_chords': periodic, 'full_parent_pair_chord_continuation': full_parent,
             'first_order_energy_prediction': prediction_proof, 'input_receipts': PINS,
             'outputs': {name: receipt(INPUT / name) for name in ('POSCAR', 'atomic.data', 'mapping.json', 'INCAR', 'KPOINTS', 'PAW.spec.json')},
             'local_budget': CAPS, 'scientific_remote_plan_frozen': False,
             'scope': {'remote_calls': 0, 'engine_calls': 0, 'DFT_calls': 0, 'new_coordinates': 1,
                       'line_searches': 0, 'alternative_targets': 0, 'full_parent_inventory_rereads': 0,
                       'predicted_energy_is_not_measured': True, 'full_parent_DFT_transfer_claim': False},
             'four_layers': {
                 'construction_accuracy': {'observed_evidence': 'Single center displacement with fixed other24 tokens; same25 periodic paths, original full CAD/owner/anchor and full-parent1.5/1.8A moving-pair paths certified.', 'status': 'ONE_LOCAL_CANDIDATE_PREPARED', 'largest_unknown': 'Conditional original CAD scale/material/process intent and displacement changes ideal native placement.', 'next_action': 'Independent readback of the candidate and proof.'},
                 'numerical_executability': {'observed_evidence': 'No new engine;006 control bytes copied exactly.', 'status': 'NEW_GEOMETRY_NOT_EXECUTED', 'largest_unknown': 'Electronic convergence at the new geometry.', 'next_action': 'After independent construction review, perform the authorised single constrained static DFT measurement.'},
                 'physical_credibility': {'observed_evidence': 'Existing006 force gives an exact first-order negative energy prediction; no measured response.', 'status': 'PREDICTION_ONLY', 'largest_unknown': 'Higher-order response and finite-domain boundary/model bias.', 'next_action': 'Compare actual electronic free-energy difference against the prediction at identical controls.'},
                 'decision_usability': {'observed_evidence': 'One attributed candidate, full source/output pins and explicit limits.', 'status': 'REVIEWABLE_LOCAL_GEOMETRY', 'largest_unknown': 'Actual supported descent decision awaits DFT response.', 'next_action': 'Preserve independent review and returned raw evidence; do not transfer25-domain DFT to full parent.'}}}
    guard(); write_json(PREP / 'result.json', proof)
    return proof


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CPU, (30, 31))
    signal.alarm(120)
    result = None
    try:
        result = main()
        status = 'LOCAL_SINGLE_CANDIDATE_GEOMETRY_PREPARATION_COMPLETED'
    except Exception as error:
        status = 'LOCAL_SINGLE_CANDIDATE_GEOMETRY_PREPARATION_FAILED_PRESERVED_NO_RETRY'
        if not (HERE / 'failure.json').exists():
            write_json(HERE / 'failure.json', {'status': status, 'error': repr(error), 'input_receipts': PINS,
                                             'no_alternative_candidate_generated': True})
    actual = {'CPU_seconds': time.process_time() - CPU0, 'wall_seconds': time.monotonic() - WALL0,
              'RSS_bytes': rss(), 'output_bytes_before_receipt': output_bytes()}
    final = {'status': status, 'passed': result is not None, 'actual': actual, 'caps': CAPS,
             'source': receipt(Path(__file__).resolve()), 'remote_calls': 0, 'engine_calls': 0,
             'budget_checks': {k: actual[k] <= CAPS[k] for k in ('CPU_seconds', 'wall_seconds', 'RSS_bytes')}}
    final['budget_checks']['output_bytes'] = actual['output_bytes_before_receipt'] + 16384 <= CAPS['output_bytes']
    if result is not None:
        final['result'] = receipt(PREP / 'result.json')
    write_json(HERE / 'execution-receipt.json', final)
    print(json.dumps(final, sort_keys=True))
    sys.exit(0 if result is not None and all(final['budget_checks'].values()) else 1)
