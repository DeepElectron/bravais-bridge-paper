#!/usr/bin/env python3
"""Independently read actual R2 frozen initial data; no producer import or engine."""
from pathlib import Path
import hashlib
import json
import math
import resource
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
FULL = HERE.parent.parent/'construction-control/raw-gaa-full-body-contact-001'
REGION = HERE.parent/'raw-gaa-complete-body-contact-regional-direction-001'
PAD = 1e-8
CHUNK = 32768


def pin(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return dict(bytes=Path(path).stat().st_size, sha256=h.hexdigest())


def demand(value, message):
    if not value:
        raise ValueError(message)


def sdf_from_aabb(points, aabb, radius):
    # Independent world-frame source: original authority AABB, not producer center.
    lo, hi = np.asarray(aabb)
    q = np.abs(points-(lo+hi)/2)-((hi-lo)/2-radius)
    excess = np.maximum(q, 0)
    outside = np.hypot(np.hypot(excess[:, 0], excess[:, 1]), excess[:, 2])
    return outside+np.minimum(q.max(axis=1), 0)-radius


def main():
    cpu, wall = time.process_time(), time.monotonic()
    output = HERE/'initial-independent-readback-001.json'
    demand(not output.exists(), 'Preserve previous readback; use a fresh file')
    config_path = FULL/'config.json'
    authority_path = FULL/'source-authority.json'
    config = json.loads(config_path.read_text())
    authority = json.loads(authority_path.read_text())
    analysis_path = REGION/'analysis-001/result.json'
    analysis = json.loads(analysis_path.read_text())
    radii = {n['id']: n['geometry']['radius_A']
             for n in config['base_config']['scene']['nodes'] if n['id'] in ('body', 'contact')}
    cases = {}
    for owner in ('body', 'contact'):
        report_path = HERE/('initial-geometry-'+owner+'.json')
        report = json.loads(report_path.read_text())
        refs = {Path(v['path']).resolve(): v for v in report['input_receipts']}
        for path in (config_path, authority_path, analysis_path):
            demand(all(pin(path)[k] == refs[path.resolve()][k] for k in ('bytes', 'sha256')),
                   'Actual small source pin changed: '+str(path))
        source_path = REGION/'input'/(owner+'-endpoint.atomic.data')
        demand(all(pin(source_path)[k] == refs[source_path.resolve()][k] for k in ('bytes', 'sha256')),
               'Actual complete coordinate payload pin changed')
        array_path = HERE/('initial-coordinates-'+owner+'.npz')
        demand(pin(array_path) == {k: report['frozen_arrays_receipt'][k] for k in ('bytes', 'sha256')},
               'Actual saved-array bytes/SHA changed')
        with np.load(array_path, allow_pickle=False) as saved:
            arrays = {k: saved[k] for k in saved.files}
        for k, a in arrays.items():
            actual = dict(dtype=a.dtype.str, shape=list(a.shape),
                          sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
            demand(actual == report['frozen_array_pins'][k], 'Actual array pin: '+k)
        ids, types, xyz = arrays['ids'], arrays['types'], arrays['xyz_A']
        n = len(ids)
        demand(n == report['atom_count'] and np.array_equal(ids, np.arange(1, n+1))
               and set(np.unique(types)) == {1, 2} and xyz.shape == (n, 3)
               and np.isfinite(xyz).all(), 'Complete actual identity/type/finite coordinate arrays')
        packed = np.empty(n, dtype=[('id', '>u4'), ('type', 'u1'), ('xyz', '>f8', (3,))])
        packed['id'], packed['type'], packed['xyz'] = ids, types, xyz
        trace = hashlib.sha256(packed.tobytes()).hexdigest()
        demand(trace == report['full_ID_type_XYZ_trace_SHA256']
               == analysis['cases'][owner]['full_ID_type_XYZ_trace_SHA256'],
               'All original identity/type/coordinate rows agree with independent prior trace')
        del packed
        distances = {role: sdf_from_aabb(xyz, authority['complete_original_solid_world_AABB_A'][role], radii[role])
                     for role in ('body', 'contact')}
        clearance = np.empty(n)
        for role, typ in (('body', 1), ('contact', 2)):
            m = types == typ
            clearance[m] = -distances[role][m]
            if role != owner:
                clearance[m] = np.minimum(clearance[m], distances[owner][m])
        difference = float(np.max(np.abs(clearance-arrays['effective_level_A'])))
        demand(difference < 1e-10, 'Independent AABB SDF and parent-chain measurement differ')
        membership = np.where(clearance > PAD, 1, np.where(clearance < -PAD, -1, 0))
        core = np.where(clearance > 5+PAD, 1, np.where(clearance <= 5-PAD, -1, 0))
        demand(np.array_equal(membership, arrays['initial_membership'])
               and np.array_equal(core, arrays['core_state']), 'Every actual core and membership identity agrees')
        demand(np.all(membership == 1), 'This actual baseline has no OUT or membership unknown')
        role_results, trees, role_rows = {}, {}, {}
        for role, typ, expected in (('body', 1, 4), ('contact', 2, 8)):
            rows = np.flatnonzero(types == typ)
            role_rows[role] = rows
            tree = cKDTree(xyz[rows])
            trees[role] = tree
            hosts = np.flatnonzero((types == typ) & (core == 1))
            cutoff = report['coordination_cutoffs'][role]['cutoff_A']
            # Sorted first target+2 distances prove all first-shell counts without
            # calling the producer's radius-list method or storing adjacency.
            checked = 0
            for start in range(0, len(hosts), CHUNK):
                take = hosts[start:start+CHUNK]
                d, _ = tree.query(xyz[take], k=expected+2, eps=0, workers=1)
                low = np.count_nonzero(d <= cutoff-PAD, axis=1)-1
                high = np.count_nonzero(d <= cutoff+PAD, axis=1)-1
                demand(np.all(d[:, -1] > cutoff+PAD), 'Extra neighbors require a larger independent query')
                demand(np.all(low == expected) and np.all(high == expected)
                       and np.array_equal(low, arrays['initial_core_coordination_lower'][take])
                       and np.array_equal(high, arrays['initial_core_coordination_upper'][take]),
                       'Every actual core same-species coordination agrees')
                checked += len(take)
            demand(checked == report['roles'][role]['core_count'], 'All frozen cores independently checked')
            role_results[role] = dict(atom_count=len(rows), core_count=checked,
                                     every_core_coordination=expected, unknown_count=0)
        pair_results = []
        for left, right, threshold in (('body', 'body', 1.776), ('body', 'contact', 2.184),
                                        ('contact', 'contact', 2.592)):
            left_rows, right_rows = role_rows[left], role_rows[right]
            best = (math.inf, None, None)
            for start in range(0, len(left_rows), CHUNK):
                take = left_rows[start:start+CHUNK]
                d, neighbor = trees[right].query(xyz[take], k=2 if left == right else 1, eps=0, workers=1)
                if left == right:
                    original = right_rows[neighbor]
                    d[original == take[:, None]] = np.inf
                    index = np.unravel_index(np.argmin(d), d.shape)
                    i, j = int(take[index[0]]), int(original[index])
                else:
                    index = int(np.argmin(d))
                    i, j = int(take[index]), int(right_rows[neighbor[index]])
                candidate = (math.dist(xyz[i], xyz[j]), int(ids[i]), int(ids[j]))
                if candidate < best:
                    best = candidate
            pair_results.append(dict(roles=[left, right], engine_ids=list(best[1:]),
                                     minimum_A=best[0], threshold_A=threshold,
                                     initial_C3_passed=best[0] >= threshold))
        cases[owner] = dict(atom_count=n, every_identity_coordinate_core_membership_checked=True,
                           source_trace_SHA256=trace, SDF_max_abs_difference_A=difference,
                           roles=role_results, initial_C5_exceedance_count=0, initial_C5_unknown_count=0,
                           initial_pair_minima=pair_results,
                           initial_C3_passed=all(v['initial_C3_passed'] for v in pair_results),
                           report_receipt=pin(report_path), arrays_receipt=pin(array_path))
        del arrays, xyz, ids, types, distances, clearance, membership, core, trees, role_rows
    result = dict(status='R2_ACTUAL_INITIAL_INDEPENDENT_READBACK_COMPLETED', cases=cases,
                  constructor_calls=0, engine_calls=0, optimizer_calls=0, remote_calls=0,
                  final_coordinates_consumed=False, numerical_convergence_credit='NONE', physical_credit='NONE',
                  scope='Complete actual initial identities, world effective-CAD cores/membership, all core coordination, three pair minima; not final acceptance',
                  independent_reader_receipt=pin(Path(__file__)), CPU_seconds=time.process_time()-cpu,
                  wall_seconds=time.monotonic()-wall,
                  RSS_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024))
    with output.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
