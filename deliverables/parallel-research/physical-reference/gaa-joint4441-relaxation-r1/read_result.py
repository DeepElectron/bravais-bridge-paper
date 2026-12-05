#!/usr/bin/env python3
"""Read one actual R1 result. C4/C5/C6 and overall delivery remain unevaluated."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import struct
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FORCE_LIMIT = 0.05
STEP_LIMIT = 20000
EVALUATION_LIMIT = 40000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pin(path):
    data = path.read_bytes()
    return dict(path=str(path.resolve()), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def bits(values):
    return b''.join(struct.pack('>d', float(v)) for v in values)


def load_dump(path):
    lines = path.read_text().splitlines()
    require(len(lines) >= 9 and lines[0] == 'ITEM: TIMESTEP'
            and lines[2] == 'ITEM: NUMBER OF ATOMS', 'Incomplete dump header: ' + str(path))
    n = int(lines[3])
    require(lines[4] == 'ITEM: BOX BOUNDS ff ff ff', 'Expected orthogonal FFF dump')
    bounds = [list(map(float, row.split())) for row in lines[5:8]]
    require(all(len(row) == 2 for row in bounds), 'Expected three orthogonal bounds')
    require(lines[8] == 'ITEM: ATOMS id type x y z fx fy fz'
            and len(lines) == n + 9, 'Expected one complete eight-column frame')
    rows, duplicates = {}, []
    for line in lines[9:]:
        fields = line.split()
        require(len(fields) == 8, 'Expected id type x y z fx fy fz')
        ident, atom_type = int(fields[0]), int(fields[1])
        if ident in rows:
            duplicates.append(ident)
        rows[ident] = dict(type=atom_type, xyz=list(map(float, fields[2:5])),
                           force=list(map(float, fields[5:8])))
    return dict(step=int(lines[1]), declared_atoms=n, bounds=bounds,
                rows=rows, duplicate_ids=duplicates)


def read_log(path):
    text = path.read_text()
    stops = re.findall(r'^\s*Stopping criterion\s*=\s*(.+)$', text, re.MULTILINE)
    counts = re.findall(r'Iterations, force evaluations\s*=\s*(\d+)\s+(\d+)', text)
    require(len(stops) == len(counts) == 1, 'Expected exactly one FIRE minimization summary')
    samples, header = [], None
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0] == 'Step' and 'PotEng' in fields and 'c_freeF' in fields:
            header = fields
            continue
        if header is None:
            continue
        if len(fields) != len(header):
            header = None
            continue
        try:
            values = list(map(float, fields))
        except ValueError:
            header = None
            continue
        samples.append(dict(zip(header, values)))
    require(samples, 'No actual thermodynamic samples found')
    return dict(stopping_criterion=stops[0].strip(), iterations=int(counts[0][0]),
                force_evaluations=int(counts[0][1]), thermo_samples=samples,
                reported_errors=[line for line in text.splitlines() if line.lstrip().startswith('ERROR:')],
                initial_raw_marker='\nR1_INITIAL_RAW_SAVED\n' in text,
                final_raw_marker='\nR1_FINAL_RAW_SAVED_NOT_DELIVERY_ACCEPTANCE\n' in text)


def force_summary(ids, rows, metadata):
    ids = sorted(ids)
    if not ids:
        return dict(count=0, finite=True, maximum_norm_eV_per_A=None,
                    rms_norm_eV_per_A=None, maximum_identity=None)
    finite = all(math.isfinite(v) for i in ids for v in rows[i]['force'])
    if not finite:
        return dict(count=len(ids), finite=False, maximum_norm_eV_per_A=None,
                    rms_norm_eV_per_A=None, maximum_identity=None)
    norms = {i: math.hypot(*rows[i]['force']) for i in ids}
    worst = min(ids, key=lambda i: (-norms[i], i))
    a = metadata[worst]
    identity = {k: a[k] for k in ('engine_id', 'species', 'material', 'region', 'source_key')}
    return dict(count=len(ids), finite=True, maximum_norm_eV_per_A=norms[worst],
                rms_norm_eV_per_A=math.sqrt(math.fsum(v*v for v in norms.values()) / len(ids)),
                maximum_identity=identity, maximum_vector_eV_per_A=rows[worst]['force'])


def pair_minima(rows, metadata, radii):
    # eps=0 requests exact nearest-neighbor search in the binary64 tree metric.
    # These are floating geometric observations, not rational interval certificates.
    import numpy as np
    from scipy.spatial import cKDTree
    groups = {}
    for i in sorted(rows):
        groups.setdefault(metadata[i]['species'], []).append(i)
    result = []
    for left, right in itertools.combinations_with_replacement(sorted(groups), 2):
        li, ri = groups[left], groups[right]
        if left == right and len(li) < 2:
            result.append(dict(species_pair=[left, right], passed=None, status='NO_DISTINCT_PAIR'))
            continue
        lp = np.asarray([rows[i]['xyz'] for i in li], dtype=float)
        rp = np.asarray([rows[i]['xyz'] for i in ri], dtype=float)
        tree = cKDTree(rp)
        _, nearest = tree.query(lp, k=2 if left == right else 1, eps=0.0)
        candidates = []
        for index, i in enumerate(li):
            neighbors = nearest[index] if left == right else [nearest[index]]
            for index2 in neighbors:
                j = ri[int(index2)]
                if i == j:
                    continue
                distance = math.hypot(*(rows[i]['xyz'][k]-rows[j]['xyz'][k] for k in range(3)))
                candidates.append((distance, min(i, j), max(i, j)))
        distance, i, j = min(candidates)
        threshold = 0.8 * (float(radii[left]) + float(radii[right]))
        result.append(dict(species_pair=[left, right], atom_ids=[i, j], minimum_A=distance,
            threshold_A=threshold, margin_A=distance-threshold, passed=distance >= threshold,
            source_keys=[metadata[i]['source_key'], metadata[j]['source_key']]))
    return result


def displacement_summary(ids, rows, metadata):
    import numpy as np
    ids = sorted(ids)
    values = [math.hypot(*(rows[i]['xyz'][k]-metadata[i]['xyz_A'][k] for k in range(3))) for i in ids]
    worst = min(range(len(ids)), key=lambda k: (-values[k], ids[k]))
    return dict(count=len(ids), rms_A=math.sqrt(math.fsum(v*v for v in values)/len(values)),
        mean_A=math.fsum(values)/len(values), minimum_A=min(values), maximum_A=values[worst],
        maximum_atom_id=ids[worst], maximum_source_key=metadata[ids[worst]]['source_key'],
        quantiles_A={str(q): float(np.quantile(values, q)) for q in (0.5, 0.9, 0.95, 0.99)})


def analyze(args):
    preparation_path = HERE / 'preparation.json'
    prep = json.loads(preparation_path.read_bytes())
    receipts = dict(preparation=pin(preparation_path), analyzer=pin(Path(__file__)),
                    raw=pin(args.raw), optim=pin(args.optim), log=pin(args.log))
    sources = {}
    for name in ('atomic', 'metadata', 'model'):
        ref = prep['source_receipts'][name]
        path = REPO / ref['path']
        actual = pin(path)
        require(all(actual[k] == ref[k] for k in ('bytes', 'sha256')), 'Bound source changed: ' + name)
        receipts['source:' + name] = actual
        sources[name] = path
    original = json.loads(sources['metadata'].read_bytes())
    metadata = {a['engine_id']: a for a in original['atoms']}
    n = int(prep['atom_count'])
    require(n == len(metadata) == len(original['atoms']) == 4441, 'Complete source identity required')
    fixed = set(prep['fixed_atom_ids'])
    require(not fixed and original['explicit_anchor_ids'] == [], 'This R1 deck has the explicit empty fixed group')
    free = set(metadata)-fixed
    initial_path = args.raw.parent / 'initial.raw'
    receipts['initial_raw'] = pin(initial_path)
    initial, optim, raw = load_dump(initial_path), load_dump(args.optim), load_dump(args.raw)
    log = read_log(args.log)
    bounds = prep['bounds_A']
    require(len(bounds) == 3 and all(len(x) == 2 for x in bounds), 'Three declared bounds required')
    identities = {}
    for label, frame in [('initial', initial), ('optim', optim), ('raw', raw)]:
        identities[label] = (frame['declared_atoms'] == n and not frame['duplicate_ids']
            and set(frame['rows']) == set(metadata)
            and all(frame['rows'][i]['type'] == int(metadata[i]['type']) for i in metadata))
    identity_ok = all(identities.values())
    complete_finite = all(math.isfinite(v) for frame in (initial, optim, raw)
        for row in frame['rows'].values() for v in row['xyz'] + row['force'])
    bounds_ok = all(bits(v for pair in frame['bounds'] for v in pair)
                    == bits(v for pair in bounds for v in pair) for frame in (initial, optim, raw))
    inside = {label: all(bounds[k][0] <= row['xyz'][k] <= bounds[k][1]
              for row in frame['rows'].values() for k in range(3))
              for label, frame in [('initial', initial), ('optim', optim), ('raw', raw)]}
    same_endpoint = identity_ok and all(bits(raw['rows'][i]['xyz']) == bits(optim['rows'][i]['xyz']) for i in metadata)
    initial_matches = identity_ok and all(bits(initial['rows'][i]['xyz']) == bits(metadata[i]['xyz_A']) for i in metadata)
    fixed_unchanged = identity_ok and all(bits(raw['rows'][i]['xyz']) == bits(metadata[i]['xyz_A']) for i in fixed)
    observed_thermo_finite = all(math.isfinite(v) for sample in log['thermo_samples'] for v in sample.values())
    observed_counts_ok = all(sample['Atoms'] == n for sample in log['thermo_samples'])
    force = force_summary(free, raw['rows'], metadata) if identity_ok else None
    reaction = force_summary(fixed, raw['rows'], metadata) if identity_ok else None
    c1 = bool(force and force['finite'] and force['count'] > 0
              and force['maximum_norm_eV_per_A'] <= FORCE_LIMIT and log['iterations'] <= STEP_LIMIT)
    checks = dict(complete_identity_and_type=identity_ok, all_saved_coordinates_and_force_components_finite=complete_finite,
        declared_FFF_box_unchanged=bounds_ok, all_saved_sites_inside_box=all(inside.values()),
        raw_and_optim_coordinates_bitwise_equal=same_endpoint, initial_coordinates_bitwise_equal_to_bound_source=initial_matches,
        fixed_coordinates_unchanged=fixed_unchanged, observed_thermo_finite=observed_thermo_finite,
        observed_thermo_atom_counts_unchanged=observed_counts_ok, no_reported_LAMMPS_error=not log['reported_errors'],
        final_dump_steps_match_minimization=(raw['step'] == optim['step'] == initial['step'] + log['iterations']),
        initial_and_final_raw_markers_present=log['initial_raw_marker'] and log['final_raw_marker'])
    c2 = all(checks.values())
    pairs = pair_minima(raw['rows'], metadata, prep['covalent_radii_A']) if identity_ok and complete_finite else None
    c3 = all(row['passed'] is True for row in pairs) if pairs is not None else None
    displacement = None
    if identity_ok and complete_finite:
        displacement = dict(all=displacement_summary(metadata, raw['rows'], metadata), by_role={})
        for role in sorted({a['region'] for a in metadata.values()}):
            ids = [i for i, a in metadata.items() if a['region'] == role]
            displacement['by_role'][role] = displacement_summary(ids, raw['rows'], metadata)
    thermo = log.pop('thermo_samples')
    # Non-finite observed thermo values remain explicit without invalid JSON literals.
    thermo = [{k: v if math.isfinite(v) else None for k, v in row.items()} for row in thermo]
    return dict(status='R1_ACTUAL_RESULT_READ', reader_completed=True, criteria={'C1': c1, 'C2': c2, 'C3': c3,
        'C4': None, 'C5': None, 'C6': None}, overall_delivery_passed=None,
        delivery_status='INCOMPLETE_C4_C5_C6_NOT_EVALUATED', physical_credit='NONE_ADDED_BY_READER',
        numerical_optimality_credit='NONE', atom_count=n, raw_force_component_count=3*len(raw['rows']),
        species_counts=dict(Counter(a['species'] for a in metadata.values())), fixed_atom_ids=sorted(fixed),
        free_raw_force=force, fixed_raw_reaction=reaction, C1_force_limit_eV_per_A=FORCE_LIMIT,
        C1_step_limit=STEP_LIMIT, C2_checks=checks, C2_scope='Initial/final saved forces and coordinates plus observed thermo; unsaved internal evaluations not independently read',
        pair_minima=pairs, C3_radii_A=prep['covalent_radii_A'], C3_factor=0.8,
        C3_metric='Binary64 Cartesian Euclidean minima, cKDTree eps=0; no added distance tolerance or exact-arithmetic certificate',
        saved_initial_pair_minima=prep['baseline_pair_minima'], displacement=displacement,
        solver=log, min_evaluation_ceiling=EVALUATION_LIMIT,
        min_evaluation_ceiling_respected=log['force_evaluations'] <= EVALUATION_LIMIT,
        static_run0_evaluations_requested_outside_minimize=2,
        preparation_criteria_confirmed=prep['criteria_confirmed'],
        thermo_samples=thermo, unevaluated={'C4':'No crystal-core selection/coordination audit',
        'C5':'No actual original-CAD crossing-distance audit', 'C6':'No interface coordination/width audit; sampled thermo is saved, not a C6 decision'},
        criteria_confirmation='Use the status in PROJECT-CLOSEOUT-20261008.md; this reader does not freeze or confirm it',
        input_receipts=receipts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--optim', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Fresh output required; preserve prior result/failure')
    cpu, wall = time.process_time(), time.monotonic()
    try:
        result = analyze(args)
        code = 0 if all(result['criteria'][k] is True for k in ('C1', 'C2', 'C3')) else 2
    except Exception as exc:
        result = dict(status='R1_READER_FAILED_PRESERVED', reader_completed=False,
            criteria={k: None for k in ('C1', 'C2', 'C3', 'C4', 'C5', 'C6')}, overall_delivery_passed=None,
            physical_credit='NONE', failure=dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc()))
        code = 2
    result.update(CPU_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall)
    with args.output.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], criteria=result['criteria'], overall_delivery_passed=None)))
    return code


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    raise SystemExit(main())
