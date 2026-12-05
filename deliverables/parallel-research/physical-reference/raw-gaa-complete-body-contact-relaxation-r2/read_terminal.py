#!/usr/bin/env python3
"""Read one REAL R2 terminal collection; no construction, engine or core reselection.

Usage: read_terminal.py body|contact --collection collection-OWNER --output fresh.json
The final geometry APIs are called only on complete finite original-ID arrays.
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import re
import resource
import sys
import time
import traceback

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FORCE_LIMIT = .05
STEP_LIMIT = 5000
EVALUATION_LIMIT = 10000
RADII = {1: 1.11, 2: 1.62}
SPECIES = {1: 'Si', 2: 'W'}
COUNTS = {'body': 726752, 'contact': 730651}
ENGINE_PINS = {
    'binary': (122054928, '7dbb1393d73572411399481e18b0728d21f9f0e6168f0931166e85511ca9bc25'),
    'model': (441377086, '10d390ebb8d4ee36bd9ea3df268327dbb92de598fabcec40d0e6a93085422916'),
}
DECK_PINS = {
    'body': (1732, '1f448338f3aba78bc57677b1365b0ccdf4b59177fe4503556d68809276215e33'),
    'contact': (1741, 'a5ef8cd1503a8ec6c6cf194253c9cb3404db21ad3e5a749d6a66a45908c191cf'),
}
PINS = {
    'geometry_metrics.py': (25540, '8cf283016e72c3c67f6caa46e86efcd4bfa83918506ca9c5ce65ea583316984e'),
    'measure_interface.py': (15252, 'be84926c04f876b555537fa94adad1e616d00f169b10d3669d02d8bf4ecc9005'),
    'initial-geometry-body.json': (12604, '7bff563e9ee23b0d8d07a0600aae3ce0466ec5383faefecd6e822fcad14f2e51'),
    'initial-geometry-contact.json': (12617, '737be1302a0e3e4b9b48ccc2f00fefd9239b7cb01938bf6da70c8b51119acdd6'),
    'initial-interface-body.json': (10816, '540f4ab4fdb27ffaf8be2fb5cc865017bb482e17bf9cd4985e345143cc3bb973'),
    'initial-interface-contact.json': (10672, '0f8c14a192d49fbdceb431b72f45118366002bc5ce4dcc64f70dbcceaeebd4e9'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def receipt(path, expected=None):
    path = Path(path).resolve()
    h, count = hashlib.sha256(), 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
            count += len(chunk)
    actual = dict(path=str(path), bytes=count, sha256=h.hexdigest())
    if expected is not None:
        require(all(actual[k] == expected[k] for k in ('bytes', 'sha256')), 'Changed bound input: '+str(path))
    return actual


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8))


def array_receipts(arrays):
    return {k: dict(dtype=v.dtype.str, shape=list(v.shape),
            sha256=hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()) for k, v in arrays.items()}


def load_npz(path, expected, expected_arrays):
    pin = receipt(path, expected)
    with np.load(path, allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    require(array_receipts(arrays) == expected_arrays, 'Frozen array contents: '+str(path))
    return arrays, pin


def load_helper(name):
    path = HERE/(name+'.py')
    spec = importlib.util.spec_from_file_location('_r2_read_'+name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_dump(path, n):
    """Stream one eight-column frame directly into ID-ordered NumPy arrays."""
    values = np.empty((n, 6), dtype=np.float64)
    types = np.empty(n, dtype=np.uint8)
    seen = np.zeros(n, dtype=bool)
    with path.open() as stream:
        require(stream.readline().rstrip() == 'ITEM: TIMESTEP', 'Dump timestep header: '+str(path))
        step = int(stream.readline())
        require(stream.readline().rstrip() == 'ITEM: NUMBER OF ATOMS', 'Dump count header')
        require(int(stream.readline()) == n, 'Complete original atom count')
        require(stream.readline().rstrip() == 'ITEM: BOX BOUNDS ff ff ff', 'Orthogonal FFF box required')
        bounds = np.asarray([list(map(float, stream.readline().split())) for _ in range(3)], dtype=np.float64)
        require(bounds.shape == (3, 2) and np.isfinite(bounds).all() and np.all(bounds[:, 1] > bounds[:, 0]), 'Finite box bounds')
        require(stream.readline().rstrip() == 'ITEM: ATOMS id type x y z fx fy fz', 'Original eight dump columns')
        for _ in range(n):
            fields = stream.readline().split()
            require(len(fields) == 8, 'Complete dump row')
            ident, typ = int(fields[0]), int(fields[1])
            require(1 <= ident <= n and typ in (1, 2) and not seen[ident-1], 'Unique original ID and Si/W type')
            seen[ident-1] = True
            types[ident-1] = typ
            values[ident-1] = fields[2:]
        require(not stream.read().strip(), 'Exactly one dump frame, no trailing frames')
    require(seen.all(), 'Every original ID present')
    return dict(step=step, types=types, values=values, bounds=bounds,
                finite=bool(np.isfinite(values).all()),
                inside=bool(np.all((values[:, :3] >= bounds[:, 0]) & (values[:, :3] <= bounds[:, 1]))))


def read_log(path, owner):
    text = path.read_text()
    stops = re.findall(r'^\s*Stopping criterion\s*=\s*(.+)$', text, re.MULTILINE)
    counts = re.findall(r'Iterations, force evaluations\s*=\s*(\d+)\s+(\d+)', text)
    require(len(stops) == len(counts) == 1, 'Exactly one real minimization summary required')
    initial_marker = 'R2_'+owner.upper()+'_INITIAL_RAW_SAVED'
    final_marker = 'R2_'+owner.upper()+'_FINAL_RAW_SAVED_NOT_DELIVERY_ACCEPTANCE'
    samples, header = [], None
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0] == 'Step' and all(k in fields for k in ('Atoms', 'PotEng', 'c_freeF')):
            header = fields
            continue
        if header is None:
            continue
        if len(fields) != len(header):
            header = None
            continue
        try:
            row = dict(zip(header, map(float, fields)))
        except ValueError:
            header = None
            continue
        samples.append(row)
    require(samples, 'Real thermo samples required')
    lines = [line.strip() for line in text.splitlines()]
    marker_checks = dict(initial_saved=lines.count(initial_marker) == 1,
                         final_saved=lines.count(final_marker) == 1)
    marker_checks['ordered'] = (marker_checks['initial_saved'] and marker_checks['final_saved']
                               and lines.index(initial_marker) < lines.index(final_marker))
    return dict(stopping_criterion=stops[0].strip(), iterations=int(counts[0][0]),
                force_evaluations=int(counts[0][1]), thermo_samples=samples, raw_markers=marker_checks,
                reported_errors=[line for line in lines if line.startswith('ERROR')])


def force_readout(frame, ids, types):
    force = frame['values'][:, 3:]
    if not np.isfinite(force).all():
        return dict(finite=False, maximum_norm_eV_per_A=None, rms_norm_eV_per_A=None)
    norm = np.hypot(np.hypot(force[:, 0], force[:, 1]), force[:, 2])
    worst = int(np.argmax(norm))
    return dict(finite=True, count=len(ids), component_count=3*len(ids),
        maximum_norm_eV_per_A=float(norm[worst]), rms_norm_eV_per_A=math.sqrt(float(np.mean(norm*norm))),
        maximum_engine_id=int(ids[worst]), maximum_species=SPECIES[int(types[worst])],
        maximum_original_role='body' if types[worst] == 1 else 'contact',
        maximum_vector_eV_per_A=force[worst].tolist())


def pair_minima(xyz, ids, types):
    """All three pair classes; eps=0 tree search, no added geometric tolerance."""
    indices = {typ: np.flatnonzero(types == typ) for typ in (1, 2)}
    points = {typ: xyz[which] for typ, which in indices.items()}
    trees = {typ: cKDTree(points[typ]) for typ in points}
    result = []
    for left, right in itertools.combinations_with_replacement((1, 2), 2):
        li, ri = indices[left], indices[right]
        distance = math.inf
        pair = None
        for start in range(0, len(li), 32768):
            hosts = li[start:start+32768]
            _, near = trees[right].query(xyz[hosts], k=2 if left == right else 1, eps=0, workers=1)
            if left == right:
                # k=2 includes self, including when distinct sites coincide.
                target0, target1 = ri[near[:, 0]], ri[near[:, 1]]
                target = np.where(target0 != hosts, target0, target1)
            else:
                target = ri[near]
            delta = xyz[hosts]-xyz[target]
            actual = np.hypot(np.hypot(delta[:, 0], delta[:, 1]), delta[:, 2])
            q = int(np.argmin(actual))
            found = (min(int(ids[hosts[q]]), int(ids[target[q]])), max(int(ids[hosts[q]]), int(ids[target[q]])))
            if float(actual[q]) < distance or (float(actual[q]) == distance and (pair is None or found < pair)):
                distance, pair = float(actual[q]), found
        threshold = .8*(RADII[left]+RADII[right])
        result.append(dict(species_pair=[SPECIES[left], SPECIES[right]], atom_ids=list(pair),
            minimum_A=distance, threshold_A=threshold, margin_A=distance-threshold, passed=distance >= threshold))
    return result


def displacement_readout(xyz, frozen):
    delta = xyz-frozen['xyz_A']
    norm = np.hypot(np.hypot(delta[:, 0], delta[:, 1]), delta[:, 2])
    result = {}
    for name, mask in [('all', np.ones(len(norm), dtype=bool)), ('body', frozen['types'] == 1), ('contact', frozen['types'] == 2)]:
        which = np.flatnonzero(mask)
        values = norm[which]
        worst = int(which[int(np.argmax(values))])
        result[name] = dict(count=len(which), RMS_A=math.sqrt(float(np.mean(values*values))),
            minimum_A=float(np.min(values)), maximum_A=float(np.max(values)), maximum_engine_id=int(frozen['ids'][worst]),
            quantiles_A={str(q): float(np.quantile(values, q)) for q in (.5, .9, .95, .99)})
    return result


def collection_readback(collection, owner):
    """Consume the actual worker/collector index; trajectory remains remote."""
    receipt_path = collection.parent/('collection-receipt-'+owner+'.json')
    saved = json.loads(receipt_path.read_bytes())
    require(saved['status'] == 'COMPLETE_ALLOWLISTED_PUBLIC_RESPONSE_COLLECTED_VERIFIED'
            and saved['owner'] == owner, 'Actual verified owner collection receipt')
    terminal_path = collection/'response/terminal.json'
    terminal_pin = receipt(terminal_path, saved['terminal'])
    terminal = json.loads(terminal_path.read_bytes())
    require(terminal['owner'] == owner and terminal['atom_count'] == COUNTS[owner]
            and terminal['fixed_atom_count'] == 0, 'Actual original owner/count/empty fixed group')
    require(terminal['engine_calls'] == terminal['returned_engine_calls'] == 1, 'Exactly one returned engine call')
    files = terminal['files']
    require(isinstance(files, dict) and files, 'Actual public response file index')
    actual = {}
    for relative, expected in files.items():
        path = collection/relative
        require(path.resolve().is_relative_to(collection.resolve()) and relative.startswith('response/'), 'Public collection relative path')
        actual[relative] = receipt(path, expected)
    require(saved['indexed_public_files'] == len(files), 'Collected index count')
    require(saved['collected_bytes'] == sum(v['bytes'] for v in actual.values())+terminal_pin['bytes'], 'Collected public bytes including terminal')
    require(saved['retained_files_locally_verified'] is saved['retained_files_collected'] is False
            and saved['retained_remote_files'] == terminal['retained_files'], 'Remote trajectory is indexed, not locally verified')
    return terminal, dict(collection_receipt=receipt(receipt_path), terminal=terminal_pin,
                         public_files=actual, retained_trajectory_collected=False)


def analyze(args):
    pins = dict(reader=receipt(Path(__file__)))
    for name in ('geometry_metrics.py', 'measure_interface.py', 'initial-geometry-'+args.owner+'.json', 'initial-interface-'+args.owner+'.json'):
        size, sha = PINS[name]
        pins[name] = receipt(HERE/name, dict(bytes=size, sha256=sha))
    geometry = json.loads((HERE/('initial-geometry-'+args.owner+'.json')).read_bytes())
    interface = json.loads((HERE/('initial-interface-'+args.owner+'.json')).read_bytes())
    for report in (geometry, interface):
        require(report['winner_region'] == args.owner, 'Frozen original ownership case')
        for ref in report['input_receipts']:
            pins[ref['path']] = receipt(ref['path'], ref)
    frozen, pins['frozen_arrays'] = load_npz(HERE/('initial-coordinates-'+args.owner+'.npz'),
        geometry['frozen_arrays_receipt'], geometry['frozen_array_pins'])
    cohort, pins['frozen_cohort'] = load_npz(HERE/('initial-interface-cohort-'+args.owner+'.npz'),
        interface['frozen_cohort_arrays_receipt'], interface['frozen_cohort_array_pins'])
    ids, types = frozen['ids'], frozen['types']
    n = COUNTS[args.owner]
    require(geometry['atom_count'] == interface['complete_inventory_atom_count'] == len(ids) == n,
            'Correct complete R2 owner inventory')
    require(np.array_equal(ids, np.arange(1, n+1)) and np.isin(types, (1, 2)).all(), 'Original complete sorted Si/W IDs')
    terminal, collected = collection_readback(args.collection, args.owner)
    atomic_ref = next(r for r in geometry['input_receipts'] if r['path'].endswith(args.owner+'-endpoint.atomic.data'))
    expected_inputs = dict(data=(atomic_ref['bytes'], atomic_ref['sha256']),
                          deck=DECK_PINS[args.owner], **ENGINE_PINS)
    for name, expected in expected_inputs.items():
        ref = terminal['input_receipts'][name]
        require((ref['bytes'], ref['sha256']) == expected, 'Actual remote source pin: '+name)
    pins['executed_deck'] = receipt(HERE/('in_relax-'+args.owner+'.lmp'),
        dict(bytes=DECK_PINS[args.owner][0], sha256=DECK_PINS[args.owner][1]))
    rawdir = args.collection/'response/raw'
    frames = {}
    for label, name in [('initial', 'initial.raw'), ('optim', 'final.optim'), ('raw', 'final.raw')]:
        path = rawdir/name
        pins[name] = receipt(path)
        frames[label] = load_dump(path, n)
    pins['r2.log'] = receipt(rawdir/'r2.log')
    log = read_log(rawdir/'r2.log', args.owner)
    original_box = np.asarray(geometry['engine_box_A'], dtype=np.float64)
    identity = all(np.array_equal(frame['types'], types) for frame in frames.values())
    finite = all(frame['finite'] for frame in frames.values())
    initial_xyz = frames['initial']['values'][:, :3]
    xyz = frames['raw']['values'][:, :3]
    checks = dict(complete_original_ID_type_inventory=identity,
        all_saved_coordinates_and_force_components_finite=finite,
        original_FFF_box_unchanged=all(same_bits(f['bounds'], original_box) for f in frames.values()),
        all_saved_coordinates_inside_original_box=all(f['inside'] for f in frames.values()),
        initial_XYZ_bitwise_equal_to_frozen_REGION=same_bits(np.ascontiguousarray(initial_xyz), frozen['xyz_A']),
        final_optim_XYZ_bitwise_equal_to_final_raw=same_bits(np.ascontiguousarray(xyz), np.ascontiguousarray(frames['optim']['values'][:, :3])),
        observed_thermo_finite=all(math.isfinite(v) for row in log['thermo_samples'] for v in row.values()),
        observed_thermo_atom_count_unchanged=all(row['Atoms'] == n for row in log['thermo_samples']),
        recorded_thermo_endpoints_match_dump_steps=(log['thermo_samples'][0]['Step'] == frames['initial']['step']
                                                   and log['thermo_samples'][-1]['Step'] == frames['raw']['step']),
        no_reported_LAMMPS_ERROR=not log['reported_errors'] and not any(
            line.lstrip().startswith('ERROR') for name in ('run.stdout', 'run.stderr', 'bootstrap-lammps.log')
            for line in (rawdir/name).read_text().splitlines()),
        actual_initial_final_markers=all(log['raw_markers'].values()),
        dump_steps_match_actual_iterations=(frames['raw']['step'] == frames['optim']['step'] == frames['initial']['step']+log['iterations']),
        engine_exited_zero=terminal['engine_exit_code'] == 0)
    force = force_readout(frames['raw'], ids, types)
    c1 = bool(force['finite'] and force['maximum_norm_eV_per_A'] <= FORCE_LIMIT and log['iterations'] <= STEP_LIMIT)
    c2 = all(checks.values())
    pair_rows = geometry_final = c6 = displacement = None
    if identity and finite and checks['initial_XYZ_bitwise_equal_to_frozen_REGION']:
        pair_rows = pair_minima(xyz, ids, types)
        geometry_final = load_helper('geometry_metrics').measure_final(ids, types, xyz, geometry, frozen)
        c6 = load_helper('measure_interface').measure_final(ids, types, xyz, interface, cohort)
        displacement = displacement_readout(xyz, frozen)
    criteria = dict(C1=c1, C2=c2, C3=all(v['passed'] is True for v in pair_rows) if pair_rows else None,
        C4=geometry_final['C4']['passed_applicable_initial_cores'] if geometry_final else None,
        C5=geometry_final['C5']['passed'] if geometry_final else None, C6=None)
    # Budget checks are filled from the actual worker fields below, not force convergence.
    budget = read_budget(terminal, collected, log)
    accepted = bool(all(criteria[k] is True for k in ('C1', 'C2', 'C3', 'C4', 'C5')) and budget['passed'])
    thermo = log.pop('thermo_samples')
    energies = dict(initial_run0_eV=thermo[0]['PotEng'], final_run0_eV=thermo[-1]['PotEng'],
                    delta_same_inventory_eV=thermo[-1]['PotEng']-thermo[0]['PotEng'])
    return dict(status='R2_ACTUAL_TERMINAL_READ', reader_completed=True, owner=args.owner, atom_count=n,
        criteria=criteria, overall_delivery_passed=accepted,
        acceptance_scope='Only this complete owner inventory, original finite FFF boundary and frozen GRACE/C1-C5 protocol; no arbitrary interface or DFT guarantee',
        physical_credit='NONE_ADDED_BY_READER', numerical_optimality_credit='NONE',
        fixed_atom_ids=[], free_atom_count=n, free_raw_force=force,
        fixed_raw_reaction=dict(count=0, status='EMPTY_EXPLICIT_FIXED_GROUP'),
        C1_force_limit_eV_per_A=FORCE_LIMIT, C1_step_limit=STEP_LIMIT, C2_checks=checks,
        C2_scope='All saved initial/optim/final coordinates and forces, plus recorded thermo; unsaved internal evaluations not independently read',
        C3_pair_minima=pair_rows, C3_radii_A={'Si': 1.11, 'W': 1.62}, C3_factor=.8,
        C3_metric='Binary64 Cartesian Euclidean minimum using cKDTree eps=0; no extra tolerance or exact-arithmetic certificate',
        C4=geometry_final['C4'] if geometry_final else None, C5=geometry_final['C5'] if geometry_final else None,
        C6=dict(final=c6, initial_report=pins['initial-interface-'+args.owner+'.json'], report_only=True,
                energy_curve=thermo, path_scope='Only actual recorded thermo; no interpolation claimed as unrecorded evaluations'),
        same_inventory_energy=energies, minimization=log, budget=budget, displacement=displacement,
        collected_response=collected, source_receipts=pins, engine_calls=0, remote_calls=0, constructor_calls=0)


def read_budget(terminal, collected, log):
    """Budget failure stays distinct from failure to reach physical force tolerance."""
    gib = 1024**3
    expected = dict(engine_seconds=43195.0, whole_seconds=43200.0, owned_cleanup_seconds_max=5,
        root_bytes_max=6_000_000_000, root_bytes_guard=5_900_000_000,
        public_collected_bytes_max=600_000_000, finalization_reserve_seconds=120.0,
        owned_rss_bytes_max=32*gib, available_memory_bytes_min=24*gib,
        gpu0_entry_free_MiB_min=None, gpu0_runtime_free_MiB_min=1024)
    advertised = terminal['budget']
    def within(value, bound, upper=True):
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            return None
        return bool(value <= bound if upper else value >= bound)
    checks = dict(advertised_budget_matches_frozen_R2=advertised == expected,
        terminal_engine_returned_zero=terminal['engine_exit_code'] == terminal['exit_code'] == 0,
        worker_terminal_clean=terminal['status'] == 'ENGINE_EXITED_ZERO_PENDING_LOCAL_ANALYSIS',
        complete_artifact_index=terminal['artifact_index_complete'] is True,
        no_scientific_retry=terminal['scientific_retry_count'] == 0,
        engine_elapsed_within_limit=within(terminal['engine_elapsed_seconds'], expected['engine_seconds']),
        effective_engine_deadline_respected=within(terminal['engine_elapsed_seconds'], terminal['effective_engine_wall_limit_seconds']),
        whole_elapsed_within_limit=within(terminal['elapsed'], expected['whole_seconds']),
        current_elapsed_within_limit=within(terminal['current_elapsed_seconds'], expected['whole_seconds']),
        root_bytes_within_limit=within(terminal['root_bytes_before_terminal']+collected['terminal']['bytes'], expected['root_bytes_max']),
        public_bytes_within_limit=within(terminal['public_bytes_before_terminal']+collected['terminal']['bytes'], expected['public_collected_bytes_max']),
        locally_collected_bytes_within_limit=within(sum(v['bytes'] for v in collected['public_files'].values())+collected['terminal']['bytes'], expected['public_collected_bytes_max']),
        sampled_owned_RSS_within_limit=within(terminal['maximum_sampled_owned_rss_bytes'], expected['owned_rss_bytes_max']),
        sampled_available_memory_within_limit=within(terminal['minimum_sampled_available_memory_bytes'], expected['available_memory_bytes_min'], False),
        sampled_gpu0_free_within_limit=within(terminal['minimum_sampled_gpu0_free_MiB'], expected['gpu0_runtime_free_MiB_min'], False),
        admission_memory_within_limit=within(terminal['admission_available_memory_bytes'], expected['available_memory_bytes_min'], False),
        admission_gpu0_reading_valid=within(terminal['admission_gpu0_free_MiB'], 0, False),
        actual_iterations_within_limit=0 <= log['iterations'] <= STEP_LIMIT,
        actual_force_evaluations_within_limit=0 <= log['force_evaluations'] <= EVALUATION_LIMIT)
    passed = False if False in checks.values() else True if all(v is True for v in checks.values()) else None
    return dict(passed=passed, checks=checks, declared=advertised,
        engine_elapsed_seconds=terminal['engine_elapsed_seconds'], whole_elapsed_seconds=terminal['elapsed'],
        sampled_resources=dict(maximum_owned_RSS_bytes=terminal['maximum_sampled_owned_rss_bytes'],
            minimum_available_memory_bytes=terminal['minimum_sampled_available_memory_bytes'], minimum_gpu0_free_MiB=terminal['minimum_sampled_gpu0_free_MiB']),
        remote_retained_files=terminal['retained_files'], retained_files_locally_verified=False,
        resource_scope='Only actual admission and sampled extrema; unsampled peaks not independently certified',
        stop_reason=terminal['stop_reason'], time_limit_interpretation='An engineering time limit is not a proof of physical nonconvergence')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('owner', choices=('body', 'contact'))
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Fresh result path required; preserve previous outcomes')
    start, wall = time.process_time(), time.monotonic()
    try:
        result = analyze(args)
        code = 0 if result['overall_delivery_passed'] else 2
    except Exception as exc:
        result = dict(status='R2_TERMINAL_READ_FAILED_PRESERVED', reader_completed=False, owner=args.owner,
            criteria={k: None for k in ('C1', 'C2', 'C3', 'C4', 'C5', 'C6')}, overall_delivery_passed=False,
            error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc(),
            engine_calls=0, remote_calls=0, constructor_calls=0)
        code = 2
    result.update(CPU_seconds=time.process_time()-start, wall_seconds=time.monotonic()-wall,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024))
    # Nonfinite measurements are failures, represented as null rather than invalid JSON.
    def clean(value):
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    with args.output.open('x') as stream:
        json.dump(clean(result), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], owner=args.owner, criteria=result['criteria'],
                         overall_delivery_passed=result['overall_delivery_passed'], output=str(args.output))))
    return code


if __name__ == '__main__':
    sys.exit(main())
