#!/usr/bin/env python3
"""R2 C6 fixed initial Si/W atomic-neighborhood cohorts, report only.

Initial cohort = every atom whose nearest unlike-species atom is <=6 A away.
This is an ATOMIC neighborhood, not a CAD-distance interface definition.
Final readout retains original cohort IDs and queries all current material atoms.
Projection is fixed world +X; no intrinsic curved-interface or chemical width.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import resource
import signal
import sys
import time

import numpy as np
import scipy
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
INITIAL_JSON = {
    'body': dict(bytes=12604, sha256='7bff563e9ee23b0d8d07a0600aae3ce0466ec5383faefecd6e822fcad14f2e51'),
    'contact': dict(bytes=12617, sha256='737be1302a0e3e4b9b48ccc2f00fefd9239b7cb01938bf6da70c8b51119acdd6')}
ROLES = {'Si': (1, 'body'), 'W': (2, 'contact')}
COHORT_DISTANCE_A = 6.0
PAD_A = 1e-8
BATCH = 32768
MAX_NEW_OUTPUT_BYTES = 20_000_000
DISTANCE_EDGES = np.asarray([0., 1.5, 2., 2.5, 3., 4., 5., 6., 8., 10., 20., np.inf])
QUANTILES = [0., .05, .25, .5, .75, .95, 1.]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def receipt(path, expected=None):
    path = Path(path).resolve()
    h, count = hashlib.sha256(), 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
            count += len(chunk)
    result = dict(path=str(path), bytes=count, sha256=h.hexdigest())
    if expected:
        require(all(result[k] == expected[k] for k in ('bytes', 'sha256')), 'Exact measured initial pin '+str(path))
    return result


def array_pins(arrays):
    return {k: dict(dtype=a.dtype.str, shape=list(a.shape),
                    sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
            for k, a in arrays.items()}


def quantiles(values):
    values = np.asarray(values)
    if not len(values):
        return None
    require(np.isfinite(values).all(), 'Finite measured distribution')
    return {str(q): float(v) for q, v in zip(QUANTILES, np.quantile(values, QUANTILES, method='linear'))}


def nearest_unlike(xyz, types, hosts_by_type=None):
    """Exact eps=0 tree nearest-neighbor queries; never enumerate full pairs."""
    distances = np.full(len(xyz), np.nan)
    for typ in (1, 2):
        hosts = np.flatnonzero(types == typ) if hosts_by_type is None else hosts_by_type[typ]
        tree = cKDTree(xyz[types != typ])
        for start in range(0, len(hosts), BATCH):
            which = hosts[start:start+BATCH]
            d, _ = tree.query(xyz[which], k=1, eps=0, workers=1)
            distances[which] = d
        require(np.isfinite(distances[hosts]).all(), 'Finite unlike nearest-neighbor distances')
        del tree
    return distances


def readout(xyz, types, cohort_ids, cohort_types, cutoffs, nearest=None):
    """Read ONLY frozen hosts, with all same/unlike current atoms as neighbor pools."""
    indices = cohort_ids.astype(np.int64)-1
    require(np.all((indices >= 0) & (indices < len(xyz))) and np.array_equal(types[indices], cohort_types),
            'Frozen original cohort identity/material mapping')
    hosts_by_type = {typ: indices[cohort_types == typ] for typ in (1, 2)}
    if nearest is None:
        nearest = nearest_unlike(xyz, types, hosts_by_type)
    lower = np.empty(len(indices), dtype=np.int16)
    upper = np.empty(len(indices), dtype=np.int16)
    roles = {}
    for species, (typ, role) in ROLES.items():
        at = np.flatnonzero(cohort_types == typ)
        hosts = indices[at]
        tree = cKDTree(xyz[types == typ])
        pad = max(PAD_A, 256*np.finfo(float).eps*(1+float(np.max(np.abs(xyz[types == typ])))))
        for start in range(0, len(at), BATCH):
            subset = at[start:start+BATCH]
            points = xyz[indices[subset]]
            lo = tree.query_ball_point(points, cutoffs[role]['cutoff_A']-pad, eps=0, return_length=True, workers=1)-1
            hi = tree.query_ball_point(points, cutoffs[role]['cutoff_A']+pad, eps=0, return_length=True, workers=1)-1
            require(np.all(lo >= 0) and np.all(hi < 32767), 'Finite exact integer coordination counts')
            lower[subset], upper[subset] = lo, hi
        histogram_low = dict(sorted(Counter(map(int, lower[at])).items()))
        histogram_high = dict(sorted(Counter(map(int, upper[at])).items()))
        distance_hist = np.histogram(nearest[hosts], bins=DISTANCE_EDGES)[0]
        require(sum(histogram_low.values()) == sum(histogram_high.values()) == int(np.sum(distance_hist)) == len(at),
                'Every histogram closes to its frozen species cohort')
        roles[species] = dict(cohort_count=len(at), fixed_source_cutoff_A=cutoffs[role]['cutoff_A'],
            same_species_coordination_histogram_lower=histogram_low,
            same_species_coordination_histogram_upper=histogram_high,
            coordination_threshold_unknown_hosts=int(np.count_nonzero(lower[at] != upper[at])),
            same_species_neighbor_pool_count=int(np.count_nonzero(types == typ)),
            unlike_species_neighbor_pool_count=int(np.count_nonzero(types != typ)),
            unlike_nearest_distance_quantiles_A=quantiles(nearest[hosts]),
            unlike_nearest_distance_histogram_counts=distance_hist.tolist(),
            world_X_quantiles_A=quantiles(xyz[hosts, 0]))
        del tree
    union_q = quantiles(xyz[indices, 0])
    si_q, w_q = roles['Si']['world_X_quantiles_A'], roles['W']['world_X_quantiles_A']
    span = union_q['0.95']-union_q['0.05'] if union_q else None
    overlap = si_q['0.95']-w_q['0.05'] if si_q and w_q else None
    result = dict(cohort_count=len(indices), by_species=roles,
        fixed_world_projection_direction=[1., 0., 0.], all_cohort_world_X_quantiles_A=union_q,
        occupancy_projection_span_A=span, signed_projection_overlap_A=overlap,
        span_formula='Q0.95(world X of Si+W frozen cohort union)-Q0.05(same union)',
        overlap_formula='Q0.95(world X of frozen Si cohort)-Q0.05(world X of frozen W cohort)',
        quantile_method='numpy.quantile(method=linear); h=(n-1)*q, interpolate floor(h) and ceil(h)',
        projection_interpretation='Atomic center occupancy span and signed projection overlap along fixed world +X; not intrinsic curved-CAD width, chemical mixing thickness or a bond label',
        coordination_definition='Frozen source-shell midpoint cutoff; every current same-species inventory atom is eligible, exclude the host itself; +/- arithmetic pad reports any cutoff uncertainty',
        nearest_distribution_definition='Frozen hosts to ALL current unlike-species atoms, eps=0 nearest query',
        unlike_distance_histogram_edges_A=[None if math.isinf(v) else float(v) for v in DISTANCE_EDGES],
        unlike_distance_histogram_rule='Left-inclusive/right-exclusive bins; final upper None means infinity',
        energy_curve=None, energy_curve_status='Not generated by this coordinate-only measurement; use actual recorded engine data separately',
        acceptance_status='C6_REPORT_ONLY_NO_PASS_GATE')
    return result, lower, upper, nearest[indices]


def measure_final(final_ids, final_types, final_xyz_A, initial_interface_report, frozen_cohort_arrays):
    """PURE MEMORY final C6 API. No IO, no reselection, no construction or engine.

    Requires complete original-ID ordered final arrays, the frozen initial JSON,
    and its cohort NPZ arrays. Neighbor pools are complete current inventories.
    """
    report = initial_interface_report
    cohort = {k: np.asarray(v) for k, v in frozen_cohort_arrays.items()}
    require(array_pins(cohort) == report['frozen_cohort_array_pins'], 'Frozen cohort arrays unchanged')
    ids, types = np.asarray(final_ids), np.asarray(final_types)
    xyz = np.asarray(final_xyz_A, dtype=np.float64)
    n = report['complete_inventory_atom_count']
    require(ids.shape == types.shape == (n,) and np.array_equal(ids, np.arange(1, n+1)), 'Complete original IDs in original order')
    require(np.isin(types, [1, 2]).all(), 'Original Si/W types')
    require(array_pins(dict(ids=ids.astype(np.int32), types=types.astype(np.uint8))) == report['complete_inventory_identity_array_pins'],
            'Complete original ID/type mapping unchanged')
    require(xyz.shape == (n, 3) and np.isfinite(xyz).all(), 'Complete finite current world XYZ')
    result, _, _, _ = readout(xyz, types, cohort['ids'], cohort['types'], report['coordination_cutoffs'])
    result.update(stage='FINAL_FIXED_INITIAL_COHORT_READOUT', cohort_reselected=False,
                  engine_calls=0, remote_calls=0, constructor_calls=0)
    return result


def main():
    total_cpu, total_wall = time.process_time(), time.monotonic()
    source_pin = receipt(Path(__file__))
    outputs, summary = [], {}
    for owner in ('body', 'contact'):
        start_cpu, start_wall = time.process_time(), time.monotonic()
        json_path = HERE/('initial-geometry-'+owner+'.json')
        geometry_pin = receipt(json_path, INITIAL_JSON[owner])
        geometry = json.loads(json_path.read_text())
        input_pin = receipt(geometry['frozen_arrays_receipt']['path'], geometry['frozen_arrays_receipt'])
        with np.load(input_pin['path'], allow_pickle=False) as data:
            initial = {k: data[k] for k in ('ids', 'types', 'xyz_A')}
        expected_arrays = {k: geometry['frozen_array_pins'][k] for k in initial}
        require(array_pins(initial) == expected_arrays, 'Actual previously frozen ID/type/world XYZ arrays')
        ids, types, xyz = initial['ids'], initial['types'], initial['xyz_A']
        require(len(ids) == geometry['atom_count'] and np.array_equal(ids, np.arange(1, len(ids)+1)), 'Complete measured original inventory')
        require(np.isin(types, [1, 2]).all() and np.isfinite(xyz).all(), 'Finite Si/W initial inventory')
        nearest = nearest_unlike(xyz, types)
        mask = nearest <= COHORT_DISTANCE_A
        cohort_ids, cohort_types = ids[mask], types[mask]
        result, low, high, cohort_nearest = readout(xyz, types, cohort_ids, cohort_types, geometry['coordination_cutoffs'], nearest)
        arrays = dict(ids=cohort_ids, types=cohort_types, initial_world_X_A=xyz[mask, 0],
            initial_unlike_nearest_A=cohort_nearest, initial_same_species_coordination_lower=low,
            initial_same_species_coordination_upper=high)
        npz = HERE/('initial-interface-cohort-'+owner+'.npz')
        out = HERE/('initial-interface-'+owner+'.json')
        require(not npz.exists() and not out.exists(), 'Fresh C6 outputs; preserve all existing measurements')
        np.savez(npz, **arrays)
        outputs.append(npz)
        bytype_selection = {}
        for species, (typ, _) in ROLES.items():
            m = types == typ
            selected = m & mask
            bytype_selection[species] = dict(full_inventory_count=int(np.count_nonzero(m)),
                cohort_count=int(np.count_nonzero(selected)),
                excluded_count=int(np.count_nonzero(m & ~mask)),
                numerical_selection_boundary_unknown_count=int(np.count_nonzero(m & (np.abs(nearest-COHORT_DISTANCE_A) <= PAD_A))),
                minimum_absolute_distance_to_6A_threshold_A=float(np.min(np.abs(nearest[m]-COHORT_DISTANCE_A))))
        result.update(status='ACTUAL_INITIAL_FIXED_ATOMIC_INTERFACE_COHORT_MEASURED', winner_region=owner,
            complete_inventory_atom_count=len(ids), initial_cohort_selection_by_species=bytype_selection,
            initial_cohort_definition='Every initial original-ID atom whose nearest unlike-species atom in complete actual initial inventory is <=6 Angstrom; atomic neighborhood, not exact CAD boundary distance',
            cohort_distance_A=COHORT_DISTANCE_A, initial_selection_comparison='KD-tree eps=0 binary64 distance <=6; +/-1e-8 selection-boundary ambiguity independently reported and retained',
            original_IDs_fixed_before_R2_optimization=True, future_coordinates_consumed=False, cohort_reselected=False,
            coordination_cutoffs=geometry['coordination_cutoffs'], numerical_arithmetic_allowance_A=PAD_A,
            input_receipts=[source_pin, geometry_pin, input_pin], frozen_cohort_arrays_receipt=receipt(npz),
            frozen_cohort_array_pins=array_pins(arrays), complete_inventory_identity_array_pins={k: expected_arrays[k] for k in ('ids', 'types')},
            frozen_cohort_array_schema=dict(ids='Original IDs sorted in original inventory order', types='1=Si/body,2=W/contact',
                initial_world_X_A='Actual initial world +X projection, row corresponds to cohort ID',
                initial_unlike_nearest_A='Initial nearest distance to any unlike-species atom in complete inventory',
                initial_same_species_coordination_lower='Neighbor count at frozen source midpoint minus arithmetic pad',
                initial_same_species_coordination_upper='Neighbor count at frozen source midpoint plus arithmetic pad'),
            final_api='measure_final(final_ids,final_types,final_xyz_A,initial_interface_report,frozen_cohort_arrays); pure memory, frozen hosts and complete current neighbor pools',
            CPU_seconds=time.process_time()-start_cpu, wall_seconds=time.monotonic()-start_wall,
            RSS_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024),
            runtime=dict(executable=sys.executable, python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
            engine_calls=0, remote_calls=0, constructor_calls=0, optimizer_calls=0)
        with out.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        outputs.append(out)
        require(sum(p.stat().st_size for p in outputs)+Path(__file__).stat().st_size <= MAX_NEW_OUTPUT_BYTES, '20MB new C6 output budget')
        summary[owner] = dict(result_receipt=receipt(out), cohort_receipt=result['frozen_cohort_arrays_receipt'],
            counts={s: v['cohort_count'] for s, v in result['by_species'].items()},
            occupancy_projection_span_A=result['occupancy_projection_span_A'], signed_projection_overlap_A=result['signed_projection_overlap_A'],
            selection_unknown=sum(v['numerical_selection_boundary_unknown_count'] for v in bytype_selection.values()),
            same_species_coordination_unknown=sum(v['coordination_threshold_unknown_hosts'] for v in result['by_species'].values()))
        del initial, ids, types, xyz, nearest, mask, cohort_ids, cohort_types, arrays, low, high, cohort_nearest, m, selected
    print(json.dumps(dict(cases=summary, source_receipt=source_pin, CPU_seconds=time.process_time()-total_cpu,
        wall_seconds=time.monotonic()-total_wall,
        RSS_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024),
        new_output_bytes=sum(p.stat().st_size for p in outputs)+Path(__file__).stat().st_size,
        engine_calls=0, remote_calls=0, constructor_calls=0), indent=2))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CPU, (120, 121))
    signal.alarm(180)
    main()
