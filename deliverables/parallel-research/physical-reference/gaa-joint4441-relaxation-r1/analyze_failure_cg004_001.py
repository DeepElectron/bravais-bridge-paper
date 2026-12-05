#!/usr/bin/env python3
"""One local readout of the preserved CG004 failure causes; no producer imports."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import resource
import sys
import time

resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
START_CPU, START_WALL = time.process_time(), time.monotonic()
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
RAW = HERE/'cg-backend-004/collection/response/raw'
OUT = HERE/'actual-failure-cause-cg004-001.json'
RADII = {'N': .71, 'Si': 1.11, 'Ti': 1.60, 'W': 1.62}
FOCUS = [('N', 'N'), ('N', 'Ti'), ('Ti', 'W'), ('W', 'W')]


def require(v, message):
    if not v:
        raise ValueError(message)


def receipt(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=h.hexdigest())


def frames(path):
    with path.open() as f:
        while (line := f.readline()):
            require(line.strip() == 'ITEM: TIMESTEP', 'Actual dump frame header')
            step = int(f.readline())
            require(f.readline().strip() == 'ITEM: NUMBER OF ATOMS', 'Actual dump atom-count header')
            n = int(f.readline())
            require(f.readline().strip().startswith('ITEM: BOX BOUNDS'), 'Actual dump box header')
            box = np.array([list(map(float, f.readline().split()[:2])) for _ in range(3)])
            header = f.readline().split()[2:]
            values = np.loadtxt(io.StringIO(''.join(f.readline() for _ in range(n))))
            require(values.shape == (n, len(header)) and np.isfinite(values).all(), 'Complete finite saved dump')
            ix = {name: i for i, name in enumerate(header)}
            require(np.array_equal(values[:, ix['id']], np.arange(1, n+1)), 'Complete original sorted dump IDs')
            yield dict(step=step, box=box, types=values[:, ix['type']].astype(int),
                       xyz=values[:, [ix['x'], ix['y'], ix['z']]])


def statistics(values):
    v = np.asarray(values, float)
    if not len(v):
        return dict(count=0)
    return dict(count=len(v), minimum_A=float(v.min()), maximum_A=float(v.max()),
                mean_A=float(v.mean()), RMS_A=float(np.sqrt(np.mean(v*v))),
                quantiles_A={str(q): float(x) for q, x in zip([.05, .5, .95], np.quantile(v, [.05, .5, .95]))})


def grouped_counts(pairs, labels):
    counts = {}
    for i, j in pairs:
        key = ' | '.join(sorted((str(labels[i]), str(labels[j]))))
        counts[key] = counts.get(key, 0)+1
    return dict(sorted(counts.items()))


def pair_minimum(xyz, species, a, b):
    ia, ib = np.flatnonzero(species == a), np.flatnonzero(species == b)
    tree = cKDTree(xyz[ib])
    d, near = tree.query(xyz[ia], k=2 if a == b else 1, eps=0, workers=1)
    if a == b:
        d, near = d[:, 1], near[:, 1]
    k = int(np.argmin(d))
    i, j = int(ia[k]), int(ib[int(near[k])])
    distance = float(np.linalg.norm(xyz[j]-xyz[i]))
    threshold = .8*(RADII[a]+RADII[b])
    return dict(species_pair=[a, b], atom_ids=[i+1, j+1], minimum_A=distance,
                threshold_A=threshold, margin_A=distance-threshold,
                below_frozen_threshold=distance < threshold)


def all_violations(xyz, species, materials, components):
    # Complete unordered all-pair search: no pair beyond the largest frozen
    # element-specific threshold can violate. Exact eps=0 spatial enumeration,
    # followed by each pair's own binary64 Cartesian norm and threshold.
    pairs = cKDTree(xyz).query_pairs(2*.8*max(RADII.values()), eps=0, output_type='ndarray')
    lengths = np.linalg.norm(xyz[pairs[:, 1]]-xyz[pairs[:, 0]], axis=1)
    floors = np.array([.8*(RADII[species[i]]+RADII[species[j]]) for i, j in pairs])
    pairs, lengths, floors = pairs[lengths < floors], lengths[lengths < floors], floors[lengths < floors]
    rows = [dict(atom_ids=[int(i)+1, int(j)+1], species_pair=sorted((str(species[i]), str(species[j]))),
                 material_pair=sorted((str(materials[i]), str(materials[j]))),
                 component_pair=sorted((str(components[i]), str(components[j]))),
                 distance_A=float(d), threshold_A=float(t), margin_A=float(d-t))
            for (i, j), d, t in zip(pairs, lengths, floors)]
    rows.sort(key=lambda r: (r['species_pair'], r['distance_A'], r['atom_ids']))
    return dict(total_violation_pair_count=len(rows),
                species_pair_counts=grouped_counts(pairs, species),
                material_pair_counts=grouped_counts(pairs, materials),
                component_pair_counts=grouped_counts(pairs, components), rows=rows)


def rigid_metrics(initial, final, ids):
    i = np.asarray(ids, int)-1
    x, y = initial[i], final[i]
    delta, xc, yc = y-x, x-x.mean(axis=0), y-y.mean(axis=0)
    shift = delta.mean(axis=0)
    u, singular, vt = np.linalg.svd(xc.T@yc)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u@vt)
    rotation = u@correction@vt
    translation = y.mean(axis=0)-x.mean(axis=0)@rotation
    residual = xc@rotation-yc
    return dict(count=len(i), original_atom_ids=list(map(int, ids)),
                raw_RMS_displacement_A=float(np.sqrt(np.mean(np.sum(delta*delta, axis=1)))),
                centroid_displacement_vector_A=shift.tolist(), centroid_displacement_norm_A=float(np.linalg.norm(shift)),
                translation_removed_RMS_residual_A=float(np.sqrt(np.mean(np.sum((delta-shift)**2, axis=1)))),
                best_proper_rigid_RMS_residual_A=float(np.sqrt(np.mean(np.sum(residual*residual, axis=1)))),
                row_vector_rotation_matrix=rotation.tolist(), row_vector_affine_translation_A=translation.tolist(),
                rotation_angle_degrees=float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2, -1, 1)))),
                centered_initial_rank=int(np.linalg.matrix_rank(xc)), alignment_cross_covariance_singular_values=singular.tolist(),
                rigid_fit_formula='Y_fit=(X-mean(X)) @ R + mean(Y); R=U diag(1,1,det(U Vt)) Vt for svd(Xc.T Yc)',
                diagnostic_only_not_replacement_for_C4=True)


def native_edge_metrics(initial, final, edge_pairs):
    e = np.asarray(sorted(edge_pairs), int).reshape(-1, 2)
    d0 = np.linalg.norm(initial[e[:, 1]]-initial[e[:, 0]], axis=1)
    d1 = np.linalg.norm(final[e[:, 1]]-final[e[:, 0]], axis=1)
    changes = d1-d0
    k = int(np.argmax(np.abs(changes))) if len(e) else None
    return dict(unique_undirected_edge_count=len(e), initial_length=statistics(d0), final_length=statistics(d1),
                signed_length_change=statistics(changes), absolute_length_change=statistics(np.abs(changes)),
                relative_length_change_quantiles={str(q): float(v) for q, v in zip([0., .05, .5, .95, 1.], np.quantile(changes/d0, [0., .05, .5, .95, 1.]))} if len(e) else {},
                maximum_absolute_length_change_pair_ids=(e[k]+1).tolist() if k is not None else None,
                source_neighbor_identity_frozen=True, bond_or_current_coordination_credit='NONE_NATIVE_SOURCE_EDGE_DIAGNOSTIC')


def main():
    require(not OUT.exists(), 'Fresh cause-analysis output, preserve all previous artifacts')
    result_path, geometry_path, core_path = HERE/'actual-result-cg004-001.json', HERE/'actual-geometry-cg004-001.json', HERE/'initial-core.json'
    result, geometry, core = [json.loads(p.read_text()) for p in (result_path, geometry_path, core_path)]
    metadata_path = Path(core['input_receipts']['candidate-metadata.json']['path'])
    config_path = Path(core['input_receipts']['config.json']['path'])
    metadata, config = [json.loads(p.read_text()) for p in (metadata_path, config_path)]
    terminal_path = RAW.parent/'terminal.json'
    terminal = json.loads(terminal_path.read_text())
    inputs = {}
    for path in [Path(__file__).resolve(), result_path, geometry_path, core_path, metadata_path, config_path,
                 terminal_path, RAW/'initial.raw', RAW/'final.raw', RAW/'trajectory.dump']:
        inputs[path.name] = receipt(path)
    for name in ['initial.raw', 'final.raw', 'trajectory.dump']:
        expected = terminal['files']['response/raw/'+name]
        require({k: inputs[name][k] for k in ('bytes', 'sha256')} == expected, 'Collected actual dump pin '+name)
    for path in [metadata_path, config_path]:
        require(inputs[path.name] == core['input_receipts'][path.name], 'Frozen original input pin '+path.name)
    require(inputs['initial-core.json']['sha256'] == '190bc23eba7aae29c072df38cb41705182106bbdcbf9c2609bcc4fd69d2e801d', 'Frozen initial core report')
    initial, final = next(frames(RAW/'initial.raw')), next(frames(RAW/'final.raw'))
    atoms = sorted(metadata['atoms'], key=lambda a: a['engine_id'])
    n = len(atoms)
    require(n == 4441 and [a['engine_id'] for a in atoms] == list(range(1, n+1)), 'Complete fixed metadata identity')
    types = np.array([a['type'] for a in atoms])
    species = np.array([a['species'] for a in atoms])
    materials = np.array([a['material'] for a in atoms])
    require(np.array_equal(initial['types'], types) and np.array_equal(final['types'], types), 'Actual dump material identities')
    require(np.array_equal(initial['xyz'], np.array([a['xyz_A'] for a in atoms])), 'Actual initial XYZ equals frozen metadata')
    require(final['step'] == result['solver']['iterations'], 'Actual final step equals existing actual stopping result')
    core_rows = {r['engine_id']: r for r in core['rows']}
    components = np.array([a['region'] for a in atoms], dtype=object)
    for a in atoms:
        if a['region'] == 'contacts':
            components[a['engine_id']-1] = core_rows[a['engine_id']]['distance_to_effective_boundary']['component']
    for name, definition in core['C6']['interface_definitions'].items():
        if name.startswith('gate__'):
            label = 'spacers/'+name.split('__', 1)[1]
            for ident in definition['neighbor_pool_ids_by_side'][1]:
                components[ident-1] = label
    # Gate geometric subcomponent labels are frozen from initial membership in
    # the analytic union, before reading any trajectory coordinate.
    device = next(x for x in config['scene']['nodes'] if x['id'] == 'device-frame')['transform']
    a, b, c = device['rotation_rad']; ca, cb, cc, sa, sb, sc = math.cos(a), math.cos(b), math.cos(c), math.sin(a), math.sin(b), math.sin(c)
    rot = np.array([[cb*cc, -cb*sc, sb], [ca*sc+sa*sb*cc, ca*cc-sa*sb*sc, -sa*cb], [sa*sc-ca*sb*cc, sa*cc+ca*sb*sc, ca*cb]])
    affine = rot@np.diag(device['scale'])
    local = (initial['xyz']-np.array(device['translation_A']))@np.linalg.inv(affine).T
    for i, atom in enumerate(atoms):
        if atom['region'] != 'gate':
            continue
        x, y, z = local[i]
        rho = math.hypot(max(abs(y)-4, 0), z)
        wrap = abs(x) <= 16+1e-8 and 9-1e-8 <= rho <= 15+1e-8
        riser = abs(x) <= 9+1e-8 and abs(y) <= 7+1e-8 and 12-1e-8 <= z <= 24+1e-8
        require(wrap or riser, 'Initial gate analytic union membership')
        components[i] = 'gate/'+('wrap+riser' if wrap and riser else 'wrap' if wrap else 'riser')
    initial_v = all_violations(initial['xyz'], species, materials, components)
    final_v = all_violations(final['xyz'], species, materials, components)
    def pair_set(v):
        return {tuple(r['atom_ids']) for r in v['rows']}
    initial_pairs, final_pairs = pair_set(initial_v), pair_set(final_v)
    final_minima = {a+'__'+b: pair_minimum(final['xyz'], species, a, b) for a, b in FOCUS}
    initial_minima = {a+'__'+b: pair_minimum(initial['xyz'], species, a, b) for a, b in itertools.combinations_with_replacement(sorted(RADII), 2)}
    saved_samples, first_crossing = [], {a+'__'+b: None for a, b in FOCUS}
    trajectory_frames = list(frames(RAW/'trajectory.dump'))
    require(trajectory_frames and np.array_equal(trajectory_frames[0]['xyz'], initial['xyz']), 'Trajectory step zero equals actual initial raw')
    saved_frames = trajectory_frames + [final]
    for frame in saved_frames:
        require(np.array_equal(frame['types'], types), 'Saved frame complete fixed material identities')
        minima = {}
        for a, b in FOCUS:
            key = a+'__'+b
            entry = pair_minimum(frame['xyz'], species, a, b)
            i, j = np.array(final_minima[key]['atom_ids'])-1
            entry['eventual_final_worst_pair_distance_A'] = float(np.linalg.norm(frame['xyz'][j]-frame['xyz'][i]))
            entry['eventual_final_worst_pair_atom_ids'] = final_minima[key]['atom_ids']
            minima[key] = entry
            if entry['below_frozen_threshold'] and first_crossing[key] is None:
                first_crossing[key] = dict(first_observed_saved_step=frame['step'], atom_ids=entry['atom_ids'], distance_A=entry['minimum_A'],
                    preceding_saved_step=saved_samples[-1]['step'] if saved_samples else None,
                    unsaved_crossing_time='NOT_IDENTIFIED_BETWEEN_SAVED_SAMPLES' if saved_samples else 'ALREADY_PRESENT_AT_INITIAL_STATE')
        saved_samples.append(dict(step=frame['step'], origin='final.raw' if frame is final else 'trajectory.dump', minima=minima))
    for v in final_v['rows']:
        i, j = np.array(v['atom_ids'])-1
        v['initial_distance_A'] = float(np.linalg.norm(initial['xyz'][j]-initial['xyz'][i]))
        v['initially_below_frozen_threshold'] = tuple(v['atom_ids']) in initial_pairs
        crossings = [f['step'] for f in saved_frames if np.linalg.norm(f['xyz'][j]-f['xyz'][i]) < v['threshold_A']]
        v['first_observed_saved_step_below_threshold'] = crossings[0] if crossings else None
        v['source_keys'] = [atoms[i]['source_key'], atoms[j]['source_key']]
    core_ids = core['roles']['contacts']['core_ids']
    require(len(core_ids) == 197, 'Exactly frozen 197 W core IDs')
    core_groups = {'all_197': core_ids}
    for component in ['source-frustum', 'drain-frustum', 'gate-via']:
        core_groups[component] = [ident for ident in core_ids if components[ident-1] == 'contacts/'+component]
    require([len(core_groups[k]) for k in ['source-frustum', 'drain-frustum', 'gate-via']] == [94, 100, 3], 'Original source/drain/via core partition')
    rigid = {name: rigid_metrics(initial['xyz'], final['xyz'], ids) for name, ids in core_groups.items()}
    require(abs(rigid['all_197']['raw_RMS_displacement_A']-geometry['C4']['by_role']['contacts']['RMS_displacement_A']) < 1e-12,
            'Cause-only raw core RMS matches saved actual C4 readout')
    source = config['sources_by_region']['contacts']['source']
    lookup = {tuple(a['source_key']): a['engine_id']-1 for a in atoms if a['region'] == 'contacts'}
    all_edges, ordered_by_host, missing = set(), {}, {}
    for atom in atoms:
        if atom['region'] != 'contacts':
            continue
        i = atom['engine_id']-1
        host_edges, missing_count = set(), 0
        key = atom['source_key']
        for slot in source['neighbor_slots'][atom['basis_row']-1]:
            tile = np.array(key[3:])+np.array(slot['tile_offset'])
            target = tuple([key[0], key[1], source['basis_ids'][slot['basis_row']-1], *map(int, tile)])
            j = lookup.get(target)
            if j is None:
                missing_count += 1
            else:
                edge = tuple(sorted((i, j)))
                host_edges.add(edge); all_edges.add(edge)
        ordered_by_host[i] = host_edges
        missing[i] = missing_count
    edge_stats = {'all_contacts_native_edges': native_edge_metrics(initial['xyz'], final['xyz'], all_edges)}
    for name, ids in core_groups.items():
        selected = {i-1 for i in ids}
        incident = set().union(*(ordered_by_host[i] for i in selected))
        internal = {e for e in incident if e[0] in selected and e[1] in selected}
        edge_stats[name] = dict(core_host_count=len(ids), source_slots_per_host=8,
            absent_initial_source_slot_count=sum(missing[i] for i in selected),
            core_incident_native_edges=native_edge_metrics(initial['xyz'], final['xyz'], incident),
            core_internal_native_edges=native_edge_metrics(initial['xyz'], final['xyz'], internal))
    nn_rows = [v for v in final_v['rows'] if v['species_pair'] == ['N', 'N']]
    nn_ids = sorted({ident for row in nn_rows for ident in row['atom_ids']})
    nonn = np.flatnonzero(species != 'N')
    n_context = []
    for ident in nn_ids:
        i = ident-1
        context = dict(atom_id=ident, material=str(materials[i]), component=str(components[i]), source_key=atoms[i]['source_key'])
        for label, f in [('initial', initial), ('final', final)]:
            d = np.linalg.norm(f['xyz'][nonn]-f['xyz'][i], axis=1)
            j = int(nonn[np.argmin(d)])
            context[label+'_nearest_non_N'] = dict(atom_id=j+1, species=str(species[j]), distance_A=float(d.min()))
        n_context.append(context)
    report = dict(status='ACTUAL_CG004_FAILURE_CAUSE_DIAGNOSTICS_NOT_NEW_SCIENTIFIC_RUN', atom_count=n,
        input_receipts=inputs, C3_radii_A=RADII, C3_factor=.8,
        pair_enumeration_method='Complete eps=0 unordered KD pairs through maximum frozen C3 floor; each candidate recomputed with its own norm/floor; no distance tolerance added',
        fixed_initial_component_definition='Contacts use frozen initial-core component labels; spacers use frozen original C6 selector pools; gate uses original device-frame wrap/riser union membership; labels never follow final positions',
        initial_C3_violation_pairs=initial_v, final_C3_violation_pairs=final_v,
        pair_persistence=dict(initial_count=len(initial_pairs), final_count=len(final_pairs),
            same_initial_pairs_still_violating=len(initial_pairs & final_pairs), resolved_initial_pairs=len(initial_pairs-final_pairs), newly_violating_pairs=len(final_pairs-initial_pairs)),
        initial_all_ten_species_minima=initial_minima, four_failed_final_species_minima=final_minima,
        saved_trajectory_steps=[f['step'] for f in trajectory_frames], actual_final_step=final['step'],
        trajectory_sample_scope='Every preserved trajectory frame, plus actual final.raw; no reconstruction of unsaved iterations or line-search evaluations',
        four_species_minima_path=saved_samples, first_saved_threshold_exceedance=first_crossing,
        frozen_W_core_motion=rigid, frozen_W_source_neighbor_length_diagnostics=edge_stats,
        NN_short_pair_context=n_context,
        molecularization_hypothesis=dict(status='UNVALIDATED_HYPOTHESIS_ONLY',
            interpretation='Short N-N distances in saved spacer atoms may be consistent with dimer-like segregation; geometry and optimizer force convergence cannot identify a molecular state, correct chemistry, or physical accuracy',
            criterion_credit='NONE_C3_REMAINS_FAILED_AT_ITS_ORIGINAL_THRESHOLD'),
        cause_identification_limits=['One potential, one starting construction, one unconstrained finite-boundary optimization: no causal separation of potential bias from surface termination or finite-body relaxation',
            'Removing translations/rotations is diagnostic only and never substitutes for the registered raw C4 displacement',
            'Native-source edge lengths diagnose metric deformation; they do not establish chemical bonding or validate the interaction model'],
        one_minimal_revision_direction=dict(status='EVIDENCE_TARGET_FOR_ONE_REVISION_NOT_AN_AUTHORIZED_RERUN',
            target='R1 free-surface/heterointerface termination and interaction-model compatibility, using the actual failed pair identities and frozen W component drift as the local evidence set',
            action='Before choosing a changed full model or rerunning it, qualify the failed spacer N-N and TiN/W short-contact environments against independent physical reference and specify one surface/interaction correction supported by that evidence',
            constraints='Preserve original CAD, original acceptance thresholds and failed artifacts; do not add artificial anchors to force C4 or reinterpret aligned RMS as a pass; no blind optimizer rerun'),
        original_acceptance_status_unchanged=dict(C1=result['criteria']['C1'], C2=result['criteria']['C2'],
            C3=result['criteria']['C3'], C4_applicable_core=geometry['C4'].get('passed_applicable_initial_cores', geometry['C4'].get('criterion_passed')), C5=geometry.get('C5', {}).get('passed')),
        engine_calls=0, constructor_calls=0, optimizer_calls=0, remote_calls=0,
        scientific_credit='Cause diagnostics only; no material truth, new convergence or delivery acceptance credit')
    report['CPU_seconds'] = time.process_time()-START_CPU
    report['wall_seconds'] = time.monotonic()-START_WALL
    report['RSS_high_water_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024)
    require(report['CPU_seconds'] < 60 and report['RSS_high_water_bytes'] < 500_000_000, 'Frozen local analysis CPU/RSS limits')
    data = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    require(len(data) < 2_000_000, 'Frozen fresh JSON size limit')
    with OUT.open('xb') as f:
        f.write(data)
    print(json.dumps(dict(output=receipt(OUT), CPU_seconds=report['CPU_seconds'], wall_seconds=report['wall_seconds'],
        RSS_high_water_bytes=report['RSS_high_water_bytes'], initial_violations=len(initial_pairs), final_violations=len(final_pairs),
        final_counts=final_v['species_pair_counts'], core_motion={k: {s:v[s] for s in ['count', 'raw_RMS_displacement_A', 'centroid_displacement_vector_A', 'translation_removed_RMS_residual_A', 'best_proper_rigid_RMS_residual_A']} for k,v in rigid.items()})))


if __name__ == '__main__':
    main()
