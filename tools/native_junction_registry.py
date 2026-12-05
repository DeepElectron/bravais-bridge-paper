"""Finite native normal-phase screening with the shared CSG ownership body.

Cold inputs are native source cells/bases/graphs and an explicit CAD recipe.
Four samples per material are finite registry samples, not a complete period
or all physical terminations. Composition is a declared construction reference.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import itertools
import json
from pathlib import Path
import time
import traceback

import numpy as np

try:
    from . import csg_atom_mapping as csg
    from .junction_modeling import check
    from .native_curved_csg import construct_mapped_region
    from .junction_native_pose_csg import _apply_native_csg_ownership
except ImportError:
    import csg_atom_mapping as csg
    from junction_modeling import check
    from native_curved_csg import construct_mapped_region
    from junction_native_pose_csg import _apply_native_csg_ownership


def _payload(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def _normal_samples(source, mapping, fractions):
    """Shift along the placed Miller covector; preserve native identity labels."""
    c = np.asarray(source['cell_columns_A'], dtype=float)
    f = np.asarray(mapping['local_rotation_matrix'], dtype=float)
    h = np.asarray(mapping['surface_plane']['miller'], dtype=float)
    a = f@c
    reciprocal = np.linalg.solve(a.T, h)
    norm = float(np.linalg.norm(reciprocal))
    check(norm > 0 and np.isfinite(norm), 'Finite nonzero actual placed Miller covector required')
    normal, spacing = reciprocal/norm, 1/norm
    baseline = np.asarray(mapping['fractional_phase'], dtype=float)
    samples = []
    for fraction in fractions:
        displacement = float(fraction)*spacing*normal
        delta = np.linalg.solve(a, displacement)
        samples.append(dict(fraction_of_d_hkl=float(fraction), normal_displacement_A=displacement.tolist(),
            delta_fractional_phase=delta.tolist(), fractional_phase=(baseline+delta).tolist()))
    return dict(placed_cell_columns_A=a.tolist(), Miller_indices=h.tolist(), d_hkl_A=spacing,
        placed_Miller_unit_normal_bend_local=normal.tolist(),
        maximum_component_discrepancy_from_CAD_plus_u=float(np.max(np.abs(normal-[0., 0., 1.]))),
        phase_formula='baseline + solve(F @ C, fraction * d_hkl * normalized(solve((F @ C).T, h)))',
        modulo_one_applied=False, source_keys_relabelled=False, samples=samples,
        scope='Four explicitly declared fractional d_hkl samples; not a full normal translation period or complete termination enumeration')


def _compact_atom(atom):
    return {k: atom[k] for k in ('id', 'material', 'species', 'source_key', 'xyz_A', 'prebend_xyz_A')}


def _compact_sources(raw, slots, windows):
    result = {}
    for region, atoms in raw.items():
        window = windows[region]
        result[region] = dict(raw_atoms=[_compact_atom(a) for a in atoms],
            raw_source_slots={str(host): [{k: s[k] for k in ('neighbor_key', 'position_A', 'prebend_position_A',
                'present_id', 'inside_regions', 'source_window_present_id', 'source_reference_vector_A')} for s in rows]
                for host, rows in slots[region].items()},
            parent_window_atoms=[_compact_atom(a) for a in window['atoms']],
            parent_window_source_slots={host: [{k: s[k] for k in ('neighbor_key', 'position_A', 'prebend_position_A',
                'present_id', 'inside_regions', 'source_reference_vector_A')} for s in rows]
                for host, rows in window['source_slots'].items()},
            target_CSG_host_dispositions=window['target_CSG_host_dispositions'],
            target_CSG_ordered_slot_dispositions=window['target_CSG_ordered_slot_dispositions'], support=window['support'])
    return result


def _candidate_metrics(product, raw, slots, windows, settings):
    model, ledger = product['model'], product['ownership_ledger']
    atoms = model['atoms']; regions = list(raw)
    live = {(a['region'], a['original_public_id']): a for a in atoms}
    xyz = np.asarray([a['xyz_A'] for a in atoms])
    squared = np.sum((xyz[:, None, :]-xyz[None, :, :])**2, axis=2)
    squared[np.tril_indices(len(atoms))] = np.inf
    i, j = np.unravel_index(np.argmin(squared), squared.shape)
    minimum = float(np.sqrt(squared[i, j]))
    floor_pass = minimum >= settings['minimum_separation_A']
    stats, scores, edge_seen = {}, [], set()
    for region in regions:
        ref = settings['composition_references'][region]
        reference_species, formula = ref['reference_species'], ref['species_per_formula']
        check(reference_species in formula and len(formula) == 2,
              'This finite registry requires an explicit binary formula reference per material')
        other = next(sp for sp in formula if sp != reference_species)
        composition = Counter(a['species'] for a in atoms if a['region'] == region)
        residual = composition[other]-composition[reference_species]*formula[other]/formula[reference_species]
        changes, lengths, cutoff_failures, degree_counts = [], [], [], Counter()
        slot_losses = Counter(); by_species = {}
        continuous = set(ledger['continuous_excluded_ids'][region]); close = set(ledger['close_excluded_ids'][region])
        for atom in atoms:
            if atom['region'] != region: continue
            ident = atom['original_public_id']; degree = 0
            sp = atom['species']; by_species.setdefault(sp, Counter())
            for slot in slots[region][ident]:
                target = slot['present_id']; old = slot['source_window_present_id']
                if old is None: fate = 'SOURCE_WINDOW_BOUNDARY_CUT'
                elif target is None: fate = 'TARGET_CSG_CLIP_CUT'
                elif target in continuous: fate = 'CONTINUOUS_OWNERSHIP_CUT'
                elif target in close: fate = 'SIMULTANEOUS_CLOSE_CUT'
                else:
                    fate = 'RETAINED_ORIGINAL_SOURCE_SLOT'; degree += 1
                    check((region, target) in live, 'Unexplained lost native target')
                    key = (region, *sorted((ident, target)))
                    if key not in edge_seen:
                        edge_seen.add(key)
                        distance = float(np.linalg.norm(np.asarray(atom['xyz_A'])-live[(region, target)]['xyz_A']))
                        source_length = float(np.linalg.norm(slot['source_reference_vector_A']))
                        change = distance/source_length-1
                        lengths.append(distance); changes.append(change)
                        cutoff = settings['source_cutoffs_A'][atom['material']]
                        if distance >= cutoff: cutoff_failures.append([ident, target, distance, cutoff])
                slot_losses[fate] += 1; by_species[sp][fate] += 1
            degree_counts[sp+':'+str(degree)] += 1
        policy_cuts = slot_losses['CONTINUOUS_OWNERSHIP_CUT']+slot_losses['SIMULTANEOUS_CLOSE_CUT']
        host_excluded_slots = sum(len(slots[region][host]) for host in continuous | close)
        raw_edges = {tuple(sorted((host, s['present_id']))) for host, rows in slots[region].items()
                     for s in rows if s['present_id'] is not None}
        parent_edges = {tuple(sorted((int(host), s['present_id'])))
                        for host, rows in windows[region]['source_slots'].items()
                        for s in rows if s['present_id'] is not None}
        check(sum(s['present_id'] is not None for rows in slots[region].values() for s in rows) == 2*len(raw_edges),
              'Raw CAD original present edges must retain reciprocal slots')
        check(raw_edges <= parent_edges, 'Raw source edges must descend from this cold parent window')
        lost = Counter()
        for left, right in raw_edges:
            if left in continuous or right in continuous: lost['CONTINUOUS_OWNERSHIP'] += 2
            elif left in close or right in close: lost['SIMULTANEOUS_CLOSE'] += 2
        raw_loss = 2*(len(raw_edges)-len(lengths))
        check(sum(lost.values()) == raw_loss, 'Every original raw-CAD present edge loss must be attributed')
        stats[region] = dict(composition=dict(composition), reference=ref,
            signed_other_species_residual_atoms=residual, absolute_formula_residual_atoms=abs(residual),
            retained_host_policy_cut_source_slots=policy_cuts, policy_excluded_host_original_slots=host_excluded_slots,
            raw_CAD_present_source_edges=len(raw_edges), parent_window_present_source_edges=len(parent_edges),
            parent_to_CAD_present_slot_loss=2*(len(parent_edges)-len(raw_edges)),
            raw_CAD_to_final_present_slot_loss=raw_loss,
            raw_CAD_to_final_present_slot_loss_fraction=raw_loss/(2*len(raw_edges)) if raw_edges else None,
            raw_CAD_to_final_present_slot_loss_by_stage=dict(lost),
            final_host_original_slot_fates=dict(slot_losses), original_slot_fates_by_host_species={k: dict(v) for k, v in by_species.items()},
            retained_original_source_edges=len(lengths), retained_source_degree_histogram=dict(degree_counts),
            source_cutoff_failures=cutoff_failures, source_cutoff_passed=not cutoff_failures,
            retained_edge_strain_summary=dict(count=len(changes), minimum=min(changes) if changes else None,
                maximum=max(changes) if changes else None,
                rms=float(np.sqrt(np.mean(np.square(changes)))) if changes else None),
            retained_original_source_maximum_length_A=max(lengths) if lengths else None,
            parent_composition=dict(Counter(a['species'] for a in windows[region]['atoms'])),
            raw_CSG_composition=dict(Counter(a['species'] for a in raw[region])))
        scores.append(abs(residual))
    scores += [stats[r]['raw_CAD_to_final_present_slot_loss'] for r in regions]
    return dict(per_region=stats, minimum_pair=dict(distance_A=minimum,
            left=[atoms[i]['region'], atoms[i]['original_public_id'], atoms[i]['species']],
            right=[atoms[j]['region'], atoms[j]['original_public_id'], atoms[j]['species']]),
        floor_passed=floor_pass, source_cutoffs_passed=all(v['source_cutoff_passed'] for v in stats.values()),
        finite_filter_passed=floor_pass and all(v['source_cutoff_passed'] for v in stats.values()),
        Pareto_vector=scores, final_atoms=len(atoms), physical_credit='NONE')


def screen_native_normal_registry(config, output, *, budget_checkpoint=None):
    """Cold construct eight role/phase caches and apply 32 ownership choices.

    Writes exclusive candidate records and compact raw evidence; full temporary
    parent diagnostics are represented by a canonical hash. No engine or
    structural optimizer is used. A failed candidate is preserved, never retried.
    """
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    used = 0
    def checkpoint():
        if budget_checkpoint is not None: budget_checkpoint()
    def save(name, value):
        nonlocal used
        payload = _payload(value)
        check(used+len(payload) <= config['budget']['output_bytes']-200_000,
              'Registry output budget exhausted; preserve previous candidates')
        path = output/name
        with path.open('xb') as stream: stream.write(payload)
        used += len(payload)
        return dict(path=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())

    start = time.process_time(); input_receipt = save('config.json', config)
    base = config['base_config']; scene, recipe = base['scene'], base['recipe']
    sources = base['sources_by_region']; base_maps = base['source_maps_by_region']
    regions = [fill['region_id'] for fill in recipe['region_fills']]
    check(len(regions) == 2 and set(regions) == set(base_maps) == set(sources), 'Exactly two explicit mapped native regions required')
    check(config['fractions_of_d_hkl'] == [0., .25, .5, .75] and set(config['winner_regions']) == set(regions),
          'This finite observation declares four samples per region and two winners')
    check(scene['cell']['pbc'] == [False]*3 and 'boundary_ownership' not in recipe['numeric_policy'], 'FFF and UNKNOWN rejection required')
    check(len(recipe['ownership_policy']['pair_overlap_rules']) == 1, 'One explicit pair rule required')
    world = csg.node_world_matrices(scene, recipe['numeric_policy']['matrix_condition_number_max'])
    nodes = {n['id']: n for n in scene['nodes']}; materials = {m['id']: m for m in scene['materials']}
    fills = {row['region_id']: row for row in recipe['region_fills']}
    normals = {r: _normal_samples(sources[r]['source'], base_maps[r], config['fractions_of_d_hkl']) for r in regions}
    summary_rows = []; pair_receipts = []; cold_calls = 0; policy_calls = 0
    cache, cache_receipts = {}, []
    for region in regions:
        for phase_index in range(4):
            checkpoint(); cold_calls += 1
            mapping = deepcopy(base_maps[region])
            mapping['fractional_phase'] = normals[region]['samples'][phase_index]['fractional_phase']
            cache_id = region+'-phase-'+str(phase_index)
            item = dict(cache_id=cache_id, region=region, phase_index=phase_index,
                        sample=normals[region]['samples'][phase_index], cold_source_calls=1)
            try:
                fill = fills[region]
                check(np.array_equal(fill['imposed_strain_matrix'], np.eye(3)), 'Identity source strain required')
                atoms, source_slots, crop, window = construct_mapped_region(nodes[region], world[region], fill,
                    sources[region], mapping, material_record=materials[fill['scene_material_id']],
                    limits=base['limits_by_region'][region], guard_A=recipe['numeric_policy']['geometry_boundary_guard_A'],
                    cell_origin_A=np.asarray(recipe['cell_origin_A']), cell_vectors_A=np.asarray(scene['cell']['vectors_A']))
                cached = dict(atoms=atoms, slots=source_slots, readout=crop, window=window)
                full = _payload(cached)
                item.update(full_raw_diagnostic_receipt=dict(bytes=len(full), sha256=hashlib.sha256(full).hexdigest(),
                    retention='Full temporary diagnostics hashed; complete compact native host/ghost lineage saved'),
                    compact_native_evidence=_compact_sources({region: atoms}, {region: source_slots}, {region: window}))
                del full
                cache[(region, phase_index)] = cached
            except (TimeoutError, KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                item['failure'] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
                cache[(region, phase_index)] = dict(failure=item['failure'])
            receipt = save(cache_id+'-cold-source.json', item)
            cache[(region, phase_index)]['receipt'] = receipt
            cache_receipts.append(receipt)
    for first, second in itertools.product(range(4), repeat=2):
        checkpoint()
        pair_id = 'phase-'+str(first)+'-'+str(second)
        choices = dict(zip(regions, (first, second))); raw, slots, readout, windows = {}, {}, {}, {}
        pair_failure = None
        for region in regions:
            cached = cache[(region, choices[region])]
            if 'failure' in cached:
                pair_failure = dict(region=region, cached_cold_failure=cached['failure'])
            else:
                raw[region], slots[region], readout[region], windows[region] = (
                    cached['atoms'], cached['slots'], cached['readout'], cached['window'])
        pair_record = dict(pair_id=pair_id, indices=choices,
            samples={r: normals[r]['samples'][choices[r]] for r in regions},
            source_cache_receipts={r: cache[(r, choices[r])]['receipt'] for r in regions},
            source_cache_scope='Only eight role/phase cold constructions from this invocation; no external placed coordinates input',
            cold_source_calls_for_this_pair=0, cold_construction_failure=pair_failure)
        pair_receipt = save(pair_id+'-raw.json', pair_record); pair_receipts.append(pair_receipt)
        for winner in config['winner_regions']:
            checkpoint(); ident = pair_id+'-winner-'+winner
            row = dict(candidate_id=ident, pair_id=pair_id, winner_region=winner, raw_evidence=pair_receipt,
                       indices=choices, status='CANDIDATE_FAILURE_PRESERVED', physical_credit='NONE')
            try:
                if pair_failure is not None:
                    row['failure'] = pair_failure
                else:
                    candidate_recipe = deepcopy(recipe)
                    candidate_recipe['ownership_policy']['pair_overlap_rules'][0]['winner_region'] = winner
                    policy_calls += 1
                    product = _apply_native_csg_ownership(scene, candidate_recipe, sources,
                        raw=raw, slotmap=slots, crop_readout=readout, source_windows=windows, world=world)
                    metric = _candidate_metrics(product, raw, slots, windows, config)
                    row.update(status='CANDIDATE_FINITE_FILTER_PASSED' if metric['finite_filter_passed'] else 'CANDIDATE_FINITE_FILTER_REJECTED',
                        metrics=metric, ownership_ledger=product['ownership_ledger'],
                        retained_atoms=[dict(region=a['region'], raw_id=a['original_public_id'], global_id=a['global_id'],
                            species=a['species'], source_key=a['source_key'], xyz_A=a['xyz_A']) for a in product['model']['atoms']])
            except (TimeoutError, KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                row['failure'] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
            receipt = save(ident+'.json', row)
            summary_rows.append({k: row[k] for k in ('candidate_id', 'pair_id', 'winner_region', 'indices', 'status')} |
                dict(receipt=receipt, metrics=row.get('metrics'), failure=row.get('failure')))
    eligible = [r for r in summary_rows if r['status'] == 'CANDIDATE_FINITE_FILTER_PASSED']
    nondominated = []
    for candidate in eligible:
        v = np.array(candidate['metrics']['Pareto_vector'])
        dominated_by = [other['candidate_id'] for other in eligible if
            np.all(np.array(other['metrics']['Pareto_vector']) <= v) and np.any(np.array(other['metrics']['Pareto_vector']) < v)]
        candidate['dominated_by'] = dominated_by
        if not dominated_by: nondominated.append(candidate['candidate_id'])
    baseline_id = 'phase-0-0-winner-'+recipe['ownership_policy']['pair_overlap_rules'][0]['winner_region']
    baseline = next(row for row in summary_rows if row['candidate_id'] == baseline_id)
    baseline_vector = baseline['metrics']['Pareto_vector'] if baseline['status'] == 'CANDIDATE_FINITE_FILTER_PASSED' else None
    improvements = []
    for candidate in eligible:
        values = np.array(candidate['metrics']['Pareto_vector'])
        improves = baseline_vector is not None and bool(np.all(values <= baseline_vector) and np.any(values < baseline_vector))
        candidate['all_four_dimensions_no_worse_and_one_better_than_cold_zero_phase_baseline'] = improves
        if improves: improvements.append(candidate['candidate_id'])
    result = dict(status='FINITE_NATIVE_NORMAL_REGISTRY_OBSERVED', input_receipt=input_receipt,
        candidate_count=len(summary_rows), phase_pair_count=16, cold_source_constructor_calls=cold_calls,
        shared_ownership_policy_calls=policy_calls, role_phase_cache_receipts=cache_receipts,
        phase_reference=normals, candidates=summary_rows, pair_raw_receipts=pair_receipts,
        nondominated_candidate_ids=nondominated, selected_candidate_id=None,
        cold_zero_phase_baseline_id=baseline_id, cold_zero_phase_baseline_Pareto_vector=baseline_vector,
        all_four_dimension_improvement_candidate_ids=improvements,
        baseline_comparison_scope='New cold zero-phase sample using the original winner; prior observed coordinates/results are not construction inputs. Improvements require every separate dimension no worse and at least one strictly better',
        Pareto_dimensions=[r+':absolute_formula_residual_atoms' for r in regions]+
                          [r+':raw_CAD_to_final_present_slot_loss' for r in regions],
        physical_credit='NONE', engine_calls=0, optimizer_calls=0, remote_calls=0,
        CPU_seconds=time.process_time()-start, output_bytes_before_result=used,
        limitations=['Four normal-registry samples per native material and two priorities; no full normal-period or termination enumeration.',
            'Formula ratios are declared construction references; finite surfaces are not required or shown to match bulk composition.',
            'Pareto dimensions preserve separate material costs; nondomination is not physical selection or chemical validation.',
            'Original graph slots and strain readouts do not establish bonding, force, energy, stability or engine convergence.'])
    save('result.json', result)
    return result
