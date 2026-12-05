#!/usr/bin/env python3
"""Prepare one target DFT packet from actual qualified010 geometry; no engines.

This source is a preparation draft until ROOT reviews it. Running it checks
existing geometry evidence, copies three unchanged scientific input files,
binds the target analyzer input hashes and writes a fresh plan. It neither
constructs coordinates nor uploads, dispatches or reruns the006 baseline.
"""
from pathlib import Path
from decimal import Decimal
import ast
import hashlib
import json
import resource
import shutil
import signal
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
OLD = HERE.parent / 'scientific-long-reference-006'
MATCHED = HERE.parent / 'matched-grace-completion-007'
LATEST = HERE.parent / 'force-dependency-environment-grace-009'
GEOMETRY_RESULT = HERE / 'preparation-001/result.json'
INDEPENDENT_RESULT = HERE / 'independent-preparation-001/result.json'
START_CPU, START_WALL = time.process_time(), time.monotonic()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def receipt(path):
    require(path.is_file() and not path.is_symlink(), 'Regular input required: ' + str(path))
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return {'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def constants(path, names):
    tree = ast.parse(path.read_text())
    return {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in names}


def relative(path):
    return str(path.relative_to(REPO))


def main():
    for name in ('plan.json', 'entry-preparation-receipt.json', 'launch-attempt.json',
                 'staging', 'dispatch-receipt.json', 'collection'):
        require(not (HERE / name).exists(), 'Existing preparation/attempt must be preserved: ' + name)
    necessary = [GEOMETRY_RESULT, INDEPENDENT_RESULT,
                 *(HERE / 'input' / name for name in ('POSCAR', 'atomic.data', 'mapping.json'))]
    for path in necessary:
        require(path.is_file(), 'Missing qualified010 construction input: ' + str(path))
    geometry = json.loads(GEOMETRY_RESULT.read_text())
    independent = json.loads(INDEPENDENT_RESULT.read_text())
    require(geometry['passed'] is True and independent['passed'] is True,
            'Actual010 geometry and independent readback must pass before entry preparation')
    baseline_path = OLD / 'local-outcar-header-repair-001/dft-check-repaired.json'
    baseline = json.loads(baseline_path.read_text())
    matched_path = MATCHED / 'matched-analysis-001/matched-comparison.json'
    matched = json.loads(matched_path.read_text())
    require(baseline['passed'] is True and baseline['physical_label'] is True
            and len(baseline['forces_trace']) == 25, 'Qualified006 fixed-ion baseline')
    require(matched['passed'] is True and matched['center_W706276']['global_id'] == 706276
            and matched['center_W706276']['local_id'] == 15
            and matched['center_W706276']['direction']['defined'] is True, 'Qualified007 same-state center direction')
    worker_path = HERE / 'control/run_remote_once.py'
    worker = ast.parse(worker_path.read_text())
    c = constants(worker_path, {'ATTEMPT_ID', 'REMOTE_SUFFIX', 'BUDGET', 'RESOURCES',
        'EXECUTION', 'PRIOR', 'STACK_REPAIR', 'FULL_HISTORY_CAPS'})
    require(c['ATTEMPT_ID'] == HERE.name, 'Current target experiment identity')
    terminal = json.loads((LATEST / 'collection/terminal.json').read_text())
    prior = c['PRIOR']
    require(receipt(LATEST / 'plan.json') == prior['plan']
            and receipt(LATEST / 'collection/terminal.json') == prior['terminal'], 'Latest completed009 pins')
    for key, target in [('cumulative_engine_and_cleanup_elapsed_seconds_decimal', 'cumulative_engine_and_cleanup_seconds_decimal'),
                        ('cumulative_remote_generated_bytes', 'cumulative_remote_generated_bytes'),
                        ('cumulative_collected_public_bytes', 'cumulative_collected_public_bytes')]:
        require(str(terminal[key]) == str(prior[target]), 'Actual009 cumulative debit: ' + key)
    require(Decimal(prior['cumulative_engine_and_cleanup_seconds_decimal']) + Decimal(c['BUDGET']['total_engine_and_cleanup_seconds']) <= 46800
            and prior['cumulative_remote_generated_bytes'] + c['BUDGET']['remote_generated_bytes'] <= 200000000
            and prior['cumulative_collected_public_bytes'] + c['BUDGET']['collected_bytes'] <= 20000000,
            'New target within original remaining history caps')
    references = {
        'prior_nonlive_observation': LATEST / 'observation-1791444534324284000.json',
        'baseline_dft_qualification': baseline_path,
        'baseline_independent_readback': OLD / 'independent-failed-readback-001.json',
        'matched_crop_result': matched_path,
        'matched_independent_readback': MATCHED / 'independent-matched-readback-001/result.json',
        'geometry_preparation_result': GEOMETRY_RESULT,
        'geometry_independent_result': INDEPENDENT_RESULT,
        'baseline_mapping': MATCHED / 'input/mapping.json',
        'baseline_raw_XML': OLD / 'collection/raw/dft/vasprun.xml',
        'baseline_raw_OUTCAR': OLD / 'collection/raw/dft/OUTCAR',
    }
    for path in references.values():
        require(path.is_file(), 'Missing required evidence reference: ' + str(path))
    observation = json.loads(references['prior_nonlive_observation'].read_text())
    require(observation['terminal_exists'] is True and observation['verified_live_processes'] == []
            and observation['terminal_receipt'] == prior['terminal'], 'Recorded009 terminal/nonlive qualification')
    mapping = json.loads((HERE / 'input/mapping.json').read_text())
    original = json.loads((MATCHED / 'input/mapping.json').read_text())
    require(mapping['method']['common_PBC'] == [True] * 3
            and mapping['method']['cell_A'] == [[32, 0, 0], [0, 32, 0], [0, 0, 32]]
            and len(mapping['rows']) == 25, 'Common target25/32A/TTT representation')
    changed = []
    for before, after in zip(original['rows'], mapping['rows']):
        require(all(before[key] == after[key] for key in ('local_id', 'global_id', 'canonical_identity')),
                'Original25 identity, species and order')
        if before['common_local_xyz_A'] != after['common_local_xyz_A']:
            changed.append(after['global_id'])
    require(changed == [706276], 'Only current selected center changes; other24 fixed')
    for name in ('INCAR', 'KPOINTS', 'PAW.spec.json'):
        target, source = HERE / 'input' / name, OLD / 'input' / name
        if target.exists():
            require(receipt(target) == receipt(source), 'Preserve original scientific input: ' + name)
        else:
            shutil.copyfile(source, target)
    input_names = ('POSCAR', 'atomic.data', 'INCAR', 'KPOINTS', 'mapping.json', 'PAW.spec.json')
    for name in input_names:
        require({k: geometry['outputs'][name][k] for k in ('bytes', 'sha256')}
                == receipt(HERE / 'input' / name), 'Qualified geometry output binding: ' + name)
    for name in ('POSCAR', 'atomic.data', 'mapping.json'):
        require({k: independent['outputs'][name][k] for k in ('bytes', 'sha256')}
                == receipt(HERE / 'input' / name), 'Independent actual target binding: ' + name)
    analyzer_path = HERE / 'control/analyze_static.py'
    analyzer_lines = analyzer_path.read_text().splitlines(keepends=True)
    analyzer_tree = ast.parse(''.join(analyzer_lines))
    pin_node = next(n for n in analyzer_tree.body if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'INPUT_SHA')
    sha = {name: receipt(HERE / 'input' / name)['sha256'] for name in input_names}
    analyzer_lines[pin_node.lineno - 1:pin_node.end_lineno] = ['INPUT_SHA = ' + repr(sha) + '\n']
    analyzer_path.write_text(''.join(analyzer_lines))
    old_worker = OLD / 'control/run_remote_once.py'
    oldtree = ast.parse(old_worker.read_text())
    funcs = {n.name: n for n in worker.body if isinstance(n, ast.FunctionDef)}
    oldfuncs = {n.name: n for n in oldtree.body if isinstance(n, ast.FunctionDef)}
    helpers = sorted(name for name in funcs if name in oldfuncs and
        ast.dump(funcs[name], include_attributes=False) == ast.dump(oldfuncs[name], include_attributes=False))
    require('run_dft' in helpers and 'clean_owned' in helpers and 'observe_dft_stack_limits' in helpers,
            'Mature DFT execution and resource ownership helpers unchanged')
    completed = []
    for folder, phase_name in [(OLD, 'private-work/dft/phase-terminal.json'),
                               (MATCHED, 'response/raw/grace/grace-terminal.json'),
                               (LATEST, 'response/raw/grace/grace-terminal.json')]:
        local_phase = folder / 'collection' / ('raw/dft/phase-terminal.json' if folder == OLD else 'raw/grace/grace-terminal.json')
        completed.append({'remote_suffix': 'current_siw_body25_matched_static_reference_v1/attempt-001/' + folder.name,
            'plan': receipt(folder / 'plan.json'), 'terminal': receipt(folder / 'collection/terminal.json'),
            'phase_terminals': {phase_name: receipt(local_phase)}})
    old_plan = json.loads((OLD / 'plan.json').read_text())
    runtime = {name: old_plan['runtime'][name] for name in ('vasp', 'mpirun', 'potcars')}
    provenance = {'original_worker': relative(old_worker),
        'repaired_original_analyzer': relative(OLD / 'local-outcar-header-repair-001/analyze_static.py'),
        'original_launcher': relative(LATEST / 'launch.py'),
        'unchanged_helper_functions': helpers,
        'changed_worker_functions': sorted(set(funcs) - set(helpers)),
        'analyzer_changes': ['Target INPUT_SHA pins', 'Target population scope text', 'Only DFT phase time caps25918.5/25920; original scientific checks retained'],
        'not_a_VASP_ionic_task': True}
    local = [Path(__file__), HERE / 'launch.py', old_worker,
             OLD / 'local-outcar-header-repair-001/analyze_static.py', LATEST / 'launch.py',
             *(OLD / 'input' / name for name in ('INCAR', 'KPOINTS', 'PAW.spec.json')),
             *(folder / 'plan.json' for folder in (OLD, MATCHED, LATEST)),
             *(folder / 'collection/terminal.json' for folder in (OLD, MATCHED, LATEST)),
             *references.values()]
    payload = ['input/' + name for name in input_names] + ['control/run_remote_once.py', 'control/analyze_static.py']
    plan = {'attempt_id': c['ATTEMPT_ID'], 'remote_suffix': c['REMOTE_SUFFIX'],
        'destination': old_plan['destination'], 'status': 'FROZEN_ONE_TARGET_DFT_STATIC_NOT_EXECUTED',
        'authority': 'Existing destination/cumulative scope; normal platform review and any required specific human authority remain necessary. This preparation grants no execution authority.',
        'scientific_question': 'Does one predefined geometrically qualified center-only h=0.001A step along007 matched Gcrop lower the same-protocol Gaussian free energy relative to existing qualified006?',
        'scope': {'center_global_id': 706276, 'center_local_id': 15, 'atom_count': 25,
            'composition': {'Si': 9, 'W': 16}, 'fixed_other_atoms': 24,
            'requested_h_A_decimal': '0.001', 'DFT_calls': 1, 'GRACE_calls': 0,
            'baseline_DFT_reruns': 0, 'ionic_optimizer_calls': 0,
            'force_error_acceptance_threshold': None,
            'energy_comparison': 'Gaussian sigma0.05eV e_fr_energy/TOTEN, not extrapolatedE0',
            'prospective_energy_decision': {
                'prerequisites': ['Target original method, strict SCF, all25 identity/coordinate and actual budget qualification',
                                  'Main and independent010 geometry qualification with actual target input pins',
                                  'Unchanged scientific controls and qualified existing006 baseline'],
                'difference': 'Target XML e_fr_energy minus qualified006 XML e_fr_energy; OUTCAR/OSZICAR final free energies must agree within decimal printing envelopes',
                'observed_negative': 'Exact decimal-center difference < 0',
                'printing_resolved_decrease': 'Upper endpoint of target-minus-baseline decimal printing envelope < 0',
                'printing_envelope_is_physical_or_SCF_error_bound': False,
                'EDIFF_is_mathematical_energy_error_bound': False,
                'force_error_acceptance_threshold': None,
                'Armijo_or_prediction_ratio_acceptance_threshold': None,
                'cold_free_M_branch_change': 'Report magnetization/occupation and SCF diagnostics independently; no same-branch or ground-state inference',
                'credit_limit': 'One observed finite25 constrained step under the fixed protocol; no built-in VASP ionic task, continuous path, ionic convergence or parent transfer'},
            'limits': ['Only fixed25/32A TTT cold neutral free-M spin branch protocol.',
                       'No electronic seed, method change, ionic convergence or full-parent transfer.',
                       'Static target qualification and subsequent finite-step comparison are separate.']},
        'budget': c['BUDGET'], 'execution': c['EXECUTION'],
        'resource_envelope': c['RESOURCES'], 'dft_stack_repair': c['STACK_REPAIR'],
        'full_history_caps': c['FULL_HISTORY_CAPS'], 'prior_009': prior,
        'runtime': runtime, 'completed_remote_references': completed,
        'files': {name: receipt(HERE / name) for name in payload},
        'local_files': {relative(path): receipt(path) for path in sorted(set(local))},
        'reference_paths': {name: relative(path) for name, path in references.items()},
        'qualification_pins': {name: {'local_path': relative(references[name]), **receipt(references[name])}
            for name in ('baseline_dft_qualification', 'matched_crop_result', 'geometry_preparation_result', 'geometry_independent_result')},
        'source_provenance': provenance}
    with (HERE / 'plan.json').open('x') as stream:
        json.dump(plan, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    output = {'status': 'ACTUAL_LOCAL_ONE_TARGET_ENTRY_PREPARED_NOT_EXECUTED',
        'plan': receipt(HERE / 'plan.json'), 'remote_packet_files': len(payload) + 1,
        'remote_packet_bytes': sum(receipt(HERE / name)['bytes'] for name in payload) + (HERE / 'plan.json').stat().st_size,
        'actual_CPU_seconds': time.process_time() - START_CPU,
        'actual_wall_seconds': time.monotonic() - START_WALL,
        'coordinate_constructor_calls': 0, 'remote_calls': 0, 'scientific_engine_calls': 0}
    with (HERE / 'entry-preparation-receipt.json').open('x') as stream:
        json.dump(output, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(output))


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    signal.alarm(60)
    main()
