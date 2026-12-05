#!/usr/bin/env python3
"""Read existing006 and returned010 raw; never construct, optimize or dispatch.

The public analyze_case(case, target_observation) function returns ordinary JSON
data without writing. The CLI requires a fresh output directory. This primary
reader reuses only the already repaired raw parsing helpers, never check_dft().
An independent reader can consume the recorded raw receipts, exact fractions,
all25 force rows and separate qualification/energy/branch fields directly.
"""
from pathlib import Path
from decimal import Decimal
from fractions import Fraction
import argparse
import hashlib
import importlib.util
import json
import math
import resource
import signal
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
CAPS = {'CPU_seconds': 60, 'wall_seconds': 120, 'RSS_bytes': 268435456,
        'output_bytes': 8000000}
BASELINE_FREE_ENERGY_TOKEN = '-178.84674457'
REPAIRED_READER_SHA256 = '78444b4c6f6fee0532d430c878afc517c3a95dc503b6928dc3fca0bf5fe1eb45'
INPUT_NAMES = ('POSCAR', 'atomic.data', 'INCAR', 'KPOINTS', 'mapping.json', 'PAW.spec.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def receipt(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Regular existing source required: ' + str(path))
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def pin(path):
    actual = receipt(path)
    return {k: actual[k] for k in ('bytes', 'sha256')}


def load(path):
    return json.loads(Path(path).read_text())


def exact_record(value):
    return {'numerator': value.numerator, 'denominator': value.denominator, 'approx': float(value)}


def exact_saved(value):
    return Fraction(value['numerator'], value['denominator'])


def decimal_token(token):
    value = Decimal(str(token).replace('D', 'E').replace('d', 'e'))
    require(value.is_finite(), 'Finite decimal raw token')
    exponent = value.as_tuple().exponent
    unit = Fraction(10 ** exponent) if exponent >= 0 else Fraction(1, 10 ** (-exponent))
    return Fraction(value), unit / 2


def float_fraction(value):
    require(math.isfinite(value), 'Finite represented coordinate')
    return Fraction.from_float(value)


def get_reader(base):
    path = base / 'scientific-long-reference-006/local-outcar-header-repair-001/analyze_static.py'
    require(receipt(path)['sha256'] == REPAIRED_READER_SHA256, 'Original repaired parsing source binding')
    spec = importlib.util.spec_from_file_location('finite_step_repaired_raw_parser', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, receipt(path)


def verify_collection(case):
    terminal_path = case / 'collection/terminal.json'
    terminal = load(terminal_path)
    collected = load(case / 'collection-receipt.json')
    require(collected['status'] == 'INDEXED_PUBLIC_RESPONSE_COLLECTED_VERIFIED'
            and collected['terminal'] == pin(terminal_path), 'Actual indexed collection and unchanged terminal')
    total = receipt(terminal_path)['bytes']
    checked = {}
    for name, expected in terminal['response_payload_files'].items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts, 'Indexed response relative path')
        path = case / 'collection' / relative
        require(pin(path) == expected, 'Indexed raw bytes/hash differ: ' + name)
        total += expected['bytes']
        checked[name] = receipt(path)
    require(total == collected['bytes']
            and len(checked) + 1 == collected['files'], 'Actual complete indexed collection size/count')
    return terminal, {'terminal': receipt(terminal_path), 'collection_receipt': receipt(case / 'collection-receipt.json'),
                      'indexed_files': checked, 'actual_indexed_bytes': total, 'actual_indexed_file_count': len(checked) + 1}


def verify_nonlive(path, terminal_path, plan_sha):
    observation = load(path)
    require(observation['terminal_exists'] is True and observation['verified_live_processes'] == []
            and observation['terminal_receipt'] == pin(terminal_path)
            and observation['plan_sha256'] == plan_sha, 'Actual same-plan terminal/nonlive observation')
    return receipt(path)


def verify_target_budget(case, plan, terminal, index):
    budget, prior, caps = plan['budget'], plan['prior_009'], plan['full_history_caps']
    require(terminal['plan_sha256'] == receipt(case / 'plan.json')['sha256']
            and terminal['engine_calls'] == 1 and terminal['retry_count'] == 0
            and terminal['GRACE_engine_calls'] == 0 and terminal['ionic_optimizer_calls'] == 0,
            'One target DFT call; no retry, GRACE or ionic optimizer')
    require(terminal['within_frozen_budget'] is True and terminal['physical_label'] is True
            and terminal['complete_public_DFT_raw_exposed'] is True,
            'Target actual total qualification and complete public raw')
    require(len(terminal['phases']) == 1, 'Exactly one target phase')
    phase = terminal['phases'][0]
    require(phase['phase'] == 'dft' and phase['engine_calls'] == 1 and phase['engine_exit_code'] == 0
            and phase['status'] == 'ENGINE_EXITED_ZERO_PENDING_DFT_CHECK'
            and phase['within_frozen_budget'] is True and phase['owned_processes_after_cleanup'] == [],
            'Target engine/phase/owned cleanup qualification')
    require(Decimal(str(phase['engine_elapsed_seconds'])) <= Decimal(str(budget['dft_engine_seconds']))
            and Decimal(str(phase['engine_and_owned_group_cleanup_elapsed_seconds'])) <= Decimal(budget['dft_engine_and_cleanup_seconds']),
            'Target actual engine and owned-cleanup time caps')
    spent = Decimal(str(phase['engine_and_owned_group_cleanup_elapsed_seconds']))
    require(Decimal(terminal['total_engine_and_cleanup_elapsed_seconds_decimal']) == spent
            and Decimal(terminal['cumulative_engine_and_cleanup_elapsed_seconds_decimal'])
            == Decimal(prior['cumulative_engine_and_cleanup_seconds_decimal']) + spent
            and Decimal(prior['cumulative_engine_and_cleanup_seconds_decimal']) + spent <= caps['engine_and_cleanup_seconds'],
            'Exact actual cumulative engine debit')
    remote, public = terminal['final_generated_logical_bytes_including_terminal'], terminal['final_public_logical_bytes_including_terminal']
    require(public == index['actual_indexed_bytes'] and public <= budget['collected_bytes']
            and remote <= budget['remote_generated_bytes']
            and terminal['cumulative_remote_generated_bytes'] == prior['cumulative_remote_generated_bytes'] + remote
            and terminal['cumulative_collected_public_bytes'] == prior['cumulative_collected_public_bytes'] + public
            and terminal['cumulative_remote_generated_bytes'] <= caps['remote_generated_bytes']
            and terminal['cumulative_collected_public_bytes'] <= caps['collected_public_bytes'],
            'Actual indexed output and unchanged cumulative byte caps')
    envelope = plan['resource_envelope']
    require(phase['maximum_owned_aggregate_RSS_bytes'] < envelope['owned_RSS_stop_bytes']
            and phase['minimum_effective_available_memory_bytes'] >= envelope['effective_available_memory_stop_bytes'],
            'Actual original32GiB/24GiB memory envelope')
    return {'actual_phase': phase, 'actual_total_engine_and_cleanup_seconds_decimal': str(spent),
            'actual_cumulative_seconds_decimal': terminal['cumulative_engine_and_cleanup_elapsed_seconds_decimal'],
            'actual_remote_logical_bytes': remote, 'actual_collected_bytes': public,
            'remaining_full_history_seconds_decimal': str(Decimal(caps['engine_and_cleanup_seconds']) - Decimal(terminal['cumulative_engine_and_cleanup_elapsed_seconds_decimal'])),
            'remaining_remote_bytes': caps['remote_generated_bytes'] - terminal['cumulative_remote_generated_bytes'],
            'remaining_public_bytes': caps['collected_public_bytes'] - terminal['cumulative_collected_public_bytes']}


def read_state(case, inputdir, qualified, parser):
    """Read raw arrays directly and check agreement with the existing label."""
    raw = case / 'collection/raw/dft'
    require(qualified['passed'] is True and qualified['physical_label'] is True
            and not qualified['errors'] and len(qualified['forces_trace']) == 25,
            'Existing stationary fixed-ion DFT qualification')
    for name in ('OUTCAR', 'OSZICAR', 'vasprun.xml', 'phase-terminal.json', 'POSCAR', 'INCAR', 'KPOINTS'):
        require({k: qualified['raw_receipts'][name][k] for k in ('bytes', 'sha256')} == pin(raw / name),
                'Qualified raw binding: ' + name)
    for name in INPUT_NAMES:
        require({k: qualified['input_receipts'][name][k] for k in ('bytes', 'sha256')} == pin(inputdir / name),
                'Qualified input binding: ' + name)
    xml = parser._parse_xml(raw / 'vasprun.xml')
    outcar = parser._parse_outcar(raw / 'OUTCAR', 25)
    oszicar = parser._parse_oszicar(raw / 'OSZICAR')
    require(xml['calculation_count'] == 1 and len(oszicar['summaries']) == 1
            and len(outcar['force_blocks']) == 1 and len(outcar['force_blocks'][0]) == 25,
            'One complete fixed-ion raw state, full25 force rows')
    calculation = xml['calculations'][0]
    mapping = load(inputdir / 'mapping.json')
    rows = mapping['rows']
    require(len(rows) == 25 and [row['local_id'] for row in rows] == list(range(1, 26)), 'Ordered25 local identity mapping')
    reread = {'checks': {}, 'errors': []}
    parser._mapping_and_forces(reread, calculation, outcar, rows)
    parser._occupations(reread, calculation, outcar, xml['effective_parameters'])
    require(not reread['errors'], 'Raw identity/coordinate/75-force/occupation readback: ' + repr(reread['errors']))
    for actual, saved in zip(reread['forces_trace'], qualified['forces_trace']):
        require(all(actual[key] == saved[key] for key in ('local_id', 'global_id', 'canonical_identity', 'common_local_xyz_A', 'XML_force_tokens', 'OUTCAR_force_tokens')),
                'All25 directly parsed force rows agree with saved qualification')
    require(qualified['scf_trace']['last_dual_EDIFF']['passed'] is True,
            'Original strict dual-EDIFF qualification; no new energy-error interpretation')
    steps = oszicar['steps']
    require(bool(steps) and len(steps) == len(calculation['scsteps']) <= 80
            and [step['iteration'] for step in steps] == list(range(1, len(steps) + 1))
            and all(step['algorithm'] == 'DAV' for step in steps)
            and outcar['iteration_pairs'] == [[1, i] for i in range(1, len(steps) + 1)]
            and outcar['EDIFF_reached_count'] == 1 and outcar['general_timing'],
            'Actual complete one-state SCF trace')
    dE, dEe = decimal_token(steps[-1]['tokens'][1])
    deps, depse = decimal_token(steps[-1]['tokens'][2])
    require(abs(dE) + dEe < Fraction(1, 1000000) and abs(deps) + depse < Fraction(1, 1000000),
            'Actual final both changes meet original strict EDIFF1e-6')
    energy_tokens = {'XML_e_fr_energy': calculation['energy_tokens']['e_fr_energy'],
                     'OUTCAR_final_TOTEN': outcar['energy_TOTEN_tokens'][-1],
                     'OSZICAR_final_F': oszicar['summaries'][0]['F_token']}
    energy_intervals = {name: decimal_token(token) for name, token in energy_tokens.items()}
    for name, (center, error) in energy_intervals.items():
        reference, reference_error = energy_intervals['XML_e_fr_energy']
        require(abs(center - reference) <= error + reference_error, 'Final free-energy three-format print agreement: ' + name)
    require(calculation['energy_tokens'] == qualified['energy']['XML_static_tokens'], 'Raw static energy tokens match existing label')
    return {'map': mapping, 'forces': reread['forces_trace'], 'coordinate_readback': reread['coordinate_readback'],
            'energy_tokens': energy_tokens, 'other_energy_tokens_diagnostic_only': {
                key: value for key, value in calculation['energy_tokens'].items() if key != 'e_fr_energy'},
            'occupations': reread['occupations'], 'magnetization': reread['magnetization'],
            'integrated_electron_charge_diagnostic': reread['integrated_electron_charge_diagnostic'],
            'effective_XML_parameters': xml['effective_parameters'], 'requested_XML_INCAR': xml['requested_INCAR'],
            'actual_OUTCAR_echo': outcar['effective_echo'], 'generator': xml['generator'],
            'grid': outcar['grid'], 'species': xml['species'], 'atomtypes': xml['atomtypes'],
            'scf': {'iterations': len(steps), 'OSZICAR': oszicar, 'XML_scsteps': calculation['scsteps'],
                    'OUTCAR_energy_change_trace': outcar['energy_change_trace'],
                    'last_dual_EDIFF': qualified['scf_trace']['last_dual_EDIFF'],
                    'EDIFF_is_mathematical_energy_error_bound': False},
            'raw_receipts': {name: receipt(raw / name) for name in ('OUTCAR', 'OSZICAR', 'vasprun.xml', 'phase-terminal.json')},
            'full_check_dft_not_called': True}


def force_comparison(before, after, delta):
    records, before_squares, after_squares, differences = [], [], [], []
    for a, b in zip(before['forces'], after['forces']):
        require(all(a[key] == b[key] for key in ('local_id', 'global_id', 'canonical_identity')), 'Paired original25 force identities')
        fa = [decimal_token(token)[0] for token in a['XML_force_tokens']]
        fb = [decimal_token(token)[0] for token in b['XML_force_tokens']]
        diff = [y - x for x, y in zip(fa, fb)]
        old2, new2, diff2 = sum(x * x for x in fa), sum(x * x for x in fb), sum(x * x for x in diff)
        before_squares.append(old2); after_squares.append(new2); differences.append(diff2)
        records.append({'local_id': a['local_id'], 'global_id': a['global_id'], 'canonical_identity': a['canonical_identity'],
            'baseline_XYZ_A': a['common_local_xyz_A'], 'target_XYZ_A': b['common_local_xyz_A'],
            'baseline_XML_force_tokens': a['XML_force_tokens'], 'target_XML_force_tokens': b['XML_force_tokens'],
            'baseline_OUTCAR_force_tokens': a['OUTCAR_force_tokens'], 'target_OUTCAR_force_tokens': b['OUTCAR_force_tokens'],
            'target_minus_baseline_eV_per_A_exact': [exact_record(x) for x in diff],
            'baseline_force_norm_eV_per_A': math.sqrt(float(old2)), 'target_force_norm_eV_per_A': math.sqrt(float(new2)),
            'force_difference_norm_eV_per_A': math.sqrt(float(diff2)),
            'fixed_coordinate': a['common_local_xyz_A'] == b['common_local_xyz_A']})
    center = next(row for row in records if row['global_id'] == 706276)
    old_force = [decimal_token(token)[0] for token in center['baseline_XML_force_tokens']]
    new_force = [decimal_token(token)[0] for token in center['target_XML_force_tokens']]
    prediction = -sum(f * d for f, d in zip(old_force, delta))
    prediction_print = sum(decimal_token(token)[1] * abs(d) for token, d in zip(center['baseline_XML_force_tokens'], delta))
    endpoint_derivative = -sum(f * d for f, d in zip(new_force, delta))
    return {'all25_rows': records, 'force_component_count_per_state': 75,
            'whole25_vector_RMS_before_eV_per_A': math.sqrt(float(sum(before_squares) / 25)),
            'whole25_vector_RMS_after_eV_per_A': math.sqrt(float(sum(after_squares) / 25)),
            'whole25_vector_RMS_difference_eV_per_A': math.sqrt(float(sum(differences) / 25)),
            'maximum_vector_difference': max(records, key=lambda row: row['force_difference_norm_eV_per_A']),
            'center': center, 'center_first_order_prediction_eV_exact': exact_record(prediction),
            'prediction_print_only_half_width_eV_exact': exact_record(prediction_print),
            'center_endpoint_minus_F_dot_actual_delta_eV_exact': exact_record(endpoint_derivative),
            'force_error_acceptance_threshold': None, 'force_change_is_physical_validation': False}


def branch_diagnostic(before, after):
    a, b = before['magnetization'], after['magnetization']
    total_a, error_a = decimal_token(a['electron_and_M_trace'][-1]['tokens'][1])
    total_b, error_b = decimal_token(b['electron_and_M_trace'][-1]['tokens'][1])
    local = []
    for old, new in zip(a['local_tables'][-1]['rows'], b['local_tables'][-1]['rows']):
        require(old['local_id'] == new['local_id'], 'Same25 local magnetic projector ordering')
        local.append({'local_id': old['local_id'], 'global_id': before['map']['rows'][old['local_id'] - 1]['global_id'],
                      'baseline_tokens': old['tokens'], 'target_tokens': new['tokens'],
                      'target_minus_baseline_total_projector_exact': exact_record(decimal_token(new['tokens'][-1])[0] - decimal_token(old['tokens'][-1])[0])})
    occupation_diffs = []
    for old_spin, new_spin in zip(before['occupations']['spin_arrays'], after['occupations']['spin_arrays']):
        require(old_spin['spin'] == new_spin['spin'] and len(old_spin['bands']) == len(new_spin['bands']), 'Common actual spin/band arrays')
        for old_band, new_band in zip(old_spin['bands'], new_spin['bands']):
            require(old_band['band'] == new_band['band'], 'Common actual band ordering')
            occupation_diffs.append({'spin': old_spin['spin'], 'band': old_band['band'],
                'baseline_tokens': old_band['tokens'], 'target_tokens': new_band['tokens'],
                'occupation_difference_exact': exact_record(decimal_token(new_band['tokens'][1])[0] - decimal_token(old_band['tokens'][1])[0])})
    return {'baseline_total_M_last_token': a['electron_and_M_trace'][-1]['tokens'][1],
            'target_total_M_last_token': b['electron_and_M_trace'][-1]['tokens'][1],
            'target_minus_baseline_total_M_exact': exact_record(total_b - total_a),
            'difference_print_only_half_width_exact': exact_record(error_a + error_b),
            'all25_local_projector_diagnostics': local, 'all_spin_band_occupation_diagnostics': occupation_diffs,
            'baseline_SCF_iterations': before['scf']['iterations'], 'target_SCF_iterations': after['scf']['iterations'],
            'same_initial_MAGMOM_and_cold_policy': before['requested_XML_INCAR']['MAGMOM'] == after['requested_XML_INCAR']['MAGMOM'],
            'same_electronic_branch_established': False, 'same_M_proves_same_branch': False,
            'branch_change_acceptance_threshold': None, 'spin_ground_state_claim': False,
            'interpretation': 'Cold ISTART0/ICHARG2 free-M calculations may reach different stationary electronic branches. Magnetization and occupations diagnose response; no equality threshold proves branch identity.'}


def analyze_case(case, target_observation):
    case = Path(case).resolve()
    base = case.parent
    baseline_case = base / 'scientific-long-reference-006'
    plan = load(case / 'plan.json')
    require(plan['attempt_id'] == 'matched-constrained-dft-step-010', 'Exactly010 prospective experiment')
    scope = plan['scope']
    require(scope['DFT_calls'] == 1 and scope['GRACE_calls'] == 0 and scope['baseline_DFT_reruns'] == 0
            and scope['ionic_optimizer_calls'] == 0 and scope['requested_h_A_decimal'] == '0.001', 'Frozen single target scope')
    prospective = scope['prospective_energy_decision']
    require(prospective['EDIFF_is_mathematical_energy_error_bound'] is False
            and prospective['force_error_acceptance_threshold'] is None
            and prospective['Armijo_or_prediction_ratio_acceptance_threshold'] is None, 'Frozen honest energy decision')
    for name, expected in plan['files'].items():
        require(pin(case / name) == expected, 'Frozen target payload: ' + name)
    for name, expected in plan['local_files'].items():
        require(pin(REPO / name) == expected, 'Frozen local qualification: ' + name)
    refs = plan['reference_paths']
    geometry = load(REPO / refs['geometry_preparation_result'])
    independent = load(REPO / refs['geometry_independent_result'])
    require(geometry['passed'] is True and independent['passed'] is True, 'Main/independent target geometry qualified')
    for name in INPUT_NAMES:
        require({k: geometry['outputs'][name][k] for k in ('bytes', 'sha256')} == pin(case / 'input' / name), 'Qualified geometry output: ' + name)
    for name in ('POSCAR', 'atomic.data', 'mapping.json'):
        require({k: independent['outputs'][name][k] for k in ('bytes', 'sha256')} == pin(case / 'input' / name), 'Independent target input: ' + name)
    baseline_terminal, baseline_index = verify_collection(baseline_case)
    target_terminal, target_index = verify_collection(case)
    target_nonlive = verify_nonlive(target_observation, case / 'collection/terminal.json', receipt(case / 'plan.json')['sha256'])
    baseline_nonlive = verify_nonlive(baseline_case / 'observation-1791389164625366000.json',
        baseline_case / 'collection/terminal.json', receipt(baseline_case / 'plan.json')['sha256'])
    require(baseline_terminal['status'] == 'SEQUENCE_FAILED_PRESERVED' and baseline_terminal['physical_label'] is False,
            'Preserve original006 parser failure/false label without retroactive promotion')
    for phase in baseline_terminal['phases']:
        require(phase['owned_processes_after_cleanup'] == [] and phase['within_frozen_budget'] is True, 'Original006 actual phase budget/nonlive')
    budget = verify_target_budget(case, plan, target_terminal, target_index)
    baseline_qualified_path = REPO / refs['baseline_dft_qualification']
    target_qualified_path = case / 'collection/dft-check.json'
    baseline_qualified, target_qualified = load(baseline_qualified_path), load(target_qualified_path)
    parser, parser_receipt = get_reader(base)
    before = read_state(baseline_case, baseline_case / 'input', baseline_qualified, parser)
    after = read_state(case, case / 'input', target_qualified, parser)
    for name in ('INCAR', 'KPOINTS', 'PAW.spec.json'):
        require(pin(baseline_case / 'input' / name) == pin(case / 'input' / name), 'Same actual scientific controls: ' + name)
    engine_keys = ('program', 'version', 'subversion', 'platform')
    engine_before = {key: before['generator'][key] for key in engine_keys}
    engine_after = {key: after['generator'][key] for key in engine_keys}
    require(before['requested_XML_INCAR'] == after['requested_XML_INCAR']
            and engine_before == engine_after and before['species'] == after['species']
            and before['atomtypes'] == after['atomtypes'] and before['grid'] == after['grid']
            and before['occupations']['NBANDS_actual'] == after['occupations']['NBANDS_actual'],
            'Same operative requested controls, engine, PAW/species, actual grids and band count')
    for state in (before, after):
        require(state['map']['method']['cell_A'] == [[32, 0, 0], [0, 32, 0], [0, 0, 32]]
                and state['map']['method']['common_PBC'] == [True] * 3, 'Common32A TTT problem')
    changed, deltas = [], {}
    for a, b in zip(before['map']['rows'], after['map']['rows']):
        require(all(a[key] == b[key] for key in ('local_id', 'global_id', 'canonical_identity')), 'Original25 identity and material/order')
        d = [float_fraction(y) - float_fraction(x) for x, y in zip(a['common_local_xyz_A'], b['common_local_xyz_A'])]
        deltas[a['global_id']] = d
        if any(d):
            changed.append(a['global_id'])
    require(changed == [706276] and geometry['moved_global_ids'] == changed, 'One selected center moves; remaining24 exactly fixed')
    delta = deltas[706276]
    require(delta == [exact_saved(value) for value in geometry['actual_delta_A_exact']], 'Actual represented center chord agrees with qualified geometry')
    forces = force_comparison(before, after, delta)
    prediction = exact_saved(forces['center_first_order_prediction_eV_exact'])
    require(prediction == exact_saved(geometry['first_order_energy_prediction']['first_order_delta_E_actual_chord_eV_exact']),
            'Direct baseline XML center force reproduces frozen first-order prediction')
    old_energy, old_print = decimal_token(before['energy_tokens']['XML_e_fr_energy'])
    new_energy, new_print = decimal_token(after['energy_tokens']['XML_e_fr_energy'])
    require(before['energy_tokens']['XML_e_fr_energy'] == BASELINE_FREE_ENERGY_TOKEN, 'Existing qualified006 free-energy baseline; no rerun')
    difference, print_error = new_energy - old_energy, new_print + old_print
    lower, upper = difference - print_error, difference + print_error
    negative, resolved = difference < 0, upper < 0
    energy = {'definition': 'Target Gaussian finite-sigma free energy e_fr_energy minus existing006 e_fr_energy; not extrapolatedE0',
              'baseline_three_raw_free_energy_tokens': before['energy_tokens'], 'target_three_raw_free_energy_tokens': after['energy_tokens'],
              'observed_delta_free_energy_eV_exact': exact_record(difference),
              'decimal_print_only_delta_interval_eV_exact': [exact_record(lower), exact_record(upper)],
              'strict_observed_decimal_center_negative': negative, 'printing_resolved_decrease_upper_below_zero': resolved,
              'center_first_order_prediction_eV_exact': exact_record(prediction),
              'observed_minus_first_order_eV_exact': exact_record(difference - prediction),
              'observed_over_first_order_diagnostic': float(difference / prediction) if prediction else None,
              'Armijo_or_prediction_ratio_acceptance_threshold': None,
              'printing_envelope_is_physical_or_SCF_error_bound': False,
              'EDIFF_is_mathematical_energy_error_bound': False,
              'higher_order_error_bound_available': False}
    branch = branch_diagnostic(before, after)
    return {'status': 'PRINTING_RESOLVED_ONE_FINITE_STEP_DFT_FREE_ENERGY_DECREASE' if resolved else
                     ('OBSERVED_NEGATIVE_DELTA_PRINTING_SIGN_UNRESOLVED' if negative else 'ONE_FINITE_STEP_DFT_DECREASE_NOT_OBSERVED'),
            'analysis_readback_passed': True, 'attribution_and_original_DFT_qualification_passed': True,
            'prospective_observed_negative_criterion': negative, 'printing_resolved_finite_step_decrease': resolved,
            'finite_step_DFT_descent_qualified': resolved, 'physical_accuracy_accepted': False,
            'scope': prospective, 'energy': energy, 'forces': forces, 'electronic_branch_diagnostic': branch,
            'same_engine_identity': {'generator_identity_fields': list(engine_keys), 'baseline': engine_before,
                'target': engine_after, 'date_and_time_are_run_diagnostics_not_engine_identity': True},
            'geometry': {'moved_global_ids': changed, 'remaining_fixed_count': 24,
                'actual_delta_A_exact': [exact_record(d) for d in delta],
                'main_qualified_result': receipt(REPO / refs['geometry_preparation_result']),
                'independent_qualified_result': receipt(REPO / refs['geometry_independent_result']),
                'same25_identity_material_coordinate_readback_before': before['coordinate_readback'],
                'same25_identity_material_coordinate_readback_after': after['coordinate_readback']},
            'baseline_raw_state': before, 'target_raw_state': after,
            'actual_target_budget': budget, 'baseline_index': baseline_index, 'target_index': target_index,
            'actual_nonlive_observations': {'baseline': baseline_nonlive, 'target': target_nonlive},
            'source_and_qualification_receipts': {'analysis_source': receipt(Path(__file__)), 'raw_parsing_source': parser_receipt,
                'target_plan': receipt(case / 'plan.json'), 'baseline_existing_DFT_qualification': receipt(baseline_qualified_path),
                'target_existing_DFT_qualification': receipt(target_qualified_path)},
            'baseline_original_remote_false_label_preserved': True,
            'independent_reader_interface': {'state_fields': ['energy_tokens', 'forces', 'coordinate_readback', 'scf', 'magnetization', 'occupations', 'raw_receipts'],
                'decision_fields': ['analysis_readback_passed', 'prospective_observed_negative_criterion', 'printing_resolved_finite_step_decrease'],
                'exact_fraction_fields': 'numerator/denominator; approx is display only',
                'direct_raw_required': True, 'this_primary_reader_is_independent': False},
            'nonclaims': ['No built-in VASP ionic task, final ionic convergence or continuous path energy monotonicity.',
                          'No same electronic branch, spin ground state, SCF total-energy error theorem or physical model accuracy.',
                          'No transfer from this cropped25 TTT problem to the complete parent inventory.'],
            'remote_calls': 0, 'scientific_engine_calls': 0, 'coordinate_constructor_calls': 0,
            'baseline_check_dft_calls': 0, 'target_check_dft_calls': 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case', type=Path, default=HERE)
    ap.add_argument('--target-observation', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True, help='Fresh local analysis directory')
    args = ap.parse_args()
    require(not args.output.exists(), 'Preserve prior analysis; fresh output directory required')
    args.output.mkdir(parents=True)
    started_cpu, started_wall = time.process_time(), time.monotonic()
    result, error = None, None
    try:
        result = analyze_case(args.case, args.target_observation)
    except BaseException as exc:
        error = {'status': 'FINITE_STEP_ANALYSIS_FAILED_PRESERVED_NO_CREDIT',
                 'analysis_readback_passed': False, 'finite_step_DFT_descent_qualified': False,
                 'error_type': type(exc).__name__, 'error': str(exc), 'traceback': traceback.format_exc(),
                 'remote_calls': 0, 'scientific_engine_calls': 0}
    value = result if result is not None else error
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    require(len(payload) + 32768 <= CAPS['output_bytes'], 'Local output cap; preserve raw without partial claim')
    target = args.output / ('result.json' if result is not None else 'failure.json')
    target.write_bytes(payload)
    actual = {'CPU_seconds': time.process_time() - started_cpu, 'wall_seconds': time.monotonic() - started_wall,
              'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if __import__('sys').platform == 'darwin' else 1024),
              'output_bytes_before_receipt': len(payload)}
    checks = {'CPU': actual['CPU_seconds'] <= CAPS['CPU_seconds'], 'wall': actual['wall_seconds'] <= CAPS['wall_seconds'],
              'RSS': actual['peak_RSS_bytes'] <= CAPS['RSS_bytes'], 'output': len(payload) + 32768 <= CAPS['output_bytes']}
    if result is not None and not all(checks.values()):
        result['finite_step_DFT_descent_qualified'] = False
        result['status'] = 'ANALYSIS_OVER_LOCAL_BUDGET_NO_CREDIT'
        result['local_budget_checks'] = checks
        target.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n')
    execution = {'status': 'ACTUAL_LOCAL_FINITE_STEP_ANALYSIS' if result is not None and all(checks.values()) else 'ANALYSIS_FAILED_OR_OVER_LOCAL_BUDGET_NO_CREDIT',
                 'source': receipt(Path(__file__)), 'output': receipt(target), 'actual': actual, 'caps': CAPS,
                 'budget_checks': checks, 'remote_calls': 0, 'scientific_engine_calls': 0,
                 'finite_step_DFT_descent_qualified': result is not None and all(checks.values()) and result['finite_step_DFT_descent_qualified']}
    (args.output / 'execution-receipt.json').write_text(json.dumps(execution, sort_keys=True, indent=2, allow_nan=False) + '\n')
    print(json.dumps(execution, allow_nan=False))
    return 0 if result is not None and all(checks.values()) else 2


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CPU, (CAPS['CPU_seconds'], CAPS['CPU_seconds']))
    signal.alarm(CAPS['wall_seconds'])
    raise SystemExit(main())
