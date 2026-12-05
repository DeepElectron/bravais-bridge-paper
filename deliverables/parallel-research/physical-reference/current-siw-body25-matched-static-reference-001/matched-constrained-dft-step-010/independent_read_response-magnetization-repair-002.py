#!/usr/bin/env python3
"""Independent actual010 target readback and raw006 finite-step comparison.

Prepared before the target result; run only after root review and actual indexed
collection. No producer/analyzer/primary finite-step analysis imports or calls.
The raw scientific reader below is copied from the pinned006 independent reader
with the already observed NIONS/NKPTS/NBANDS Dimension-of-arrays layout.
A known failed target is attributed and costed without granting physical credit.
"""
import argparse
from decimal import Decimal
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import signal
import stat
import struct
import sys
import time
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'scientific-long-reference-006'
REPO = HERE.parents[4]
PLAN_SHA = '732410bbbe37af583322c760c13db4389dd36e70454c0597dace14def24e671b'
NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
LOCAL_CAP = {'CPU_seconds':30,'wall_seconds':120,'RSS_bytes':2147483648,'output_bytes':5000000}
CPU0, WALL0 = time.process_time(), time.monotonic()
REUSED_READER = {'path':str(BASE / 'independent_read_response.py'),'bytes':68313,
    'sha256':'2b63b45867cc2b596f263b0ba7d128c945ed29ad41f82a3cc6de29f5f1a28346'}
SUCCESS_STATUS = 'ONE_TARGET_DFT_STATIC_QUALIFIED_PENDING_LOCAL_FINITE_STEP_COMPARISON'

def demand(ok, message):
    if not ok:
        raise ValueError(message)

def number(token):
    value = float(str(token).replace("D", "E").replace("d", "e"))
    demand(math.isfinite(value), "Nonfinite raw number: " + str(token))
    return value

def interval(token):
    d = Decimal(str(token).replace("D", "E").replace("d", "e"))
    demand(d.is_finite(), "Nonfinite decimal print token")
    e = d.as_tuple().exponent
    unit = Q(10**e) if e >= 0 else Q(1, 10**-e)
    center = Q(d)
    return center - unit / 2, center + unit / 2

def overlap(first, second):
    a, b = interval(first), interval(second)
    return max(a[0], b[0]) <= min(a[1], b[1])

def exact(value):
    return {"numerator": value.numerator, "denominator": value.denominator,
            "approx": float(value)}

def bits(value):
    return struct.pack(">d", number(value))

def same_vector(first, second):
    return len(first) == len(second) and all(bits(a) == bits(b) for a, b in zip(first, second))

def arithmetic_agrees(first, second):
    a, b = number(first), number(second)
    return abs(a - b) <= 8 * max(math.ulp(a), math.ulp(b))

def receipt(path):
    info = path.lstat()
    demand(stat.S_ISREG(info.st_mode), "Regular file required: " + str(path))
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return {"bytes": info.st_size, "sha256": h.hexdigest()}

def read_json(path):
    return json.loads(path.read_text())

def inside(root, name):
    p = Path(name)
    demand(not p.is_absolute() and ".." not in p.parts and "\n" not in name,
           "Indexed relative path required")
    target = root / p
    demand(target.resolve().is_relative_to(root.resolve()) and not target.is_symlink(),
           "Indexed path leaves collection")
    return target

def named(element):
    return {n.get("name"): (n.text or "").strip() for n in element.iter()
            if n.tag in {"i", "v"} and n.get("name")}

def array(element, name):
    return [v.text.split() for v in element.findall("varray[@name='" + name + "']/v")]

def dft_raw(collection, rows, plan):
    folder = collection / "raw/dft"
    out_lines = (folder / "OUTCAR").read_text().splitlines()
    out = "\n".join(out_lines)
    for text in (out, (folder / "run.stdout").read_text()):
        demand(re.search(r"running\s+2\s+mpi-ranks,\s+with\s+1\s+threads/rank", text),
               "Actual independent two-MPI/one-thread banner readback missing")
    xml = ET.parse(folder / "vasprun.xml").getroot()
    calcs = xml.findall("calculation")
    demand(len(calcs) == 1, "Exactly one complete static XML calculation required")
    calc = calcs[0]
    parameters, incar = named(xml.find("parameters")), named(xml.find("incar"))
    for key in ("ENCUT", "GGA", "IVDW"):
        if key not in parameters and key in incar:
            parameters[key] = incar[key]
    targets = {"ENCUT": "520", "IALGO": "38", "EDIFF": "0.000001", "NELM": "80",
               "ISMEAR": "0", "SIGMA": "0.05", "ISPIN": "2", "ISYM": "0",
               "ISTART": "0", "ICHARG": "2", "AMIX": "0.2", "BMIX": "0.0001",
               "AMIX_MAG": "0.8", "BMIX_MAG": "0.0001", "IBRION": "-1",
               "NSW": "0", "ISIF": "2", "LORBIT": "11", "NWRITE": "2",
               "NELECT": "132", "NUPDOWN": "-1", "IVDW": "0"}
    for key, value in targets.items():
        demand(Decimal(parameters[key]) == Decimal(value), "Actual XML method differs: " + key)
    for key, desired in {"LASPH": "T", "LREAL": "F", "ADDGRID": "F", "LDIPOL": "F",
                         "LSORBIT": "F", "LNONCOLLINEAR": "F", "LDAU": "F",
                         "LWAVE": "F", "LCHARG": "F"}.items():
        demand(parameters[key] == desired, "Actual XML boolean differs: " + key)
    demand(parameters["GGA"] == "PE" and parameters["PREC"].lower().startswith("accura")
           and [number(t) for t in parameters["MAGMOM"].split()] == [0.] * 9 + [1.] * 16,
           "Actual functional/precision/spin seed differs")
    effective = out.split("Startparameter for this run:", 1)[1]
    echoes = {}
    for key in ["NIONS", "NKPTS", "ENCUT", "EDIFF", "NELM", "IALGO", "NSW", "IBRION",
                "NELECT", "NUPDOWN", "ISPIN", "ISMEAR", "SIGMA", "GGA", "IVDW", "NBANDS"]:
        if key in {"NIONS", "NKPTS", "NBANDS"}:
            dimensions = out.split("Dimension of arrays:", 1)[1].split("Startparameter for this run:", 1)[0]
            values = re.findall(r"\b" + key + r"\s*=\s*(\d+)\b", dimensions)
            demand(len(values) == 1, "Unique actual Dimension-of-arrays value: " + key)
            echoes[key] = values[0]
        else:
            m = re.search(r"(?<![A-Z_])" + key + r"\s*=\s*(\S+)", effective)
            demand(m is not None, "Actual OUTCAR echo absent: " + key)
            echoes[key] = m.group(1).rstrip(";")
        target = {"NIONS": "25", "NKPTS": "1"}.get(key, targets.get(key))
        if target is not None:
            demand(Decimal(echoes[key]) == Decimal(target), "Actual OUTCAR method differs: " + key)
    demand(echoes["GGA"] == "PE" and "gamma" in out_lines[0].lower(), "Actual PBE/Gamma build absent")
    species = [r.find("c").text.strip() for r in xml.findall("atominfo/array[@name='atoms']/set/rc")]
    types = [[c.text.strip() for c in r.findall("c")]
             for r in xml.findall("atominfo/array[@name='atomtypes']/set/rc")]
    demand(species == ["Si"] * 9 + ["W"] * 16
           and [(int(t[0]), t[1], Decimal(t[3])) for t in types] == [(9, "Si", Decimal(4)), (16, "W", Decimal(6))],
           "Actual ordered PAW atom/species/valence inventory differs")
    demand(all("PAW_PBE " + t[1] in t[4] for t in types), "Actual PAW functional identity differs")
    demand([[number(t) for t in v] for v in array(xml.find("kpoints"), "kpointlist")] == [[0., 0., 0.]]
           and [[number(t) for t in v] for v in array(xml.find("kpoints"), "weights")] == [[1.]],
           "Actual one-Gamma kpoint/weight differs")
    grid = {}
    for kind, pattern in [("ordinary", r"dimension x,y,z\s+NGX\s*="),
                          ("fine", r"dimension x,y,z\s+NGXF\s*="),
                          ("support", r"support\s+grid\s+NGXF\s*=")]:
        line = next(line for line in out_lines if re.search(pattern, line))
        grid[kind] = [int(t) for t in re.findall(r"=\s*(\d+)", line)]
        demand(len(grid[kind]) == 3 and all(t > 0 for t in grid[kind]), "Incomplete actual grid")
    demand(grid["support"] == grid["fine"]
           and grid["ordinary"] == [int(parameters["NG" + a]) for a in "XYZ"]
           and grid["fine"] == [int(parameters["NG" + a + "F"]) for a in "XYZ"],
           "Actual ADDGRIDfalse/grid readbacks differ")
    electronic, summaries = [], []
    for line in (folder / "OSZICAR").read_text().splitlines():
        m = re.match(r"\s*DAV:\s*(\d+)\s+(.*)", line)
        if m:
            tokens = m.group(2).split()
            demand(len(tokens) in {5, 6}, "Malformed actual Davidson row")
            [number(t) for t in tokens]
            electronic.append((int(m.group(1)), tokens))
        m = re.match(r"\s*(\d+)\s+F=\s*(" + NUM + ")", line)
        if m:
            summaries.append((int(m.group(1)), m.group(2)))
    xsteps = calc.findall("scstep")
    count = len(electronic)
    demand(1 <= count <= 80 and [i for i, _ in electronic] == list(range(1, count + 1))
           and len(xsteps) == count and len(summaries) == 1 and summaries[0][0] == 1,
           "Incomplete one-calculation SCF trace")
    pairs = [(int(a), int(b)) for a, b in re.findall(r"Iteration\s+(\d+)\(\s*(\d+)\)", out)]
    changes = re.findall(r"total energy-change \(2\. order\)\s*:\s*(" + NUM + r")\s*\(\s*(" + NUM + r")\s*\)", out)
    demand(pairs == [(1, n) for n in range(1, count + 1)] and len(changes) == count
           and out.count("aborting loop because EDIFF is reached") == 1
           and "General timing and accounting informations for this job" in out,
           "Actual SCF counts/EDIFF/normal timing differ")
    for (_, tokens), step, changed in zip(electronic, xsteps, changes):
        demand(overlap(tokens[0], named(step.find("energy"))["e_fr_energy"])
               and overlap(tokens[1], changed[0]) and overlap(tokens[2], changed[1]),
               "SCF raw energy or dual-change print intervals do not overlap")
    last_dual = [interval(t) for t in electronic[-1][1][1:3]]
    upper = [max(abs(a), abs(b)) for a, b in last_dual]
    demand(all(v < Q(1, 1_000_000) for v in upper), "Both actual changes must be strictly below EDIFF")
    final_energy = named(calc.find("energy"))["e_fr_energy"]
    toten = re.findall(r"free\s+energy\s+TOTEN\s*=\s*(" + NUM + ")", out)
    demand(toten and overlap(summaries[0][1], final_energy) and overlap(final_energy, toten[-1]),
           "Three final static free-energy print readbacks differ")
    number(final_energy)
    structure = calc.find("structure")
    cell, positions, forces = array(structure.find("crystal"), "basis"), array(structure, "positions"), array(calc, "forces")
    demand(len(cell) == 3 and len(positions) == len(forces) == 25
           and all(len(v) == 3 for v in cell + positions + forces), "Complete XML geometry/all75 forces required")
    for i in range(3):
        for j in range(3):
            lo, hi = interval(cell[i][j])
            demand(lo <= (32 if i == j else 0) <= hi, "Actual common-cell print differs")
    blocks = []
    for n, line in enumerate(out_lines):
        if "TOTAL-FORCE (eV/Angst)" in line:
            block = [line.split() for line in out_lines[n + 2:n + 27]]
            demand(len(block) == 25 and all(len(v) == 6 for v in block), "Incomplete OUTCAR force block")
            blocks.append(block)
    demand(len(blocks) == 1, "Exactly one OUTCAR raw force block required")
    readback = []
    for index, row in enumerate(rows):
        target = [Q.from_float(v) for v in row["common_local_xyz_A"]]
        frac_intervals = []
        for j, token in enumerate(positions[index]):
            lo, hi = interval(token)
            image = round(target[j] / 32 - (lo + hi) / 2)
            frac_intervals.append((lo + image, hi + image))
        for j in range(3):
            products = []
            for i in range(3):
                a, b = frac_intervals[i], interval(cell[i][j])
                possible = [x * y for x in a for y in b]
                products.append((min(possible), max(possible)))
            demand(sum(p[0] for p in products) <= target[j] <= sum(p[1] for p in products),
                   "XML source XYZ outside literal Cartesian print envelope")
            lo, hi = interval(blocks[0][index][j])
            image = round((target[j] - (lo + hi) / 2) / 32)
            demand(lo + image * 32 <= target[j] <= hi + image * 32,
                   "OUTCAR source XYZ outside literal print envelope")
            demand(overlap(forces[index][j], blocks[0][index][j + 3]), "Raw force print readbacks differ")
        readback.append({"local_id": row["local_id"], "global_id": row["global_id"],
                         "canonical_identity": row["canonical_identity"], "common_local_xyz_A": row["common_local_xyz_A"],
                         "force": [number(t) for t in forces[index]], "XML_force_tokens": forces[index],
                         "OUTCAR_XYZ_force_tokens": blocks[0][index], "XML_fractional_tokens": positions[index]})
    electron_trace = re.findall(r"number of electron\s+(" + NUM + r")\s+magnetization\s+(" + NUM + ")", out)
    demand(electron_trace, "Actual integrated-charge/M diagnostic absent")
    charge, moment = electron_trace[-1]
    number(charge); number(moment)
    bands = calc.findall("eigenvalues/array/set/set")
    nbands = int(parameters["NBANDS"])
    demand(len(bands) == 2 and [s.get("comment") for s in bands] == ["spin 1", "spin 2"],
           "Two collinear-spin band arrays required")
    sums, envelopes, top = [], [], []
    for spin in bands:
        points = spin.findall("set")
        demand(len(points) == 1 and points[0].get("comment") == "kpoint 1", "One-Gamma eigenvalue inventory differs")
        data = [r.text.split() for r in points[0].findall("r")]
        demand(len(data) == nbands and all(len(t) == 2 for t in data), "Actual NBANDS rows incomplete")
        occupied, halfunits = Q(0), Q(0)
        for eigen, occupation in data:
            number(eigen); number(occupation)
            lo, hi = interval(occupation)
            demand(hi >= 0 and lo <= 1, "Gaussian occupation outside printed unit interval")
            occupied += (lo + hi) / 2
            halfunits += (hi - lo) / 2
        lo, hi = interval(data[-1][1])
        demand(lo <= 0 <= hi, "Highest band does not print empty")
        top.append({"literal": data[-1][1], "upper_print_envelope": exact(max(abs(lo), abs(hi)))})
        sums.append(occupied); envelopes.append(halfunits)
    demand(abs(sum(sums) - 132) <= sum(envelopes), "Occupation electron sum disagrees beyond printed envelope")
    lo, hi = interval(moment)
    demand(lo - sum(envelopes) <= sums[0] - sums[1] <= hi + sum(envelopes),
           "Occupation and integrated total M differ beyond serialization envelope")
    return {"rows": readback, "method_XML": parameters, "method_OUTCAR": echoes, "grid": grid,
            "SCF_steps": count, "dual_change_upper_eV": [exact(v) for v in upper],
            "static_free_energy_tokens": [summaries[0][1], final_energy, toten[-1]],
            "SCF_last_energy_is_not_required_equal_to_ionic_F": True,
            "integrated_charge_diagnostic": {"literal": charge, "minus_NELECT_exact": exact(Q(Decimal(charge)) - 132),
                                            "not_an_exact_integer_serialization_gate": True},
            "total_M_literal": moment, "occupation_M_printed_exact": exact(sums[0] - sums[1]),
            "occupation_print_envelope": exact(sum(envelopes)), "highest_band_print_diagnostics": top,
            "serialization_envelopes_are_not_physical_tolerances": True}


def guard(output):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
    demand(time.process_time() - CPU0 < 30 and time.monotonic() - WALL0 < 120 and rss < LOCAL_CAP['RSS_bytes'],
           'Independent local CPU/wall/RSS cap')
    demand(sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) + 65536 < LOCAL_CAP['output_bytes'],
           'Independent local output cap')


def pin_expected(path, expected):
    actual = receipt(path)
    demand(actual == {k: expected[k] for k in ('bytes', 'sha256')}, 'Exact source pin: ' + str(path))
    return {'path': str(path.resolve()), **actual}


def transport(collection, observation, execution_observation):
    plan = read_json(HERE / 'plan.json')
    plan_pin = receipt(HERE / 'plan.json')
    demand(plan_pin == {'bytes':20162,'sha256':PLAN_SHA}, 'Frozen010 plan')
    demand(plan['scope']['DFT_calls'] == 1 and plan['scope']['GRACE_calls'] == 0 and
           plan['scope']['baseline_DFT_reruns'] == plan['scope']['ionic_optimizer_calls'] == 0,
           'Exactly one externally driven target, no baseline rerun or ionic optimizer')
    payload = {name: pin_expected(inside(HERE, name), pin) for name, pin in plan['files'].items()}
    local = {name: pin_expected(REPO / name, pin) for name, pin in plan['local_files'].items()}
    reused = pin_expected(Path(REUSED_READER['path']), REUSED_READER)
    terminal_path = collection / 'terminal.json'
    terminal_pin, terminal = receipt(terminal_path), read_json(terminal_path)
    obs = read_json(observation); dispatch = read_json(HERE / 'dispatch-receipt.json')
    remote_root = plan['destination']['private_root'] + '/' + plan['remote_suffix']
    demand(obs['terminal_exists'] is True and obs['verified_live_processes'] == [] and
           obs['plan_sha256'] == dispatch['plan_sha256'] == terminal['plan_sha256'] == PLAN_SHA and
           obs['remote_root'] == dispatch['remote_root'] == remote_root and
           obs['terminal_receipt'] == terminal_pin and obs['records']['response/terminal.json'] == terminal and
           (terminal['runner_PID'], terminal['runner_start_ticks']) == (dispatch['runner_PID'], dispatch['runner_start_ticks']),
           'Actual same-plan terminal, dispatch PID/start and nonlive observation')
    demand(terminal['retry_count'] == 0 and terminal['GRACE_engine_calls'] == terminal['ionic_optimizer_calls'] == 0 and
           terminal['finite_step_DFT_descent_qualified'] is False and terminal['paired_model_accuracy_observed'] is False,
           'Original terminal grants no finite-step or full-model accuracy decision')
    demand(terminal['budget'] == plan['budget'] and terminal['execution'] == plan['execution'] and
           terminal['resource_envelope'] == plan['resource_envelope'] and terminal['dft_stack_repair'] == plan['dft_stack_repair'] and
           terminal['baseline_and_geometry_pins'] == plan['qualification_pins'], 'Actual frozen execution, resource and reference scope')
    indexed = {}
    for name, wanted in terminal['response_payload_files'].items():
        demand(Path(name).name not in {'POTCAR','WAVECAR','CHGCAR','CHG'}, 'No private artifacts in indexed public response')
        actual = receipt(inside(collection, name)); demand(actual == wanted, 'Actual indexed public file ' + name)
        indexed[name] = actual
    names = {str(p.relative_to(collection)) for p in collection.rglob('*') if p.is_file()}
    demand(names == set(indexed) | {'terminal.json'}, 'Exact complete collection index')
    public_bytes = sum(v['bytes'] for v in indexed.values()) + terminal_pin['bytes']
    collected = read_json(HERE / 'collection-receipt.json')
    demand(collected['status'] == 'INDEXED_PUBLIC_RESPONSE_COLLECTED_VERIFIED' and
           collected['plan_sha256'] == PLAN_SHA and collected['terminal'] == terminal_pin and
           collected['files'] == len(indexed) + 1 and collected['bytes'] == public_bytes and
           terminal['final_public_logical_bytes_including_terminal'] == public_bytes, 'Actual collected/index byte accounting')
    for name, pin in terminal['input_receipts'].items():
        demand(pin == (plan_pin if name == 'control/plan.json' else plan['files'][name]), 'Actual frozen remote payload input pin')
    prior = plan['prior_009']
    prior_term = HERE.parent / 'force-dependency-environment-grace-009/collection/terminal.json'
    pin_expected(prior_term, prior['terminal']); prior_actual = read_json(prior_term)
    demand(prior_actual['within_frozen_budget'] is True and
           Decimal(prior_actual['cumulative_engine_and_cleanup_elapsed_seconds_decimal']) == Decimal(prior['cumulative_engine_and_cleanup_seconds_decimal']) and
           prior_actual['cumulative_remote_generated_bytes'] == prior['cumulative_remote_generated_bytes'] and
           prior_actual['cumulative_collected_public_bytes'] == prior['cumulative_collected_public_bytes'], 'Actual completed009 cumulative debit')
    phases = terminal['phases']
    demand(len(phases) <= 1 and all(p['phase'] == 'dft' for p in phases) and
           terminal['engine_calls'] == sum(p['engine_calls'] for p in phases) <= 1, 'At most the single targetDFT execution, no extra engine')
    current = sum((Decimal(str(p['engine_and_owned_group_cleanup_elapsed_seconds'])) for p in phases), Decimal(0))
    cumulative = Decimal(prior['cumulative_engine_and_cleanup_seconds_decimal']) + current
    demand(current == Decimal(terminal['total_engine_and_cleanup_elapsed_seconds_decimal']) and
           cumulative == Decimal(terminal['cumulative_engine_and_cleanup_elapsed_seconds_decimal']) and
           terminal['cumulative_remote_generated_bytes'] == prior['cumulative_remote_generated_bytes'] + terminal['final_generated_logical_bytes_including_terminal'] and
           terminal['cumulative_collected_public_bytes'] == prior['cumulative_collected_public_bytes'] + public_bytes,
           'Actual complete history Decimal time and logical/public byte debit')
    budget = {'current_time': current <= Decimal(plan['budget']['total_engine_and_cleanup_seconds']),
              'cumulative_time': cumulative <= Decimal(plan['full_history_caps']['engine_and_cleanup_seconds']),
              'current_public': public_bytes <= plan['budget']['collected_bytes'],
              'cumulative_public': terminal['cumulative_collected_public_bytes'] <= plan['full_history_caps']['collected_public_bytes'],
              'current_remote': terminal['final_generated_logical_bytes_including_terminal'] <= plan['budget']['remote_generated_bytes'],
              'cumulative_remote': terminal['cumulative_remote_generated_bytes'] <= plan['full_history_caps']['remote_generated_bytes'],
              'complete_public_raw': terminal['complete_public_DFT_raw_exposed'] is True}
    if phases:
        phase = phases[0]
        raw_phase = read_json(collection / 'raw/dft/phase-terminal.json')
        demand(all(phase.get(k) == v for k,v in raw_phase.items()) and
               set(phase)-set(raw_phase) <= {'raw_check_receipt','complete_public_raw_exposed'} and
               obs['records'].get('private-work/dft/phase-terminal.json',raw_phase) == raw_phase and
               phase['owned_processes_after_cleanup'] == [], 'Actual saved phase fields and completed owned cleanup')
        # run_dft saves its raw terminal before main adds the analysis receipt
        # and expose_dft records whether its public whitelist fit the cap.
        if 'raw_check_receipt' in phase:
            demand(phase['raw_check_receipt'] == receipt(collection/'dft-check.json'), 'Actual later-added raw-check byte pin')
        if 'complete_public_raw_exposed' in phase:
            demand(phase['complete_public_raw_exposed'] == terminal['complete_public_DFT_raw_exposed'], 'Actual later-added raw-exposure state')
        budget.update(phase_engine=Decimal(str(phase['engine_elapsed_seconds'])) <= Decimal(str(plan['budget']['dft_engine_seconds'])),
                      phase_total=Decimal(str(phase['engine_and_owned_group_cleanup_elapsed_seconds'])) <= Decimal(plan['budget']['dft_engine_and_cleanup_seconds']),
                      RSS=phase.get('maximum_owned_aggregate_RSS_bytes',0) < plan['resource_envelope']['owned_RSS_stop_bytes'],
                      available_memory=phase.get('minimum_effective_available_memory_bytes',0) >= plan['resource_envelope']['effective_available_memory_stop_bytes'])
    running = read_json(execution_observation)
    demand(running['plan_sha256'] == PLAN_SHA and running['remote_root'] == remote_root and
           running['records']['dispatch-receipt.json'] == dispatch, 'Separate actual running observation belongs to this dispatch')
    evidence = {'plan': {'path':str(HERE / 'plan.json'),**plan_pin}, 'payload':payload,
                'local_frozen_pins':local, 'reused_independent_reader_source':reused,
                'observation':{'path':str(observation.resolve()),**receipt(observation)},
                'execution_observation':{'path':str(execution_observation.resolve()),**receipt(execution_observation)},
                'dispatch':{'path':str(HERE / 'dispatch-receipt.json'),**receipt(HERE / 'dispatch-receipt.json')},
                'terminal':{'path':str(terminal_path.resolve()),**terminal_pin}, 'index':indexed,
                'public_bytes':public_bytes, 'budget_checks_independently_computed':budget,
                'cost':{'current_engine_and_cleanup_seconds_decimal':str(current),
                        'cumulative_engine_and_cleanup_seconds_decimal':str(cumulative),
                        'current_remote_generated_bytes_worker_recorded':terminal['final_generated_logical_bytes_including_terminal'],
                        'cumulative_remote_generated_bytes_worker_recorded':terminal['cumulative_remote_generated_bytes'],
                        'cumulative_public_bytes_independently_summed':terminal['cumulative_collected_public_bytes']},
                'remote_logical_count_limit':'Remote/private logical bytes are worker-recorded; complete public bytes and prior cumulative debit are independently recomputed.'}
    return plan, terminal, phases, running, evidence


def stack_and_runtime(collection, phase, terminal, plan, running):
    demand(phase['engine_calls'] == 1 and phase['engine_exit_code'] == 0 and phase['stop_reason'] is None and
           phase['status'] == 'ENGINE_EXITED_ZERO_PENDING_DFT_CHECK' and phase['retry_count'] == 0 and
           phase['within_frozen_budget'] is True and phase['execution'] == plan['execution'] and
           phase['maximum_observed_live_VASP_ranks'] == 2, 'Qualified actual oneDFT/two-rank/one-thread phase')
    demand(Decimal(0) <= Decimal(str(phase['engine_elapsed_seconds'])) <=
           Decimal(str(phase['engine_and_owned_group_cleanup_elapsed_seconds'])),
           'Actual nonnegative engine time contained in engine-plus-cleanup time')
    argv = [plan['runtime']['mpirun']['path'],'-np','2','--bind-to','none',plan['runtime']['vasp']['path']]
    demand(phase['engine_argv'] == argv, 'Actual frozen MPI command')
    for key in ('vasp','mpirun'):
        demand(terminal['runtime_receipts'][key] == plan['runtime'][key] == phase['runtime_receipts'][key], 'Actual executable runtime byte pin')
    for species in ('Si','W'):
        demand(terminal['runtime_receipts'][species] == plan['runtime']['potcars'][species] == phase['runtime_receipts']['potcars'][species], 'Actual PAW runtime byte pin')
    demand(phase['runtime_receipts']['combined_POTCAR'] == terminal['private_POTCAR_receipt'] and
           terminal['private_POTCAR_receipt']['bytes'] == 426874, 'Actual combined private Si/W PAW byte count')
    for name in ('POSCAR','INCAR','KPOINTS','mapping.json','atomic.data','PAW.spec.json'):
        demand(phase['input_receipts'][name] == plan['files']['input/' + name], 'Actual DFT original frozen input ' + name)
    for name in ('POSCAR','INCAR','KPOINTS'):
        demand(receipt(collection / 'raw/dft' / name) == plan['files']['input/' + name], 'Actual work-directory scientific input ' + name)
    child_path = collection / 'raw/dft/dft-stack-limit.json'
    child = read_json(child_path)
    demand(child == phase['child_DFT_stack_limit'] and receipt(child_path) == phase['child_DFT_stack_limit_receipt'] and
           child['child_PID'] == phase['engine_PID'] and child['before_soft_hard_bytes'][1] == -1 and
           child['after_soft_hard_bytes'] == [-1,-1] and child['global_or_user_configuration_changes'] == 0,
           'Actual child sets soft stack to existing hard only')
    captured = {(p['pid'],p['start_ticks']) for p in phase['captured_owned_PID_start_ticks']}
    sampled = phase['observed_owned_DFT_stack_limits']
    mpi = [r for r in sampled if r['comm'] in ('prterun','mpirun','orterun')]
    ranks = [r for r in sampled if r['comm'] in ('vasp_gam','vasp_std','vasp_ncl')]
    demand(len(mpi) == 1 and len(ranks) == 2 and len({(p['pid'],p['start_ticks']) for p in mpi+ranks}) == 3 and
           mpi[0]['pid'] == phase['engine_PID'] and
           all(r['soft_hard_bytes'] == [-1,-1] and (r['pid'],r['start_ticks']) in captured for r in mpi+ranks),
           'Actual MPI and exactly two distinct VASP rank stack samples bound to owned identities')
    live = running['records']['response/progress.json']['engine_processes']
    demand(all(any((r['pid'],r['start_ticks'],r['comm']) == (p['pid'],p['start_ticks'],p['comm']) for p in live) for r in mpi+ranks),
           'Actual two-rank/MPI stack identities match separate running observation')
    allowed = set(terminal['selected_cpu_affinity'])
    demand(len(allowed) == 8 and list(sorted(allowed)) == sorted(terminal['affinity_before_selection'])[:8] and
           all(set(p['affinity']) <= allowed for p in live), 'Actual owned execution confined to lowest8 permitted CPUs')
    return {'actual_child':child,'actual_MPI_and_two_rank_stack_samples':mpi+ranks,
            'separate_running_PID_start_records':live,'owned_cleanup_after':[],
            'root_cause_of_prior_SIGSEGV_not_proved':True}


def extended_raw_checks(collection, rows, parsed):
    folder = collection / 'raw/dft'
    demand((folder / 'run.stderr').stat().st_size == 0, 'Actual VASP stderr empty as qualified006')
    root = ET.parse(folder / 'vasprun.xml').getroot(); calc = root.find('calculation')
    inc = named(root.find('incar'))
    generator = named(root.find('generator'))
    demand(generator.get('program') == 'vasp' and generator.get('version') == '6.5.1' and
           'gamma-only' in generator.get('subversion','') and
           re.fullmatch(r'\d{4}\s+\d{2}\s+\d{2}',generator.get('date','')) is not None and
           re.fullmatch(r'\d{2}:\d{2}:\d{2}',generator.get('time','')) is not None,
           'Actual VASP6.5.1 Gamma generator/build/date/time readback')
    demand('NUPDOWN' not in inc and 'NELECT' not in inc and inc['ALGO'] == 'Normal', 'No fixed-M/charge override; original Normal protocol')
    snapshots = [root.find("structure[@name='initialpos']"),calc.find('structure'),root.find("structure[@name='finalpos']")]
    for structure in snapshots:
        demand(structure is not None, 'Actual initial/calculation/final structure present')
        basis, positions = array(structure.find('crystal'),'basis'), array(structure,'positions')
        demand(len(basis) == 3 and len(positions) == 25, 'All three raw structure inventories')
        demand([[Q(Decimal(t)) for t in row] for row in basis] == [[Q(32),0,0],[0,Q(32),0],[0,0,Q(32)]], 'Actual exact printed32A cell in all three structures')
        for i,row in enumerate(rows):
            for j in range(3):
                target = Q.from_float(row['common_local_xyz_A'][j]); lo,hi = interval(positions[i][j])
                demand(32*lo <= target <= 32*hi, 'Actual XYZ in each original XML position print envelope')
    osz = (folder / 'OSZICAR').read_text().splitlines(); stdout = (folder / 'run.stdout').read_text().splitlines()
    dav = [v.split() for v in osz if v.lstrip().startswith('DAV:')]
    demand(dav == [v.split() for v in stdout if v.lstrip().startswith('DAV:')], 'All actual stdout/OSZICAR SCF records identical')
    out = (folder / 'OUTCAR').read_text()
    dual = re.findall(r'total energy-change \(2\. order\)\s*:\s*(' + NUM + r')\s*\(\s*(' + NUM + r')\s*\)',out)
    demand(all(max(abs(lo),abs(hi)) < Q(1,1000000) for lo,hi in map(interval,dual[-1])), 'Both OUTCAR final changes strictly below1e-6 with print envelope')
    summaries = [v for v in osz if re.match(r'\s*1\s+F=',v)]
    demand(len(summaries) == 1, 'Single actual ionic static free-energy summary')
    mt = re.search(r'mag=\s*(' + NUM + ')',summaries[0]); demand(mt is not None, 'Actual OSZICAR total magnetization')
    mag_token = mt.group(1)
    sums, bands, alloccupations = [], [], []
    for spin in calc.findall('eigenvalues/array/set/set'):
        r = [v.text.split() for v in spin.find('set').findall('r')]
        demand(all(0 <= Q(Decimal(v[1])) <= 1 for v in r), 'All Gaussian occupation printed centers in[0,1]')
        sums.append(sum((Q(Decimal(v[1])) for v in r),Q(0)))
        bands.append(len(r)); alloccupations.append(r)
    printed_M = sums[0]-sums[1]; env = Q(parsed['occupation_print_envelope']['numerator'],parsed['occupation_print_envelope']['denominator'])
    lo,hi = interval(mag_token)
    demand(lo-env <= printed_M <= hi+env, 'Actual OSZICAR/occupation magnetization print envelopes agree')
    demand(len(bands) == 2 and bands[0] == bands[1] == int(parsed['method_XML']['NBANDS']) == int(parsed['method_OUTCAR']['NBANDS']), 'Actual XML and OUTCAR two-spin NBANDS')
    return {'generator_actual':generator,'generator_timestamp_is_recorded_not_forced_equal_to006':True,
            'all_three_XML_structure_positions_verified':True,'stdout_OSZICAR_all_DAV_rows_verified':True,
            'strict_final_OUTCAR_dual_EDIFF':True,'OSZICAR_total_M_token':mag_token,
            'occupation_electron_sum_exact':exact(sum(sums)), 'occupation_M_exact':exact(printed_M),
            'magnetization_diagnostics':{
                'unit':'mu_B',
                'last_iteration_integrated_M_token':parsed['total_M_literal'],
                'OSZICAR_recomputed_M_token':mag_token,
                'OSZICAR_minus_last_iteration_integrated_M_exact':exact(Q(Decimal(mag_token))-Q(Decimal(parsed['total_M_literal']))),
                'print_envelopes_overlap':overlap(mag_token,parsed['total_M_literal']),
                'equality_required':False,
                'official_algorithm_source':'https://vasp.at/forum/viewtopic.php?p=27009',
                'interpretation':'After SCF convergence VASP recomputes density from the wavefunctions; OSZICAR final M can differ from the last iteration integrated M. This diagnostic does not establish a common spin branch.'},
            'actual_NBANDS':bands[0],'two_spin_eigenvalue_occupation_tokens':alloccupations,
            'all_occupation_centers_in_unit_interval':True,'no_charge_or_fixed_M_override':True}


def compare_raw_states(baseline, target, oldrows, newrows, geometry):
    old_by = {r['global_id']:r for r in oldrows}
    new_by = {r['global_id']:r for r in newrows}
    demand(set(old_by) == set(new_by) and len(old_by) == 25, 'Same25 source IDs across finite step')
    delta, force_rows = {}, []
    for a,b,x,y in zip(oldrows,newrows,baseline['rows'],target['rows']):
        gid = a['global_id']
        demand(a['canonical_identity'] == b['canonical_identity'] == x['canonical_identity'] == y['canonical_identity'] and
               a['global_id'] == b['global_id'] == x['global_id'] == y['global_id'], 'All25 force identities on actual respective geometry')
        delta[gid] = [Q.from_float(v)-Q.from_float(w) for v,w in zip(b['common_local_xyz_A'],a['common_local_xyz_A'])]
        dforce = [Q(Decimal(v))-Q(Decimal(w)) for v,w in zip(y['XML_force_tokens'],x['XML_force_tokens'])]
        force_rows.append({'local_id':a['local_id'],'global_id':gid,'canonical_identity':a['canonical_identity'],
                           'baseline_XML_force_tokens':x['XML_force_tokens'],'target_XML_force_tokens':y['XML_force_tokens'],
                           'target_minus_baseline_force_eV_per_A_exact':list(map(exact,dforce)),
                           'baseline_common_XYZ_A':a['common_local_xyz_A'],'target_common_XYZ_A':b['common_local_xyz_A']})
    moved = [gid for gid,v in delta.items() if any(v)]
    demand(moved == [706276] and sum(abs(v) for v in delta[706276]) == Q(geometry['actual_L1_step_A_exact']['numerator'],geometry['actual_L1_step_A_exact']['denominator']), 'Sole actual geometry displacement from independently qualified inputs')
    center = next(r for r in baseline['rows'] if r['global_id'] == 706276)
    prediction = -sum(Q(Decimal(f))*d for f,d in zip(center['XML_force_tokens'],delta[706276]))
    claim = geometry['first_order_energy_prediction']['first_order_delta_E_actual_chord_eV_exact']
    demand(prediction == Q(claim['numerator'],claim['denominator']) < 0, 'Raw baseline F0dotdelta prediction independently reproduced')
    # dft_raw stores OSZICAR, XML e_fr_energy, OUTCAR TOTEN in that order.
    f0,f1 = baseline['static_free_energy_tokens'][1],target['static_free_energy_tokens'][1]
    difference = Q(Decimal(f1))-Q(Decimal(f0))
    zero,one = interval(f0),interval(f1)
    difference_interval = (one[0]-zero[1],one[1]-zero[0])
    return {'baseline_e_fr_energy_token':f0,'target_e_fr_energy_token':f1,
            'baseline_OSZICAR_XML_OUTCAR_F_tokens':baseline['static_free_energy_tokens'],
            'target_OSZICAR_XML_OUTCAR_F_tokens':target['static_free_energy_tokens'],
            'target_minus_baseline_e_fr_energy_eV_exact':exact(difference),
            'target_minus_baseline_XML_printing_envelope_eV_exact':[exact(v) for v in difference_interval],
            'observed_negative_decimal_center':difference < 0,
            'printing_resolved_decrease':difference_interval[1] < 0,
            'predicted_first_order_delta_E_eV_exact':exact(prediction),
            'actual_minus_predicted_eV_exact':exact(difference-prediction),
            'actual_over_prediction_ratio_diagnostic_exact':exact(difference/prediction),
            'ratio_or_Armijo_acceptance_threshold':None,'EDIFF_is_energy_error_bound':False,
            'printing_envelope_is_physical_or_SCF_error_bound':False,
            'same_ground_or_metastable_electronic_branch_claim':False,
            'baseline_total_M_token':baseline['total_M_literal'],'target_total_M_token':target['total_M_literal'],
            'integrated_M_difference_exact':exact(Q(Decimal(target['total_M_literal']))-Q(Decimal(baseline['total_M_literal']))),
            'all25_force_rows':force_rows,'raw_force_components_compared':75}


def failed_target_readback(collection, terminal, phases, evidence):
    raw = collection / 'raw/dft'
    files = {name:receipt(raw/name) for name in ('OUTCAR','OSZICAR','vasprun.xml','run.stdout','run.stderr') if (raw/name).is_file()}
    out = (raw/'OUTCAR').read_text(errors='replace') if (raw/'OUTCAR').is_file() else ''
    stdout = (raw/'run.stdout').read_text(errors='replace') if (raw/'run.stdout').is_file() else ''
    dav = [line.split() for line in stdout.splitlines() if line.lstrip().startswith('DAV:')]
    failure = read_json(collection/'failure.json') if (collection/'failure.json').exists() else None
    return {'passed':True,'readback_verified':True,'status':'ACTUAL_TARGET_FAILURE_ATTRIBUTED_NO_FINITE_STEP_PHYSICAL_DECISION',
            'target_scientifically_qualified':False,'physical_label':False,'finite_step_comparison':None,
            'actual_terminal_status':terminal['status'],'actual_terminal_error':terminal.get('error'),
            'actual_failure':failure,'actual_phase_records':phases,'transport_and_cost':evidence,
            'raw_presence_and_receipts':files,'actual_stdout_DAV_record_count':len(dav),
            'actual_OUTCAR_iteration_headers':re.findall(r'Iteration\s+(\d+)\(\s*(\d+)\)',out),
            'actual_OUTCAR_force_block_headers':out.count('TOTAL-FORCE (eV/Angst)'),
            'new_remote_operations':0,'new_engine_calls':0,'producer_or_analyzer_imports_or_calls':0,
            'four_layers':{
                'construction_accuracy':{'observed_evidence':'Previously independently qualified one-center input remains byte pinned.','status':'FROZEN_LOCAL_CANDIDATE_PRESERVED','largest_unknown':'Actual target geometry force label unavailable.','next_action':'Retain exact prepared candidate and actual failure.'},
                'numerical_executability':{'observed_evidence':'Actual returned failure, partial raw presence, nonlive terminal and consumed costs read directly.','status':'TARGET_FAILED_NO_QUALIFIED_RESPONSE','largest_unknown':'Recorded runtime/SCF failure cause or remaining convergence.','next_action':'Use actual failure to choose the next specifically authorised experiment.'},
                'physical_credibility':{'observed_evidence':'No physical finite-step result granted.','status':'UNQUALIFIED_TARGET','largest_unknown':'DFT free-energy response and75 forces at target.','next_action':'Do not compare partial or unqualified energies as a finite-step decision.'},
                'decision_usability':{'observed_evidence':'Exact indexed failure payload and actual cumulative debit preserved.','status':'ATTRIBUTABLE_FAILURE_ONLY','largest_unknown':'A supported descent decision remains unavailable.','next_action':'Report failure and costs without manufacturing a physical outcome.'}}}


def main(args):
    output = args.output.resolve(); demand(not output.exists(), 'Fresh independent response output destination')
    output.mkdir(mode=0o700)
    plan,terminal,phases,running,evidence = transport(args.collection.resolve(),args.observation.resolve(),args.execution_observation.resolve())
    guard(output)
    if terminal['status'] != SUCCESS_STATUS or terminal['physical_label'] is not True:
        demand(terminal['physical_label'] is False, 'Failed target must preserve absent physical credit')
        result = failed_target_readback(args.collection,terminal,phases,evidence)
    else:
        demand(len(phases) == 1 and terminal['engine_calls'] == 1 and terminal['within_frozen_budget'] is True and
               all(evidence['budget_checks_independently_computed'].values()), 'Actual qualified single target within all current/history caps')
        actual_stack = stack_and_runtime(args.collection,phases[0],terminal,plan,running)
        newmap,oldmap = read_json(HERE/'input/mapping.json'),read_json(BASE/'input/mapping.json')
        newrows,oldrows = newmap['rows'],oldmap['rows']
        for name in ('INCAR','KPOINTS','PAW.spec.json'):
            demand((HERE/'input'/name).read_bytes() == (BASE/'input'/name).read_bytes(), 'Exactly same006 controls ' + name)
        proof = read_json(HERE/'preparation-001/result.json'); independent = read_json(HERE/'independent-preparation-001/result.json')
        demand(proof['passed'] and independent['passed'] and all(receipt(HERE/'input'/name) == {k:independent['outputs'][name][k] for k in ('bytes','sha256')} for name in ('POSCAR','atomic.data','mapping.json')), 'Actual target uses independently qualified geometry bytes')
        baseline_qualification = read_json(BASE/'local-outcar-header-repair-001/dft-check-repaired.json')
        existing_independent = read_json(BASE/'independent-failed-readback-001.json')
        demand(baseline_qualification['passed'] and baseline_qualification['physical_label'] and existing_independent['readback_verified'] and existing_independent['local_repaired_DFT_only_reference_cross_verified'], 'Existing006 independent physical reference preserved')
        target = dft_raw(args.collection,newrows,plan); target_extra = extended_raw_checks(args.collection,newrows,target)
        guard(output)
        baseline = dft_raw(BASE/'collection',oldrows,read_json(BASE/'plan.json'))
        baseline_extra = extended_raw_checks(BASE/'collection',oldrows,baseline)
        comparison = compare_raw_states(baseline,target,oldrows,newrows,proof)
        result = {'passed':True,'readback_verified':True,'status':'INDEPENDENT_RAW_TARGET_DFT_AND_ONE_CONSTRAINED_FINITE_STEP_VERIFIED',
                  'target_scientifically_qualified':True,'physical_label':True,
                  'transport_and_cost':evidence,'actual_owned_MPI_stack_and_two_rank_execution':actual_stack,
                  'baseline_raw_readback':baseline,'baseline_additional_raw_readback':baseline_extra,
                  'target_raw_readback':target,'target_additional_raw_readback':target_extra,
                  'finite_step_comparison':comparison,'new_remote_operations':0,'new_engine_calls':0,
                  'producer_or_analyzer_imports_or_calls':0,'full_parent_DFT_transfer_claim':False,
                  'reader_reuse':{'source':REUSED_READER,'functions_copied':['number','interval','overlap','exact','bits','same_vector','arithmetic_agrees','receipt','read_json','inside','named','array','dft_raw'],
                                 'raw_reader_change':'Read unique NIONS/NKPTS/NBANDS in Dimension of arrays before Startparameter; scientific thresholds unchanged. Additional original006 strict checks applied directly to raw.'},
                  'four_layers':{
                      'construction_accuracy':{'observed_evidence':'Actual target input byte pins and25 Cartesian coordinates verified against initial/calculation/final XML and OUTCAR.','status':'ONE_CENTER_STEP_GEOMETRY_PRESERVED','largest_unknown':'Conditional CAD/process intent and finite25 boundary.','next_action':'Retain exact candidate provenance for any future experiment.'},
                      'numerical_executability':{'observed_evidence':'Single2-rank1-thread DFT, actual stack samples, strict dual EDIFF and75 finite forces; actual nonlive and costs verified.','status':'ONE_TARGET_DFT_QUALIFIED','largest_unknown':'No ionic trajectory or convergence basin evidence.','next_action':'Interpret this sole measured target within its fixed protocol.'},
                      'physical_credibility':{'observed_evidence':'Raw006/010 electronic free-energy difference, print envelopes,75 force changes and M/occupation diagnostics independently read.','status':'ONE_FINITE_DOMAIN_STEP_OBSERVED','largest_unknown':'Spin-branch continuity, higher-order and finite-domain systematic error.','next_action':'Report measured sign and diagnostics without claiming ground state or full-parent transfer.'},
                      'decision_usability':{'observed_evidence':'Attributable raw index and exact finite-step arithmetic with explicit observed-negative and print-resolved predicates.','status':'SCOPED_FINITE_STEP_DECISION_AVAILABLE','largest_unknown':'No general convergence or material reliability conclusion.','next_action':'Use only the declared25/32A fixed-protocol decision and preserve rejects.'}}}
    guard(output)
    result['local_actual_before_serialization'] = {'CPU_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0}
    new_json = (json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    with (output/'result.json').open('xb') as stream:
        stream.write(new_json)
    guard(output)
    return result,output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observation',type=Path,required=True,help='Actual final same-plan nonlive observation JSON')
    parser.add_argument('--execution-observation',type=Path,default=HERE/'observation-1791446733629582000.json',help='Existing same-dispatch running MPI/two-rank observation')
    parser.add_argument('--collection',type=Path,default=HERE/'collection')
    parser.add_argument('--output',type=Path,default=HERE/'independent-response-001')
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CPU,(30,31)); signal.alarm(120)
    result = None
    try:
        result,output = main(args)
        status = 'INDEPENDENT_ACTUAL_RESPONSE_READBACK_COMPLETED'
    except Exception as error:
        status = 'INDEPENDENT_ACTUAL_RESPONSE_READBACK_FAILED_PRESERVED'
        output = args.output.resolve(); output.mkdir(mode=0o700,exist_ok=True)
        if not (output/'failure.json').exists():
            with (output/'failure.json').open('x') as stream:
                json.dump({'status':status,'error':repr(error),'new_remote_operations':0,'new_engine_calls':0},stream,sort_keys=True)
                stream.write('\n')
    actual = {'CPU_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,
              'RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
              'output_bytes_before_receipt':sum(p.stat().st_size for p in output.rglob('*') if p.is_file())}
    summary = {'passed':result is not None,'status':status,'actual':actual,'local_caps':LOCAL_CAP,
               'source':{'path':str(Path(__file__).resolve()),**receipt(Path(__file__).resolve())},
               'new_remote_operations':0,'new_engine_calls':0}
    if result is not None:
        summary['result'] = {'path':str(output/'result.json'),**receipt(output/'result.json')}
    with (output/'execution-receipt.json').open('x') as stream:
        json.dump(summary,stream,sort_keys=True,separators=(',',':'),allow_nan=False);stream.write('\n')
    print(json.dumps(summary,sort_keys=True))
    sys.exit(0 if result is not None else 1)
