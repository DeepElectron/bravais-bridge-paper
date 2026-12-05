#!/usr/bin/env python3
"""One newly qualified Body25 target static DFT call; no GRACE or baseline rerun.

This source grants no authority. ROOT stages a separately approved fresh packet.
Raw failures remain; no automatic scientific retry or ionic optimizer is supplied.
"""
import argparse
import csv
from decimal import Decimal
import hashlib
import importlib.util
import json
import math
import re
import os
from pathlib import Path
import signal
import shutil
import stat
import subprocess
import sys
import time
import traceback

ATTEMPT_ID = "matched-constrained-dft-step-010"
REMOTE_SUFFIX = "current_siw_body25_matched_static_reference_v1/attempt-001/matched-constrained-dft-step-010"
BUDGET = {"collected_bytes": 12000000, "dft_engine_and_cleanup_seconds": 25920, "dft_engine_seconds": 25918.5, "remote_generated_bytes": 150000000, "total_engine_and_cleanup_seconds": 25920}
EXECUTION = {"mpi_ranks": 2, "omp_threads": 1, "cpu_selection": "lowest-eight-allowed-affinity", "mpi_bind_to": "none"}
RESOURCES = {"owned_RSS_stop_bytes": 34359738368, "effective_available_memory_stop_bytes": 25769803776}
FULL_HISTORY_CAPS = {"engine_and_cleanup_seconds": 46800, "remote_generated_bytes": 200000000, "collected_public_bytes": 20000000}
PRIOR = {'remote_suffix': 'current_siw_body25_matched_static_reference_v1/attempt-001/force-dependency-environment-grace-009', 'plan': {'bytes': 15913, 'sha256': '479f66a65e211181bdbed37027c23df7d9fa01d1a21afa0c683c4dc4f768bbae'}, 'terminal': {'bytes': 8825, 'sha256': 'dc0e377d57e979f57674bf5875b377904f21ca6666961602adbc32ba20005876'}, 'cumulative_engine_and_cleanup_seconds_decimal': '20734.3169090785085808', 'cumulative_remote_generated_bytes': 13771918, 'cumulative_collected_public_bytes': 4046903}
STACK_REPAIR = {'scope': 'Owned DFT exec child and its MPI/VASP descendants only', 'operation': 'Set RLIMIT_STACK soft to its existing hard value; hard remains unchanged', 'expected_hard_bytes': -1, 'observed_candidate_soft_hard_bytes': [8388608, -1], 'observed_candidate_receipt': {'local_path': 'deliverables/parallel-research/physical-reference/current-siw-body25-matched-static-reference-001/initialization-memory-repair-003/runtime-limit-observation-001.json', 'bytes': 4346, 'sha256': '725e3052647cc2e17717d4cc4b365b7b08d1dc69abc10bc260fde953d00f0872'}, 'actual_child_receipt': 'dft-stack-limit.json', 'actual_MPI_and_VASP_proc_limits_required': True, 'global_or_user_configuration_changes': 0, 'GRACE_spawn_stack_change': False, 'root_cause_proven': False, 'primary_support_url': 'https://vasp.at/forum/viewtopic.php?p=23274'}
KNOWN_RUNTIME = {'vasp': (19657192, '4c3ffca22a5475566df849b06ee9253a29fae05cc4c47d01a35ae110752c9fc5'), 'mpirun': (190592, 'c181f8588baf67bca84ed23683ab56a710ec8819d3e1fc4d148abc56504f39d1'), 'Si': (196046, '2a6df1c19701e5d97aaa59e5470b14653ddbd76935b76dacdd8792eb2eba252c'), 'W': (230828, '48c6d4bde5b0c3f7de7fe76a535852300c7192477ab749b014aa60c5f8bd0709')}
INPUT_NAMES = ("POSCAR", "INCAR", "KPOINTS", "PAW.spec.json", "mapping.json", "atomic.data")
DFT_PUBLIC = ("POSCAR", "INCAR", "KPOINTS", "OUTCAR", "OSZICAR", "CONTCAR", "vasprun.xml", "run.stdout", "run.stderr", "phase-terminal.json", "dft-stack-limit.json")
OUTPUT_STOP = BUDGET["remote_generated_bytes"] - 10000000
PUBLIC_RESERVE = 500000


def require(ok, message):
    if not ok:
        raise ValueError(message)



def receipt(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode), "Regular file required: " + str(path))
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return {"bytes": info.st_size, "sha256": h.hexdigest()}



def save(path, value, replace=False):
    payload = (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    if replace:
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as handle:
            handle.write(payload)
        os.replace(temporary, path)
    else:
        with path.open("xb") as handle:
            handle.write(payload)



def logical_bytes(root):
    # Count every regular path, including staged files, private POTCAR and public
    # copies. Do not deduplicate inodes, delete, or compress to alter accounting.
    return sum(p.lstat().st_size for p in root.rglob("*")
               if stat.S_ISREG(p.lstat().st_mode))



def relative(root, name):
    p = Path(name)
    require(not p.is_absolute() and ".." not in p.parts and
            "\n" not in name and "\r" not in name, "Relative frozen payload path")
    q = root / p
    require(not q.is_symlink() and q.resolve().is_relative_to(root), "Payload escapes root")
    return q



def process_table():
    table = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.getuid():
                continue
            fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
            pid = int(p.name)
            table[pid] = {"pid": pid, "ppid": int(fields[1]), "pgid": int(fields[2]),
                          "start_ticks": int(fields[19]), "state": fields[0],
                          "comm": (p / "comm").read_text().strip(),
                          "RSS_bytes": int(fields[21]) * os.sysconf("SC_PAGE_SIZE"),
                          "affinity": sorted(os.sched_getaffinity(pid))}
        except (OSError, ValueError, IndexError):
            pass
    return table



def owned_observation(leader, work, captured):
    table = process_table()
    ids = {leader}
    while True:
        added = {pid for pid, v in table.items() if v["ppid"] in ids or v["pgid"] == leader}
        if added <= ids:
            break
        ids |= added
    for pid, v in table.items():
        if v["comm"] not in ("vasp_std", "vasp_gam", "vasp_ncl"):
            continue
        try:
            if (Path("/proc") / str(pid) / "cwd").resolve() == work:
                ids.add(pid)
        except OSError:
            pass
    for pid in ids:
        if pid in table:
            captured[pid] = table[pid]["start_ticks"]
    return [v for pid, v in table.items()
            if captured.get(pid) == v["start_ticks"] and v["state"] != "Z"]



def stop_owned(proc, work, captured, sig, actions):
    if proc is None:
        return
    live = owned_observation(proc.pid, work, captured)
    for item in live:
        try:
            os.kill(item["pid"], sig)
            actions.append({"pid": item["pid"], "start_ticks": item["start_ticks"],
                            "signal": int(sig), "at_epoch": time.time()})
        except ProcessLookupError:
            pass
    # All processes considered here are this invocation's descendants/new PGID;
    # no other account or unrelated task is selected or signalled.
    if live:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass



def clean_owned(proc, work, captured, deadline, actions):
    if proc is None:
        return []
    proc.poll()
    stop_owned(proc, work, captured, signal.SIGTERM, actions)
    end = min(deadline, time.monotonic() + 0.5)
    while time.monotonic() < end and owned_observation(proc.pid, work, captured):
        time.sleep(min(0.025, max(0, end - time.monotonic())))
        proc.poll()
    stop_owned(proc, work, captured, signal.SIGKILL, actions)
    try:
        proc.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        pass
    return owned_observation(proc.pid, work, captured)



def available_memory():
    values = {line.split(":", 1)[0]: int(line.split()[1]) * 1024
              for line in Path("/proc/meminfo").read_text().splitlines()
              if line.startswith(("MemAvailable:", "MemTotal:"))}
    effective = values["MemAvailable"]
    groups, quota = [], None
    entries = [line.split(":", 2) for line in Path("/proc/self/cgroup").read_text().splitlines()]
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        a, b = left.split(), right.split()
        if b[0] in ("cgroup", "cgroup2"):
            mounts.append((b[0], a[3], a[4], b[2].split(",")))
    for _, controllers, location in entries:
        wanted = "cgroup2" if controllers == "" else "cgroup"
        controller_set = set(controllers.split(","))
        for kind, mount_root, mount_point, options in mounts:
            if kind != wanted or (kind == "cgroup" and "memory" not in controller_set):
                continue
            if kind == "cgroup" and "memory" not in options:
                continue
            rel = os.path.relpath(location, mount_root)
            require(not rel.startswith(".."), "Cgroup location outside its visible mount")
            mount = Path(mount_point)
            base = mount / rel
            while True:
                if kind == "cgroup2":
                    cap_path, current_path = base / "memory.max", base / "memory.current"
                else:
                    cap_path, current_path = base / "memory.limit_in_bytes", base / "memory.usage_in_bytes"
                if cap_path.exists():
                    cap_text = cap_path.read_text().strip()
                    current = int(current_path.read_text())
                    cap = None if cap_text == "max" else int(cap_text)
                    headroom = None if cap is None else max(0, cap - current)
                    if headroom is not None:
                        effective = min(effective, headroom)
                    item = {"path": str(base), "version": 2 if kind == "cgroup2" else 1,
                            "memory_limit_bytes": cap, "memory_current_bytes": current,
                            "headroom_bytes": headroom}
                    if kind == "cgroup2" and (base / "cpu.max").exists():
                        cpu = (base / "cpu.max").read_text().split()
                        item["cpu_max"] = cpu
                        if cpu[0] != "max":
                            q = int(cpu[0]) / int(cpu[1])
                            quota = q if quota is None else min(quota, q)
                    groups.append(item)
                if base == mount:
                    break
                base = base.parent
    return {**values, "effective_available_memory_bytes": effective,
            "cgroup_observations": groups, "minimum_observed_cpu_quota_ranks": quota,
            "snapshot_not_reservation": True, "memory_fit_guaranteed": False}



def resources(root, processes, enforce=True):
    memory = available_memory()
    runner = process_table().get(os.getpid())
    rss = sum(p["RSS_bytes"] for p in processes) + (runner["RSS_bytes"] if runner else 0)
    require(runner is not None, "Runner RSS observation missing")
    amount = logical_bytes(root)
    disk = os.statvfs(root)
    free = disk.f_bavail * disk.f_frsize
    value = {**memory, "owned_aggregate_RSS_bytes": rss, "generated_logical_bytes": amount,
             "free_disk_bytes": free}
    errors = []
    if rss >= RESOURCES["owned_RSS_stop_bytes"]:
        errors.append("Owned aggregate RSS reached32GiB")
    if memory["effective_available_memory_bytes"] < RESOURCES["effective_available_memory_stop_bytes"]:
        errors.append("Effective available memory below24GiB; snapshot is not a reservation")
    quota = memory["minimum_observed_cpu_quota_ranks"]
    if quota is not None and quota < 2:
        errors.append("Observed cgroup CPU quota below2 single-thread MPI ranks")
    if amount >= OUTPUT_STOP:
        errors.append("Generated logical output reached remaining-budget stop")
    if free < BUDGET["remote_generated_bytes"] - amount:
        errors.append("Insufficient disk for remaining frozen logical envelope")
    value["guard_errors"] = errors
    if enforce:
        require(not errors, "; ".join(errors))
    return value



def spawn(argv, work, env, out, err, affinity=None, dft_stack_receipt=None):
    # Child-only limits and affinity before immediate exec; GRACE default unchanged.
    code = ("import os,resource,sys,json; cpus=json.loads(sys.argv[1]); "
            "os.sched_setaffinity(0,cpus) if cpus else None; "
            "resource.setrlimit(resource.RLIMIT_CORE,(0,0)); "
            f"resource.setrlimit(resource.RLIMIT_FSIZE,({OUTPUT_STOP},{OUTPUT_STOP})); ")
    arguments = [json.dumps(affinity or [])]
    if dft_stack_receipt is None:
        code += "os.execvpe(sys.argv[2],sys.argv[2:],os.environ)"
    else:
        code += ("before=resource.getrlimit(resource.RLIMIT_STACK); "
                 "assert before[1] == -1, 'Observed DFT stack hard limit changed'; "
                 "resource.setrlimit(resource.RLIMIT_STACK,(before[1],before[1])); "
                 "after=resource.getrlimit(resource.RLIMIT_STACK); "
                 "record={'child_PID':os.getpid(),'before_soft_hard_bytes':list(before),"
                 "'after_soft_hard_bytes':list(after),'global_or_user_configuration_changes':0}; "
                 "f=open(sys.argv[2],'x'); json.dump(record,f,sort_keys=True,allow_nan=False); "
                 "f.close(); os.execvpe(sys.argv[3],sys.argv[3:],os.environ)")
        arguments.append(str(dft_stack_receipt))
    return subprocess.Popen([sys.executable, "-I", "-B", "-c", code,
                             *arguments, *argv], cwd=work, env=env,
                            stdout=out, stderr=err, start_new_session=True)



def observe_dft_stack_limits(executing, record):
    rows = record.setdefault("observed_owned_DFT_stack_limits", [])
    for v in executing:
        proc = Path("/proc") / str(v["pid"])
        try:
            limits = (proc / "limits").read_text()
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue  # It has ended before the read; no fabricated observation.
        if int(fields[19]) != v["start_ticks"]:
            continue
        match = re.search(r"^Max stack size\s+(\S+)\s+(\S+)\s+bytes[ \t]*$", limits, re.M)
        require(match is not None, "Actual owned DFT stack limit missing")
        pair = [-1 if x == "unlimited" else int(x) for x in match.groups()]
        value = {k: v[k] for k in ("pid", "start_ticks", "comm")}
        value["soft_hard_bytes"] = pair
        if value not in rows:
            rows.append(value)
        require(pair == [-1, -1], "Owned MPI/VASP stack did not inherit existing hard limit")



def runtime_check(plan):
    observed = {}
    for name in ("vasp", "mpirun", "Si", "W"):
        expected = plan["runtime"]["potcars"][name] if name in ("Si", "W") else plan["runtime"][name]
        path = Path(expected["path"])
        require(path.is_absolute(), "Runtime path must be frozen absolute")
        actual = receipt(path)
        known = dict(zip(("bytes", "sha256"), KNOWN_RUNTIME[name]))
        require(actual == {k: expected[k] for k in ("bytes", "sha256")} == known,
                "Observed runtime/PAW does not match frozen identity: " + name)
        if name in ("vasp", "mpirun"):
            require(os.access(path, os.X_OK), "Runtime is not executable: " + name)
        observed[name] = {"path": str(path), **actual}
    return observed



def check_phase_budget(record, resources_after):
    record["within_frozen_budget"] = (
        record["engine_and_owned_group_cleanup_elapsed_seconds"] <= record["phase_budget_seconds"]
        and record["engine_elapsed_seconds"] <= record["engine_timeout_seconds"]
        and record.get("maximum_owned_aggregate_RSS_bytes", 0) < RESOURCES["owned_RSS_stop_bytes"]
        and record.get("minimum_effective_available_memory_bytes", 0) >= RESOURCES["effective_available_memory_stop_bytes"]
        and resources_after["generated_logical_bytes"] <= BUDGET["remote_generated_bytes"])



def run_dft(root, plan, state, cpus):
    work = root / "private-work/dft"
    work.mkdir(parents=True)
    for name in ("POSCAR", "INCAR", "KPOINTS"):
        shutil.copyfile(root / "input" / name, work / name)
    with (work / "POTCAR").open("xb") as out:
        for species in ("Si", "W"):
            with Path(plan["runtime"]["potcars"][species]["path"]).open("rb") as inp:
                for block in iter(lambda: inp.read(1 << 20), b""):
                    out.write(block)
    require((work / "POTCAR").stat().st_size == 426874, "Si/W combined private PAW byte count")
    state["private_POTCAR_receipt"] = receipt(work / "POTCAR")
    state["private_POTCAR_relative_path"] = "private-work/dft/POTCAR"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    mpi = Path(plan["runtime"]["mpirun"]["path"])
    env["PATH"] = str(mpi.parent) + os.pathsep + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = str(mpi.parent.parent / "lib") + (
        os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    argv = [str(mpi), "-np", "2", "--bind-to", "none", plan["runtime"]["vasp"]["path"]]
    record = phase_record("dft", BUDGET["dft_engine_seconds"], BUDGET["dft_engine_and_cleanup_seconds"])
    record["execution"] = EXECUTION
    record.update(engine_argv=argv, selected_affinity=cpus, resources_before_phase=resources(root, []),
                  runtime_receipts={"vasp": state["runtime_receipts"]["vasp"],
                                    "mpirun": state["runtime_receipts"]["mpirun"],
                                    "potcars": {sp: state["runtime_receipts"][sp] for sp in ("Si", "W")},
                                    "combined_POTCAR": state["private_POTCAR_receipt"]},
                  input_receipts={name: state["input_receipts"]["input/" + name] for name in INPUT_NAMES})
    captured, proc, phase_start = {}, None, None
    try:
        with (work / "run.stdout").open("xb") as out, (work / "run.stderr").open("xb") as err:
            phase_start = time.monotonic()
            proc = spawn(argv, work, env, out, err, cpus, work / "dft-stack-limit.json")
            record.update(engine_calls=1, engine_PID=proc.pid, status="ENGINE_RUNNING")
            deadline = phase_start + BUDGET["dft_engine_and_cleanup_seconds"]
            while proc.poll() is None:
                now = time.monotonic()
                live = owned_observation(proc.pid, work, captured)
                executing = [v for v in live if v["comm"] in
                             ("vasp_std", "vasp_gam", "vasp_ncl", "mpirun", "orterun", "prterun", "orted", "prted")]
                # The very short Python exec wrapper sets affinity before MPI.
                # Its pre-exec inherited affinity is not an MPI execution sample.
                require(all(set(v["affinity"]) <= set(cpus) for v in executing), "DFT owned MPI process escaped selected affinity")
                record["observed_owned_execution_affinities"] = [
                    {k: v[k] for k in ("pid", "start_ticks", "comm", "affinity")} for v in executing]
                observe_dft_stack_limits(executing, record)
                ranks = sum(v["comm"] in ("vasp_std", "vasp_gam", "vasp_ncl") for v in executing)
                require(ranks <= 2, "DFT observed more than two MPI ranks")
                record["maximum_observed_live_VASP_ranks"] = max(record.get("maximum_observed_live_VASP_ranks", 0), ranks)
                sample = resources(root, live, enforce=False)
                update_sample(record, sample)
                progress(root, state, record, live, sample, now - phase_start)
                require(not sample["guard_errors"], "; ".join(sample["guard_errors"]))
                require(now < phase_start + BUDGET["dft_engine_seconds"], "DFT remaining engine-time limit")
                time.sleep(0.1)
            record["engine_exit_code"] = proc.returncode
            record["engine_elapsed_seconds"] = time.monotonic() - phase_start
            require(proc.returncode == 0, "DFT engine exited nonzero")
            banner = (work / "run.stdout").read_text(errors="strict")
            require(re.search(r"running\s+2\s+mpi-ranks,\s+with\s+1\s+threads/rank", banner),
                    "Actual two-MPI/one-thread banner required")
            child = json.loads((work / "dft-stack-limit.json").read_text())
            require(child["child_PID"] == proc.pid and child["before_soft_hard_bytes"][1] == -1
                    and child["after_soft_hard_bytes"] == [-1, -1]
                    and child["global_or_user_configuration_changes"] == 0, "Actual DFT child stack change")
            observed = record.get("observed_owned_DFT_stack_limits", [])
            require(any(v["comm"] in ("mpirun", "orterun", "prterun") for v in observed)
                    and any(v["comm"] in ("vasp_std", "vasp_gam", "vasp_ncl") for v in observed),
                    "Actual MPI and VASP inherited stack observations required")
            record["status"] = "ENGINE_EXITED_ZERO_PENDING_DFT_CHECK"
    except BaseException as error:
        if proc is not None and phase_start is not None and record["engine_exit_code"] is None:
            record["engine_elapsed_seconds"] = time.monotonic() - phase_start
            record["engine_exit_code"] = proc.poll()
        phase_error(record, error)
    finally:
        handlers = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGTERM, signal.SIGINT)}
        if phase_start is not None:
            record["owned_processes_after_cleanup"] = clean_owned(proc, work, captured, phase_start + BUDGET["dft_engine_and_cleanup_seconds"], record["cleanup_actions"])
            record["engine_and_owned_group_cleanup_elapsed_seconds"] = time.monotonic() - phase_start
        record["captured_owned_PID_start_ticks"] = [{"pid": pid, "start_ticks": tick} for pid, tick in sorted(captured.items())]
        try:
            after = resources(root, record["owned_processes_after_cleanup"], enforce=False)
            update_sample(record, after)
            check_phase_budget(record, after)
            require(not after["guard_errors"], "; ".join(after["guard_errors"]))
        except BaseException as error:
            phase_error(record, error)
        if record["owned_processes_after_cleanup"] or not record["within_frozen_budget"]:
            record.update(status="PHASE_FAILED_PRESERVED", stop_reason="OWNED_CLEANUP_OR_FROZEN_BUDGET", physical_label=False)
        if (work / "dft-stack-limit.json").is_file():
            record["child_DFT_stack_limit"] = json.loads((work / "dft-stack-limit.json").read_text())
            record["child_DFT_stack_limit_receipt"] = receipt(work / "dft-stack-limit.json")
        save(work / "phase-terminal.json", record)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    return work, record



def phase_record(name, timeout, budget):
    return {"phase": name, "status": "PREPARING", "engine_calls": 0, "engine_exit_code": None,
            "engine_elapsed_seconds": 0.0, "engine_and_owned_group_cleanup_elapsed_seconds": 0.0,
            "engine_timeout_seconds": timeout, "phase_budget_seconds": budget,
            "within_frozen_budget": False, "physical_label": False, "retry_count": 0,
            "stop_reason": None, "owned_processes_after_cleanup": [], "cleanup_actions": []}



def phase_error(record, error):
    record.update(status="PHASE_FAILED_PRESERVED", error_type=type(error).__name__,
                  error=str(error), traceback=traceback.format_exc(), physical_label=False)
    if record["stop_reason"] is None:
        record["stop_reason"] = str(error)



def update_sample(record, value):
    record["maximum_owned_aggregate_RSS_bytes"] = max(record.get("maximum_owned_aggregate_RSS_bytes", 0), value["owned_aggregate_RSS_bytes"])
    record["minimum_effective_available_memory_bytes"] = min(record.get("minimum_effective_available_memory_bytes", value["effective_available_memory_bytes"]), value["effective_available_memory_bytes"])
    record["maximum_generated_logical_bytes"] = max(record.get("maximum_generated_logical_bytes", 0), value["generated_logical_bytes"])



def progress(root, state, record, live, sample, elapsed):
    value = {**state, "status": "ENGINE_RUNNING", "current_phase": record["phase"],
             "current_elapsed_seconds": elapsed, "engine_processes": live,
             "current_resource_snapshot": sample, "last_observed_epoch": time.time()}
    save(root / "response/progress.json", value, replace=True)



def expose_dft(root, work, record):
    public = root / "response/raw/dft"
    public.mkdir()
    complete = True
    retained = {}
    for name in DFT_PUBLIC:
        path = work / name
        if not path.is_file():
            continue
        item = receipt(path)
        if logical_bytes(root / "response") + item["bytes"] + PUBLIC_RESERVE <= BUDGET["collected_bytes"] and logical_bytes(root) + item["bytes"] < BUDGET["remote_generated_bytes"]:
            shutil.copyfile(path, public / name)
        else:
            complete = False
            retained[name] = {"remote_relative_path": str(path.relative_to(root)), **item,
                              "retained_remote": True, "not_collected": True}
    if retained:
        save(public / "retained-remote.json", retained)
    record["complete_public_raw_exposed"] = complete
    return complete


def verify_existing_reference(root, plan):
    require(plan["prior_009"] == PRIOR, "Latest completed cumulative debit differs")
    require(plan["full_history_caps"] == FULL_HISTORY_CAPS, "Original total caps differ")
    require(Decimal(PRIOR["cumulative_engine_and_cleanup_seconds_decimal"])
            + Decimal(BUDGET["total_engine_and_cleanup_seconds"]) <= FULL_HISTORY_CAPS["engine_and_cleanup_seconds"]
            and PRIOR["cumulative_remote_generated_bytes"] + BUDGET["remote_generated_bytes"] <= FULL_HISTORY_CAPS["remote_generated_bytes"]
            and PRIOR["cumulative_collected_public_bytes"] + BUDGET["collected_bytes"] <= FULL_HISTORY_CAPS["collected_public_bytes"],
            "New target exceeds remaining original envelope")
    handles, workdirs, verified = {}, set(), []
    for reference in plan["completed_remote_references"]:
        old = Path(plan["destination"]["private_root"]) / reference["remote_suffix"]
        require(old != root and old.parent == root.parent, "Completed sibling reference destination")
        require(receipt(old / "control/plan.json") == reference["plan"]
                and receipt(old / "response/terminal.json") == reference["terminal"],
                "Completed reference plan/terminal changed")
        terminal = json.loads((old / "response/terminal.json").read_text())
        if reference["remote_suffix"] == PRIOR["remote_suffix"]:
            require(reference["plan"] == PRIOR["plan"] and reference["terminal"] == PRIOR["terminal"]
                    and terminal["within_frozen_budget"] is True
                    and str(terminal["cumulative_engine_and_cleanup_elapsed_seconds_decimal"])
                    == PRIOR["cumulative_engine_and_cleanup_seconds_decimal"]
                    and terminal["cumulative_remote_generated_bytes"] == PRIOR["cumulative_remote_generated_bytes"]
                    and terminal["cumulative_collected_public_bytes"] == PRIOR["cumulative_collected_public_bytes"],
                    "Actual009 complete budget debit")
        handles[terminal["runner_PID"]] = terminal["runner_start_ticks"]
        workdirs.add(old)
        for phase in terminal.get("phases", []):
            require(phase.get("owned_processes_after_cleanup") == [], "Completed reference owned cleanup")
            handles.update({v["pid"]: v["start_ticks"] for v in phase.get("captured_owned_PID_start_ticks", [])})
        for relative_name, pin in reference["phase_terminals"].items():
            require(receipt(relative(old, relative_name)) == pin, "Completed phase terminal changed")
        workdirs.update(old / name for name in ("private-work/dft", "response/raw/grace"))
        verified.append({"remote_suffix": reference["remote_suffix"], "terminal": reference["terminal"]})
    require(any(v["remote_suffix"] == PRIOR["remote_suffix"] for v in verified), "Latest009 reference required")
    for pid, value in process_table().items():
        if value["state"] == "Z":
            continue
        require(handles.get(pid) != value["start_ticks"], "Prior owned process still live")
        try:
            cwd = (Path("/proc") / str(pid) / "cwd").resolve()
        except OSError:
            continue
        require(cwd not in workdirs, "Prior task cwd process still live")
    return {"references": verified, "prior_verified_live_processes": [], "latest_cumulative_debit": PRIOR}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--plan-sha256", required=True)
    ap.add_argument("--execute-once", action="store_true")
    args = ap.parse_args()
    require(args.execute_once, "Explicit --execute-once required; source grants no authority")
    os.umask(0o077)
    root = args.run_root
    require(root.is_absolute() and not root.is_symlink(), "Dedicated absolute run root")
    root = root.resolve(strict=True)
    planfile = root / "control/plan.json"
    require(receipt(planfile)["sha256"] == args.plan_sha256, "Frozen plan SHA mismatch")
    plan = json.loads(planfile.read_text())
    require(root == Path(plan["destination"]["private_root"]) / REMOTE_SUFFIX
            and plan["attempt_id"] == ATTEMPT_ID and plan["remote_suffix"] == REMOTE_SUFFIX,
            "Frozen new target identity/destination")
    require(plan["budget"] == BUDGET and plan["execution"] == EXECUTION
            and plan["resource_envelope"] == RESOURCES and plan["dft_stack_repair"] == STACK_REPAIR,
            "Frozen resource/scientific budget differs")
    require(Path(__file__).resolve() == root / "control/run_remote_once.py", "Staged worker identity")
    expected_names = {"input/" + name for name in INPUT_NAMES} | {
        "control/run_remote_once.py", "control/analyze_static.py"}
    require(set(plan["files"]) == expected_names, "Exactly one DFT target payload; no GRACE deck")
    input_receipts = {"control/plan.json": receipt(planfile)}
    for name, wanted in plan["files"].items():
        observed = receipt(relative(root, name))
        require(observed == wanted, "Frozen staged file mismatch: " + name)
        input_receipts[name] = observed
    prior_verified = verify_existing_reference(root, plan)
    for name in ("PRELAUNCH_ATTEMPT", "response", "private-work"):
        require(not (root / name).exists(), "Preserve previous attempt; never execute twice")
    save(root / "PRELAUNCH_ATTEMPT", {"plan_sha256": args.plan_sha256, "started_epoch": time.time(), "automatic_retries": 0})
    (root / "response/raw").mkdir(parents=True, mode=0o700)
    state = {"attempt_id": ATTEMPT_ID, "plan_sha256": args.plan_sha256, "status": "PREFLIGHT",
             "runner_PID": os.getpid(), "runner_start_ticks": process_table()[os.getpid()]["start_ticks"],
             "started_epoch": time.time(), "engine_calls": 0, "phases": [], "retry_count": 0,
             "input_receipts": input_receipts, "physical_label": False,
             "paired_model_error": False, "paired_model_accuracy_observed": False,
             "finite_step_DFT_descent_qualified": False, "ionic_optimizer_calls": 0, "GRACE_engine_calls": 0,
             "atom_count": 25, "composition": {"Si": 9, "W": 16}, "budget": BUDGET,
             "prior_reference_verified": prior_verified, "execution": EXECUTION,
             "resource_envelope": RESOURCES, "dft_stack_repair": STACK_REPAIR,
             "baseline_and_geometry_pins": plan["qualification_pins"],
             "excluded_from_pull": ["POTCAR", "WAVECAR", "CHGCAR", "CHG"],
             "scope": "One target25 static32A TTT neutral/free-M spin-PBE response; finite-step comparison requires separately qualified006 baseline and local analysis; no parent transfer or built-in ionic task"}
    dft_qualified, public_complete, exit_code = False, True, 2

    def interrupted(signum, _frame):
        raise InterruptedError("Runner received signal " + str(signum))

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        runtime = runtime_check(plan)
        state["runtime_receipts"] = runtime
        spec = json.loads((root / "input/PAW.spec.json").read_text())
        require(spec["species_order"] == ["Si", "W"], "PAW species ordering")
        for row in spec["POTCAR_materials"]:
            require({k: row[k] for k in ("path", "bytes", "sha256")} == runtime[row["element"]],
                    "Prepared PAW differs from frozen runtime")
        cpus = sorted(os.sched_getaffinity(0))[:8]
        require(len(cpus) == 8, "At least8 CPUs in actual affinity required")
        state["affinity_before_selection"] = sorted(os.sched_getaffinity(0))
        state["selected_cpu_affinity"] = cpus
        state["current_resource_snapshot"] = resources(root, [])
        analyzer_spec = importlib.util.spec_from_file_location("body25_target_static_analysis", root / "control/analyze_static.py")
        analysis = importlib.util.module_from_spec(analyzer_spec)
        analyzer_spec.loader.exec_module(analysis)
        work, dft = run_dft(root, plan, state, cpus)
        state["phases"].append(dft)
        state["engine_calls"] += dft["engine_calls"]
        require(dft["status"] == "ENGINE_EXITED_ZERO_PENDING_DFT_CHECK" and dft["within_frozen_budget"],
                "Target DFT engine/resource/budget did not qualify")
        check = analysis.check_dft(work, root / "input")
        save(root / "response/dft-check.json", check)
        dft_qualified = check.get("passed") is True and check.get("physical_label") is True and not check.get("errors", [])
        dft["raw_check_receipt"] = receipt(root / "response/dft-check.json")
        public_complete = expose_dft(root, work, dft)
        state["dft_raw_check_passed"] = dft_qualified
        require(dft_qualified, "Target DFT actual-method/SCF/25-force check failed")
        require(public_complete, "Complete target raw whitelist does not fit collection cap; raw retained")
        resources(root, [])
        state["status"] = "ONE_TARGET_DFT_STATIC_QUALIFIED_PENDING_LOCAL_FINITE_STEP_COMPARISON"
        exit_code = 0
    except BaseException as error:
        state.update(status="TARGET_DFT_FAILED_PRESERVED", error_type=type(error).__name__,
                     error=str(error), traceback=traceback.format_exc())
        save(root / "response/failure.json", {"error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc()})
        work = root / "private-work/dft"
        if work.exists() and not (root / "response/raw/dft").exists():
            public_complete = expose_dft(root, work, state["phases"][0] if state["phases"] else {})
    finally:
        state["total_engine_and_cleanup_elapsed_seconds_decimal"] = str(sum(
            (Decimal(str(p["engine_and_owned_group_cleanup_elapsed_seconds"])) for p in state["phases"]), Decimal(0)))
        state["total_engine_and_cleanup_elapsed_seconds"] = float(state["total_engine_and_cleanup_elapsed_seconds_decimal"])
        state["cumulative_engine_and_cleanup_elapsed_seconds_decimal"] = str(
            Decimal(PRIOR["cumulative_engine_and_cleanup_seconds_decimal"]) + Decimal(state["total_engine_and_cleanup_elapsed_seconds_decimal"]))
        state["finished_epoch"] = time.time()
        state["generated_logical_bytes_before_terminal"] = logical_bytes(root)
        state["public_payload_bytes_before_terminal"] = logical_bytes(root / "response")
        state["complete_public_DFT_raw_exposed"] = public_complete
        state["response_payload_files"] = {str(p.relative_to(root / "response")): receipt(p)
            for p in sorted((root / "response").rglob("*")) if p.is_file()}
        whitelist = {"dft-check.json", "failure.json", "progress.json"} | {
            "raw/dft/" + name for name in DFT_PUBLIC + ("retained-remote.json",)}
        require(set(state["response_payload_files"]) <= whitelist, "Unlisted/private public response")
        state["within_frozen_budget"] = (
            Decimal(state["total_engine_and_cleanup_elapsed_seconds_decimal"]) <= Decimal(BUDGET["total_engine_and_cleanup_seconds"])
            and Decimal(state["cumulative_engine_and_cleanup_elapsed_seconds_decimal"]) <= FULL_HISTORY_CAPS["engine_and_cleanup_seconds"]
            and all(p["within_frozen_budget"] for p in state["phases"])
            and state["generated_logical_bytes_before_terminal"] <= BUDGET["remote_generated_bytes"]
            and state["public_payload_bytes_before_terminal"] <= BUDGET["collected_bytes"] and public_complete)
        state["physical_label"] = dft_qualified and state["within_frozen_budget"]
        for _ in range(3):
            n = len((json.dumps(state, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode())
            logical, public = logical_bytes(root) + n, logical_bytes(root / "response") + n
            state["final_generated_logical_bytes_including_terminal"] = logical
            state["final_public_logical_bytes_including_terminal"] = public
            state["cumulative_remote_generated_bytes"] = PRIOR["cumulative_remote_generated_bytes"] + logical
            state["cumulative_collected_public_bytes"] = PRIOR["cumulative_collected_public_bytes"] + public
            if (logical > BUDGET["remote_generated_bytes"] or public > BUDGET["collected_bytes"]
                    or state["cumulative_remote_generated_bytes"] > FULL_HISTORY_CAPS["remote_generated_bytes"]
                    or state["cumulative_collected_public_bytes"] > FULL_HISTORY_CAPS["collected_public_bytes"]
                    or not state["within_frozen_budget"]):
                state.update(status="BUDGET_OR_PUBLIC_RAW_FAILED_PRESERVED_NO_LABEL", within_frozen_budget=False, physical_label=False)
                exit_code = 2
        save(root / "response/terminal.json", state)
    print(json.dumps({k: state[k] for k in ("status", "engine_calls", "physical_label", "finite_step_DFT_descent_qualified")}, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())


