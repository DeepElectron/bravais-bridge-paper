#!/usr/bin/env python3
"""One detached single-inventory R2 CG execution; no scientific retries or remote analysis."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time
import traceback

LIMIT = 6_000_000_000
GUARD = 5_900_000_000
PUBLIC_LIMIT = 600_000_000
WALL = 43200.0
ENGINE_WALL = 43195.0
# Multi-GB retained SHA indexing must fit the SAME total wall budget.
FINALIZE_RESERVE = 120.0
PUBLIC_PATHS = frozenset(('progress.json', 'raw/initial.raw', 'raw/final.optim',
    'raw/final.raw', 'raw/r2.log', 'raw/bootstrap-lammps.log', 'raw/run.stdout',
    'raw/run.stderr', 'raw/resources.jsonl'))
CASES = {
    'body': {'count': 726752, 'data': (47983964, '6fe618f13cf9974e65f933a017bb52f3e7f1bbc528656d50afb17064348b0d05'),
             'deck': (1732, '1f448338f3aba78bc57677b1365b0ccdf4b59177fe4503556d68809276215e33')},
    'contact': {'count': 730651, 'data': (48242242, 'e408feb686c6201fa60abdedb6effea3b73e0a5a691cd8d7a146cfac7b061f30'),
                'deck': (1741, 'a5ef8cd1503a8ec6c6cf194253c9cb3404db21ad3e5a749d6a66a45908c191cf')},
}
GIB = 1024**3
EXPECTED = {
    'binary': (122054928, '7dbb1393d73572411399481e18b0728d21f9f0e6168f0931166e85511ca9bc25'),
    'model': (441377086, '10d390ebb8d4ee36bd9ea3df268327dbb92de598fabcec40d0e6a93085422916'),
}


def receipt(path, deadline=None):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('Whole budget reached while indexing; artifact preserved, SHA incomplete')
            h.update(block)
    return dict(bytes=path.stat().st_size, sha256=h.hexdigest())


def write_progress(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def proc(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=int(pid), pgid=int(fields[2]), sid=int(fields[3]),
            start_ticks=int(fields[19]), rss_bytes=int(fields[21])*os.sysconf('SC_PAGE_SIZE'),
            cpu_seconds=(int(fields[11])+int(fields[12]))/os.sysconf('SC_CLK_TCK'))
    except (FileNotFoundError, ProcessLookupError):
        return None


def group_stats(engine):
    members = []
    if engine is not None:
        for entry in Path('/proc').iterdir():
            if entry.name.isdigit():
                item = proc(entry.name)
                if item and item['pgid'] == engine.pid and item['sid'] == engine.pid:
                    members.append(item)
    own = proc(os.getpid())
    return dict(engine_members=members, owned_rss_bytes=sum(p['rss_bytes'] for p in members)+(own['rss_bytes'] if own else 0),
                engine_cpu_seconds=sum(p['cpu_seconds'] for p in members))


def available_memory():
    line = next(line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    return int(line.split()[1])*1024


def gpu_memory(timeout):
    result = subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=index,memory.free',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=timeout, check=True)
    index, free = result.stdout.strip().split(',')
    if int(index.strip()) != 0:
        raise RuntimeError('GPU0 query identity differs')
    return int(free.strip())


def total_bytes(root):
    current = sum(path.stat().st_size for path in root.rglob('*') if path.is_file())
    # The failed Contact input is preserved and charged to the SAME 6GB budget.
    if root.name == 'attempt-003-contact':
        for name in ('attempt-001-contact', 'attempt-002-contact'):
            prior = root.parent/name
            current += sum(path.stat().st_size for path in prior.rglob('*') if path.is_file())
    return current


def stop_owned(engine, deadline, actions):
    if engine is None:
        return
    engine.poll()
    leader = proc(engine.pid)
    if leader and leader['start_ticks'] != engine.r1_start_ticks:
        raise RuntimeError('Owned engine PID identity changed; refusing a signal')
    if not group_stats(engine)['engine_members']:
        engine.poll()
        return
    actions.append(dict(signal='SIGTERM', pgid=engine.pid, epoch=time.time()))
    try:
        os.killpg(engine.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    term_deadline = min(deadline-0.25, time.monotonic()+3.5)
    while time.monotonic() < term_deadline:
        engine.poll()
        if not group_stats(engine)['engine_members']:
            break
        time.sleep(0.05)
    if group_stats(engine)['engine_members']:
        actions.append(dict(signal='SIGKILL', pgid=engine.pid, epoch=time.time()))
        try:
            os.killpg(engine.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    engine.wait(timeout=max(0.01, deadline-time.monotonic()))


def interrupted(signum, _frame):
    raise RuntimeError('Worker received '+signal.Signals(signum).name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'binary', 'model'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--owner', choices=tuple(CASES), required=True)
    args = parser.parse_args()
    if not all(path.is_absolute() for path in (args.root, args.binary, args.model)):
        raise ValueError('Absolute root/binary/model paths required')
    root = args.root
    attempt = {'body': 'attempt-002-body', 'contact': 'attempt-003-contact'}[args.owner]
    if root.name != attempt:
        raise ValueError('The single owner destination differs from the declared R2 case')
    expected = dict(EXPECTED, data=CASES[args.owner]['data'], deck=CASES[args.owner]['deck'])
    response, raw, retained = root/'response', root/'response/raw', root/'retained'
    # Exclusive creation is also the one-launch claim; never remove it on failure.
    response.mkdir(exist_ok=False)
    raw.mkdir()
    retained.mkdir(exist_ok=False)
    started, cpu_started = time.monotonic(), time.process_time()
    deadline = started+WALL
    runner = proc(os.getpid())
    result = dict(owner=args.owner, atom_count=CASES[args.owner]['count'], fixed_atom_count=0,
        status='PREPARING', runner_pid=os.getpid(), runner_start_ticks=runner['start_ticks'],
        engine_pid=None, engine_start_ticks=None, engine_calls=0, returned_engine_calls=0, engine_exit_code=None,
        started_epoch=time.time(), stop_reason=None, input_receipts={}, cleanup_actions=[],
        budget=dict(engine_seconds=ENGINE_WALL, whole_seconds=WALL, owned_cleanup_seconds_max=5,
            root_bytes_max=LIMIT, root_bytes_guard=GUARD, public_collected_bytes_max=PUBLIC_LIMIT,
            finalization_reserve_seconds=FINALIZE_RESERVE, owned_rss_bytes_max=32*GIB,
            available_memory_bytes_min=24*GIB, gpu0_entry_free_MiB_min=None,
            gpu0_runtime_free_MiB_min=1024),
        numerical_convergence_credit='PENDING_LOCAL_RAW_FORCE_READBACK', physical_credit='NONE',
        scientific_retry_count=0, remote_analysis_calls=0)
    engine = None
    engine_started = None
    engine_finished = None
    streams = []
    max_rss, max_engine_cpu, minimum_available, minimum_gpu = 0, 0.0, None, None
    resources = None
    exit_code = 2
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, interrupted)
    signal.setitimer(signal.ITIMER_REAL, WALL-5)
    try:
        write_progress(response/'progress.json', result)
        paths = dict(data=root/'input'/(args.owner+'-endpoint.atomic.data'), deck=root/('in_relax-'+args.owner+'.lmp'),
                     binary=args.binary, model=args.model)
        for name, path in paths.items():
            actual = receipt(path)
            result['input_receipts'][name] = dict(path=str(path), **actual)
            if (actual['bytes'], actual['sha256']) != expected[name]:
                raise ValueError('Current pinned '+name+' differs')
        if args.owner == 'contact':
            prior_expected = {
                'attempt-001-contact': {'input/failed-transfer-partial-001.data': dict(bytes=8814592,
                    sha256='9ac669020ae2dc8082288d7faa8ecf6f7f2afec934ab456fd3549986c0ee44e4')},
                'attempt-002-contact': {'input/contact-endpoint.atomic.data': dict(bytes=48242242,
                    sha256=CASES['contact']['data'][1])},
            }
            result['preserved_preengine_transfers'] = []
            for name, wanted in prior_expected.items():
                prior = root.parent/name
                if (prior/'response').exists() or any(prior.glob('bootstrap.*')):
                    raise ValueError('Prior Contact has execution evidence, not a pre-engine failure')
                prior_files = {str(p.relative_to(prior)): receipt(p) for p in prior.rglob('*') if p.is_file()}
                if prior_files != wanted:
                    raise ValueError('Preserved pre-engine Contact transfer bytes/SHA differ')
                result['preserved_preengine_transfers'].append(dict(root=str(prior), files=prior_files,
                    logical_bytes=sum(v['bytes'] for v in prior_files.values()), engine_calls=0,
                    collected=False, locally_verified=False))
            result['root_bytes_scope'] = 'Current root plus both preserved pre-engine Contact roots; hardlinked input counted at each logical path; public and trajectory indices cover current root only'
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) < 8:
            raise RuntimeError('Fewer than eight allowed CPU IDs')
        os.sched_setaffinity(0, allowed[:8])
        result['cpu_affinity'] = sorted(os.sched_getaffinity(0))
        available, gpu = available_memory(), gpu_memory(2)
        result.update(admission_available_memory_bytes=available, admission_gpu0_free_MiB=gpu)
        if available < 24*GIB:
            raise RuntimeError('Available memory admission failed')
        if total_bytes(root) >= GUARD:
            raise RuntimeError('Root output guard reached before engine')
        env = dict(os.environ, OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='0')
        argv = [str(args.binary), '-k', 'on', 'g', '1', '-pk', 'kokkos', 'newton', 'on', 'neigh', 'half',
                '-in', str(paths['deck']), '-var', 'root', str(root), '-var', 'model', str(args.model),
                '-var', 'out', str(raw), '-log', str(raw/'bootstrap-lammps.log')]
        result['engine_argv'] = argv
        streams = [(raw/name).open('xb') for name in ('run.stdout', 'run.stderr')]
        engine_started = time.monotonic()
        engine = subprocess.Popen(argv, cwd=raw, env=env, start_new_session=True,
                                  stdout=streams[0], stderr=streams[1])
        result['engine_calls'] = 1
        engine.r1_start_ticks = proc(engine.pid)['start_ticks']
        result.update(status='ENGINE_RUNNING', engine_pid=engine.pid, engine_start_ticks=engine.r1_start_ticks)
        engine_deadline = min(engine_started+ENGINE_WALL, deadline-FINALIZE_RESERVE)
        result['effective_engine_wall_limit_seconds'] = engine_deadline-engine_started
        next_probe = 0.0
        next_saved_sample = 0.0
        while True:
            now = time.monotonic()
            if now >= engine_deadline:
                result['stop_reason'] = 'ENGINE_OR_WHOLE_WALL_LIMIT'
                raise TimeoutError(result['stop_reason'])
            if now >= next_probe:
                resources = group_stats(engine)
                resources.update(epoch=time.time(), available_memory_bytes=available_memory(),
                    gpu0_free_MiB=gpu_memory(min(2, max(0.01, engine_deadline-now))), root_bytes=total_bytes(root), public_bytes=total_bytes(response))
                max_rss = max(max_rss, resources['owned_rss_bytes'])
                max_engine_cpu = max(max_engine_cpu, resources['engine_cpu_seconds'])
                minimum_available = min(minimum_available, resources['available_memory_bytes']) if minimum_available is not None else resources['available_memory_bytes']
                minimum_gpu = min(minimum_gpu, resources['gpu0_free_MiB']) if minimum_gpu is not None else resources['gpu0_free_MiB']
                if (resources['owned_rss_bytes'] > 32*GIB or resources['available_memory_bytes'] < 24*GIB
                        or resources['gpu0_free_MiB'] < 1024 or resources['root_bytes'] >= GUARD
                        or resources['public_bytes'] >= PUBLIC_LIMIT-1_000_000):
                    result['stop_reason'] = 'SAMPLED_RESOURCE_OR_OUTPUT_GUARD'
                    raise RuntimeError(result['stop_reason'])
                result.update(current_elapsed_seconds=now-started, engine_elapsed_seconds=now-engine_started,
                              resources=resources)
                write_progress(response/'progress.json', result)
                if now >= next_saved_sample:
                    with (raw/'resources.jsonl').open('a') as stream:
                        stream.write(json.dumps(resources, sort_keys=True)+'\n')
                    next_saved_sample = now+60
                next_probe = now+5
            if engine.poll() is not None:
                break
            time.sleep(min(0.5, max(0.01, engine_deadline-time.monotonic())))
        result['engine_exit_code'] = engine.returncode
        result['returned_engine_calls'] = 1
        engine_finished = time.monotonic()
        if engine.returncode != 0:
            result['stop_reason'] = 'ENGINE_NONZERO_EXIT'
            raise RuntimeError('LAMMPS exited '+str(engine.returncode))
        if not all((raw/name).is_file() for name in ('initial.raw', 'final.optim', 'final.raw', 'r2.log')):
            raise RuntimeError('Missing actual final outputs')
        if not (retained/'trajectory.dump').is_file():
            raise RuntimeError('Missing retained actual trajectory')
        marker = ('\nR2_'+args.owner.upper()+'_FINAL_RAW_SAVED_NOT_DELIVERY_ACCEPTANCE\n').encode()
        if marker not in (raw/'run.stdout').read_bytes():
            raise RuntimeError('Final raw-force marker absent')
        result.update(status='ENGINE_EXITED_ZERO_PENDING_LOCAL_ANALYSIS', stop_reason='ENGINE_EXIT_ZERO_NOT_C1')
        exit_code = 0
    except BaseException as error:
        result.update(status='FAILED_PRESERVED' if result['engine_calls'] else 'REJECTED_BEFORE_ENGINE',
            stop_reason=result['stop_reason'] or type(error).__name__, error=str(error), traceback=traceback.format_exc())
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
            signal.signal(sig, signal.SIG_IGN)
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            stop_owned(engine, min(time.monotonic()+4.0, deadline-1.0), result['cleanup_actions'])
        except Exception as error:
            result.update(status='FAILED_OWNED_CLEANUP_PRESERVED', cleanup_error=str(error))
            exit_code = 2
        for stream in streams:
            stream.close()
        if engine is not None:
            result['engine_exit_code'] = engine.poll()
            result['returned_engine_calls'] = int(engine.returncode is not None)
            if engine_finished is None and engine.returncode is not None:
                engine_finished = time.monotonic()
        result.update(elapsed=time.monotonic()-started, current_elapsed_seconds=time.monotonic()-started,
            engine_elapsed_seconds=engine_finished-engine_started if engine_finished is not None else None,
            resources=resources, maximum_sampled_owned_rss_bytes=max_rss,
            maximum_sampled_engine_cpu_seconds=max_engine_cpu, minimum_sampled_available_memory_bytes=minimum_available,
            minimum_sampled_gpu0_free_MiB=minimum_gpu, worker_CPU_seconds=time.process_time()-cpu_started,
            reaped_children_CPU_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
            resource_scope='RSS sum for owned engine session plus worker; engine CPU sampled separately; sampled peaks are lower bounds; output guard is sampled, not a filesystem quota',
            exit_code=exit_code, finished_epoch=time.time())
        write_progress(response/'progress.json', result)
        # Complete public and retained indices are distinct; only public is collected.
        result['files'], result['retained_files'] = {}, {}
        result['artifact_index_complete'] = True
        try:
            for path in sorted(response.rglob('*')):
                if not path.is_file() or path.name == 'terminal.json':
                    continue
                if str(path.relative_to(response)) not in PUBLIC_PATHS:
                    raise ValueError('Unlisted public output: '+str(path.relative_to(root)))
                result['files'][str(path.relative_to(root))] = receipt(path, deadline-2)
            for path in sorted(retained.rglob('*')):
                if path.is_file():
                    if path != retained/'trajectory.dump':
                        raise ValueError('Unlisted retained output: '+str(path.relative_to(root)))
                    result['retained_files'][str(path.relative_to(root))] = receipt(path, deadline-2)
        except Exception as error:
            result.update(status='FAILED_ARTIFACT_INDEX_PRESERVED', artifact_index_complete=False,
                          artifact_index_error=str(error))
            exit_code = 2
        result.update(retained_artifacts_collected=False,
            retained_index_scope='Remote full bytes/SHA; original trajectory remains remote and is NOT locally verified by collection',
            public_artifact_scope='Only files under response; terminal is bound by the collector separately',
            remote_control_not_collected=['input/'+args.owner+'-endpoint.atomic.data',
                'in_relax-'+args.owner+'.lmp', 'run_remote.py', 'bootstrap.stdout', 'bootstrap.stderr'])
        result['root_bytes_before_terminal'] = total_bytes(root)
        result['public_bytes_before_terminal'] = total_bytes(response)
        result.update(elapsed=time.monotonic()-started, current_elapsed_seconds=time.monotonic()-started,
            worker_CPU_seconds=time.process_time()-cpu_started, finished_epoch=time.time())
        result['total_CPU_seconds'] = result['worker_CPU_seconds']+result['reaped_children_CPU_seconds']
        result['exit_code'] = exit_code
        payload = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
        if (result['root_bytes_before_terminal']+len(payload) > LIMIT
                or result['public_bytes_before_terminal']+len(payload) > PUBLIC_LIMIT
                or time.monotonic() > deadline):
            result.update(status='FAILED_FINAL_BUDGET_PRESERVED', exit_code=2)
            exit_code = 2
            payload = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
        with (response/'terminal.json').open('xb') as stream:
            stream.write(payload)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
