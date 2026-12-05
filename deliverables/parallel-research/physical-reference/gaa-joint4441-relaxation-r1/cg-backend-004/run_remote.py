#!/usr/bin/env python3
"""One detached R1 CG execution; no scientific retries or remote analysis."""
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

LIMIT = 196_000_000
GUARD = 191_000_000
WALL = 43150.0
ENGINE_WALL = 43145.0
GIB = 1024**3
EXPECTED = {
    'data': (281804, '54eee38729e6db0112a5053df6d5cd2a69cab3e0d786b803d4ac1ad75ed8d2ac'),
    'deck': (1709, '47846b0a68142df849583f1dc4dfce245ba6ca18e81164bf47ee9a0574860f16'),
    'binary': (122054928, '7dbb1393d73572411399481e18b0728d21f9f0e6168f0931166e85511ca9bc25'),
    'model': (441377086, '10d390ebb8d4ee36bd9ea3df268327dbb92de598fabcec40d0e6a93085422916'),
}


def receipt(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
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
    return sum(path.stat().st_size for path in root.rglob('*') if path.is_file())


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
    args = parser.parse_args()
    if not all(path.is_absolute() for path in (args.root, args.binary, args.model)):
        raise ValueError('Absolute root/binary/model paths required')
    root = args.root
    response, raw = root/'response', root/'response/raw'
    # Exclusive creation is also the one-launch claim; never remove it on failure.
    response.mkdir(exist_ok=False)
    raw.mkdir()
    started, cpu_started = time.monotonic(), time.process_time()
    deadline = started+WALL
    runner = proc(os.getpid())
    result = dict(status='PREPARING', runner_pid=os.getpid(), runner_start_ticks=runner['start_ticks'],
        engine_pid=None, engine_start_ticks=None, engine_calls=0, returned_engine_calls=0, engine_exit_code=None,
        started_epoch=time.time(), stop_reason=None, input_receipts={}, cleanup_actions=[],
        budget=dict(engine_seconds=ENGINE_WALL, whole_seconds=WALL, owned_cleanup_seconds_max=5,
            root_bytes_max=LIMIT, root_bytes_guard=GUARD, owned_rss_bytes_max=32*GIB,
            available_memory_bytes_min=24*GIB, gpu0_entry_free_MiB_min=18000,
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
        paths = dict(data=root/'input/candidate.atomic.data', deck=root/'in_relax.lmp',
                     binary=args.binary, model=args.model)
        for name, path in paths.items():
            actual = receipt(path)
            result['input_receipts'][name] = dict(path=str(path), **actual)
            if (actual['bytes'], actual['sha256']) != EXPECTED[name]:
                raise ValueError('Current pinned '+name+' differs')
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) < 8:
            raise RuntimeError('Fewer than eight allowed CPU IDs')
        os.sched_setaffinity(0, allowed[:8])
        result['cpu_affinity'] = sorted(os.sched_getaffinity(0))
        available, gpu = available_memory(), gpu_memory(2)
        result.update(admission_available_memory_bytes=available, admission_gpu0_free_MiB=gpu)
        if available < 24*GIB or gpu < 18000:
            raise RuntimeError('Memory/GPU0 admission failed')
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
        engine_deadline = min(engine_started+ENGINE_WALL, deadline-5)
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
                    gpu0_free_MiB=gpu_memory(min(2, max(0.01, engine_deadline-now))), root_bytes=total_bytes(root))
                max_rss = max(max_rss, resources['owned_rss_bytes'])
                max_engine_cpu = max(max_engine_cpu, resources['engine_cpu_seconds'])
                minimum_available = min(minimum_available, resources['available_memory_bytes']) if minimum_available is not None else resources['available_memory_bytes']
                minimum_gpu = min(minimum_gpu, resources['gpu0_free_MiB']) if minimum_gpu is not None else resources['gpu0_free_MiB']
                if (resources['owned_rss_bytes'] > 32*GIB or resources['available_memory_bytes'] < 24*GIB
                        or resources['gpu0_free_MiB'] < 1024 or resources['root_bytes'] >= GUARD):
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
        if not all((raw/name).is_file() for name in ('initial.raw', 'final.optim', 'final.raw', 'r1.log', 'trajectory.dump')):
            raise RuntimeError('Missing actual final outputs')
        if b'\nR1_FINAL_RAW_SAVED_NOT_DELIVERY_ACCEPTANCE\n' not in (raw/'run.stdout').read_bytes():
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
        result['files'] = {str(path.relative_to(root)): receipt(path) for path in sorted(response.rglob('*'))
                           if path.is_file() and path.name != 'terminal.json'}
        result['root_bytes_before_terminal'] = total_bytes(root)
        result.update(elapsed=time.monotonic()-started, current_elapsed_seconds=time.monotonic()-started,
            worker_CPU_seconds=time.process_time()-cpu_started, finished_epoch=time.time())
        result['total_CPU_seconds'] = result['worker_CPU_seconds']+result['reaped_children_CPU_seconds']
        payload = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
        if result['root_bytes_before_terminal']+len(payload) > LIMIT or time.monotonic() > deadline:
            result.update(status='FAILED_FINAL_BUDGET_PRESERVED', exit_code=2)
            exit_code = 2
            payload = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
        with (response/'terminal.json').open('xb') as stream:
            stream.write(payload)
    print(json.dumps(dict(status=result['status'], engine_pid=result['engine_pid'], exit_code=exit_code)))
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
