#!/usr/bin/env python3
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

GIB = 1024 ** 3

def pin(path: Path) -> dict:
    h = hashlib.sha256()
    sz = 0
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
            sz += len(blk)
    return {"bytes": sz, "sha256": h.hexdigest()}

def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)

def gpu0_free_mib(fallback: int | None = None) -> int:
    try:
        res = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=25, check=True,
        )
        return int(res.stdout.strip())
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError):
        if fallback is not None:
            return fallback
        raise

def proc_rss_bytes(pid: int) -> int:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0

def mem_avail_bytes() -> int:
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) * 1024
    return 0

def main() -> int:
    root = Path(sys.argv[1]).resolve()
    cfg = json.loads((root / "control" / "config.json").read_text())
    response = root / "response"
    raw = response / "raw"
    retained = root / "retained"
    inp = root / "input"
    for d in (response, raw, retained, inp):
        d.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    progress = {
        "status": "INITIALIZING",
        "owner": cfg["owner"],
        "atom_count": cfg["atoms"],
        "runner_pid": os.getpid(),
        "started_epoch": time.time(),
    }
    write_json_atomic(response / "progress.json", progress)

    exit_code = 2
    engine_rc = None
    engine_elapsed = 0.0
    max_rss = 0
    min_avail = None
    min_gpu_free = None
    proc = None

    try:
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) >= 8:
            os.sched_setaffinity(0, allowed[:8])

        src_data = Path(cfg["source_data"])
        dst_data = inp / cfg["data_filename"]
        if not dst_data.exists():
            os.link(src_data, dst_data)
        assert pin(dst_data) == {"bytes": cfg["source_bytes"], "sha256": cfg["source_sha256"]}
        assert pin(Path(cfg["binary"])) == cfg["binary_pin"]
        assert pin(Path(cfg["model"])) == cfg["model_pin"]

        adm_avail = mem_avail_bytes()
        adm_gpu = gpu0_free_mib()
        if adm_avail < 24 * GIB or adm_gpu < 4000:
            raise RuntimeError(f"Admission guard failed: avail={adm_avail}, gpu0_free_MiB={adm_gpu}")
        last_gpu = adm_gpu
        progress.update(
            status="RUNNING_ENGINE",
            admission_available_memory_bytes=adm_avail,
            admission_gpu0_free_MiB=adm_gpu,
        )
        write_json_atomic(response / "progress.json", progress)

        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="0",
        )
        argv = [
            cfg["binary"],
            "-k", "on", "g", "1",
            "-pk", "kokkos", "newton", "on", "neigh", "half",
            "-in", str(root / "control" / "in_relax.lmp"),
            "-var", "root", str(root),
            "-var", "out", str(raw),
            "-var", "model", cfg["model"],
            "-log", str(raw / "bootstrap-lammps.log"),
            "-screen", "none",
        ]
        t_eng = time.monotonic()
        hard_deadline = t_eng + cfg["hard_wall_sec"]
        with (raw / "run.stdout").open("xb") as out_f, (raw / "run.stderr").open("xb") as err_f:
            proc = subprocess.Popen(
                argv, cwd=root, env=env, stdin=subprocess.DEVNULL,
                stdout=out_f, stderr=err_f, start_new_session=True,
            )
            st_fields = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()
            progress["engine"] = {"pid": proc.pid, "start_ticks": int(st_fields[19])}
            write_json_atomic(response / "progress.json", progress)

            while proc.poll() is None:
                rss = proc_rss_bytes(proc.pid) + proc_rss_bytes(os.getpid())
                avail = mem_avail_bytes()
                gfree = gpu0_free_mib(fallback=last_gpu)
                last_gpu = gfree
                max_rss = max(max_rss, rss)
                min_avail = avail if min_avail is None else min(min_avail, avail)
                min_gpu_free = gfree if min_gpu_free is None else min(min_gpu_free, gfree)
                if avail < 24 * GIB or rss > 56 * GIB or gfree < 256:
                    os.killpg(proc.pid, 15)
                    time.sleep(2.0)
                    if proc.poll() is None:
                        os.killpg(proc.pid, 9)
                    raise RuntimeError(f"Safety guard triggered: rss={rss}, avail={avail}, gfree={gfree}")
                if time.monotonic() > hard_deadline:
                    os.killpg(proc.pid, 15)
                    time.sleep(2.0)
                    if proc.poll() is None:
                        os.killpg(proc.pid, 9)
                    raise TimeoutError("Hard wall deadline exceeded")
                progress.update(
                    elapsed_seconds=time.monotonic() - started,
                    maximum_sampled_owned_rss_bytes=max_rss,
                    minimum_sampled_available_memory_bytes=min_avail,
                    minimum_sampled_gpu0_free_MiB=min_gpu_free,
                )
                write_json_atomic(response / "progress.json", progress)
                time.sleep(5.0)
            engine_rc = proc.returncode
        engine_elapsed = time.monotonic() - t_eng
        if engine_rc != 0:
            raise RuntimeError(f"LAMMPS exited nonzero: {engine_rc}")
        progress["status"] = "ENGINE_EXITED_ZERO_PENDING_LOCAL_ANALYSIS"
        exit_code = 0
    except BaseException as exc:
        progress["status"] = "FAILED_PRESERVED"
        progress["error"] = str(exc)
        progress["traceback"] = traceback.format_exc()
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, 15)
                time.sleep(2.0)
                if proc.poll() is None:
                    os.killpg(proc.pid, 9)
            except Exception:
                pass
        pub_files = {
            str(p.relative_to(root)): pin(p)
            for p in sorted(raw.rglob("*"))
            if p.is_file()
        }
        ret_files = {
            str(p.relative_to(root)): pin(p)
            for p in sorted(retained.rglob("*"))
            if p.is_file()
        }
        terminal = dict(
            progress,
            exit_code=exit_code,
            engine_exit_code=engine_rc,
            engine_elapsed_seconds=engine_elapsed,
            elapsed_seconds=time.monotonic() - started,
            maximum_sampled_owned_rss_bytes=max_rss,
            minimum_sampled_available_memory_bytes=min_avail,
            minimum_sampled_gpu0_free_MiB=min_gpu_free,
            files=pub_files,
            retained_files=ret_files,
            input_receipts={
                "data": pin(inp / cfg["data_filename"]) if (inp / cfg["data_filename"]).exists() else None,
                "deck": pin(root / "control" / "in_relax.lmp"),
                "binary": cfg["binary_pin"],
                "model": cfg["model_pin"],
            },
        )
        write_json_atomic(response / "terminal.json", terminal)
    return exit_code

if __name__ == "__main__":
    raise SystemExit(main())
