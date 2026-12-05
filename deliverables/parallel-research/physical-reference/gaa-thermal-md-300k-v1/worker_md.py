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

def gpu0_free_mib() -> int:
    res = subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5, check=True,
    )
    return int(res.stdout.strip())

def mem_avail_bytes() -> int:
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) * 1024
    return 0

def main() -> int:
    root = Path(sys.argv[1]).resolve()
    binary = sys.argv[2]
    model = sys.argv[3]
    response = root / "response"
    raw = response / "raw"
    response.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((root / "manifest.json").read_text())
    started = time.monotonic()
    progress = {
        "status": "RUNNING_THERMAL_MD_SUITE",
        "runner_pid": os.getpid(),
        "started_epoch": time.time(),
        "arms": {},
    }
    write_json_atomic(response / "progress.json", progress)

    exit_code = 2
    min_gpu_free = None
    try:
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) >= 8:
            os.sched_setaffinity(0, allowed[:8])

        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="0",
        )

        for arm in manifest["arms"]:
            aid = arm["arm_id"]
            adm_avail = mem_avail_bytes()
            adm_gpu = gpu0_free_mib()
            if adm_avail < 24 * GIB or adm_gpu < 2500:
                raise RuntimeError(f"Admission guard failed before {aid}: avail={adm_avail}, gpu_free={adm_gpu}")
            progress["arms"][aid] = {"status": "RUNNING", "started_s": time.monotonic() - started, "admission_gpu0_free_MiB": adm_gpu}
            write_json_atomic(response / "progress.json", progress)

            argv = [
                binary,
                "-k", "on", "g", "1",
                "-pk", "kokkos", "newton", "on", "neigh", "half",
                "-in", str(root / "inputs" / aid / "in_md.lmp"),
                "-var", "root", str(root),
                "-var", "out", str(raw),
                "-var", "model", model,
                "-log", str(raw / f"{aid}_bootstrap.log"),
                "-screen", "none",
            ]
            t0 = time.monotonic()
            with (raw / f"{aid}.stdout").open("xb") as out_f, (raw / f"{aid}.stderr").open("xb") as err_f:
                proc = subprocess.Popen(argv, cwd=raw, env=env, stdin=subprocess.DEVNULL, stdout=out_f, stderr=err_f, start_new_session=True)
                while proc.poll() is None:
                    gfree = gpu0_free_mib()
                    min_gpu_free = gfree if min_gpu_free is None else min(min_gpu_free, gfree)
                    if gfree < 256 or mem_avail_bytes() < 24 * GIB:
                        os.killpg(proc.pid, 15)
                        time.sleep(2.0)
                        if proc.poll() is None:
                            os.killpg(proc.pid, 9)
                        raise RuntimeError(f"Resource guard tripped during {aid}: gfree={gfree}")
                    if time.monotonic() - t0 > 7200:
                        os.killpg(proc.pid, 15)
                        raise TimeoutError(f"Timeout during {aid}")
                    progress["arms"][aid]["elapsed_s"] = time.monotonic() - t0
                    progress["minimum_gpu0_free_MiB"] = min_gpu_free
                    write_json_atomic(response / "progress.json", progress)
                    time.sleep(5.0)
                rc = proc.returncode
            dt = time.monotonic() - t0
            marker = f"THERMAL_MD_QUENCH_DONE_{aid}".encode()
            ok = (rc == 0) and (raw / f"{aid}_quench.raw").is_file() and (marker in (raw / f"{aid}.log").read_bytes())
            progress["arms"][aid].update(status="DONE" if ok else "FAILED", returncode=rc, elapsed_s=dt)
            write_json_atomic(response / "progress.json", progress)
            if not ok:
                raise RuntimeError(f"MD arm {aid} failed: rc={rc}")

        progress["status"] = "THERMAL_MD_COMPLETED"
        exit_code = 0
    except BaseException as exc:
        progress["status"] = "FAILED_PRESERVED"
        progress["error"] = str(exc)
        progress["traceback"] = traceback.format_exc()
    finally:
        files = {
            str(p.relative_to(root)): pin(p)
            for p in sorted(raw.rglob("*"))
            if p.is_file()
        }
        terminal = dict(
            progress,
            exit_code=exit_code,
            total_elapsed_s=time.monotonic() - started,
            minimum_gpu0_free_MiB=min_gpu_free,
            files=files,
        )
        write_json_atomic(response / "terminal.json", terminal)
    return exit_code

if __name__ == "__main__":
    raise SystemExit(main())
