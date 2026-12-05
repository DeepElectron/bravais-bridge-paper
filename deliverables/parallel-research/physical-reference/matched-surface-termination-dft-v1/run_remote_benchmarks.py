#!/usr/bin/env python3
"""Detached remote runner for the 5 matched VASP 6.5.1 PBE + GRACE-3L benchmarks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

VASP_DIR = Path(os.environ["BRAVAIS_VASP_BIN_DIR"])
MPIRUN = Path(os.environ["BRAVAIS_MPIRUN"])
POTCAR_ROOT = Path(os.environ["BRAVAIS_POTCAR_ROOT"])
GRACE_BIN = Path(os.environ["BRAVAIS_GRACE_BIN"])
GRACE_MODEL = Path(os.environ["BRAVAIS_GRACE_MODEL"])
PRIOR_ATTEMPT = Path(os.environ["BRAVAIS_PRIOR_SURFACE_RUN"])

POTCAR_SHAS = {
    "Si": "2a6df1c19701e5d97aaa59e5470b14653ddbd76935b76dacdd8792eb2eba252c",
    "Ti": "25f970c4a3fb3651fd88a874985f9a77728d97c413bdcd4eb3fb818f6258cefe",
    "N": "c3b51ab8258f836d3c8d29beefa95be51fc95b5d0ab7aca6cba204207a69162a",
    "W": "48c6d4bde5b0c3f7de7fe76a535852300c7192477ab749b014aa60c5f8bd0709",
}


def receipt(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1048576), b""):
            h.update(blk)
    return {"bytes": path.stat().st_size, "sha256": h.hexdigest()}


def write_progress(path: Path, data: dict[str, object]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def gpu0_free_mib() -> int:
    res = subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    return int(res.stdout.strip())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    root = args.root.resolve()
    response = root / "response"
    work = root / "private_work"
    response.mkdir(exist_ok=False)
    work.mkdir(exist_ok=False)

    manifest = json.loads((root / "manifest.json").read_text())
    started = time.monotonic()
    progress: dict[str, object] = {
        "status": "RUNNING",
        "pid": os.getpid(),
        "started_epoch": time.time(),
        "vasp_std_receipt": receipt(VASP_DIR / "vasp_std"),
        "vasp_gam_receipt": receipt(VASP_DIR / "vasp_gam"),
        "mpirun_receipt": receipt(MPIRUN),
        "grace_bin_receipt": receipt(GRACE_BIN),
        "grace_model_receipt": receipt(GRACE_MODEL),
        "potcar_receipts": {},
        "cases": {},
    }
    write_progress(response / "progress.json", progress)

    exit_code = 2
    try:
        for sp, expected_sha in POTCAR_SHAS.items():
            pr = receipt(POTCAR_ROOT / sp / "POTCAR")
            if pr["sha256"] != expected_sha:
                raise ValueError(f"POTCAR SHA mismatch for {sp}: {pr}")
            progress["potcar_receipts"][sp] = pr

        if subprocess.run(["pgrep", "-x", "vasp_std"], capture_output=True).returncode == 0 or subprocess.run(
            ["pgrep", "-x", "vasp_gam"], capture_output=True
        ).returncode == 0:
            raise RuntimeError("Competing vasp process detected; refusing admission")

        # Phase 1: Run (or reuse verified attempt-001 converged outputs for) all 5 VASP 6.5.1 PBE relaxations
        prior_term_path = PRIOR_ATTEMPT / "response" / "terminal.json"
        prior_term = json.loads(prior_term_path.read_text()) if prior_term_path.is_file() else {"cases": {}}
        for case in manifest["cases"]:
            cid = case["case_id"]
            c_in = root / "cases" / cid
            c_work = work / cid / "vasp"
            c_pub = response / "cases" / cid / "vasp"
            c_work.mkdir(parents=True)
            c_pub.mkdir(parents=True)

            prior_case = prior_term.get("cases", {}).get(cid, {})
            prior_pub = PRIOR_ATTEMPT / "response" / "cases" / cid / "vasp"
            if prior_case.get("vasp_status") == "DONE" and prior_case.get("vasp_ionic_converged") is True and (prior_pub / "CONTCAR").is_file():
                for fn in ("CONTCAR", "OUTCAR", "OSZICAR", "run.stdout", "run.stderr"):
                    if (prior_pub / fn).is_file():
                        (c_pub / fn).write_bytes((prior_pub / fn).read_bytes())
                progress["cases"][cid] = dict(prior_case, reused_from_attempt_001=True)
                write_progress(response / "progress.json", progress)
                continue

            for fname in ("POSCAR", "INCAR", "KPOINTS"):
                (c_work / fname).write_bytes((c_in / fname).read_bytes())
            # If attempt-001 reached step-69 CONTCAR on case_c1 before timeout, continue cleanly from it
            prior_contcar = PRIOR_ATTEMPT / "private_work" / cid / "vasp" / "CONTCAR"
            continued_from_prior = False
            if prior_contcar.is_file() and prior_contcar.stat().st_size > 200:
                lines = prior_contcar.read_text().splitlines()
                if len(lines) >= 27:
                    (c_pub / "attempt001_partial_CONTCAR").write_bytes(prior_contcar.read_bytes())
                    if (prior_pub / "run.stdout").is_file():
                        (c_pub / "attempt001_partial_stdout").write_bytes((prior_pub / "run.stdout").read_bytes())
                    (c_work / "POSCAR").write_bytes(prior_contcar.read_bytes())
                    continued_from_prior = True

            potcar_bytes = b"".join((POTCAR_ROOT / s / "POTCAR").read_bytes() for s in case["species_order"])
            (c_work / "POTCAR").write_bytes(potcar_bytes)
            potcar_sha = hashlib.sha256(potcar_bytes).hexdigest()

            vbin = VASP_DIR / case["vasp_binary"]
            progress["cases"][cid] = {
                "vasp_status": "RUNNING",
                "vasp_started_s": time.monotonic() - started,
                "continued_from_attempt_001_contcar": continued_from_prior,
            }
            write_progress(response / "progress.json", progress)

            t0 = time.monotonic()
            env = dict(
                os.environ,
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            with (c_pub / "run.stdout").open("xb") as out, (c_pub / "run.stderr").open("xb") as err:
                proc = subprocess.run(
                    ["nice", "-n", "10", str(MPIRUN), "-np", "32", "--bind-to", "core", str(vbin)],
                    cwd=c_work,
                    env=env,
                    stdout=out,
                    stderr=err,
                    timeout=3600,
                )
            dt = time.monotonic() - t0
            for pub_name in ("CONTCAR", "OUTCAR", "OSZICAR"):
                if (c_work / pub_name).is_file():
                    (c_pub / pub_name).write_bytes((c_work / pub_name).read_bytes())
            outcar_txt = (c_pub / "OUTCAR").read_text(errors="replace") if (c_pub / "OUTCAR").is_file() else ""
            ionic_converged = "reached required accuracy - stopping structural energy minimisation" in outcar_txt
            timing_ok = "General timing and accounting informations for this job:" in outcar_txt
            progress["cases"][cid].update(
                vasp_status="DONE" if (proc.returncode == 0 and timing_ok) else "FAILED",
                vasp_returncode=proc.returncode,
                vasp_elapsed_s=dt,
                vasp_ionic_converged=ionic_converged,
                combined_potcar_sha256=potcar_sha,
            )
            write_progress(response / "progress.json", progress)
            if proc.returncode != 0 or not timing_ok:
                raise RuntimeError(f"VASP failed on {cid}: rc={proc.returncode}, timing_ok={timing_ok}")

        # Phase 2: Run all 5 GRACE-3L relaxations on GPU0 (wait cleanly if R1-v2 is still holding GPU0 VRAM)
        wait_deadline = time.monotonic() + 3600.0
        while gpu0_free_mib() < 4500 and time.monotonic() < wait_deadline:
            time.sleep(5.0)
        for case in manifest["cases"]:
            cid = case["case_id"]
            c_in = root / "cases" / cid
            c_pub = response / "cases" / cid / "grace"
            c_pub.mkdir(parents=True)
            progress["cases"][cid]["grace_status"] = "RUNNING"
            write_progress(response / "progress.json", progress)

            t0 = time.monotonic()
            env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="0")
            argv = [
                str(GRACE_BIN),
                "-k", "on", "g", "1",
                "-pk", "kokkos", "newton", "on", "neigh", "half",
                "-in", str(c_in / "in_grace.lmp"),
                "-var", "case_dir", str(c_in),
                "-var", "model", str(GRACE_MODEL),
                "-var", "out", str(c_pub),
                "-log", str(c_pub / "lammps.log"),
            ]
            with (c_pub / "run.stdout").open("xb") as out, (c_pub / "run.stderr").open("xb") as err:
                proc = subprocess.run(argv, cwd=c_pub, env=env, stdout=out, stderr=err, timeout=300)
            dt = time.monotonic() - t0
            done_ok = proc.returncode == 0 and (c_pub / "final.raw").is_file()
            progress["cases"][cid].update(
                grace_status="DONE" if done_ok else "FAILED",
                grace_returncode=proc.returncode,
                grace_elapsed_s=dt,
            )
            write_progress(response / "progress.json", progress)
            if not done_ok:
                raise RuntimeError(f"GRACE failed on {cid}: rc={proc.returncode}")

        progress["status"] = "COMPLETED_PENDING_LOCAL_READBACK"
        exit_code = 0
    except BaseException as exc:
        progress["status"] = "FAILED_PRESERVED"
        progress["error"] = str(exc)
        progress["traceback"] = traceback.format_exc()
    finally:
        progress["total_elapsed_s"] = time.monotonic() - started
        progress["finished_epoch"] = time.time()
        progress["exit_code"] = exit_code
        write_progress(response / "progress.json", progress)
        files = {
            str(p.relative_to(root)): receipt(p)
            for p in sorted(response.rglob("*"))
            if p.is_file() and p.name != "terminal.json"
        }
        terminal = dict(progress, files=files)
        with (response / "terminal.json").open("xb") as f:
            f.write((json.dumps(terminal, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
