#!/usr/bin/env python3
"""Detached CPU-only remote runner for VASP 6.5.1 PBE relaxations, spin-polarized PDOS (DOSCAR),
and planar-averaged Hartree electrostatic potentials (LOCPOT).

Touches ZERO GPUs during VASP execution so GPU0 runs LAMMPS Kokkos completely undisturbed in parallel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback

VASP_DIR = Path(os.environ["BRAVAIS_VASP_BIN_DIR"])
MPIRUN = Path(os.environ["BRAVAIS_MPIRUN"])
POTCAR_ROOT = Path(os.environ["BRAVAIS_POTCAR_ROOT"])

POTCAR_SHAS = {
    "Si": "2a6df1c19701e5d97aaa59e5470b14653ddbd76935b76dacdd8792eb2eba252c",
    "Ti": "25f970c4a3fb3651fd88a874985f9a77728d97c413bdcd4eb3fb818f6258cefe",
    "N": "c3b51ab8258f836d3c8d29beefa95be51fc95b5d0ab7aca6cba204207a69162a",
    "W": "48c6d4bde5b0c3f7de7fe76a535852300c7192477ab749b014aa60c5f8bd0709",
    "H": "c7c1440066f80b3689496d8a45f8df6af183c40e59b514734edddfaa6840a3be",
}


def receipt(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    sz = 0
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1048576), b""):
            h.update(blk)
            sz += len(blk)
    return {"bytes": sz, "sha256": h.hexdigest()}


def write_progress(path: Path, data: dict[str, object]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def extract_locpot_planar_z(locpot_path: Path) -> dict[str, object]:
    """Stream-parse VASP LOCPOT header + first 3D potential block (V_ion + V_Hartree in eV)
    and compute exact planar (x, y) mean/min/max profile along z without loading huge arrays twice.
    """
    loc_pin = receipt(locpot_path)
    with locpot_path.open("r", errors="replace") as f:
        comment = f.readline().strip()
        scale = float(f.readline().split()[0])
        a1 = [scale * float(x) for x in f.readline().split()[:3]]
        a2 = [scale * float(x) for x in f.readline().split()[:3]]
        a3 = [scale * float(x) for x in f.readline().split()[:3]]
        sp_line = f.readline().split()
        if sp_line[0].isdigit():
            counts = [int(x) for x in sp_line]
        else:
            counts = [int(x) for x in f.readline().split()]
        n_ions = sum(counts)
        mode_ln = f.readline().strip()
        if mode_ln.lower().startswith("s"):
            mode_ln = f.readline().strip()
        atom_z = []
        lz = math.sqrt(a3[0] ** 2 + a3[1] ** 2 + a3[2] ** 2)
        for _ in range(n_ions):
            vals = [float(x) for x in f.readline().split()[:3]]
            if mode_ln.lower().startswith("d"):
                atom_z.append(vals[2] * lz)
            else:
                atom_z.append(vals[2])
        # Advance to NGXF NGYF NGZF line
        grid_dims = None
        for line in f:
            toks = line.split()
            if len(toks) == 3 and all(t.isdigit() for t in toks):
                grid_dims = (int(toks[0]), int(toks[1]), int(toks[2]))
                break
        if grid_dims is None:
            raise ValueError(f"Could not find NGX NGY NGZ in {locpot_path}")
        ngx, ngy, ngz = grid_dims
        n_plane = ngx * ngy
        n_tot = n_plane * ngz

        plane_sums = [0.0] * ngz
        plane_mins = [math.inf] * ngz
        plane_maxs = [-math.inf] * ngz
        idx = 0
        for line in f:
            for tok in line.split():
                v = float(tok)
                iz = idx // n_plane
                plane_sums[iz] += v
                if v < plane_mins[iz]:
                    plane_mins[iz] = v
                if v > plane_maxs[iz]:
                    plane_maxs[iz] = v
                idx += 1
                if idx == n_tot:
                    break
            if idx == n_tot:
                break
        if idx != n_tot:
            raise ValueError(f"Truncated LOCPOT {locpot_path}: read {idx}/{n_tot}")

    z_A = [lz * iz / ngz for iz in range(ngz)]
    v_mean = [s / n_plane for s in plane_sums]
    return {
        "comment": comment,
        "locpot_receipt": loc_pin,
        "grid_dims": [ngx, ngy, ngz],
        "lz_A": lz,
        "atom_z_A": atom_z,
        "z_A": z_A,
        "v_planar_mean_eV": v_mean,
        "v_planar_min_eV": plane_mins,
        "v_planar_max_eV": plane_maxs,
    }


def run_vasp_stage(
    mpirun_np: int,
    vbin: Path,
    work_dir: Path,
    pub_dir: Path,
    save_doscar: bool,
    save_locpot_z: bool,
) -> dict[str, object]:
    pub_dir.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    t0 = time.monotonic()
    with (pub_dir / "run.stdout").open("xb") as out, (pub_dir / "run.stderr").open("xb") as err:
        proc = subprocess.run(
            ["nice", "-n", "10", str(MPIRUN), "-np", str(mpirun_np), "--bind-to", "core", str(vbin)],
            cwd=work_dir,
            env=env,
            stdout=out,
            stderr=err,
            timeout=7200,
            check=False,
        )
    dt = time.monotonic() - t0
    for pub_name in ("CONTCAR", "OUTCAR", "OSZICAR"):
        if (work_dir / pub_name).is_file():
            (pub_dir / pub_name).write_bytes((work_dir / pub_name).read_bytes())
    if save_doscar and (work_dir / "DOSCAR").is_file():
        (pub_dir / "DOSCAR").write_bytes((work_dir / "DOSCAR").read_bytes())
    locpot_meta = None
    if save_locpot_z and (work_dir / "LOCPOT").is_file():
        locpot_prof = extract_locpot_planar_z(work_dir / "LOCPOT")
        (pub_dir / "locpot_planar_z.json").write_text(json.dumps(locpot_prof, indent=2, sort_keys=True) + "\n")
        locpot_meta = locpot_prof["locpot_receipt"]

    outcar_txt = (pub_dir / "OUTCAR").read_text(errors="replace") if (pub_dir / "OUTCAR").is_file() else ""
    timing_ok = "General timing and accounting informations for this job:" in outcar_txt
    ionic_conv = "reached required accuracy - stopping structural energy minimisation" in outcar_txt
    return {
        "returncode": proc.returncode,
        "elapsed_s": dt,
        "timing_ok": timing_ok,
        "ionic_converged": ionic_conv,
        "locpot_receipt": locpot_meta,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--np", type=int, default=32)
    args = ap.parse_args()
    root = args.root.resolve()
    response = root / "response"
    work = root / "private_work"
    response.mkdir(exist_ok=False)
    work.mkdir(exist_ok=False)

    manifest = json.loads((root / "manifest.json").read_text())
    started = time.monotonic()
    progress: dict[str, object] = {
        "status": "RUNNING_VASP_CPU_SUITE",
        "pid": os.getpid(),
        "mpi_ranks": args.np,
        "started_epoch": time.time(),
        "vasp_std_receipt": receipt(VASP_DIR / "vasp_std"),
        "vasp_gam_receipt": receipt(VASP_DIR / "vasp_gam"),
        "mpirun_receipt": receipt(MPIRUN),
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

        for case in manifest["cases"]:
            cid = case["case_id"]
            c_in = root / "cases" / cid
            potcar_bytes = b"".join((POTCAR_ROOT / s / "POTCAR").read_bytes() for s in case["species_order"])
            potcar_sha = hashlib.sha256(potcar_bytes).hexdigest()
            progress["cases"][cid] = {"status": "RUNNING", "combined_potcar_sha256": potcar_sha}
            write_progress(response / "progress.json", progress)

            relaxed_poscar_bytes = (c_in / "POSCAR").read_bytes()

            if case["has_vasp_relax"]:
                w_rel = work / cid / "relax"
                p_rel = response / "cases" / cid / "vasp_relax"
                w_rel.mkdir(parents=True)
                (w_rel / "POSCAR").write_bytes(relaxed_poscar_bytes)
                (w_rel / "INCAR").write_bytes((c_in / "INCAR_relax").read_bytes())
                (w_rel / "KPOINTS").write_bytes((c_in / "KPOINTS_relax").read_bytes())
                (w_rel / "POTCAR").write_bytes(potcar_bytes)

                res_rel = run_vasp_stage(
                    args.np,
                    VASP_DIR / case["vasp_relax_binary"],
                    w_rel,
                    p_rel,
                    save_doscar=False,
                    save_locpot_z=False,
                )
                progress["cases"][cid]["relax"] = res_rel
                write_progress(response / "progress.json", progress)
                if res_rel["returncode"] != 0 or not res_rel["timing_ok"]:
                    raise RuntimeError(f"VASP relax failed on {cid}: {res_rel}")
                relaxed_poscar_bytes = (p_rel / "CONTCAR").read_bytes()

            if case["has_vasp_static_elec"]:
                w_el = work / cid / "elec"
                p_el = response / "cases" / cid / "vasp_elec"
                w_el.mkdir(parents=True)
                (w_el / "POSCAR").write_bytes(relaxed_poscar_bytes)
                (w_el / "INCAR").write_bytes((c_in / "INCAR_elec").read_bytes())
                (w_el / "KPOINTS").write_bytes((c_in / "KPOINTS_elec").read_bytes())
                (w_el / "POTCAR").write_bytes(potcar_bytes)

                res_el = run_vasp_stage(
                    args.np,
                    VASP_DIR / case["vasp_static_elec_binary"],
                    w_el,
                    p_el,
                    save_doscar=True,
                    save_locpot_z=bool(case["has_locpot"]),
                )
                progress["cases"][cid]["elec"] = res_el
                write_progress(response / "progress.json", progress)
                if res_el["returncode"] != 0 or not res_el["timing_ok"]:
                    raise RuntimeError(f"VASP static elec failed on {cid}: {res_el}")

            progress["cases"][cid]["status"] = "DONE"
            write_progress(response / "progress.json", progress)

        progress["status"] = "VASP_CPU_SUITE_COMPLETED"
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
