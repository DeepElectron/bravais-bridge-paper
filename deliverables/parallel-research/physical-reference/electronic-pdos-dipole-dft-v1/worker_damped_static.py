#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, math, os, re, subprocess, time, traceback
from pathlib import Path

VASP_DIR = Path(os.environ["BRAVAIS_VASP_BIN_DIR"])
MPIRUN = Path(os.environ["BRAVAIS_MPIRUN"])
POTCAR_ROOT = Path(os.environ["BRAVAIS_POTCAR_ROOT"])


def receipt(path: Path) -> dict:
    h = hashlib.sha256()
    sz = 0
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1048576), b""):
            h.update(blk)
            sz += len(blk)
    return {"bytes": sz, "sha256": h.hexdigest()}


def extract_locpot_planar_z(locpot_path: Path) -> dict:
    loc_pin = receipt(locpot_path)
    with locpot_path.open("r", errors="replace") as f:
        comment = f.readline().strip()
        scale = float(f.readline().split()[0])
        a1 = [scale * float(x) for x in f.readline().split()[:3]]
        a2 = [scale * float(x) for x in f.readline().split()[:3]]
        a3 = [scale * float(x) for x in f.readline().split()[:3]]
        sp_line = f.readline().split()
        counts = [int(x) for x in sp_line] if sp_line[0].isdigit() else [int(x) for x in f.readline().split()]
        n_ions = sum(counts)
        mode_ln = f.readline().strip()
        if mode_ln.lower().startswith("s"):
            mode_ln = f.readline().strip()
        atom_z = []
        lz = math.sqrt(a3[0] ** 2 + a3[1] ** 2 + a3[2] ** 2)
        for _ in range(n_ions):
            vals = [float(x) for x in f.readline().split()[:3]]
            atom_z.append(vals[2] * lz if mode_ln.lower().startswith("d") else vals[2])
        grid_dims = None
        for line in f:
            toks = line.split()
            if len(toks) == 3 and all(t.isdigit() for t in toks):
                grid_dims = (int(toks[0]), int(toks[1]), int(toks[2]))
                break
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


def check_scf(oszicar: Path, nelm: int) -> dict:
    lines = oszicar.read_text(errors="replace").splitlines()
    scf_lines = [ln for ln in lines if re.match(r"^\s*(DAV|RMM|CG|CGA|SDA|DMP):\s*\d+", ln)]
    if not scf_lines:
        return {"converged": False, "steps": 0, "last_dE_eV": None}
    toks = scf_lines[-1].split()
    st = int(toks[1])
    de = float(toks[3])
    return {"converged": (st < nelm) and (abs(de) <= 1e-5), "steps": st, "last_dE_eV": de}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--np", type=Path, default=None)
    args_raw, _ = ap.parse_known_args()
    root = args_raw.root.resolve()
    spec = json.loads((root / "repair_manifest.json").read_text())
    np_ranks = int(spec.get("mpi_ranks", 64))
    resp = root / "response"
    work = root / "private_work"
    resp.mkdir(exist_ok=False)
    work.mkdir(exist_ok=False)

    if subprocess.run(["pgrep", "-x", "vasp_std"], capture_output=True).returncode == 0 or subprocess.run(
        ["pgrep", "-x", "vasp_gam"], capture_output=True
    ).returncode == 0:
        raise RuntimeError("Competing vasp process detected; refusing admission")

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    progress = {"status": "RUNNING_SCF_REPAIR", "started_epoch": time.time(), "cases": {}}
    (resp / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")

    exit_code = 2
    t0_all = time.monotonic()
    try:
        for c in spec["cases"]:
            cid = c["case_id"]
            wdir = work / cid
            pdir = resp / "cases" / cid / "vasp_elec"
            wdir.mkdir(parents=True)
            pdir.mkdir(parents=True)
            potcar_bytes = b"".join((POTCAR_ROOT / s / "POTCAR").read_bytes() for s in c["species_order"])
            (wdir / "POSCAR").write_bytes((root / "inputs" / cid / "POSCAR").read_bytes())
            (wdir / "KPOINTS").write_bytes((root / "inputs" / cid / "KPOINTS").read_bytes())
            (wdir / "POTCAR").write_bytes(potcar_bytes)

            # Stage 1: Variational ALGO=All WAVECAR preconditioning without LDIPOL
            (wdir / "INCAR").write_text(c["incar_stage1"])
            vbin = VASP_DIR / c["vasp_binary"]
            t1 = time.monotonic()
            with (pdir / "stage1.stdout").open("xb") as out1, (pdir / "stage1.stderr").open("xb") as err1:
                r1 = subprocess.run(
                    ["nice", "-n", "10", str(MPIRUN), "-np", str(np_ranks), "--bind-to", "core", str(vbin)],
                    cwd=wdir, env=env, stdout=out1, stderr=err1, timeout=1800, check=False
                )
            dt1 = time.monotonic() - t1
            scf1 = check_scf(wdir / "OSZICAR", 120)

            # Stage 2: Variational ALGO=All from WAVECAR with LVHAR=.TRUE., IDIPOL=3, LDIPOL=.TRUE., LORBIT=11
            (wdir / "INCAR").write_text(c["incar_stage2"])
            t2 = time.monotonic()
            with (pdir / "run.stdout").open("xb") as out2, (pdir / "run.stderr").open("xb") as err2:
                r2 = subprocess.run(
                    ["nice", "-n", "10", str(MPIRUN), "-np", str(np_ranks), "--bind-to", "core", str(vbin)],
                    cwd=wdir, env=env, stdout=out2, stderr=err2, timeout=1800, check=False
                )
            dt2 = time.monotonic() - t2
            scf2 = check_scf(wdir / "OSZICAR", 120)

            # Fallback if Stage 2 needed damped linear Kerker density mixing instead of ALGO=All
            if not scf2["converged"]:
                (wdir / "INCAR").write_text(c["incar_stage2_fallback"])
                with (pdir / "fallback.stdout").open("xb") as out3, (pdir / "fallback.stderr").open("xb") as err3:
                    r2 = subprocess.run(
                        ["nice", "-n", "10", str(MPIRUN), "-np", str(np_ranks), "--bind-to", "core", str(vbin)],
                        cwd=wdir, env=env, stdout=out3, stderr=err3, timeout=1800, check=False
                    )
                scf2 = check_scf(wdir / "OSZICAR", 150)

            for fn in ("OUTCAR", "OSZICAR", "DOSCAR"):
                if (wdir / fn).is_file():
                    (pdir / fn).write_bytes((wdir / fn).read_bytes())
            loc_meta = None
            if (wdir / "LOCPOT").is_file():
                prof = extract_locpot_planar_z(wdir / "LOCPOT")
                (pdir / "locpot_planar_z.json").write_text(json.dumps(prof, indent=2, sort_keys=True) + "\n")
                loc_meta = prof["locpot_receipt"]
            # Clean heavy scratch WAVECAR & LOCPOT from private_work after saving planar profile
            for tmpf in ("WAVECAR", "LOCPOT", "CHG", "CHGCAR"):
                if (wdir / tmpf).is_file():
                    (wdir / tmpf).unlink()

            progress["cases"][cid] = {
                "stage1_elapsed_s": dt1,
                "stage1_scf": scf1,
                "stage2_elapsed_s": dt2,
                "stage2_scf": scf2,
                "returncode": r2.returncode,
                "locpot_receipt": loc_meta,
            }
            (resp / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
            if r2.returncode != 0 or not scf2["converged"]:
                raise RuntimeError(f"SCF repair did not converge on {cid}: {progress['cases'][cid]}")

        progress["status"] = "SCF_REPAIR_COMPLETED"
        exit_code = 0
    except BaseException as exc:
        progress["status"] = "FAILED_PRESERVED"
        progress["error"] = str(exc)
        progress["traceback"] = traceback.format_exc()
    finally:
        progress["total_elapsed_s"] = time.monotonic() - t0_all
        progress["exit_code"] = exit_code
        (resp / "progress.json").write_text(json.dumps(progress, indent=2) + "\n")
        files = {
            str(p.relative_to(root)): receipt(p)
            for p in sorted(resp.rglob("*"))
            if p.is_file() and p.name != "terminal.json"
        }
        with (resp / "terminal.json").open("xb") as f:
            f.write((json.dumps(dict(progress, files=files), indent=2, sort_keys=True) + "\n").encode())
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
