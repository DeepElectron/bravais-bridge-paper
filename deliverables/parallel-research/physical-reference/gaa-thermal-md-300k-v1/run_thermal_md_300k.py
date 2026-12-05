#!/usr/bin/env python3
"""Prepare or evaluate the saved 300 K NVT and quench experiment."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE.parent / "gaa-joint4441-relaxation-r1"))
import geometry_metrics as gm
from termination_and_anchoring import format_lammps_atomic_data

MASSES_4 = {1: (28.085, "Si"), 2: (47.867, "Ti"), 3: (14.007, "N"), 4: (183.84, "W")}



MASSES_5 = {1: (28.085, "Si"), 2: (47.867, "Ti"), 3: (14.007, "N"), 4: (183.84, "W"), 5: (1.0080, "H")}



def receipt(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    sz = 0
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
            sz += len(blk)
    return {"bytes": sz, "sha256": h.hexdigest()}



def load_converged_xyz_into_atoms(meta_atoms: list[dict], dump_path: Path) -> list[dict]:
    lines = dump_path.read_text().splitlines()
    xyz_by_id = {}
    for ln in lines[9:]:
        toks = ln.split()
        if len(toks) >= 5:
            xyz_by_id[int(toks[0])] = [float(toks[2]), float(toks[3]), float(toks[4])]
    assert len(xyz_by_id) == len(meta_atoms)
    out = []
    for a in meta_atoms:
        rec = dict(a)
        rec["xyz_A"] = xyz_by_id[int(a["engine_id"])]
        out.append(rec)
    return out



def make_md_deck(
    arm_id: str,
    elem_str: str,
    dt_ps: float,
    tdamp_ps: float,
    md_steps: int,
    snap_every: int,
    seed: int,
) -> str:
    return f"""clear
log ${{out}}/{arm_id}.log
units metal
atom_style atomic/kk
boundary f f f
read_data ${{root}}/inputs/{arm_id}/converged_0k.atomic.data
pair_style grace/3l/kk chunksize 512
pair_coeff * * ${{model}} {elem_str}
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
run_style verlet/kk

include ${{root}}/inputs/{arm_id}/anchors.include.lmp
group free subtract all anchors
velocity anchors set 0.0 0.0 0.0
fix hold anchors setforce/kk 0.0 0.0 0.0

variable Fmag atom sqrt(fx*fx+fy*fy+fz*fz)
compute freeF free reduce max v_Fmag
compute freeT free temp

thermo 20
thermo_style custom step time atoms c_freeT pe ke etotal c_freeF fmax
thermo_modify temp freeT norm no lost error flush yes format float %.17g

timestep {dt_ps}
run 0
write_dump all custom ${{out}}/{arm_id}_pre_md.dump id type x y z fx fy fz modify sort id format float %.17g

velocity free create 300.0 {seed} mom yes rot no dist gaussian temp freeT
dump mdsnap all custom {snap_every} ${{out}}/{arm_id}_md_snapshots.dump id type x y z vx vy vz
dump_modify mdsnap sort id format float %.17g

fix therm free nvt/kk temp 300.0 300.0 {tdamp_ps}
fix_modify therm temp freeT
run {md_steps}
unfix therm
undump mdsnap
write_dump all custom ${{out}}/{arm_id}_end_300k.dump id type x y z vx vy vz fx fy fz modify sort id format float %.17g

# Post-anneal 0 K quench to verify absence of irreversible thermal bond breakage / defect creation
velocity all set 0.0 0.0 0.0
min_style cg/kk
min_modify norm max dmax 0.015
minimize 0.0 0.05 5000 10000
write_dump all custom ${{out}}/{arm_id}_quench.optim id type x y z fx fy fz modify sort id format float %.17g

unfix hold
run 0
write_dump all custom ${{out}}/{arm_id}_quench.raw id type x y z fx fy fz modify sort id format float %.17g
print "THERMAL_MD_QUENCH_DONE_{arm_id}"
"""



REMOTE_MD_RUNNER = r'''#!/usr/bin/env python3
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
'''



def do_prepare() -> dict:
    r1_v5_dir = REPO / "deliverables/parallel-research/physical-reference/gaa-joint-conditioned-relaxation-r1-v5"
    r1_v6_dir = REPO / "deliverables/parallel-research/physical-reference/gaa-joint-chem-passivated-relaxation-r1-v6-h"

    if not (r1_v6_dir / "collection/response/raw/final.raw").is_file():
        raise FileNotFoundError("R1-v6-H collection/response/raw/final.raw not yet collected; collect R1-v6-H first.")

    v5_prep = json.loads((r1_v5_dir / "preparation.json").read_text())
    v5_meta = json.loads((r1_v5_dir / "input/candidate-metadata.json").read_text())
    v5_atoms_0k = load_converged_xyz_into_atoms(v5_meta["atoms"], r1_v5_dir / "collection/response/raw/final.raw")

    v6_prep = json.loads((r1_v6_dir / "preparation.json").read_text())
    v6_meta = json.loads((r1_v6_dir / "input/candidate-metadata.json").read_text())
    v6_atoms_0k = load_converged_xyz_into_atoms(v6_meta["atoms"], r1_v6_dir / "collection/response/raw/final.raw")

    arms_cfg = [
        {
            "arm_id": "r1_v5_300k",
            "atoms": v5_atoms_0k,
            "bounds_A": v5_prep["bounds_A"],
            "masses": MASSES_4,
            "anchors_bytes": (r1_v5_dir / "anchors.include.lmp").read_bytes(),
            "elem_str": "Si Ti N W",
            "dt_ps": 0.001,
            "tdamp_ps": 0.05,
            "md_steps": 2000,
            "snap_every": 200,
            "seed": 20261114,
            "source_final_raw": receipt(r1_v5_dir / "collection/response/raw/final.raw"),
        },
        {
            "arm_id": "r1_v6_h_300k",
            "atoms": v6_atoms_0k,
            "bounds_A": v6_prep["bounds_A"],
            "masses": MASSES_5,
            "anchors_bytes": (r1_v6_dir / "anchors.include.lmp").read_bytes(),
            "elem_str": "Si Ti N W H",
            "dt_ps": 0.0005,
            "tdamp_ps": 0.04,
            "md_steps": 2500,
            "snap_every": 250,
            "seed": 20261115,
            "source_final_raw": receipt(r1_v6_dir / "collection/response/raw/final.raw"),
        },
    ]

    manifest = {"schema": "bravais-bridge/gaa-thermal-md-300k@1", "arms": []}
    for cfg in arms_cfg:
        aid = cfg["arm_id"]
        adir = HERE / "inputs" / aid
        adir.mkdir(parents=True, exist_ok=True)
        data_txt = format_lammps_atomic_data(
            cfg["atoms"],
            cfg["bounds_A"],
            cfg["masses"],
            f"Converged 0 K starting structure for 300 K NVT MD ({aid}, {len(cfg['atoms'])} atoms)",
        )
        (adir / "converged_0k.atomic.data").write_text(data_txt)
        (adir / "anchors.include.lmp").write_bytes(cfg["anchors_bytes"])
        deck = make_md_deck(aid, cfg["elem_str"], cfg["dt_ps"], cfg["tdamp_ps"], cfg["md_steps"], cfg["snap_every"], cfg["seed"])
        (adir / "in_md.lmp").write_text(deck)
        manifest["arms"].append({
            "arm_id": aid,
            "atom_count": len(cfg["atoms"]),
            "dt_ps": cfg["dt_ps"],
            "md_steps": cfg["md_steps"],
            "total_md_time_ps": cfg["dt_ps"] * cfg["md_steps"],
            "snap_every": cfg["snap_every"],
            "source_final_raw": cfg["source_final_raw"],
            "files": {
                "converged_0k.atomic.data": receipt(adir / "converged_0k.atomic.data"),
                "anchors.include.lmp": receipt(adir / "anchors.include.lmp"),
                "in_md.lmp": receipt(adir / "in_md.lmp"),
            },
        })

    (HERE / "worker_md.py").write_text(REMOTE_MD_RUNNER)
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest



def parse_multi_frame_dump(path: Path) -> list[dict]:
    lines = path.read_text().splitlines()
    frames = []
    idx = 0
    while idx < len(lines):
        if lines[idx].strip() != "ITEM: TIMESTEP":
            idx += 1
            continue
        step = int(lines[idx + 1].strip())
        n = int(lines[idx + 3].strip())
        xyz = {}
        for k in range(n):
            toks = lines[idx + 9 + k].split()
            xyz[int(toks[0])] = [float(toks[2]), float(toks[3]), float(toks[4])]
        frames.append({"step": step, "xyz": xyz})
        idx += 9 + n
    return frames



def parse_md_log_thermo(path: Path) -> dict:
    txt = path.read_text()
    md_samples = []
    quench_samples = []
    header = None
    in_min = False
    for ln in txt.splitlines():
        if ln.strip().startswith("min_style"):
            in_min = True
        toks = ln.split()
        if toks and toks[0] == "Step" and "c_freeT" in toks:
            header = toks
            continue
        if header and len(toks) == len(header):
            try:
                vals = [float(x) for x in toks]
                row = dict(zip(header, vals))
                if in_min:
                    quench_samples.append(row)
                else:
                    md_samples.append(row)
            except ValueError:
                header = None
        elif header:
            header = None
    stops = re.findall(r"^\s*Stopping criterion\s*=\s*(.+)$", txt, re.M)
    counts = re.findall(r"Iterations, force evaluations\s*=\s*(\d+)\s+(\d+)", txt)
    return {
        "md_thermo": md_samples,
        "quench_thermo": quench_samples,
        "quench_stopping_criterion": stops[-1].strip() if stops else None,
        "quench_iterations": int(counts[-1][0]) if counts else None,
        "quench_force_evals": int(counts[-1][1]) if counts else None,
    }



def evaluate_all() -> dict:
    raw_dir = HERE / "collection/response/raw"
    config = json.loads(
        (REPO / "deliverables/parallel-research/physical-reference/gaa-spacer-joint-origin-001/attempt-001/public-output/config.json").read_text()
    )
    shells = gm.neighbor_shells(config)
    v5_dir = REPO / "deliverables/parallel-research/physical-reference/gaa-joint-conditioned-relaxation-r1-v5"
    v6_dir = REPO / "deliverables/parallel-research/physical-reference/gaa-joint-chem-passivated-relaxation-r1-v6-h"

    arms_meta = {
        "r1_v5_300k": {
            "meta": json.loads((v5_dir / "input/candidate-metadata.json").read_text()),
            "core": json.loads((v5_dir / "initial-core.json").read_text()),
            "ledger": None,
            "dt_ps": 0.001,
        },
        "r1_v6_h_300k": {
            "meta": json.loads((v6_dir / "input/candidate-metadata.json").read_text()),
            "core": json.loads((v6_dir / "initial-core.json").read_text()),
            "ledger": json.loads((v6_dir / "input/passivation-ledger.json").read_text())["passivant_records"],
            "dt_ps": 0.0005,
        },
    }

    report = {"schema": "bravais-bridge/gaa-thermal-md-300k-evaluation@1", "arms": {}}

    for aid, info in arms_meta.items():
        atoms = info["meta"]["atoms"]
        by_id = {int(a["engine_id"]): a for a in atoms}
        fixed = set(map(int, info["meta"]["explicit_anchor_ids"]))
        free = set(by_id) - fixed
        w_core = [int(i) for i in info["core"]["roles"]["contacts"]["core_ids"]]
        n_ids = [i for i, a in by_id.items() if a["species"] == "N"]
        si_ids = [i for i, a in by_id.items() if a["species"] == "Si"]
        h_ids = [i for i, a in by_id.items() if a["species"] == "H"]

        log_info = parse_md_log_thermo(raw_dir / f"{aid}.log")
        snaps = parse_multi_frame_dump(raw_dir / f"{aid}_md_snapshots.dump")
        pre_fr = parse_multi_frame_dump(raw_dir / f"{aid}_pre_md.dump")[0]
        quench_lines = (raw_dir / f"{aid}_quench.raw").read_text().splitlines()
        quench_xyz, quench_f = {}, {}
        for ln in quench_lines[9:]:
            t = ln.split()
            if len(t) >= 8:
                quench_xyz[int(t[0])] = np.asarray([float(t[2]), float(t[3]), float(t[4])], dtype=float)
                quench_f[int(t[0])] = np.asarray([float(t[5]), float(t[6]), float(t[7])], dtype=float)

        # Determine pre-MD 0 K covalent host for each passivant H atom
        pre_md_h_hosts = {}
        if h_ids:
            pts_n0 = np.asarray([pre_fr["xyz"][i] for i in n_ids], dtype=float)
            pts_si0 = np.asarray([pre_fr["xyz"][i] for i in si_ids], dtype=float)
            tree_n0 = cKDTree(pts_n0)
            tree_si0 = cKDTree(pts_si0)
            for hid in h_ids:
                ph0 = np.asarray(pre_fr["xyz"][hid], dtype=float)
                dn0, in0 = tree_n0.query(ph0, k=1)
                dsi0, isi0 = tree_si0.query(ph0, k=1)
                if float(dn0) <= 1.35:
                    pre_md_h_hosts[hid] = ("N", n_ids[int(in0)], float(dn0))
                else:
                    pre_md_h_hosts[hid] = ("Si", si_ids[int(isi0)], float(dsi0))

        # Compute time-series metrics across MD snapshots
        snap_series = []
        # Lindemann index on 197-atom unanchored W core: delta_L = < sqrt(<r_ij^2>_t - <r_ij>_t^2) / <r_ij>_t >_{NN pairs}
        w_pts0 = np.asarray([pre_fr["xyz"][i] for i in w_core], dtype=float)
        w_tree0 = cKDTree(w_pts0)
        nn_pairs = sorted(w_tree0.query_pairs(r=float(shells["contacts"]["cutoff_A"])))
        pair_dists_t = np.zeros((len(snaps), len(nn_pairs)), dtype=float)

        for s_idx, fr in enumerate(snaps):
            t_ps = fr["step"] * info["dt_ps"]
            pts_n = np.asarray([fr["xyz"][i] for i in n_ids], dtype=float)
            tree_n = cKDTree(pts_n)
            d_nn, _ = tree_n.query(pts_n, k=2)
            min_nn = float(d_nn[:, 1].min())

            min_hh = None
            max_nh = None
            max_sih = None
            desorbed_h_snap = 0
            if h_ids:
                pts_si = np.asarray([fr["xyz"][i] for i in si_ids], dtype=float)
                tree_si = cKDTree(pts_si)
                pts_h = np.asarray([fr["xyz"][i] for i in h_ids], dtype=float)
                d_hh, _ = cKDTree(pts_h).query(pts_h, k=2)
                min_hh = float(d_hh[:, 1].min())
                nh_d, sih_d = [], []
                for hid in h_ids:
                    ph = np.asarray(fr["xyz"][hid], dtype=float)
                    dn, _ = tree_n.query(ph, k=1)
                    dsi, _ = tree_si.query(ph, k=1)
                    dn_f, dsi_f = float(dn), float(dsi)
                    if pre_md_h_hosts[hid][0] == "N":
                        nh_d.append(dn_f)
                    else:
                        sih_d.append(dsi_f)
                    if dn_f > 1.35 and dsi_f > 1.85:
                        desorbed_h_snap += 1
                max_nh = float(max(nh_d)) if nh_d else None
                max_sih = float(max(sih_d)) if sih_d else None

            w_pts = np.asarray([fr["xyz"][i] for i in w_core], dtype=float)
            w_rmsd = float(np.sqrt(np.mean(np.sum((w_pts - w_pts0) ** 2, axis=1))))
            for p_idx, (ia, ib) in enumerate(nn_pairs):
                pair_dists_t[s_idx, p_idx] = float(np.linalg.norm(w_pts[ia] - w_pts[ib]))

            snap_series.append({
                "step": fr["step"],
                "time_ps": round(t_ps, 5),
                "min_d_NN_A": min_nn,
                "min_d_HH_A": min_hh,
                "max_covalent_NH_A": max_nh,
                "max_covalent_SiH_A": max_sih,
                "desorbed_free_H_count": desorbed_h_snap if h_ids else None,
                "w_core_rmsd_vs_0k_A": w_rmsd,
            })

        # Exclude t=0 frame when computing thermal Lindemann fluctuations
        d_sub = pair_dists_t[1:] if len(snaps) > 2 else pair_dists_t
        mean_rij = np.mean(d_sub, axis=0)
        std_rij = np.std(d_sub, axis=0)
        lindemann_w_core = float(np.mean(std_rij / mean_rij))

        # Post-quench C1, C3, C4 audit
        max_free_f_quench = float(max(np.linalg.norm(quench_f[i]) for i in free))
        heavy_atoms = [a for a in atoms if a["species"] != "H"]
        core_ids_by_role = {r: info["core"]["roles"][r]["core_ids"] for r in gm.ROLES}
        quench_coord = gm.coordination(heavy_atoms, quench_xyz, shells, core_ids_by_role)
        w_quench_8fold = float(quench_coord["contacts"]["fraction"])
        w_quench_rms_vs_pre_md = float(
            np.sqrt(np.mean([np.sum((quench_xyz[i] - np.asarray(pre_fr["xyz"][i])) ** 2) for i in w_core]))
        )
        w_quench_rms_vs_raw4441 = float(
            np.sqrt(np.mean([np.sum((quench_xyz[i] - np.asarray(by_id[i]["unmodified_raw_xyz_A"])) ** 2) for i in w_core]))
        )

        pts_n_q = np.asarray([quench_xyz[i] for i in n_ids], dtype=float)
        tree_n_q = cKDTree(pts_n_q)
        min_nn_quench = float(tree_n_q.query(pts_n_q, k=2)[0][:, 1].min())
        min_hh_quench = None
        detached_h_quench = 0
        host_hop_vs_pre_md_quench = 0
        if h_ids:
            pts_si_q = np.asarray([quench_xyz[i] for i in si_ids], dtype=float)
            tree_si_q = cKDTree(pts_si_q)
            pts_h_q = np.asarray([quench_xyz[i] for i in h_ids], dtype=float)
            min_hh_quench = float(cKDTree(pts_h_q).query(pts_h_q, k=2)[0][:, 1].min())
            for hid in h_ids:
                phq = quench_xyz[hid]
                dnq, inq = tree_n_q.query(phq, k=1)
                dsiq, isiq = tree_si_q.query(phq, k=1)
                dnq_f, dsiq_f = float(dnq), float(dsiq)
                if dnq_f > 1.35 and dsiq_f > 1.85:
                    detached_h_quench += 1
                else:
                    q_sp, q_host = ("N", n_ids[int(inq)]) if dnq_f <= 1.35 else ("Si", si_ids[int(isiq)])
                    if (q_sp, q_host) != (pre_md_h_hosts[hid][0], pre_md_h_hosts[hid][1]):
                        host_hop_vs_pre_md_quench += 1

        temps = [s["c_freeT"] for s in log_info["md_thermo"][len(log_info["md_thermo"]) // 4 :]]
        pes = [s["PotEng"] for s in log_info["md_thermo"]]

        report["arms"][aid] = {
            "atom_count": len(atoms),
            "free_atom_count": len(free),
            "total_md_time_ps": snap_series[-1]["time_ps"],
            "equilibrated_temp_mean_K": float(np.mean(temps)),
            "equilibrated_temp_std_K": float(np.std(temps)),
            "pre_md_0k_pe_eV": float(pes[0]),
            "post_quench_0k_pe_eV": (
                float(log_info["quench_thermo"][-1]["PotEng"]) if log_info["quench_thermo"] else None
            ),
            "post_quench_delta_pe_vs_pre_md_eV": (
                float(log_info["quench_thermo"][-1]["PotEng"] - pes[0]) if log_info["quench_thermo"] else None
            ),
            "dynamic_min_d_NN_across_all_snapshots_A": float(min(s["min_d_NN_A"] for s in snap_series)),
            "dynamic_min_d_HH_across_all_snapshots_A": (
                float(min(s["min_d_HH_A"] for s in snap_series)) if h_ids else None
            ),
            "dynamic_max_covalent_NH_A": (
                float(max(s["max_covalent_NH_A"] for s in snap_series)) if h_ids else None
            ),
            "dynamic_max_covalent_SiH_A": (
                float(max(s["max_covalent_SiH_A"] for s in snap_series)) if h_ids else None
            ),
            "n2_dimer_events_300k": sum(1 for s in snap_series if s["min_d_NN_A"] < 1.50),
            "h2_dimer_events_300k": sum(1 for s in snap_series if h_ids and s["min_d_HH_A"] < 1.40),
            "dynamic_desorbed_free_H_events_300k": sum(1 for s in snap_series if h_ids and s["desorbed_free_H_count"] > 0),
            "w_core_lindemann_index_300k": lindemann_w_core,
            "w_core_lindemann_solid_passed_lt_0p10": lindemann_w_core < 0.10,
            "w_core_max_dynamic_rmsd_A": float(max(s["w_core_rmsd_vs_0k_A"] for s in snap_series)),
            "post_quench": {
                "stopping_criterion": log_info["quench_stopping_criterion"],
                "iterations": log_info["quench_iterations"],
                "force_evals": log_info["quench_force_evals"],
                "max_free_force_eV_per_A": max_free_f_quench,
                "C1_passed": max_free_f_quench <= 0.05,
                "min_d_NN_A": min_nn_quench,
                "min_d_HH_A": min_hh_quench,
                "detached_passivant_H_count": detached_h_quench,
                "host_hop_vs_pre_md_count": host_hop_vs_pre_md_quench if h_ids else None,
                "w_core_8fold_retention_fraction": w_quench_8fold,
                "w_core_rms_vs_pre_md_0k_A": w_quench_rms_vs_pre_md,
                "w_core_rms_vs_raw4441_A": w_quench_rms_vs_raw4441,
                "C4_passed": (w_quench_rms_vs_raw4441 <= 0.20) and (w_quench_8fold >= 0.95),
            },
            "snapshot_series": snap_series,
            "md_thermo_series": [
                {
                    "step": int(s["Step"]),
                    "time_ps": round(float(s["Time"]), 5),
                    "temp_K": float(s["c_freeT"]),
                    "pe_eV": float(s["PotEng"]),
                    "ke_eV": float(s["KinEng"]),
                    "etot_eV": float(s["TotEng"]),
                }
                for s in log_info["md_thermo"]
            ],
        }

    (HERE / "evaluation-thermal-md-300k.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        do_prepare()
    else:
        evaluate_all()


if __name__ == "__main__":
    main()
