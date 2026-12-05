#!/usr/bin/env python3
"""Generate the original LAMMPS deck or evaluate a supplied R2 response."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
R2_DIR = HERE.parent
REPO = HERE.parents[4]

OWNERS = {
    "contact": {
        "atoms": 730651,
        "source_bytes": 48242242,
        "source_sha256": "e408feb686c6201fa60abdedb6effea3b73e0a5a691cd8d7a146cfac7b061f30",
        "data_filename": "contact-endpoint.atomic.data",
        "advised_v2_sec_per_iter": 1542.893681867,
        "advised_v2_sec_per_feval": 308.5787363734
    },
    "body": {
        "atoms": 726752,
        "source_bytes": 47983964,
        "source_sha256": "6fe618f13cf9974e65f933a017bb52f3e7f1bbc528656d50afb17064348b0d05",
        "data_filename": "body-endpoint.atomic.data",
        "advised_v2_sec_per_iter": 454.0864060623678,
        "advised_v2_sec_per_feval": 443.8822171620899
    }
}

BINARY_PIN = {
    "bytes": 122566696,
    "sha256": "ef1cc9967ccb75997ab174e81e5618fe6a17969cba90c9d9a336b1d7b7ee2b41"
}
MODEL_PIN = {
    "bytes": 441377086,
    "sha256": "10d390ebb8d4ee36bd9ea3df268327dbb92de598fabcec40d0e6a93085422916"
}


def receipt(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    sz = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            sz += len(chunk)
    return {"bytes": sz, "sha256": h.hexdigest()}



def make_deck(owner: str, data_filename: str, timeout_sec: int, max_iter: int = 5000, max_eval: int = 10000) -> str:
    tag = owner.upper()
    return f"""clear
log ${{out}}/r2.log
units metal
atom_style atomic/kk
boundary f f f
read_data ${{root}}/input/{data_filename}
pair_style grace/3l/kk chunksize 512
pair_coeff * * ${{model}} Si W
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
run_style verlet/kk

group anchors empty
group free subtract all anchors
velocity all set 0.0 0.0 0.0
variable Fmag atom sqrt(fx*fx+fy*fy+fz*fz)
compute freeF free reduce max v_Fmag
thermo 1
thermo_style custom step atoms pe dt c_freeF fmax fnorm
thermo_modify norm no lost error flush yes format float %.17g

timer timeout {timeout_sec} every 1
fix initialize_mass all nve/kk
run 0
unfix initialize_mass
write_dump all custom ${{out}}/initial.raw id type x y z fx fy fz modify sort id format float %.17g
print "R2_{tag}_INITIAL_RAW_SAVED"

fix hold anchors setforce/kk 0.0 0.0 0.0
dump path all custom 100 ${{root}}/retained/trajectory.dump id type x y z
dump_modify path sort id format float %.17g
timestep 0.001
min_style cg/kk
min_modify norm max
minimize 0.0 0.05 {max_iter} {max_eval}
timer timeout off
write_dump all custom ${{out}}/final.optim id type x y z fx fy fz modify sort id format float %.17g
undump path

unfix hold
run 0
write_dump all custom ${{out}}/final.raw id type x y z fx fy fz modify sort id format float %.17g
print "R2_{tag}_FINAL_RAW_SAVED_NOT_DELIVERY_ACCEPTANCE"
"""



def load_helper(name: str):
    path = R2_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_r2_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod



def load_dump(path: Path, n: int) -> dict:
    values = np.empty((n, 6), dtype=np.float64)
    types = np.empty(n, dtype=np.uint8)
    seen = np.zeros(n, dtype=bool)
    with path.open() as stream:
        assert stream.readline().rstrip() == "ITEM: TIMESTEP"
        step = int(stream.readline())
        assert stream.readline().rstrip() == "ITEM: NUMBER OF ATOMS"
        assert int(stream.readline()) == n
        assert stream.readline().rstrip() == "ITEM: BOX BOUNDS ff ff ff"
        bounds = np.asarray([list(map(float, stream.readline().split())) for _ in range(3)], dtype=np.float64)
        assert stream.readline().rstrip() == "ITEM: ATOMS id type x y z fx fy fz"
        for _ in range(n):
            f = stream.readline().split()
            ident, typ = int(f[0]), int(f[1])
            seen[ident - 1] = True
            types[ident - 1] = typ
            values[ident - 1] = f[2:]
    assert seen.all()
    return {
        "step": step,
        "types": types,
        "values": values,
        "bounds": bounds,
        "finite": bool(np.isfinite(values).all()),
        "inside": bool(np.all((values[:, :3] >= bounds[:, 0]) & (values[:, :3] <= bounds[:, 1]))),
    }



def evaluate_owner(owner: str, coll_override: Path | None = None, w_w_dft_eq_A: float = 2.4050) -> dict:
    info = OWNERS[owner]
    n = info["atoms"]
    coll = coll_override.resolve() if coll_override is not None else (HERE / f"collection-{owner}")
    rawdir = coll / "response/raw"
    term = json.loads((coll / "response/terminal.json").read_text())

    geometry = json.loads((R2_DIR / f"initial-geometry-{owner}.json").read_text())
    interface = json.loads((R2_DIR / f"initial-interface-{owner}.json").read_text())
    with np.load(R2_DIR / f"initial-coordinates-{owner}.npz", allow_pickle=False) as s:
        frozen = {k: s[k] for k in s.files}
    with np.load(R2_DIR / f"initial-interface-cohort-{owner}.npz", allow_pickle=False) as s:
        cohort = {k: s[k] for k in s.files}

    ids, types = frozen["ids"], frozen["types"]
    frames = {
        label: load_dump(rawdir / fn, n)
        for label, fn in (("initial", "initial.raw"), ("optim", "final.optim"), ("raw", "final.raw"))
    }

    log_txt = (rawdir / "r2.log").read_text()
    stops = re.findall(r"^\s*Stopping criterion\s*=\s*(.+)$", log_txt, re.M)
    counts = re.findall(r"Iterations, force evaluations\s*=\s*(\d+)\s+(\d+)", log_txt)
    min_times = re.findall(r"Minimization time\s*=\s*([0-9.eE+-]+)", log_txt)
    samples, header = [], None
    for ln in log_txt.splitlines():
        f = ln.split()
        if f and f[0] == "Step" and "PotEng" in f and "c_freeF" in f:
            header = f
            continue
        if header and len(f) == len(header):
            try:
                samples.append(dict(zip(header, map(float, f))))
            except ValueError:
                header = None
        elif header:
            header = None

    force = frames["raw"]["values"][:, 3:]
    fnorm = np.hypot(np.hypot(force[:, 0], force[:, 1]), force[:, 2])
    worst = int(np.argmax(fnorm))
    init_force = frames["initial"]["values"][:, 3:]
    init_fnorm = np.hypot(np.hypot(init_force[:, 0], init_force[:, 1]), init_force[:, 2])

    xyz_ini = frames["initial"]["values"][:, :3]
    xyz_fin = frames["raw"]["values"][:, :3]
    orig_box = np.asarray(geometry["engine_box_A"], dtype=np.float64)

    c2_checks = {
        "complete_original_ID_type_inventory": all(np.array_equal(fr["types"], types) for fr in frames.values()),
        "all_saved_coordinates_and_forces_finite": all(fr["finite"] for fr in frames.values()),
        "original_FFF_box_unchanged": all(np.array_equal(fr["bounds"], orig_box) for fr in frames.values()),
        "all_saved_coordinates_inside_box": all(fr["inside"] for fr in frames.values()),
        "initial_XYZ_bitwise_equal_to_frozen_REGION": np.array_equal(
            np.ascontiguousarray(xyz_ini).view(np.uint8),
            np.ascontiguousarray(frozen["xyz_A"]).view(np.uint8),
        ),
        "engine_exited_zero": term["engine_exit_code"] == 0,
    }
    c2_pass = all(c2_checks.values())

    species = {1: "Si", 2: "W"}
    radii = {1: 1.11, 2: 1.62}
    dft_floors = {
        ("Si", "Si"): round(0.80 * 2.3517, 6),
        ("Si", "W"): round(0.80 * 2.6200, 6),
        ("W", "W"): round(0.80 * w_w_dft_eq_A, 6),
    }

    def compute_pairs(coords: np.ndarray) -> list[dict]:
        idx = {t: np.flatnonzero(types == t) for t in (1, 2)}
        trees = {t: cKDTree(coords[idx[t]]) for t in (1, 2)}
        rows = []
        for l, r in itertools.combinations_with_replacement((1, 2), 2):
            li, ri = idx[l], idx[r]
            d_min = math.inf
            best_pair = None
            cordero_thr = round(0.80 * (radii[l] + radii[r]), 6)
            dft_thr = dft_floors[(species[l], species[r])]
            for start in range(0, len(li), 32768):
                hosts = li[start:start + 32768]
                _, near = trees[r].query(coords[hosts], k=2 if l == r else 1, eps=0, workers=1)
                if l == r:
                    t0, t1 = ri[near[:, 0]], ri[near[:, 1]]
                    tgt = np.where(t0 != hosts, t0, t1)
                else:
                    tgt = ri[near]
                delta = coords[hosts] - coords[tgt]
                d = np.hypot(np.hypot(delta[:, 0], delta[:, 1]), delta[:, 2])
                q = int(np.argmin(d))
                cand = (min(int(ids[hosts[q]]), int(ids[tgt[q]])), max(int(ids[hosts[q]]), int(ids[tgt[q]])))
                if float(d[q]) < d_min:
                    d_min, best_pair = float(d[q]), cand
            if l == r:
                below_cordero = len(trees[l].query_pairs(r=cordero_thr - 1e-12))
                below_dft = len(trees[l].query_pairs(r=dft_thr - 1e-12))
            else:
                below_cordero = sum(len(x) for x in trees[l].query_ball_tree(trees[r], r=cordero_thr - 1e-12))
                below_dft = sum(len(x) for x in trees[l].query_ball_tree(trees[r], r=dft_thr - 1e-12))
            rows.append({
                "species_pair": [species[l], species[r]],
                "atom_ids": list(best_pair),
                "minimum_A": d_min,
                "cordero_unadjusted_threshold_A": cordero_thr,
                "cordero_passed": d_min >= cordero_thr,
                "pairs_below_cordero": below_cordero,
                "dft_calibrated_threshold_A": dft_thr,
                "dft_calibrated_passed": d_min >= dft_thr,
                "pairs_below_dft_calibrated": below_dft,
            })
        return rows

    pair_ini = compute_pairs(xyz_ini)
    pair_fin = compute_pairs(xyz_fin)
    geo_fin = load_helper("geometry_metrics").measure_final(ids, types, xyz_fin, geometry, frozen)
    c6_fin = load_helper("measure_interface").measure_final(ids, types, xyz_fin, interface, cohort)

    disp = np.hypot(
        np.hypot(xyz_fin[:, 0] - frozen["xyz_A"][:, 0], xyz_fin[:, 1] - frozen["xyz_A"][:, 1]),
        xyz_fin[:, 2] - frozen["xyz_A"][:, 2],
    )
    iters = int(counts[0][0]) if counts else 0
    fevals = int(counts[0][1]) if counts else 0
    min_wall_s = float(min_times[0]) if min_times else None
    sec_per_iter = (term["engine_elapsed_seconds"] / iters) if iters > 0 else None
    sec_per_feval = (term["engine_elapsed_seconds"] / (fevals + 2)) if fevals > 0 else None
    min_only_sec_per_feval = (min_wall_s / fevals) if (min_wall_s and fevals > 0) else None

    max_f = float(fnorm[worst])
    rms_f = math.sqrt(float(np.mean(fnorm * fnorm)))
    init_max_f = float(np.max(init_fnorm))
    init_rms_f = math.sqrt(float(np.mean(init_fnorm * init_fnorm)))

    c1_strict = (max_f <= 0.05) and (iters <= 5000)
    c3_cordero = all(r["cordero_passed"] for r in pair_fin)
    c3_dft = all(r["dft_calibrated_passed"] for r in pair_fin)
    c4_pass = bool(geo_fin["C4"]["passed_applicable_initial_cores"])
    c5_pass = bool(geo_fin["C5"]["passed"])

    out = {
        "status": "R2_HALO_STAGED_V4_UVM_ENDPOINT_EVALUATED",
        "owner": owner,
        "collection_path": str(coll),
        "atom_count": n,
        "stopping_criterion": stops[0].strip() if stops else None,
        "iterations": iters,
        "force_evaluations": fevals,
        "engine_elapsed_seconds": term["engine_elapsed_seconds"],
        "minimization_loop_seconds": min_wall_s,
        "seconds_per_iteration": sec_per_iter,
        "seconds_per_force_eval": sec_per_feval,
        "min_loop_seconds_per_force_eval": min_only_sec_per_feval,
        "speedup_vs_advised_v2": {
            "per_iteration_speedup_x": (info["advised_v2_sec_per_iter"] / sec_per_iter) if sec_per_iter else None,
            "per_feval_speedup_x": (info["advised_v2_sec_per_feval"] / sec_per_feval) if sec_per_feval else None,
            "advised_v2_sec_per_iter": info["advised_v2_sec_per_iter"],
            "advised_v2_sec_per_feval": info["advised_v2_sec_per_feval"],
        },
        "sampled_resources": {
            "maximum_owned_rss_bytes": term["maximum_sampled_owned_rss_bytes"],
            "minimum_available_memory_bytes": term["minimum_sampled_available_memory_bytes"],
            "minimum_gpu0_free_MiB": term["minimum_sampled_gpu0_free_MiB"],
            "admission_gpu0_free_MiB": term.get("admission_gpu0_free_MiB"),
        },
        "energy_eV": {
            "initial_run0_eV": samples[0]["PotEng"],
            "final_run0_eV": samples[-1]["PotEng"],
            "delta_eV": samples[-1]["PotEng"] - samples[0]["PotEng"],
            "delta_meV_per_atom": 1000.0 * (samples[-1]["PotEng"] - samples[0]["PotEng"]) / n,
        },
        "forces_eV_per_A": {
            "initial_max_norm": init_max_f,
            "initial_rms_norm": init_rms_f,
            "final_max_norm": max_f,
            "final_rms_norm": rms_f,
            "final_max_atom_id": int(ids[worst]),
            "final_max_species": species[int(types[worst])],
            "fraction_atoms_below_0p05_eV_per_A": float(np.mean(fnorm <= 0.05)),
            "fraction_atoms_below_0p10_eV_per_A": float(np.mean(fnorm <= 0.10)),
            "fraction_atoms_below_0p20_eV_per_A": float(np.mean(fnorm <= 0.20)),
        },
        "displacement_A": {
            "all_rms_A": math.sqrt(float(np.mean(disp * disp))),
            "all_max_A": float(np.max(disp)),
            "q50_A": float(np.quantile(disp, 0.50)),
            "q99_A": float(np.quantile(disp, 0.99)),
        },
        "criteria": {
            "C1_strict_0p05": c1_strict,
            "C2_integrity": c2_pass,
            "C3_cordero_unadjusted": c3_cordero,
            "C3_dft_calibrated": c3_dft,
            "C4_unanchored_cores": c4_pass,
            "C5_cad_envelope": c5_pass,
        },
        "C2_checks": c2_checks,
        "C3_initial_pairs": pair_ini,
        "C3_final_pairs": pair_fin,
        "C4": geo_fin["C4"],
        "C5": geo_fin["C5"],
        "C6": c6_fin,
        "thermo_step_count": len(samples),
        "thermo_samples": samples,
        "terminal_pin": receipt(coll / "response/terminal.json"),
    }
    out_path = coll.parent / f"evaluation-{owner}-halo-staged.json"
    with out_path.open("x") as stream:
        json.dump(out, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return out



def stage_run(root, owner, source, binary, model, timeout):
    inputs = OWNERS[owner]
    data_pin = {"bytes": inputs["source_bytes"], "sha256": inputs["source_sha256"]}
    for path, expected in ((source, data_pin), (binary, BINARY_PIN), (model, MODEL_PIN)):
        if receipt(path) != expected:
            raise ValueError(f"Input differs from the experiment pin: {path}")
    control = root / "control"
    root.mkdir()
    control.mkdir()
    config = {
        "owner": owner,
        "atoms": inputs["atoms"],
        "source_data": str(source.resolve()),
        "data_filename": inputs["data_filename"],
        "source_bytes": data_pin["bytes"],
        "source_sha256": data_pin["sha256"],
        "binary": str(binary.resolve()),
        "binary_pin": BINARY_PIN,
        "model": str(model.resolve()),
        "model_pin": MODEL_PIN,
        "timeout_sec": timeout,
        "hard_wall_sec": timeout + 900,
        "max_iter": 5000,
        "max_eval": 10000,
    }
    (control / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (control / "in_relax.lmp").write_text(make_deck(owner, config["data_filename"], timeout))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner", choices=OWNERS)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--deck", type=Path)
    action.add_argument("--collection", type=Path)
    action.add_argument("--stage", type=Path, metavar="FRESH_DIRECTORY")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--timeout-sec", type=int, default=1800)
    args = parser.parse_args()
    if args.stage is not None:
        if any(path is None for path in (args.source, args.binary, args.model)):
            parser.error("--stage requires --source, --binary and --model")
        stage_run(args.stage, args.owner, args.source, args.binary, args.model, args.timeout_sec)
    elif args.deck is not None:
        deck = make_deck(args.owner, OWNERS[args.owner]["data_filename"], args.timeout_sec)
        with args.deck.open("x") as stream:
            stream.write(deck)
    else:
        evaluate_owner(args.owner, args.collection)


if __name__ == "__main__":
    main()
