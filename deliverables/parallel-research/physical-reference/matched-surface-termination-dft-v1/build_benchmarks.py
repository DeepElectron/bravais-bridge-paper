#!/usr/bin/env python3
"""Build 5 matched VASP 6.5.1 PBE + GRACE-3L surface/interface termination benchmarks.

Cases:
  1. case_a_w_stepped_ridge_v1 (20 W): BCC W(001) 2x2 stepped/ridge slab with 3-coord
     apex, 4/5-coord step/terrace, and 8-coord bulk interior.
  2. case_b1_tin_stepped_edge_v1 (14 atoms: 7 Ti, 7 N): Rocksalt TiN(001) slab with
     stoichiometric [100] 3-coordinated step ribbon.
  3. case_b2_tin001_w001_interface_v1 (15 atoms: 5 Ti, 5 N, 5 W): Coherent TiN(001)/W(001)
     heterointerface relaxed to ionic force equilibrium (EDIFFG = -0.02 eV/A).
  4. case_c1_r1_spacer_unpruned_v1 (R1 right_spacer N4393-N4398 local pocket, unpruned):
     Demonstrates spontaneous N2 dimerization (d ~ 1.10 A) of 1-coordinated N radicals.
  5. case_c2_r1_spacer_pruned_v1 (same R1 right_spacer pocket after min_coord>=2 pruning):
     Demonstrates complete elimination of N2 formation (min d(N-N) > 2.5 A).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]

MASSES = {"Si": 28.085, "Ti": 47.867, "N": 14.007, "W": 183.84}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_text(path: Path, text: str) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode()
    path.write_bytes(raw)
    return {"path": str(path.relative_to(HERE)), "bytes": len(raw), "sha256": sha256_bytes(raw)}


def format_poscar(comment: str, cell_diag: tuple[float, float, float], species_order: list[str], atoms: list[dict]) -> str:
    grouped = {s: [a for a in atoms if a["species"] == s] for s in species_order}
    ordered = [a for s in species_order for a in grouped[s]]
    lines = [
        comment,
        "1.0",
        f"  {cell_diag[0]:.12f}  0.000000000000  0.000000000000",
        f"  0.000000000000  {cell_diag[1]:.12f}  0.000000000000",
        f"  0.000000000000  0.000000000000  {cell_diag[2]:.12f}",
        "  " + "  ".join(species_order),
        "  " + "  ".join(str(len(grouped[s])) for s in species_order),
        "Selective dynamics",
        "Cartesian",
    ]
    for a in ordered:
        x, y, z = a["xyz"]
        flag = "F F F" if a["fixed"] else "T T T"
        lines.append(f"  {x:.12f}  {y:.12f}  {z:.12f}  {flag}")
    lines.append("")
    return "\n".join(lines), ordered


def format_lammps_case(
    case_id: str,
    cell_diag: tuple[float, float, float],
    species_order: list[str],
    ordered_atoms: list[dict],
    ftol: float = 0.02,
) -> tuple[str, str]:
    type_map = {s: idx + 1 for idx, s in enumerate(species_order)}
    dlines = [
        f"Matched benchmark {case_id}",
        "",
        f"{len(ordered_atoms)} atoms",
        f"{len(species_order)} atom types",
        "",
        f"0.0 {cell_diag[0]:.12f} xlo xhi",
        f"0.0 {cell_diag[1]:.12f} ylo yhi",
        f"0.0 {cell_diag[2]:.12f} zlo zhi",
        "",
        "Masses",
        "",
    ]
    for s, tid in type_map.items():
        dlines.append(f"{tid} {MASSES[s]:.8f} # {s}")
    dlines.extend(["", "Atoms # atomic", ""])
    fixed_ids = []
    for idx, a in enumerate(ordered_atoms, start=1):
        x, y, z = a["xyz"]
        dlines.append(f"{idx} {type_map[a['species']]} {x:.12f} {y:.12f} {z:.12f}")
        if a["fixed"]:
            fixed_ids.append(idx)
    dlines.append("")

    elem_str = " ".join(species_order)
    anchor_line = f"group anchors id {' '.join(map(str, fixed_ids))}" if fixed_ids else "group anchors empty"
    in_lines = [
        "clear",
        "log ${out}/grace.log",
        "units metal",
        "atom_style atomic/kk",
        "boundary p p p",
        "read_data ${case_dir}/structure.atomic.data",
        "pair_style grace/3l/kk chunksize 512",
        f"pair_coeff * * ${{model}} {elem_str}",
        "neighbor 2.0 bin",
        "neigh_modify every 1 delay 0 check yes",
        "run_style verlet/kk",
        anchor_line,
        "group free subtract all anchors",
        "velocity all set 0.0 0.0 0.0",
        "variable Fmag atom sqrt(fx*fx+fy*fy+fz*fz)",
        "compute freeF free reduce max v_Fmag",
        "thermo 10",
        "thermo_style custom step atoms pe c_freeF fmax fnorm",
        "thermo_modify norm no lost error flush yes format float %.17g",
        "fix initm all nve/kk",
        "run 0",
        "unfix initm",
        "write_dump all custom ${out}/initial.raw id type x y z fx fy fz modify sort id format float %.17g",
        "fix hold anchors setforce/kk 0.0 0.0 0.0",
        "min_style cg/kk",
        "min_modify norm max",
        f"minimize 0.0 {ftol} 2000 5000",
        "write_dump all custom ${out}/final.optim id type x y z fx fy fz modify sort id format float %.17g",
        "unfix hold",
        "run 0",
        "write_dump all custom ${out}/final.raw id type x y z fx fy fz modify sort id format float %.17g",
        'print "GRACE_CASE_DONE"',
        "",
    ]
    return "\n".join(dlines), "\n".join(in_lines)


def build_case_a() -> dict:
    a0 = 3.1651709263907075
    cell = (2.0 * a0, 2.0 * a0, 18.0)
    z0 = 2.0
    atoms = []
    # BCC (001) planes: even l at (ix*a0, iy*a0), odd l at ((ix+0.5)*a0, (iy+0.5)*a0), dz = 0.5*a0
    for layer in range(6):
        z = z0 + 0.5 * a0 * layer
        for ix in range(2):
            for iy in range(2):
                if layer == 4 and (ix, iy) == (1, 1):
                    # Step vacancy creating 3-coordinated apex support
                    continue
                if layer == 5 and (ix, iy) != (0, 0):
                    # Single ridge/apex atom at (0.5*a0, 0.5*a0, z0 + 2.5*a0) bonded to (0,0), (1,0), (0,1) on layer 4 -> CN=3!
                    continue
                shift = 0.5 * a0 if (layer % 2 == 1) else 0.0
                x = ix * a0 + shift
                y = iy * a0 + shift
                atoms.append({"species": "W", "xyz": [x, y, z], "fixed": layer < 2, "tag": f"L{layer}_{ix}_{iy}"})
    return {
        "case_id": "case_a_w_stepped_ridge_v1",
        "description": "BCC W(001) 2x2 stepped/apex slab spanning CN=3 apex, CN=4-6 step/terrace, and CN=8 bulk interior.",
        "cell_diag": cell,
        "species_order": ["W"],
        "vasp_binary": "vasp_std",
        "kpoints": (4, 4, 1),
        "ismear": 1,
        "sigma": 0.20,
        "encut": 500,
        "ediffg": -0.02,
        "nsw": 60,
        "atoms": atoms,
    }


def build_case_b1() -> dict:
    a0 = 4.240
    d = 0.5 * a0  # 2.120 A
    cell = (a0, a0, 18.0)
    z0 = 2.0
    atoms = []
    # Rocksalt TiN(001): in 1x1 conventional cell (4.24 x 4.24), each (001) plane at z = z0 + l*d has 2 Ti and 2 N:
    # (ix, iy) in {0,1}^2 at (ix*d, iy*d): species is Ti if (ix+iy+l)%2==0 else N.
    for layer in range(3):
        z = z0 + layer * d
        for ix in range(2):
            for iy in range(2):
                sp = "Ti" if (ix + iy + layer) % 2 == 0 else "N"
                atoms.append({"species": sp, "xyz": [ix * d, iy * d, z], "fixed": layer == 0, "tag": f"L{layer}_{ix}_{iy}"})
    # Layer 3: [100] stoichiometric step ribbon (iy = 0 only -> 1 Ti + 1 N, each having 2 neighbors along x + 1 below = CN 3!)
    layer = 3
    z = z0 + layer * d
    for ix in range(2):
        iy = 0
        sp = "Ti" if (ix + iy + layer) % 2 == 0 else "N"
        atoms.append({"species": sp, "xyz": [ix * d, iy * d, z], "fixed": False, "tag": f"step_{sp}_{ix}"})
    return {
        "case_id": "case_b1_tin_stepped_edge_v1",
        "description": "Rocksalt TiN(001) slab with stoichiometric [100] 3-coordinated Ti-N step edge.",
        "cell_diag": cell,
        "species_order": ["Ti", "N"],
        "vasp_binary": "vasp_std",
        "kpoints": (5, 5, 1),
        "ismear": 1,
        "sigma": 0.20,
        "encut": 500,
        "ediffg": -0.02,
        "nsw": 60,
        "atoms": atoms,
    }


def build_case_b2() -> dict:
    # Read exact coordinates from benchmarks/nanosheet/tin_w_coupon_v1/POSCAR
    poscar = (REPO / "benchmarks/nanosheet/tin_w_coupon_v1/POSCAR").read_text().splitlines()
    ax = float(poscar[2].split()[0])
    ay = float(poscar[3].split()[1])
    sp_names = poscar[5].split()
    sp_counts = [int(x) for x in poscar[6].split()]
    # Check whether Direct or Cartesian:
    mode_idx = 7 if poscar[7].strip().lower()[0] in ("d", "c") else 8
    mode = poscar[mode_idx].strip().lower()[0]
    cz_old = float(poscar[4].split()[2])
    raw_coords = []
    idx = mode_idx + 1
    for sp, cnt in zip(sp_names, sp_counts):
        for _ in range(cnt):
            vals = [float(v) for v in poscar[idx].split()[:3]]
            if mode == "d":
                vals = [vals[0] * ax, vals[1] * ay, vals[2] * cz_old]
            raw_coords.append((sp, vals))
            idx += 1
    z_min = min(v[2] for _, v in raw_coords)
    atoms = []
    # Shift z so lowest W atom sits at z = 2.5 A inside a 23.0 A cell (>12 A vacuum)
    for sp, (x, y, z) in raw_coords:
        z_new = z - z_min + 2.5
        is_bottom_w = abs(z - z_min) < 1e-4 and sp == "W"
        atoms.append({"species": sp, "xyz": [x, y, z_new], "fixed": is_bottom_w, "tag": f"{sp}_{z_new:.2f}"})
    return {
        "case_id": "case_b2_tin001_w001_interface_v1",
        "description": "Coherent TiN(001)/W(001) heterointerface relaxed from 1.85 A initial gap to PBE/GRACE equilibrium.",
        "cell_diag": (ax, ay, 23.0),
        "species_order": ["Ti", "N", "W"],
        "vasp_binary": "vasp_std",
        "kpoints": (6, 6, 1),
        "ismear": 1,
        "sigma": 0.20,
        "encut": 520,
        "ediffg": -0.02,
        "nsw": 60,
        "atoms": atoms,
    }


def build_cases_c1_c2() -> tuple[dict, dict]:
    meta = json.loads(
        (REPO / "deliverables/parallel-research/physical-reference/gaa-joint4441-force-step-grace-001/input/candidate-metadata.json").read_text()
    )
    by_id = {a["engine_id"]: a for a in meta["atoms"]}
    mid = 0.5 * (np.asarray(by_id[4393]["xyz_A"]) + np.asarray(by_id[4398]["xyz_A"]))
    pocket = [
        a for a in meta["atoms"]
        if a["region"] == "spacers" and float(np.linalg.norm(np.asarray(a["xyz_A"]) - mid)) <= 4.8
    ]
    pocket.sort(key=lambda a: a["engine_id"])
    xyz = np.asarray([a["xyz_A"] for a in pocket], dtype=float)
    mins = xyz.min(axis=0)
    maxs = xyz.max(axis=0)
    pad = 3.5  # >= 7.0 A vacuum clearance across periodic boundaries (> 6.0 A GRACE cutoff)
    cell = tuple(float(np.ceil((maxs[k] - mins[k] + 2.0 * pad) * 2.0) / 2.0) for k in range(3))

    c1_atoms = []
    for a in pocket:
        p = np.asarray(a["xyz_A"], dtype=float)
        r_mid = float(np.linalg.norm(p - mid))
        shifted = (p - mins + pad).tolist()
        c1_atoms.append(
            {
                "species": a["species"],
                "xyz": shifted,
                "fixed": r_mid > 3.0,
                "r1_engine_id": a["engine_id"],
                "tag": f"R1_{a['engine_id']}_{a['species']}",
            }
        )

    # Apply our exact min_coord>=2 rule to mobile inner atoms (exempting fixed outer boundary shell):
    alive = {a["r1_engine_id"]: a for a in c1_atoms}
    while True:
        rem = []
        ids = sorted(alive)
        pts = np.asarray([alive[i]["xyz"] for i in ids], dtype=float)
        tree = cKDTree(pts)
        for idx, aid in enumerate(ids):
            if alive[aid]["fixed"]:
                continue
            sp = alive[aid]["species"]
            cnt = sum(
                1 for j in tree.query_ball_point(pts[idx], 2.25, eps=0.0)
                if ids[j] != aid and alive[ids[j]]["species"] != sp
            )
            if cnt < 2:
                rem.append(aid)
        if not rem:
            break
        for aid in rem:
            del alive[aid]
    c2_atoms = [alive[i] for i in sorted(alive)]

    common = {
        "cell_diag": cell,
        "species_order": ["Si", "N"],
        "vasp_binary": "vasp_gam",
        "kpoints": (1, 1, 1),
        "ismear": 0,
        "sigma": 0.12,
        "encut": 450,
        "ediffg": -0.02,
        "nsw": 80,
    }
    case_c1 = {
        "case_id": "case_c1_r1_spacer_unpruned_v1",
        "description": "Literal R1 right_spacer pocket around 1-coordinated N4393/N4398 (unpruned, 18 atoms).",
        "atoms": c1_atoms,
        **common,
    }
    case_c2 = {
        "case_id": "case_c2_r1_spacer_pruned_v1",
        "description": "Same R1 right_spacer pocket after min_coord>=2 pruning removes dangling N4393/N4398 (16 atoms).",
        "atoms": c2_atoms,
        **common,
    }
    return case_c1, case_c2


def format_incar(case: dict) -> str:
    lines = [
        f"SYSTEM = {case['case_id']}",
        "PREC = Accurate",
        f"ENCUT = {case['encut']}",
        "EDIFF = 1E-6",
        f"EDIFFG = {case['ediffg']}",
        "IBRION = 2",
        f"NSW = {case['nsw']}",
        "POTIM = 0.35",
        "ISIF = 2",
        "ALGO = Normal",
        "AMIN = 0.01",
        f"ISMEAR = {case['ismear']}",
        f"SIGMA = {case['sigma']}",
        "ISPIN = 1",
        "ISYM = 0",
        "LASPH = .TRUE.",
        "ADDGRID = .TRUE.",
        "LREAL = .FALSE.",
        "LWAVE = .FALSE.",
        "LCHARG = .FALSE.",
        "NELM = 140",
        "NCORE = 4",
        "",
    ]
    return "\n".join(lines)


def format_kpoints(kpts: tuple[int, int, int]) -> str:
    return f"Gamma-centered mesh\n0\nGamma\n{kpts[0]} {kpts[1]} {kpts[2]}\n0 0 0\n"


def main() -> int:
    c1, c2 = build_cases_c1_c2()
    cases = [build_case_a(), build_case_b1(), build_case_b2(), c1, c2]
    manifest = {"schema": "bravais-bridge/matched-surface-termination-dft@1", "cases": []}

    for case in cases:
        cid = case["case_id"]
        cdir = HERE / "cases" / cid
        poscar_txt, ordered = format_poscar(cid, case["cell_diag"], case["species_order"], case["atoms"])
        incar_txt = format_incar(case)
        kpts_txt = format_kpoints(case["kpoints"])
        lmp_data_txt, lmp_in_txt = format_lammps_case(cid, case["cell_diag"], case["species_order"], ordered, ftol=0.02)

        files = {
            "POSCAR": write_text(cdir / "POSCAR", poscar_txt),
            "INCAR": write_text(cdir / "INCAR", incar_txt),
            "KPOINTS": write_text(cdir / "KPOINTS", kpts_txt),
            "structure.atomic.data": write_text(cdir / "structure.atomic.data", lmp_data_txt),
            "in_grace.lmp": write_text(cdir / "in_grace.lmp", lmp_in_txt),
            "atoms.json": write_text(cdir / "atoms.json", json.dumps(ordered, indent=2, sort_keys=True) + "\n"),
        }
        vol = float(case["cell_diag"][0] * case["cell_diag"][1] * case["cell_diag"][2])
        manifest["cases"].append(
            {
                "case_id": cid,
                "description": case["description"],
                "atom_count": len(ordered),
                "free_atom_count": sum(1 for a in ordered if not a["fixed"]),
                "fixed_atom_count": sum(1 for a in ordered if a["fixed"]),
                "species_order": case["species_order"],
                "species_counts": {s: sum(1 for a in ordered if a["species"] == s) for s in case["species_order"]},
                "cell_diag_A": list(case["cell_diag"]),
                "cell_volume_A3": vol,
                "vasp_binary": case["vasp_binary"],
                "kpoints": list(case["kpoints"]),
                "files": files,
            }
        )

    write_text(HERE / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "BENCHMARKS_BUILT", "cases": [(c["case_id"], c["atom_count"], round(c["cell_volume_A3"], 1), c["species_counts"]) for c in manifest["cases"]]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
