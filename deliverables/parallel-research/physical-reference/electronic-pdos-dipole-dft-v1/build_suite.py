#!/usr/bin/env python3
"""Build matched VASP 6.5.1 PBE + GRACE-3L electronic structure (PDOS, local spin moments),
planar-averaged Hartree electrostatic potential (LOCPOT), and -H surface passivation suite.

Cases:
  1. case_c3_r1_spacer_h_passivated_v1 (19 atoms: Si7 N9 H3):
     Literal R1 right_spacer pocket (case_c2) passivated via tools/chemical_passivation.py
     (+2 Si-H silane 1.480 A, +1 N-H imide 1.020 A). Completes the C1 -> C2 -> C3 R1 pocket triad.
  2. bulk_s0_beta_si3n4 (14 atoms: Si6 N8):
     3D periodic beta-Si3N4 (P6_3/m, SG 176) reference crystal for Kohn-Sham PBE band gap & PDOS.
  3. slab_s1_si3n4_unconditioned (16 atoms: Si6 N10):
     3D laterally periodic beta-Si3N4(0001) cleaved slab retaining inversion-symmetric 1-coordinated
     N(CN=1) surface radicals, testing open-shell mid-gap radical trap states (ISPIN=2).
  4. slab_s2_si3n4_pruned (14 atoms: Si6 N8):
     Same periodic beta-Si3N4(0001) slab after min_coord>=2 (2-core) pruning removes N(CN=1) radicals.
  5. slab_s3_si3n4_h_passivated (26 atoms: Si6 N8 H12):
     Same periodic beta-Si3N4(0001) slab passivated via outward bond-cone -H placement (6 Si-H + 6 N-H),
     restoring 100% bulk-like Si(CN=4) and N(CN=3) coordination.
  6. elec_b2_tin001_w001 (15 atoms: Ti5 N5 W5):
     Converged coherent TiN(001)/W(001) metallic contact heterointerface (case_b2 CONTCAR) evaluated
     with dense 12x12x1 k-mesh, ISPIN=2, LORBIT=11, LVHAR=.TRUE., IDIPOL=3, LDIPOL=.TRUE.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "tools"))

from chemical_passivation import DEFAULT_ASI3N4_PASSIVATION_POLICY, passivate_cleaved_surface

MASSES = {"Si": 28.085, "Ti": 47.867, "N": 14.007, "W": 183.84, "H": 1.0080}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_text(path: Path, text: str) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return {"path": str(path.relative_to(HERE)), "bytes": len(raw), "sha256": sha256_bytes(raw)}


def format_poscar_matrix(
    comment: str,
    cell_rows: list[list[float]],
    species_order: list[str],
    atoms: list[dict],
) -> tuple[str, list[dict]]:
    grouped = {s: [a for a in atoms if a["species"] == s] for s in species_order}
    ordered = [a for s in species_order for a in grouped[s]]
    lines = [
        comment,
        "1.0",
    ]
    for row in cell_rows:
        lines.append(f"  {row[0]:18.12f}  {row[1]:18.12f}  {row[2]:18.12f}")
    lines.extend([
        "  " + "  ".join(species_order),
        "  " + "  ".join(str(len(grouped[s])) for s in species_order),
        "Selective dynamics",
        "Cartesian",
    ])
    for a in ordered:
        x, y, z = a["xyz"]
        flag = "F F F" if a.get("fixed", False) else "T T T"
        lines.append(f"  {x:18.12f}  {y:18.12f}  {z:18.12f}  {flag}")
    lines.append("")
    return "\n".join(lines), ordered


def format_lammps_triclinic_or_ortho(
    case_id: str,
    cell_rows: list[list[float]],
    species_order: list[str],
    ordered_atoms: list[dict],
    ftol: float = 0.02,
) -> tuple[str, str]:
    # cell_rows: a = (lx, 0, 0), b = (xy, ly, 0), c = (xz, yz, lz)
    a_vec, b_vec, c_vec = [np.asarray(r, dtype=float) for r in cell_rows]
    assert abs(a_vec[1]) < 1e-12 and abs(a_vec[2]) < 1e-12 and abs(b_vec[2]) < 1e-12
    lx = float(a_vec[0])
    xy, ly = float(b_vec[0]), float(b_vec[1])
    xz, yz, lz = float(c_vec[0]), float(c_vec[1]), float(c_vec[2])
    is_triclinic = (abs(xy) > 1e-10) or (abs(xz) > 1e-10) or (abs(yz) > 1e-10)

    type_map = {s: idx + 1 for idx, s in enumerate(species_order)}
    dlines = [
        f"Matched electronic/passivation benchmark {case_id}",
        "",
        f"{len(ordered_atoms)} atoms",
        f"{len(species_order)} atom types",
        "",
        f"0.0 {lx:.12f} xlo xhi",
        f"0.0 {ly:.12f} ylo yhi",
        f"0.0 {lz:.12f} zlo zhi",
    ]
    if is_triclinic:
        dlines.append(f"{xy:.12f} {xz:.12f} {yz:.12f} xy xz yz")
    dlines.extend(["", "Masses", ""])
    for s, tid in type_map.items():
        dlines.append(f"{tid} {MASSES[s]:.8f} # {s}")
    dlines.extend(["", "Atoms # atomic", ""])
    fixed_ids = []
    for idx, a in enumerate(ordered_atoms, start=1):
        x, y, z = a["xyz"]
        dlines.append(f"{idx} {type_map[a['species']]} {x:.12f} {y:.12f} {z:.12f}")
        if a.get("fixed", False):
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
    ]
    if is_triclinic:
        in_lines.append("box tilt large")
    in_lines.extend([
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
        "min_modify norm max dmax 0.02",
        f"minimize 0.0 {ftol} 2000 5000",
        "write_dump all custom ${out}/final.optim id type x y z fx fy fz modify sort id format float %.17g",
        "unfix hold",
        "run 0",
        "write_dump all custom ${out}/final.raw id type x y z fx fy fz modify sort id format float %.17g",
        'print "GRACE_CASE_DONE"',
        "",
    ])
    return "\n".join(dlines), "\n".join(in_lines)


def wyckoff_6h(x: float, y: float) -> list[tuple[float, float, float]]:
    pts = [
        (x, y, 0.25), (-y, x - y, 0.25), (-x + y, -x, 0.25),
        (-x, -y, 0.75), (y, -x + y, 0.75), (x - y, x, 0.75),
    ]
    return [(u % 1.0, v % 1.0, w % 1.0) for u, v, w in pts]


def build_case_c3() -> dict:
    c2_dir = REPO / "deliverables/parallel-research/physical-reference/matched-surface-termination-dft-v1"
    c2_manifest = json.loads((c2_dir / "manifest.json").read_text())
    c2_entry = next(c for c in c2_manifest["cases"] if c["case_id"] == "case_c2_r1_spacer_pruned_v1")
    c2_atoms = json.loads((c2_dir / "cases/case_c2_r1_spacer_pruned_v1/atoms.json").read_text())

    heavy = []
    fixed_ids = set()
    for idx, a in enumerate(c2_atoms, 1):
        heavy.append({
            "engine_id": idx,
            "species": a["species"],
            "region": "spacers",
            "material": "Si3N4",
            "xyz_A": list(map(float, a["xyz"])),
            "fixed": bool(a["fixed"]),
            "tag": a["tag"],
            "r1_engine_id": a.get("r1_engine_id"),
        })
        if a["fixed"]:
            fixed_ids.add(idx)

    comb, ledger, summ = passivate_cleaved_surface(
        heavy, DEFAULT_ASI3N4_PASSIVATION_POLICY, passivant_lammps_type=3, exempt_engine_ids=fixed_ids
    )
    atoms_out = []
    for a in comb:
        atoms_out.append({
            "species": a["species"],
            "xyz": list(map(float, a["xyz_A"])),
            "fixed": bool(a.get("fixed", False)),
            "tag": a.get("tag", f"H_on_{a.get('host_species')}_{a.get('host_engine_id')}"),
            "host_engine_id": a.get("host_engine_id"),
            "r1_engine_id": a.get("r1_engine_id"),
        })

    cx, cy, cz = c2_entry["cell_diag_A"]
    return {
        "case_id": "case_c3_r1_spacer_h_passivated_v1",
        "description": "Literal R1 right_spacer pocket (case_c2) passivated with explicit -H functional groups (+2 Si-H, +1 N-H -> 19 atoms).",
        "cell_rows": [[cx, 0.0, 0.0], [0.0, cy, 0.0], [0.0, 0.0, cz]],
        "species_order": ["Si", "N", "H"],
        "atoms": atoms_out,
        "passivation_summary": summ,
        "passivation_ledger": ledger,
        "run_grace": True,
        "vasp_relax": {
            "binary": "vasp_gam",
            "kpoints": (1, 1, 1),
            "encut": 450,
            "ediffg": -0.02,
            "nsw": 80,
            "potim": 0.35,
            "ismear": 0,
            "sigma": 0.12,
            "ispin": 1,
            "magmom": None,
        },
        "vasp_static_elec": None,
    }


def build_beta_si3n4_series() -> list[dict]:
    a, c, Lz = 7.608, 2.911, 20.0
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    cell_slab = [a1.tolist(), a2.tolist(), [0.0, 0.0, Lz]]
    cell_bulk = [a1.tolist(), a2.tolist(), [0.0, 0.0, c]]

    si_frac = wyckoff_6h(0.1740, 0.7660)
    n1_frac = wyckoff_6h(0.3295, 0.0298)
    n2_frac = [(1.0 / 3.0, 2.0 / 3.0, 0.25), (2.0 / 3.0, 1.0 / 3.0, 0.75)]

    # 1. Bulk S0 (14 atoms)
    bulk_atoms = []
    for idx, (u, v, w) in enumerate(si_frac, 1):
        xyz = u * a1 + v * a2 + np.array([0.0, 0.0, w * c])
        bulk_atoms.append({"species": "Si", "xyz": xyz.tolist(), "fixed": False, "tag": f"bulk_Si_{idx}"})
    for idx, (u, v, w) in enumerate(n1_frac + n2_frac, 1):
        xyz = u * a1 + v * a2 + np.array([0.0, 0.0, w * c])
        bulk_atoms.append({"species": "N", "xyz": xyz.tolist(), "fixed": False, "tag": f"bulk_N_{idx}"})

    case_s0 = {
        "case_id": "bulk_s0_beta_si3n4",
        "description": "Bulk 3D periodic beta-Si3N4 (P6_3/m, 14 atoms) reference crystal for Kohn-Sham PBE band gap & PDOS.",
        "cell_rows": cell_bulk,
        "species_order": ["Si", "N"],
        "atoms": bulk_atoms,
        "run_grace": False,
        "vasp_relax": {
            "binary": "vasp_std",
            "kpoints": (4, 4, 8),
            "encut": 450,
            "ediffg": -0.02,
            "nsw": 40,
            "ismear": 0,
            "sigma": 0.05,
            "ispin": 2,
            "magmom": "6*0.0 8*0.0",
        },
        "vasp_static_elec": {
            "binary": "vasp_std",
            "kpoints": (6, 6, 12),
            "encut": 450,
            "ismear": 0,
            "sigma": 0.04,
            "ispin": 2,
            "magmom": "6*0.0 8*0.0",
            "lvhar": False,
            "idipol": None,
        },
    }

    # 2. Slab S2: min_coord>=2 pruned stoichiometric (0001) slab (14 atoms: Si6 N8)
    z_mid = 10.0

    def slab_cart(u: float, v: float, w_rel: float) -> np.ndarray:
        return (u % 1.0) * a1 + (v % 1.0) * a2 + np.array([0.0, 0.0, z_mid + (w_rel - 0.50) * c])

    s2_atoms = []
    for idx, (u, v, w) in enumerate(si_frac, 1):
        s2_atoms.append({"species": "Si", "xyz": slab_cart(u, v, w).tolist(), "fixed": False, "tag": f"s2_Si_{idx}"})
    for idx, (u, v, w) in enumerate(n1_frac + n2_frac, 1):
        s2_atoms.append({"species": "N", "xyz": slab_cart(u, v, w).tolist(), "fixed": False, "tag": f"s2_N_{idx}"})

    # 3. Slab S1: Unconditioned cleaved (0001) slab retaining 2 inversion-symmetric N(CN=1) dangling radicals (16 atoms: Si6 N10)
    # Bottom radical at (0.6705, 0.9702, w=-0.25), top radical at (0.3295, 0.0298, w=+1.25)
    s1_atoms = [dict(x) for x in s2_atoms]
    s1_atoms.append({"species": "N", "xyz": slab_cart(0.6705, 0.9702, -0.25).tolist(), "fixed": False, "tag": "s1_radical_N_bot"})
    s1_atoms.append({"species": "N", "xyz": slab_cart(0.3295, 0.0298, +1.25).tolist(), "fixed": False, "tag": "s1_radical_N_top"})

    # 4. Slab S3: Outward bond-cone -H passivated (0001) slab (26 atoms: Si6 N8 H12; 6 Si-H + 6 N-H)
    tiled = []
    exempt = set()
    tid = 1
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            shift = dx * a1 + dy * a2
            for idx_base, atom in enumerate(s2_atoms, 1):
                rec = {
                    "engine_id": tid,
                    "species": atom["species"],
                    "region": "spacers",
                    "material": "Si3N4",
                    "xyz_A": (np.asarray(atom["xyz"], dtype=float) + shift).tolist(),
                    "base_idx": idx_base if (dx, dy) == (0, 0) else None,
                }
                tiled.append(rec)
                if (dx, dy) != (0, 0):
                    exempt.add(tid)
                tid += 1

    def slab_depth_normal(x: np.ndarray) -> tuple[float, np.ndarray]:
        return (0.0, np.array([0.0, 0.0, 1.0 if x[2] >= z_mid else -1.0], dtype=float))

    _, s3_ledger, s3_summ = passivate_cleaved_surface(
        tiled,
        DEFAULT_ASI3N4_PASSIVATION_POLICY,
        passivant_lammps_type=3,
        exempt_engine_ids=exempt,
        surface_depth_and_outward_normal_fn=slab_depth_normal,
    )
    # Wrap lateral fractional coordinates (u, v) cleanly into [0, 1) while preserving exact z
    B_lat = np.column_stack([a1[:2], a2[:2]])
    B_inv = np.linalg.inv(B_lat)
    s3_atoms = [dict(x) for x in s2_atoms]
    for idx_h, rec in enumerate(s3_ledger, 1):
        raw_xyz = np.asarray(rec["xyz_A"], dtype=float)
        uv = (B_inv @ raw_xyz[:2]) % 1.0
        wrapped_xy = uv[0] * a1[:2] + uv[1] * a2[:2]
        s3_atoms.append({
            "species": "H",
            "xyz": [float(wrapped_xy[0]), float(wrapped_xy[1]), float(raw_xyz[2])],
            "fixed": False,
            "tag": f"s3_H_{idx_h}_{rec['host_species']}",
            "host_species": rec["host_species"],
        })

    case_s1 = {
        "case_id": "slab_s1_si3n4_unconditioned",
        "description": "Laterally periodic beta-Si3N4(0001) unconditioned cleaved slab retaining 2 inversion-symmetric 1-coordinated N(CN=1) surface radicals (16 atoms: Si6 N10).",
        "cell_rows": cell_slab,
        "species_order": ["Si", "N"],
        "atoms": s1_atoms,
        "run_grace": True,
        "vasp_relax": {
            "binary": "vasp_std",
            "kpoints": (3, 3, 1),
            "encut": 450,
            "ediffg": -0.02,
            "nsw": 60,
            "ismear": 0,
            "sigma": 0.05,
            "ispin": 2,
            "magmom": "6*0.0 8*0.0 2*1.5",
        },
        "vasp_static_elec": {
            "binary": "vasp_std",
            "kpoints": (6, 6, 1),
            "encut": 450,
            "ismear": 0,
            "sigma": 0.04,
            "ispin": 2,
            "magmom": "6*0.0 8*0.0 2*1.5",
            "lvhar": True,
            "idipol": 3,
        },
    }
    case_s2 = {
        "case_id": "slab_s2_si3n4_pruned",
        "description": "Laterally periodic beta-Si3N4(0001) slab after min_coord>=2 (2-core) pruning removes N(CN=1) radicals (14 atoms: Si6 N8).",
        "cell_rows": cell_slab,
        "species_order": ["Si", "N"],
        "atoms": s2_atoms,
        "run_grace": True,
        "vasp_relax": {
            "binary": "vasp_std",
            "kpoints": (3, 3, 1),
            "encut": 450,
            "ediffg": -0.02,
            "nsw": 60,
            "ismear": 0,
            "sigma": 0.05,
            "ispin": 2,
            "magmom": "6*0.0 8*0.0",
        },
        "vasp_static_elec": {
            "binary": "vasp_std",
            "kpoints": (6, 6, 1),
            "encut": 450,
            "ismear": 0,
            "sigma": 0.04,
            "ispin": 2,
            "magmom": "6*0.0 8*0.0",
            "lvhar": True,
            "idipol": 3,
        },
    }
    case_s3 = {
        "case_id": "slab_s3_si3n4_h_passivated",
        "description": "Laterally periodic beta-Si3N4(0001) slab chemically passivated with outward -H groups (6 Si-H + 6 N-H -> 26 atoms: Si6 N8 H12).",
        "cell_rows": cell_slab,
        "species_order": ["Si", "N", "H"],
        "atoms": s3_atoms,
        "passivation_summary": s3_summ,
        "run_grace": True,
        "vasp_relax": {
            "binary": "vasp_std",
            "kpoints": (3, 3, 1),
            "encut": 450,
            "ediffg": -0.02,
            "nsw": 60,
            "ismear": 0,
            "sigma": 0.05,
            "ispin": 2,
            "magmom": "6*0.0 8*0.0 12*0.0",
        },
        "vasp_static_elec": {
            "binary": "vasp_std",
            "kpoints": (6, 6, 1),
            "encut": 450,
            "ismear": 0,
            "sigma": 0.04,
            "ispin": 2,
            "magmom": "6*0.0 8*0.0 12*0.0",
            "lvhar": True,
            "idipol": 3,
        },
    }
    return [case_s0, case_s1, case_s2, case_s3]


def build_elec_b2() -> dict:
    contcar_lines = (
        REPO / "deliverables/parallel-research/physical-reference/matched-surface-termination-dft-v1/collection/response/cases/case_b2_tin001_w001_interface_v1/vasp/CONTCAR"
    ).read_text().splitlines()
    scale = float(contcar_lines[1].strip())
    cell_rows = [[scale * float(x) for x in contcar_lines[2 + k].split()] for k in range(3)]
    A = np.asarray(cell_rows, dtype=float)
    sp_names = contcar_lines[5].split()
    sp_counts = [int(x) for x in contcar_lines[6].split()]
    mode_idx = 8 if contcar_lines[7].strip().lower().startswith("s") else 7
    mode = contcar_lines[mode_idx].strip().lower()[0]
    atoms = []
    idx = mode_idx + 1
    for sp, cnt in zip(sp_names, sp_counts):
        for k in range(cnt):
            toks = contcar_lines[idx].split()
            vals = np.asarray([float(toks[0]), float(toks[1]), float(toks[2])], dtype=float)
            cart = (vals @ A) if mode == "d" else vals
            fixed = (len(toks) >= 6 and toks[3] == "F")
            atoms.append({"species": sp, "xyz": cart.tolist(), "fixed": fixed, "tag": f"b2_{sp}_{k+1}"})
            idx += 1
    return {
        "case_id": "elec_b2_tin001_w001",
        "description": "PBE-relaxed coherent TiN(001)/W(001) heterointerface (15 atoms: Ti5 N5 W5) evaluated for spin-polarized PDOS and planar Hartree electrostatic potential/work-function step.",
        "cell_rows": cell_rows,
        "species_order": ["Ti", "N", "W"],
        "atoms": atoms,
        "run_grace": False,
        "vasp_relax": None,
        "vasp_static_elec": {
            "binary": "vasp_std",
            "kpoints": (12, 12, 1),
            "encut": 520,
            "ismear": 0,
            "sigma": 0.05,
            "ispin": 2,
            "magmom": "5*0.3 5*0.0 5*0.3",
            "lvhar": True,
            "idipol": 3,
        },
    }


def format_relax_incar(cid: str, cfg: dict) -> str:
    lines = [
        f"SYSTEM = {cid}_relax",
        "PREC = Accurate",
        f"ENCUT = {cfg['encut']}",
        "EDIFF = 1E-6",
        f"EDIFFG = {cfg['ediffg']}",
        "IBRION = 2",
        f"NSW = {cfg['nsw']}",
        f"POTIM = {cfg.get('potim', 0.30):.2f}",
        "ISIF = 2",
        "ALGO = Normal",
        "AMIN = 0.01",
        f"ISMEAR = {cfg['ismear']}",
        f"SIGMA = {cfg['sigma']}",
        f"ISPIN = {cfg['ispin']}",
    ]
    if cfg.get("magmom"):
        lines.append(f"MAGMOM = {cfg['magmom']}")
    lines.extend([
        "LORBIT = 11",
        "ISYM = 0",
        "LASPH = .TRUE.",
        "ADDGRID = .TRUE.",
        "LREAL = .FALSE.",
        "LWAVE = .FALSE.",
        "LCHARG = .FALSE.",
        "NELM = 150",
        "NCORE = 8",
        "",
    ])
    return "\n".join(lines)


def format_static_elec_incar(cid: str, cfg: dict) -> str:
    lines = [
        f"SYSTEM = {cid}_static_elec",
        "PREC = Accurate",
        f"ENCUT = {cfg['encut']}",
        "EDIFF = 1E-7",
        "IBRION = -1",
        "NSW = 0",
        "ALGO = Normal",
        "AMIN = 0.01",
        f"ISMEAR = {cfg['ismear']}",
        f"SIGMA = {cfg['sigma']}",
        f"ISPIN = {cfg['ispin']}",
        f"MAGMOM = {cfg['magmom']}",
        "LORBIT = 11",
        "NEDOS = 2001",
        "EMIN = -16.0",
        "EMAX = 12.0",
        "ISYM = 0",
        "LASPH = .TRUE.",
        "ADDGRID = .TRUE.",
        "LREAL = .FALSE.",
        "LWAVE = .FALSE.",
        "LCHARG = .FALSE.",
        "NELM = 180",
        "NCORE = 8",
    ]
    if cfg.get("lvhar"):
        lines.append("LVHAR = .TRUE.")
    if cfg.get("idipol") is not None:
        lines.append(f"IDIPOL = {cfg['idipol']}")
        lines.append("LDIPOL = .TRUE.")
    lines.append("")
    return "\n".join(lines)


def format_kpoints(kpts: tuple[int, int, int]) -> str:
    return f"Gamma-centered mesh\n0\nGamma\n{kpts[0]} {kpts[1]} {kpts[2]}\n0 0 0\n"


def main() -> int:
    cases = [build_case_c3(), *build_beta_si3n4_series(), build_elec_b2()]
    manifest = {
        "schema": "bravais-bridge/electronic-pdos-dipole-dft@1",
        "cases": [],
    }
    for case in cases:
        cid = case["case_id"]
        cdir = HERE / "cases" / cid
        poscar_txt, ordered = format_poscar_matrix(cid, case["cell_rows"], case["species_order"], case["atoms"])
        files = {
            "POSCAR": write_text(cdir / "POSCAR", poscar_txt),
            "atoms.json": write_text(cdir / "atoms.json", json.dumps(ordered, indent=2, sort_keys=True) + "\n"),
        }
        if case["vasp_relax"] is not None:
            files["INCAR_relax"] = write_text(cdir / "INCAR_relax", format_relax_incar(cid, case["vasp_relax"]))
            files["KPOINTS_relax"] = write_text(cdir / "KPOINTS_relax", format_kpoints(case["vasp_relax"]["kpoints"]))
        if case["vasp_static_elec"] is not None:
            files["INCAR_elec"] = write_text(cdir / "INCAR_elec", format_static_elec_incar(cid, case["vasp_static_elec"]))
            files["KPOINTS_elec"] = write_text(cdir / "KPOINTS_elec", format_kpoints(case["vasp_static_elec"]["kpoints"]))
        if case["run_grace"]:
            lmp_data, lmp_in = format_lammps_triclinic_or_ortho(cid, case["cell_rows"], case["species_order"], ordered, ftol=0.02)
            files["structure.atomic.data"] = write_text(cdir / "structure.atomic.data", lmp_data)
            files["in_grace.lmp"] = write_text(cdir / "in_grace.lmp", lmp_in)
        if "passivation_summary" in case:
            files["passivation_summary.json"] = write_text(
                cdir / "passivation_summary.json",
                json.dumps(case["passivation_summary"], indent=2, sort_keys=True) + "\n",
            )

        vol = float(abs(np.linalg.det(np.asarray(case["cell_rows"], dtype=float))))
        manifest["cases"].append({
            "case_id": cid,
            "description": case["description"],
            "atom_count": len(ordered),
            "species_order": case["species_order"],
            "species_counts": {s: sum(1 for a in ordered if a["species"] == s) for s in case["species_order"]},
            "cell_rows_A": case["cell_rows"],
            "cell_volume_A3": vol,
            "has_vasp_relax": case["vasp_relax"] is not None,
            "vasp_relax_binary": case["vasp_relax"]["binary"] if case["vasp_relax"] else None,
            "has_vasp_static_elec": case["vasp_static_elec"] is not None,
            "vasp_static_elec_binary": case["vasp_static_elec"]["binary"] if case["vasp_static_elec"] else None,
            "has_locpot": bool(case["vasp_static_elec"] and case["vasp_static_elec"].get("lvhar")),
            "run_grace": case["run_grace"],
            "files": files,
        })

    write_text(HERE / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "status": "ELECTRONIC_SUITE_BUILT",
        "cases": [
            (c["case_id"], c["atom_count"], c["species_counts"], c["has_vasp_relax"], c["has_vasp_static_elec"], c["run_grace"])
            for c in manifest["cases"]
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
