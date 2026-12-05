#!/usr/bin/env python3
"""Stage the two-step static SCF continuation from a saved response."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def check_oszicar_scf(oszicar_path: Path, nelm: int = 180) -> dict[str, object]:
    lines = oszicar_path.read_text(errors="replace").splitlines()
    scf_lines = [ln for ln in lines if re.match(r"^\s*(DAV|RMM|CG|CGA|SDA|DMP):\s*\d+", ln)]
    if not scf_lines:
        return {"converged": False, "steps": 0, "last_dE_eV": None}
    last_toks = scf_lines[-1].split()
    step_num = int(last_toks[1])
    last_de = float(last_toks[3])
    converged = (step_num < nelm) and (abs(last_de) <= 1e-5)
    return {"converged": converged, "steps": step_num, "last_dE_eV": last_de}


def build_incars(cid: str, encut: int, sigma: float, magmom_line: str, dipol_z: float) -> tuple[str, str, str]:
    common = [
        f"SYSTEM = {cid}_scf_damped",
        "PREC = Accurate",
        f"ENCUT = {encut}",
        "IBRION = -1",
        "NSW = 0",
        "ISMEAR = 0",
        f"SIGMA = {sigma}",
        "ISPIN = 2",
        f"MAGMOM = {magmom_line}",
        "ISYM = 0",
        "LASPH = .TRUE.",
        "ADDGRID = .TRUE.",
        "LREAL = .FALSE.",
        "NCORE = 8",
    ]
    st1 = "\n".join(common + [
        "ALGO = All",
        "TIME = 0.4",
        "EDIFF = 1E-6",
        "NELM = 120",
        "LWAVE = .TRUE.",
        "LCHARG = .FALSE.",
    ]) + "\n"
    st2 = "\n".join(common + [
        "ISTART = 1",
        "ALGO = All",
        "TIME = 0.35",
        "EDIFF = 1E-6",
        "NELM = 120",
        "LORBIT = 11",
        "NEDOS = 2001",
        "EMIN = -16.0",
        "EMAX = 12.0",
        "LVHAR = .TRUE.",
        "IDIPOL = 3",
        "LDIPOL = .TRUE.",
        f"DIPOL = 0.5 0.5 {dipol_z:.4f}",
        "LWAVE = .FALSE.",
        "LCHARG = .FALSE.",
    ]) + "\n"
    fb = "\n".join(common + [
        "ISTART = 1",
        "ALGO = Normal",
        "IMIX = 4",
        "AMIX = 0.08",
        "BMIX = 0.0001",
        "AMIX_MAG = 0.16",
        "BMIX_MAG = 0.0001",
        "EDIFF = 1E-6",
        "NELM = 150",
        "LORBIT = 11",
        "NEDOS = 2001",
        "EMIN = -16.0",
        "EMAX = 12.0",
        "LVHAR = .TRUE.",
        "IDIPOL = 3",
        "LDIPOL = .TRUE.",
        f"DIPOL = 0.5 0.5 {dipol_z:.4f}",
        "LWAVE = .FALSE.",
        "LCHARG = .FALSE.",
    ]) + "\n"
    return st1, st2, fb

def prepare(collection: Path, output: Path) -> None:
    if not (collection / "terminal.json").is_file():
        raise FileNotFoundError("A collected electronic-suite response is required")
    manifest = json.loads((HERE / "manifest.json").read_text())
    repair_cases = []
    output.mkdir()
    for case in manifest["cases"]:
        if not case["has_vasp_static_elec"]:
            continue
        cid = case["case_id"]
        osz = collection / "cases" / cid / "vasp_elec/OSZICAR"
        chk = check_oszicar_scf(osz, 180)
        if chk["converged"]:
            continue
        # Get exact relaxed CONTCAR from attempt-002 (or static POSCAR if no relax)
        if case["has_vasp_relax"]:
            poscar_bytes = (collection / "cases" / cid / "vasp_relax/CONTCAR").read_bytes()
        else:
            poscar_bytes = (HERE / "cases" / cid / "POSCAR").read_bytes()
        kpoints_bytes = (HERE / "cases" / cid / "KPOINTS_elec").read_bytes()
        orig_incar = (HERE / "cases" / cid / "INCAR_elec").read_text()
        encut = int(re.search(r"ENCUT\s*=\s*(\d+)", orig_incar).group(1))
        sigma = float(re.search(r"SIGMA\s*=\s*([0-9.]+)", orig_incar).group(1))
        mag_m = re.search(r"MAGMOM\s*=\s*(.+)", orig_incar)
        mag_line = mag_m.group(1).strip() if mag_m else " ".join(["0.0"] * case["atom_count"])

        plines = poscar_bytes.decode(errors="replace").splitlines()
        pscale = float(plines[1].split()[0])
        plz = pscale * float(plines[4].split()[2])
        pcounts = sum(int(x) for x in plines[6].split())
        pidx = 8 if plines[7].strip().lower().startswith("s") else 7
        pmode = plines[pidx].strip().lower()[0]
        pzs = [float(plines[pidx + 1 + k].split()[2]) for k in range(pcounts)]
        dipol_z = (sum(pzs) / len(pzs)) if pmode == "d" else (sum(pzs) / len(pzs)) / plz

        st1, st2, fb = build_incars(cid, encut, sigma, mag_line, dipol_z)
        repair_cases.append({
            "case_id": cid,
            "species_order": case["species_order"],
            "vasp_binary": case["vasp_static_elec_binary"],
            "attempt002_scf_check": chk,
            "poscar_sha256": hashlib.sha256(poscar_bytes).hexdigest(),
            "incar_stage1": st1,
            "incar_stage2": st2,
            "incar_stage2_fallback": fb,
        })

        target = output / "inputs" / cid
        target.mkdir(parents=True)
        (target / "POSCAR").write_bytes(poscar_bytes)
        (target / "KPOINTS").write_bytes(kpoints_bytes)

    if not repair_cases:
        print("All saved static cases are already SCF converged.")
        return
    (output / "repair_manifest.json").write_text(
        json.dumps({"mpi_ranks": 64, "cases": repair_cases}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True, help="Saved response directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.collection, args.output)
