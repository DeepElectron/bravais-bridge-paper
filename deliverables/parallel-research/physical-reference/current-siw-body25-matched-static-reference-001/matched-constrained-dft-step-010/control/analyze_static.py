#!/usr/bin/env python3
"""Read one real Body25 static response; never execute a scientific engine.

check_dft(work, inputdir) returns JSON-compatible dictionaries, including failed/partial observations.
The caller owns total-task resource accounting and withdrawal of any label
if the complete task exceeds its frozen budget. No force-error pass gate.
"""
from pathlib import Path
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
INPUT_SHA = {'POSCAR': '7ed17d6e8f3beb21f2cdcd2363f7b639074a96f7f95d0d3d95459dae8d3906ce', 'atomic.data': '97f5db10bc556e7b72efe04bf911568c66dcb6dd7a4181f594ac147d32e5628c', 'INCAR': '0a4a73dfd356737f0e2ecb808bfe73113bb03c382f8958d8e5613228ee48ef03', 'KPOINTS': 'f72a6f4db0d318b7598d54f1221c11ff4d5e60e0b9c33b51eecaa6b00aecab1e', 'mapping.json': '3a1714f3bb7c4db01704a9e49e4cfdd27bb7bcc64f78b1277c34126badbf3526', 'PAW.spec.json': '3168d1311ea7a4033900257302f014dc66bca1f45a1fdd4ca7b1e052910099fc'}
METHOD_NUM = {
    "ENCUT": 520, "IALGO": 38, "EDIFF": 1e-6, "NELM": 80,
    "ISMEAR": 0, "SIGMA": .05, "ISPIN": 2, "ISYM": 0,
    "ISTART": 0, "ICHARG": 2, "AMIX": .2, "BMIX": .0001,
    "AMIX_MAG": .8, "BMIX_MAG": .0001, "IBRION": -1,
    "NSW": 0, "ISIF": 2, "LORBIT": 11, "NWRITE": 2,
    "NELECT": 132, "NUPDOWN": -1,
}
METHOD_BOOL = {
    "LASPH": True, "LREAL": False, "ADDGRID": False,
    "LDIPOL": False, "LSORBIT": False, "LNONCOLLINEAR": False,
    "LDAU": False, "LWAVE": False, "LCHARG": False,
}
TRUE_FP32_ECHO = "[GRACE-3L/KK] radial MLP: true-fp32 cuBLAS SGEMM enabled (CUDA)"
SCOPE = {
    "population": "Body W706276 R5, Si9/W16, 25 original atoms; center target h=0.001 A",
    "common_boundary": "32 A cubic TTT finite periodic vacuum box",
    "electronic_scope": "neutral PBE/observed PAW, collinear spin2, free M, Si0/W+1 seed",
    "physical_limits": [
        "one converged electronic branch, not a spin ground-state search",
        "one target static response alone does not establish ionic convergence or finite-step descent",
        "no cell, vacuum, cutoff, grid, crop or termination convergence",
        "no transfer of cropped labels to complete parent inventories",
        "parent FFF and cropped TTT forces are distinct boundary problems",
    ],
    "force_error_acceptance_threshold": None,
}


def _float(token):
    value = float(str(token).replace("D", "E").replace("d", "e"))
    if not math.isfinite(value):
        raise ValueError("nonfinite numeric token: " + str(token))
    return value


def _printed(token):
    """Exact decimal center and half the final printed unit (rounding envelope).

    This envelope concerns serialization only. It is not an SCF, force accuracy,
    structural, or physical tolerance. Integer tags are read as exact integers.
    """
    dec = Decimal(str(token).replace("D", "E").replace("d", "e"))
    if not dec.is_finite():
        raise ValueError("nonfinite decimal token")
    exponent = dec.as_tuple().exponent
    unit = Fraction(10 ** exponent, 1) if exponent >= 0 else Fraction(1, 10 ** (-exponent))
    return Fraction(dec), unit / 2


def _frac_record(value):
    return {"numerator": value.numerator, "denominator": value.denominator,
            "approx": float(value)}


def _receipt(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def _read_json(path):
    return json.loads(Path(path).read_text())


def _inputs(inputdir):
    root = Path(inputdir)
    receipts = {name: _receipt(root / name) for name in INPUT_SHA}
    bad = [name for name in INPUT_SHA if receipts[name]["sha256"] != INPUT_SHA[name]]
    if bad:
        raise ValueError("common-input byte pins differ: " + ", ".join(bad))
    mapping = _read_json(root / "mapping.json")
    rows = mapping["rows"]
    if len(rows) != 25 or [r["local_id"] for r in rows] != list(range(1, 26)):
        raise ValueError("common mapping is not local IDs1..25")
    return mapping, rows, receipts, _read_json(root / "PAW.spec.json")


def _capture(result, label, operation):
    try:
        return operation()
    except (OSError, ValueError, KeyError, TypeError, IndexError, ET.ParseError) as exc:
        result["errors"].append(label + ": " + type(exc).__name__ + ": " + str(exc))
        return None


def _check(result, name, passed, detail=None):
    result["checks"][name] = {"passed": bool(passed), "detail": detail}
    if not passed:
        result["errors"].append(name)


def _parse_oszicar(path):
    steps, summaries = [], []
    for line in Path(path).read_text().splitlines():
        match = re.match(r"\s*([A-Z]+)\s*:\s*(\d+)\s+(.*)", line)
        if match:
            tokens = match.group(3).split()
            if len(tokens) not in (5, 6):
                raise ValueError("unexpected real electronic trace row: " + line)
            values = [_float(t) for t in tokens]
            steps.append({"algorithm": match.group(1), "iteration": int(match.group(2)),
                          "E_eV": values[0], "dE_eV": values[1], "deps_eV": values[2],
                          "ncg": int(values[3]), "rms": values[4],
                          "rms_charge": values[5] if len(values) == 6 else None,
                          "tokens": tokens, "raw": line})
        match = re.match(r"\s*(\d+)\s+F=\s*(" + NUMBER + r")\s+E0=\s*(" + NUMBER + r")(.*)", line)
        if match:
            mag = re.search(r"mag\s*=\s*(" + NUMBER + ")", match.group(4))
            summaries.append({"ionic_step": int(match.group(1)), "F_eV": _float(match.group(2)),
                              "E0_eV": _float(match.group(3)), "F_token": match.group(2),
                              "magnetization": _float(mag.group(1)) if mag else None,
                              "mag_token": mag.group(1) if mag else None, "raw": line})
    return {"steps": steps, "summaries": summaries}


def _parameter_dict(element):
    values = {}
    if element is not None:
        for child in element.iter():
            if child.tag in ("i", "v") and child.get("name"):
                values[child.get("name").strip()] = (child.text or "").strip()
    return values


def _varray_tokens(element, name):
    selected = element.find("varray[@name='" + name + "']") if element is not None else None
    return [v.text.split() for v in selected.findall("v")] if selected is not None else []


def _parse_xml(path):
    root = ET.parse(path).getroot()  # a truncated XML is partial evidence, not qualified output
    calculations = root.findall("calculation")
    result = {"generator": _parameter_dict(root.find("generator")),
              "effective_parameters": _parameter_dict(root.find("parameters")),
              "requested_INCAR": _parameter_dict(root.find("incar")),
              "calculation_count": len(calculations)}
    ai = root.find("atominfo")
    result["species"] = [rc.find("c").text.strip() for rc in ai.findall("array[@name='atoms']/set/rc")]
    result["atomtypes"] = [[c.text.strip() for c in rc.findall("c")]
                           for rc in ai.findall("array[@name='atomtypes']/set/rc")]
    kp = root.find("kpoints")
    result["kpoint_tokens"] = _varray_tokens(kp, "kpointlist")
    result["weight_tokens"] = _varray_tokens(kp, "weights")
    result["calculations"] = []
    for calculation in calculations:
        structure = calculation.find("structure")
        item = {"cell_tokens": _varray_tokens(structure.find("crystal"), "basis"),
                "fractional_tokens": _varray_tokens(structure, "positions"),
                "force_tokens": _varray_tokens(calculation, "forces"),
                "energy_tokens": _parameter_dict(calculation.find("energy")),
                "scsteps": [], "eigenvalues": []}
        for step in calculation.findall("scstep"):
            item["scsteps"].append({"energy_tokens": _parameter_dict(step.find("energy")),
                                    "time_tokens": [(e.get("name"), (e.text or "").strip())
                                                    for e in step.findall("time")]})
        for spin in calculation.findall("eigenvalues/array/set/set"):
            for point in spin.findall("set"):
                item["eigenvalues"].append({"spin": spin.get("comment"), "kpoint": point.get("comment"),
                                           "band_tokens": [r.text.split() for r in point.findall("r")]})
        result["calculations"].append(item)
    return result


def _parse_outcar(path, count):
    lines = Path(path).read_text().splitlines()
    text = "\n".join(lines)
    result = {"EDIFF_reached_count": text.count("aborting loop because EDIFF is reached"),
              "general_timing": "General timing and accounting informations for this job" in text,
              "gamma_build_echo": any("vasp." in line and "gamma" in line.lower() for line in lines[:20]),
              "iteration_pairs": [list(map(int, pair)) for pair in re.findall(r"Iteration\s+(\d+)\(\s*(\d+)\)", text)],
              "force_blocks": [], "magnetization_tables": [], "electron_magnetization_trace": [],
              "grid": {}, "effective_echo": {}, "energy_TOTEN_tokens": [], "raw_band_tables": [],
              "energy_change_trace": []}
    start = text.find("Startparameter for this run:")
    effective = text[start:] if start >= 0 else ""
    for key in list(METHOD_NUM) + list(METHOD_BOOL) + ["NBANDS", "NIONS", "NKPTS", "PREC", "GGA", "IVDW"]:
        pattern = r"(?<![A-Z_])" + key + r"\s*=\s*(\S+)"
        found = re.findall(pattern, effective)
        if found:
            result["effective_echo"][key] = found[0].rstrip(";")
    # These two actual array dimensions precede Startparameter in VASP6.5.1.
    # Keep scientific method tags restricted to their original effective block.
    dimensions_start = text.find("Dimension of arrays:")
    dimensions = text[dimensions_start:start] if 0 <= dimensions_start < start else ""
    for key in ["NIONS", "NKPTS"]:
        tokens = re.findall(r"(?<![A-Z_])" + key + r"\s*=\s*(\d+)\b", dimensions)
        if len(tokens) == 1:
            result["effective_echo"][key] = tokens[0]
    for key, prefix in [("ordinary", r"dimension x,y,z\s+NGX\s*="),
                        ("fine", r"dimension x,y,z\s+NGXF\s*="),
                        ("support", r"support grid\s+NGXF\s*=")]:
        relevant = next((line for line in lines if re.search(prefix, line)), None)
        if relevant:
            result["grid"][key] = [int(x) for x in re.findall(r"=\s*(\d+)", relevant)]
    for index, line in enumerate(lines):
        change = re.search(r"total energy-change \(2\. order\)\s*:\s*(" + NUMBER + r")\s*\(\s*(" + NUMBER + r")\s*\)", line)
        if change:
            result["energy_change_trace"].append({"dE_eV": _float(change.group(1)),
                                                   "deps_eV": _float(change.group(2)),
                                                   "tokens": list(change.groups()), "raw": line})
        match = re.search(r"number of electron\s+(" + NUMBER + r")\s+magnetization\s+(" + NUMBER + ")", line)
        if match:
            result["electron_magnetization_trace"].append({"electrons": _float(match.group(1)),
                                                         "magnetization": _float(match.group(2)),
                                                         "tokens": list(match.groups())})
        match = re.search(r"free\s+energy\s+TOTEN\s*=\s*(" + NUMBER + ")", line)
        if match:
            result["energy_TOTEN_tokens"].append(match.group(1))
        if "TOTAL-FORCE (eV/Angst)" in line:
            rows = []
            for entry in lines[index + 2:index + 2 + count]:
                tokens = entry.split()
                if len(tokens) != 6:
                    break
                [_float(t) for t in tokens]
                rows.append(tokens)
            result["force_blocks"].append(rows)
        if "magnetization (x)" in line:
            header = next((j for j in range(index + 1, min(index + 8, len(lines)))
                           if "# of ion" in lines[j]), None)
            rows, total = [], None
            if header is not None:
                columns = lines[header].split()[3:]
                for entry in lines[header + 2:header + count + 6]:
                    fields = entry.split()
                    if fields and fields[0].isdigit() and len(fields) == len(columns) + 1:
                        rows.append({"local_id": int(fields[0]), "tokens": fields[1:],
                                     "values": [_float(t) for t in fields[1:]]})
                    elif fields and fields[0] == "tot":
                        total = fields[1:]
                        break
                result["magnetization_tables"].append({"columns": columns, "rows": rows, "total_tokens": total})
        if re.search(r"band No\.\s+band energies\s+occupation", line):
            table = []
            for entry in lines[index + 1:]:
                fields = entry.split()
                if len(fields) != 3 or not fields[0].isdigit():
                    break
                [_float(t) for t in fields[1:]]
                table.append(fields)
            result["raw_band_tables"].append(table)
    return result


def _phase_terminal(path, status):
    value = _read_json(path)
    okay = (value.get("status") == status and value.get("engine_calls") == 1
            and value.get("engine_exit_code") == 0 and value.get("within_frozen_budget") is True)
    # Both are actual runner accounting fields, not estimates from timestamps.
    for key in ["engine_elapsed_seconds", "engine_and_owned_group_cleanup_elapsed_seconds"]:
        okay = okay and key in value and _float(value[key]) >= 0
    okay = okay and value.get("owned_processes_after_cleanup") == []
    engine_cap, phase_cap = (25918.5, 25920) if status == "ENGINE_EXITED_ZERO_PENDING_DFT_CHECK" else (118.5, 120)
    okay = okay and value.get("engine_elapsed_seconds", math.inf) <= engine_cap
    okay = okay and value.get("engine_and_owned_group_cleanup_elapsed_seconds", math.inf) <= phase_cap
    okay = okay and value.get("retry_count") == 0
    return value, bool(okay)


def _method_check(result, xml, outcar, rows, paw):
    parameters = dict(xml["effective_parameters"])
    # VASP6.5.1 does not always duplicate these operative INCAR tags under
    # parameters. Their actual OUTCAR effective echo is independently required.
    fallback = {key: xml["requested_INCAR"][key] for key in ["ENCUT", "GGA", "IVDW"]
                if key not in parameters and key in xml["requested_INCAR"]}
    parameters.update(fallback)
    observed = {key: parameters.get(key) for key in list(METHOD_NUM) + list(METHOD_BOOL)
                + ["PREC", "GGA", "IVDW", "MAGMOM", "NBANDS", "NGX", "NGY", "NGZ", "NGXF", "NGYF", "NGZF"]}
    result["method"] = {"expected_numeric": METHOD_NUM, "expected_boolean": METHOD_BOOL,
                        "actual_XML_parameters": observed, "actual_OUTCAR_echo": outcar["effective_echo"],
                        "generator": xml["generator"], "requested_XML_INCAR": xml["requested_INCAR"],
                        "operative_tags_only_in_XML_INCAR": list(fallback)}
    for key, target in METHOD_NUM.items():
        _check(result, "actual_method_" + key, key in parameters and _float(parameters[key]) == target,
               parameters.get(key))
    for key, target in METHOD_BOOL.items():
        _check(result, "actual_method_" + key, parameters.get(key) in (["T", ".TRUE."] if target else ["F", ".FALSE."]),
               parameters.get(key))
    _check(result, "actual_method_PREC", parameters.get("PREC", "").lower().startswith("accura"))
    _check(result, "actual_method_GGA", parameters.get("GGA") == "PE" and outcar["effective_echo"].get("GGA") == "PE")
    # IVDW is an INCAR key in VASP6.5.1 XML; the effective OUTCAR echo must also be zero.
    _check(result, "actual_method_IVDW", xml["requested_INCAR"].get("IVDW") == "0"
           and outcar["effective_echo"].get("IVDW") == "0")
    magmom = [_float(v) for v in parameters.get("MAGMOM", "").split()]
    _check(result, "actual_MAGMOM_seed", magmom == [0.] * 9 + [1.] * 16)
    _check(result, "actual_species_and_order", xml["species"] == ["Si"] * 9 + ["W"] * 16)
    actual_types = xml["atomtypes"]
    _check(result, "actual_PAW_valence_species", len(actual_types) == 2
           and [(int(a[0]), a[1], _float(a[3])) for a in actual_types] == [(9, "Si", 4.), (16, "W", 6.)]
           and all("PAW_PBE " + a[1] in a[4] for a in actual_types), actual_types)
    _check(result, "conditional_neutral_ZVAL_sum", paw["conditional_neutral_valence_electron_count"] == 132)
    for key, target in {"NIONS": 25, "NKPTS": 1, "ISPIN": 2, "NELM": 80, "IALGO": 38,
                        "NSW": 0, "IBRION": -1, "NELECT": 132, "ENCUT": 520,
                        "EDIFF": 1e-6, "ISMEAR": 0, "SIGMA": .05, "NUPDOWN": -1}.items():
        token = outcar["effective_echo"].get(key)
        _check(result, "OUTCAR_effective_" + key, token is not None and _float(token) == target, token)
    _check(result, "actual_Gamma_only", len(xml["kpoint_tokens"]) == 1
           and len(xml["weight_tokens"]) == 1
           and [_float(t) for t in xml["kpoint_tokens"][0]] == [0., 0., 0.]
           and _float(xml["weight_tokens"][0][0]) == 1.)
    _check(result, "actual_Gamma_build", outcar["gamma_build_echo"])
    result["grid"] = {"OUTCAR": outcar["grid"],
                      "XML": {key: parameters.get(key) for key in ["NGX", "NGY", "NGZ", "NGXF", "NGYF", "NGZF"]},
                      "not_a_grid_convergence_study": True}
    grid = outcar["grid"]
    _check(result, "actual_three_grids_recorded", set(grid) == {"ordinary", "fine", "support"}
           and all(len(v) == 3 and all(x > 0 for x in v) for v in grid.values()))
    if set(grid) == {"ordinary", "fine", "support"}:
        _check(result, "ADDGRID_false_support_equals_fine", grid["support"] == grid["fine"])
        for name, suffix in [("ordinary", ""), ("fine", "F")]:
            _check(result, "grid_XML_OUTCAR_" + name,
                   grid[name] == [int(parameters["NG" + axis + suffix]) for axis in "XYZ"])


def _mapping_and_forces(result, calculation, outcar, rows):
    cell = calculation["cell_tokens"]
    frac = calculation["fractional_tokens"]
    forces = calculation["force_tokens"]
    _check(result, "actual_XML_arrays_complete", len(cell) == 3 and all(len(v) == 3 for v in cell)
           and len(frac) == 25 and all(len(v) == 3 for v in frac)
           and len(forces) == 25 and all(len(v) == 3 for v in forces))
    if not result["checks"]["actual_XML_arrays_complete"]["passed"]:
        return
    actual_cell, cell_err = zip(*[zip(*[_printed(t) for t in v]) for v in cell])
    actual_cell, cell_err = list(actual_cell), list(cell_err)
    all_cell = all(abs(actual_cell[i][j] - (32 if i == j else 0)) <= cell_err[i][j]
                   for i in range(3) for j in range(3))
    _check(result, "actual_cell_common_print_intervals", all_cell)
    out_blocks = outcar["force_blocks"]
    _check(result, "exactly_one_complete_OUTCAR_force_block", len(out_blocks) == 1 and len(out_blocks[0]) == 25)
    mapping_checks, crossforces = [], []
    force_rows = []
    for index, row in enumerate(rows):
        target = [Fraction.from_float(x) for x in row["common_local_xyz_A"]]
        fcenter, ferr = zip(*[_printed(t) for t in frac[index]])
        images = [round(target[j] / 32 - fcenter[j]) for j in range(3)]
        corrected = [fcenter[j] + images[j] for j in range(3)]
        centers = [sum(corrected[i] * actual_cell[i][j] for i in range(3)) for j in range(3)]
        bounds = [sum(abs(actual_cell[i][j]) * ferr[i]
                      + abs(corrected[i]) * cell_err[i][j] + ferr[i] * cell_err[i][j]
                      for i in range(3)) for j in range(3)]
        differences = [abs(centers[j] - target[j]) for j in range(3)]
        okay = all(differences[j] <= bounds[j] for j in range(3))
        record = {"local_id": index + 1, "global_id": row["global_id"], "periodic_images": images,
                  "XML_fractional_tokens": frac[index], "common_local_xyz_A": row["common_local_xyz_A"],
                  "cartesian_difference_exact": [_frac_record(d) for d in differences],
                  "serialization_envelope_exact": [_frac_record(b) for b in bounds], "passed": okay}
        if len(out_blocks) == 1 and len(out_blocks[0]) == 25:
            out_tokens = out_blocks[0][index]
            out_ok, force_ok = [], []
            for j in range(3):
                value, bound = _printed(out_tokens[j])
                image = round((target[j] - value) / 32)
                out_ok.append(abs(value + image * 32 - target[j]) <= bound)
                force_xml, ex = _printed(forces[index][j])
                force_out, eo = _printed(out_tokens[j + 3])
                force_ok.append(abs(force_xml - force_out) <= ex + eo)
            record["OUTCAR_cartesian_tokens"] = out_tokens[:3]
            record["OUTCAR_mapping_passed"] = all(out_ok)
            crossforces.append(all(force_ok))
        mapping_checks.append(record)
        force_rows.append({"local_id": row["local_id"], "global_id": row["global_id"],
                           "species": row["canonical_identity"][1], "canonical_identity": row["canonical_identity"],
                           "common_local_xyz_A": row["common_local_xyz_A"],
                           "force_eV_per_A": [_float(t) for t in forces[index]],
                           "XML_force_tokens": forces[index],
                           "OUTCAR_force_tokens": out_blocks[0][index][3:] if len(out_blocks) == 1 and len(out_blocks[0]) == 25 else None})
    _check(result, "all25_periodic_XYZ_mapping", all(r["passed"] for r in mapping_checks)
           and all(r.get("OUTCAR_mapping_passed", False) for r in mapping_checks))
    _check(result, "all75_force_components_XML_OUTCAR", len(crossforces) == 25 and all(crossforces))
    result["coordinate_readback"] = {"actual_cell_tokens": cell, "rows": mapping_checks,
                                     "envelope_kind": "exact decimal print rounding only; not a physical threshold"}
    result["forces_trace"] = force_rows


def _occupations(result, calculation, outcar, parameters):
    arrays = calculation["eigenvalues"]
    nbands = int(parameters["NBANDS"])
    _check(result, "two_spin_one_Gamma_band_arrays", len(arrays) == 2
           and [a["spin"] for a in arrays] == ["spin 1", "spin 2"]
           and all(a["kpoint"] == "kpoint 1" and len(a["band_tokens"]) == nbands for a in arrays))
    if not result["checks"]["two_spin_one_Gamma_band_arrays"]["passed"]:
        return
    spin_records, totals, errors = [], [], []
    legal = True
    for array in arrays:
        bands, count, print_error = [], Fraction(0), Fraction(0)
        for i, tokens in enumerate(array["band_tokens"]):
            if len(tokens) != 2:
                raise ValueError("eigenvalue/occupation row must have two values")
            center, error = _printed(tokens[1])
            legal = legal and -error <= center <= 1 + error
            count += center
            print_error += error
            bands.append({"band": i + 1, "eigenvalue_eV": _float(tokens[0]),
                          "occupation": _float(tokens[1]), "tokens": tokens})
        top, top_error = _printed(array["band_tokens"][-1][1])
        zero_printed = abs(top) <= top_error
        spin_records.append({"spin": array["spin"], "bands": bands,
                             "occupation_sum": _frac_record(count), "sum_print_envelope": _frac_record(print_error),
                             "highest_band_prints_zero": zero_printed,
                             "highest_band_occupation_upper": _frac_record(abs(top) + top_error)})
        totals.append(count)
        errors.append(print_error)
    _check(result, "Gaussian_occupations_finite_and_in_unit_interval", legal)
    _check(result, "highest_band_empty_at_actual_print_precision", all(a["highest_band_prints_zero"] for a in spin_records),
           "No mathematical exact-zero or NBANDS-convergence claim; upper bounds are reported.")
    total, total_error = sum(totals), sum(errors)
    _check(result, "occupation_electron_sum_print_intervals", abs(total - 132) <= total_error,
           {"sum": _frac_record(total), "print_envelope": _frac_record(total_error)})
    trace = outcar["electron_magnetization_trace"]
    _check(result, "actual_electron_magnetization_trace_present", bool(trace))
    mag_compatible = False
    if trace:
        ne, ne_error = _printed(trace[-1]["tokens"][0])
        mag, mag_error = _printed(trace[-1]["tokens"][1])
        # This is an integrated real-space charge, which can differ slightly
        # from NELECT. That numerical deviation is not a serialization error.
        result["integrated_electron_charge_diagnostic"] = {
            "actual_last_OUTCAR_token": trace[-1]["tokens"][0],
            "actual_minus_NELECT": _frac_record(ne - 132),
            "not_required_equal_to_neutral_integer_within_print_envelope": True,
        }
        mag_compatible = abs((totals[0] - totals[1]) - mag) <= total_error + mag_error
    _check(result, "occupation_total_magnetization_print_intervals", mag_compatible)
    tables = outcar["magnetization_tables"]
    _check(result, "all25_local_magnetic_moments_recorded", bool(tables)
           and [r["local_id"] for r in tables[-1]["rows"]] == list(range(1, 26))
           and tables[-1]["total_tokens"] is not None)
    result["occupations"] = {"NBANDS_actual": nbands, "spin_arrays": spin_records,
                             "electrons_from_occupation_sum": _frac_record(total),
                             "sum_print_envelope": _frac_record(total_error),
                             "weight": 1, "spin2_occupancy_degeneracy_factor": 1,
                             "OUTCAR_raw_band_tables": outcar["raw_band_tables"],
                             "top_band_empty_is_printed_diagnostic_not_band_convergence": True}
    result["magnetization"] = {"electron_and_M_trace": trace, "local_tables": tables,
                               "local_projector_sum_need_not_equal_total_M": True,
                               "one_free_M_SCF_branch_not_spin_ground_state": True}


def check_dft(work, inputdir):
    """Qualify the one stationary fixed-ion Body25 DFT response, or retain failure.

    Per-stage terminal/budget/cleanup plus actual outputs are required. Caller
    additionally checks total-task budget before publishing this physical label.
    An unrelated later GRACE failure does not erase a qualifying DFT observation.
    """
    work = Path(work)
    result = {"passed": False, "physical_label": False, "status": "NO_QUALIFIED_DFT_FORCE_LABEL",
              "errors": [], "checks": {}, "forces_trace": [], "scf_trace": {}, "scope": SCOPE,
              "caller_total_task_budget_check_required": True, "input_receipts": {}, "raw_receipts": {}}
    inp = _capture(result, "common inputs", lambda: _inputs(inputdir))
    for name in ["OUTCAR", "OSZICAR", "vasprun.xml", "phase-terminal.json", "POSCAR", "INCAR", "KPOINTS"]:
        pin = _capture(result, "raw receipt " + name, lambda name=name: _receipt(work / name))
        if pin:
            result["raw_receipts"][name] = pin
    terminal = _capture(result, "DFT terminal", lambda: _phase_terminal(work / "phase-terminal.json", "ENGINE_EXITED_ZERO_PENDING_DFT_CHECK"))
    if terminal:
        result["phase_terminal"] = terminal[0]
        _check(result, "DFT_stage_terminal_and_budget", terminal[1])
    oszicar = _capture(result, "OSZICAR parse", lambda: _parse_oszicar(work / "OSZICAR"))
    outcar = _capture(result, "OUTCAR parse", lambda: _parse_outcar(work / "OUTCAR", 25))
    xml = _capture(result, "vasprun.xml complete parse", lambda: _parse_xml(work / "vasprun.xml"))
    if oszicar:
        result["scf_trace"]["OSZICAR"] = oszicar
    if outcar:
        result["scf_trace"]["OUTCAR_iteration_pairs"] = outcar["iteration_pairs"]
        result["scf_trace"]["explicit_EDIFF_reached_count"] = outcar["EDIFF_reached_count"]
        result["scf_trace"]["OUTCAR_energy_change_trace"] = outcar["energy_change_trace"]
        result["observed_OUTCAR_force_blocks"] = outcar["force_blocks"]
        result["observed_OUTCAR_electron_magnetization_trace"] = outcar["electron_magnetization_trace"]
        result["observed_OUTCAR_local_magnetization_tables"] = outcar["magnetization_tables"]
        _check(result, "explicit_EDIFF_and_normal_timing", outcar["EDIFF_reached_count"] == 1 and outcar["general_timing"])
    if inp:
        mapping, rows, receipts, paw = inp
        result["input_receipts"] = receipts
        _check(result, "actual_DFT_work_inputs_same_bytes", all(
            result["raw_receipts"].get(name, {}).get("sha256") == INPUT_SHA[name]
            for name in ["POSCAR", "INCAR", "KPOINTS"]))
        if terminal:
            _check(result, "DFT_phase_frozen_input_receipts", all(
                terminal[0].get("input_receipts", {}).get(name, {}).get("sha256") == INPUT_SHA[name]
                and terminal[0].get("input_receipts", {}).get(name, {}).get("bytes") == receipts[name]["bytes"]
                for name in INPUT_SHA))
            runtime = terminal[0].get("runtime_receipts", {})
            _check(result, "actual_PAW_runtime_byte_pins", all(
                runtime.get("potcars", {}).get(p["element"], {}).get("sha256") == p["sha256"]
                and runtime.get("potcars", {}).get(p["element"], {}).get("bytes") == p["bytes"]
                for p in paw["POTCAR_materials"]))
    if inp and outcar and xml:
        _capture(result, "effective method readback", lambda: _method_check(result, xml, outcar, rows, paw))
        _check(result, "one_static_XML_calculation", xml["calculation_count"] == 1)
        if xml["calculation_count"] == 1:
            calculation = xml["calculations"][0]
            result["scf_trace"]["XML"] = calculation["scsteps"]
            _capture(result, "coordinate and full force readback", lambda: _mapping_and_forces(result, calculation, outcar, rows))
            _capture(result, "occupations and magnetic readback", lambda: _occupations(result, calculation, outcar, xml["effective_parameters"]))
            result["energy"] = {"XML_static_tokens": calculation["energy_tokens"],
                                "OUTCAR_TOTEN_tokens": outcar["energy_TOTEN_tokens"],
                                "force_derivative_energy": "Gaussian finite-sigma free energy, not extrapolated E0",
                                "different_Hamiltonian_absolute_energy_comparison": False}
            _check(result, "finite_static_free_energy", "e_fr_energy" in calculation["energy_tokens"]
                   and math.isfinite(_float(calculation["energy_tokens"].get("e_fr_energy", "nan"))))
            if oszicar:
                steps = oszicar["steps"]
                _check(result, "one_static_OSZICAR_summary", len(oszicar["summaries"]) == 1
                       and oszicar["summaries"][0]["ionic_step"] == 1)
                _check(result, "complete_Davidson_trace_same_XML_length", bool(steps)
                       and all(s["algorithm"] == "DAV" for s in steps)
                       and [s["iteration"] for s in steps] == list(range(1, len(steps) + 1))
                       and len(steps) == len(calculation["scsteps"]) and len(steps) <= 80)
                _check(result, "OUTCAR_XML_OSZICAR_iteration_count", outcar["iteration_pairs"] == [[1, i] for i in range(1, len(steps) + 1)])
                if steps:
                    dE, dEerr = _printed(steps[-1]["tokens"][1])
                    deps, depserr = _printed(steps[-1]["tokens"][2])
                    limit = Fraction(1, 1000000)
                    dual = abs(dE) + dEerr < limit and abs(deps) + depserr < limit
                    result["scf_trace"]["last_dual_EDIFF"] = {
                        "abs_dE_eV": float(abs(dE)), "abs_deps_eV": float(abs(deps)),
                        "dE_print_upper_eV": float(abs(dE) + dEerr),
                        "deps_print_upper_eV": float(abs(deps) + depserr),
                        "strict_threshold_eV": 1e-6, "passed": dual,
                        "NELM_or_exit0_alone_is_qualification": False}
                    _check(result, "last_both_changes_strictly_below_EDIFF", dual)
                    changes = outcar["energy_change_trace"]
                    changes_okay = len(changes) == len(steps)
                    for step, change in zip(steps, changes):
                        for j in range(2):
                            a, ea = _printed(step["tokens"][j + 1])
                            b, eb = _printed(change["tokens"][j])
                            changes_okay = changes_okay and abs(a - b) <= ea + eb
                    _check(result, "all_dual_changes_OSZICAR_OUTCAR_print_intervals", changes_okay)
                    compatible = True
                    for step, xstep in zip(steps, calculation["scsteps"]):
                        e1, er1 = _printed(step["tokens"][0])
                        e2, er2 = _printed(xstep["energy_tokens"]["e_fr_energy"])
                        compatible = compatible and abs(e1 - e2) <= er1 + er2
                    _check(result, "all_SCF_free_energies_OSZICAR_XML_print_intervals", compatible)
                if len(oszicar["summaries"]) == 1 and "e_fr_energy" in calculation["energy_tokens"]:
                    centers = [oszicar["summaries"][0]["F_token"], calculation["energy_tokens"]["e_fr_energy"]]
                    if outcar["energy_TOTEN_tokens"]:
                        centers.append(outcar["energy_TOTEN_tokens"][-1])
                    energy_print_okay = len(centers) == 3
                    for first, second in zip(centers, centers[1:]):
                        a, ea = _printed(first)
                        b, eb = _printed(second)
                        energy_print_okay = energy_print_okay and abs(a - b) <= ea + eb
                    _check(result, "static_free_energy_three_raw_formats_print_intervals", energy_print_okay,
                           "SCF E need not equal static F because of the reference-atom subtraction.")
    if not result["errors"] and len(result["forces_trace"]) == 25:
        result.update(passed=True, physical_label=True, status="ONE_BODY25_FIXED_ION_DFT_FORCE_LABEL")
    return result

