#!/usr/bin/env python3
"""Local complete-set replay against existing frozen surface searches.

No archived producer is imported or executed. This is an implementation
verification, not a new material search, atom construction or engine run.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LIBRARY = ROOT / "tools/surface_lattice_match.py"
OUTPUT_LIMIT = 20_000_000
OUTPUT = HERE


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    used = sum(p.stat().st_size for p in OUTPUT.iterdir() if p.is_file())
    if used + len(payload) > OUTPUT_LIMIT:
        raise RuntimeError("20 MB local output budget exceeded")
    with (OUTPUT / name).open("xb") as stream:
        stream.write(payload)


def identity(matrix):
    return tuple(map(int, np.asarray(matrix).flat))


def record_key(module, row, film_hnf, sub_hnf, film_matrix, sub_matrix):
    return (identity(row[film_hnf]), identity(row[sub_hnf]),
            module.relation_key(np.asarray(row[film_matrix]), np.asarray(row[sub_matrix])))


def compare(module, produced, archived, names):
    current = {record_key(module, r, "film_HNF", "substrate_HNF", "film_matrix", "substrate_matrix"): r for r in produced}
    prior = {record_key(module, r, *names[:4]): r for r in archived}
    if len(current) != len(produced) or len(prior) != len(archived):
        raise AssertionError("duplicate exact HNF/relation identity")
    if set(current) != set(prior):
        raise AssertionError({"missing_keys": repr(set(prior) - set(current)), "extra_keys": repr(set(current) - set(prior))})
    max_metric_error = max_angle_error = max_deformation_error = 0.0
    for key, row in current.items():
        old = prior[key]
        max_metric_error = max(max_metric_error, abs(row["maximum_absolute_principal_strain"] - old[names[4]]),
                               abs(row["stretch_shear"] - old["stretch_shear"]), abs(row["area_strain"] - old["area_strain"]))
        max_angle_error = max(max_angle_error, abs((row["twist_deg"] - old[names[5]] + 180) % 360 - 180))
        max_deformation_error = max(max_deformation_error, float(np.max(np.abs(np.asarray(row["deformation_2x2"]) - np.asarray(old[names[6]])))))
        if "hard_pass" in old and row["hard_pass"] != old["hard_pass"]:
            raise AssertionError("changed archived hard-pass membership")
    if max_metric_error > 1e-10 or max_angle_error > 1e-8 or max_deformation_error > 1e-10:
        raise AssertionError("metrics disagree with frozen results")
    return {"all_saved_identities_equal": True, "record_count": len(current),
            "maximum_metric_difference": max_metric_error, "maximum_periodic_angle_difference_deg": max_angle_error,
            "maximum_deformation_difference": max_deformation_error}


def metric_readback(result):
    errors, margins = [], []
    parameters = result["parameters"]
    for row in result["records"]:
        singular = np.linalg.svd(np.asarray(row["deformation_2x2"]), compute_uv=False)
        errors.append(max(abs(a-b) for a,b in zip(sorted(singular), row["singular_stretches"])))
        margins.append(parameters["max_principal_strain"] - row["maximum_absolute_principal_strain"])
    maximum = max(errors, default=0.0)
    if maximum > 1e-10:
        raise AssertionError("analytic polar stretches disagree with SVD readback")
    return {"maximum_analytic_vs_SVD_stretch_difference": maximum,
            "minimum_abs_saved_strain_margin": min(map(abs, margins), default=None),
            "saved_records_within_1e_minus_10_of_strain_threshold": sum(abs(m) < 1e-10 for m in margins)}


def run(module):
    begin = time.process_time()
    ni = ROOT / "benchmarks/nanosheet/nisi001_si001_coincidence_v1"
    ti = ROOT / "benchmarks/nanosheet/gate_stack_source_v2/tin111_hfo2001_coincidence_v1"
    n = json.loads((ni / "results.json").read_text())
    if sha(ni / "envelope-candidates.jsonl.gz") != n["candidate_archive_sha256"]:
        raise AssertionError("NiSi archive hash mismatch")
    for relative, digest in n["inputs"].items():
        if sha(ROOT / relative) != digest:
            raise AssertionError("NiSi frozen source mismatch: " + relative)
    archived_n = [json.loads(line) for line in gzip.decompress((ni / "envelope-candidates.jsonl.gz").read_bytes()).splitlines()]
    e = json.loads((ti / "evaluation.json").read_text())
    a = json.loads((ti / "independent-audit.json").read_text())
    if not a["bounded_search_pass"] or sha(ti / "evaluation.json") != a["formal_evaluation_byte_check"]["observed_sha256"]:
        raise AssertionError("TiN archived independent audit/byte binding invalid")
    plan = json.loads((ti / "plan.json").read_text())
    for source in plan["sources"].values():
        if isinstance(source, dict) and "path" in source and "sha256" in source and sha(ROOT / source["path"]) != source["sha256"]:
            raise AssertionError("TiN frozen source mismatch")
    nresult = module.search_surface_matches(np.asarray(n["surface_bases_A"]["NiSi"]), np.asarray(n["surface_bases_A"]["Si"]),
                  max_film_index=12, max_substrate_index=64, max_principal_strain=.05,
                  max_twist_deg=.5, max_stretch_shear=.03, atom_proxy_weights=(32, 24), atom_proxy_limit=512,
                  source_metadata={"frozen_result": str((ni / "results.json").relative_to(ROOT)), "sha256": sha(ni / "results.json"),
                                   "source_inputs": n["inputs"]}, maximum_correspondences=10_000)
    ncomparison = compare(module, nresult["records"], archived_n,
                 ("HNF_NiSi", "HNF_Si", "reduced_supercell_matrix_NiSi", "effective_supercell_matrix_Si",
                  "maximum_absolute_principal_strain", "residual_twist_deg", "deformation_2x2"))
    for current, expected in (("film_HNF", "HNF_NiSi"), ("substrate_HNF", "HNF_Si"),
                              ("determinant_pairs_after_area_and_proxy", "determinant_pairs_admitted"),
                              ("HNF_cell_pairs", "HNF_cell_pairs"), ("SL2Z_correspondences_tested", "SL2Z_correspondences_tested")):
        if nresult["statistics"][current] != n["statistics"][expected]:
            raise AssertionError("NiSi complete enumeration count differs: " + current)
    if nresult["statistics"]["raw_hard_pass"] != n["hard_pass_count"]:
        raise AssertionError("NiSi hard candidate count changed")
    nb = metric_readback(nresult)
    save("nisi001-replay.json", nresult)
    bases = e["result"]["base_surface_cells_A"]
    tresult = module.search_surface_matches(np.asarray(bases["TiN_111_primitive_triangular"]), np.asarray(bases["HfO2_001_unique_b_rectangle"]),
                  max_film_index=12, max_substrate_index=12, max_principal_strain=.03,
                  max_twist_deg=.5, max_stretch_shear=.03, atom_proxy_weights=(6, 12), atom_proxy_limit=192,
                  source_metadata={"frozen_result": str((ti / "evaluation.json").relative_to(ROOT)), "sha256": sha(ti / "evaluation.json"),
                                   "frozen_independent_audit_sha256": sha(ti / "independent-audit.json"), "source_inputs": e["input_hashes"]},
                  maximum_correspondences=10_000)
    thard = [r for r in tresult["records"] if r["hard_pass"]]
    tcomparison = compare(module, thard, a["independent_result"]["raw_hard_candidates"],
                 ("HNF_TiN", "HNF_HfO2", "reduced_supercell_matrix_TiN", "effective_supercell_matrix_HfO2",
                  "maximum_absolute_principal_engineering_strain", "twist_deg", "deformation_TiN_to_fixed_HfO2"))
    for current, expected in (("film_HNF", "HNF_TiN"), ("substrate_HNF", "HNF_HfO2"),
                             *[(k, k) for k in ("determinant_pairs_after_proxy", "determinant_pairs_after_area_and_proxy", "HNF_cell_pairs",
                                               "SL2Z_correspondences_tested", "principal_strain_pass", "stretch_shear_pass", "twist_pass", "raw_hard_pass")]):
        if tresult["statistics"][current] != e["result"]["statistics"][expected]:
            raise AssertionError("TiN complete enumeration count differs: " + current)
    tb = metric_readback(tresult)
    save("tin111-hfo2001-replay.json", tresult)
    # Discriminating regression for the archived core's hidden 15% metric gate.
    regression = module.search_surface_matches(np.eye(2), 1.2 * np.eye(2), max_film_index=1, max_substrate_index=1,
                     max_principal_strain=.25, max_twist_deg=.5, max_stretch_shear=0.,
                     atom_proxy_weights=(1, 1), atom_proxy_limit=2, max_basis_length_A=1.25)
    hard = [r for r in regression["records"] if r["hard_pass"]]
    if len(hard) != 1 or abs(hard[0]["maximum_absolute_principal_strain"] - .2) > 1e-12:
        raise AssertionError("explicit >15 percent strain domain is silently truncated")
    save("explicit-strain-regression.json", regression)
    output = {"status": "PASS_COMPLETE_SAVED_SURFACE_MATCH_REPLAYS", "library_sha256": sha(LIBRARY), "replay_script_sha256": sha(Path(__file__)),
              "cpu_seconds": time.process_time() - begin,
              "NiSi001_Si001": {"full_strain_envelope_comparison": ncomparison, "statistics": nresult["statistics"], "metric_readback": nb,
                                 "vector_bounds": nresult["vector_bound_checks"]},
              "TiN111_HfO2001": {"full_saved_hard_set_comparison": tcomparison, "statistics": tresult["statistics"], "metric_readback": tb,
                                   "vector_bounds": tresult["vector_bound_checks"],
                                   "archive_limit": "The old archive stores the full one-record hard set and envelope counts, not all six strain-envelope coordinates. All six new records are saved; no claim of six-record old byte replay."},
              "regression": {"declared_strain_limit": .25, "returned_strain": hard[0]["maximum_absolute_principal_strain"], "hard_count": len(hard)},
              "engine_calls": 0, "remote_calls": 0, "new_atom_coordinates": 0}
    save("results.json", output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE,
                        help="Fresh result directory; defaults to the script directory without overwriting existing results")
    args = parser.parse_args()
    OUTPUT = args.output.expanduser().resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "attempt.json").exists():
        raise SystemExit("Existing local attempt preserved; select a new verification output directory before another run")
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    sys.dont_write_bytecode = True
    save("attempt.json", {"maximum_CPU_seconds": 120, "maximum_output_bytes": OUTPUT_LIMIT,
                          "library_sha256": sha(LIBRARY), "script_sha256": sha(Path(__file__))})
    spec = importlib.util.spec_from_file_location("surface_lattice_match", LIBRARY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        run(module)
    except Exception as exc:
        save("failure.json", {"error": str(exc), "traceback": traceback.format_exc()})
        raise
