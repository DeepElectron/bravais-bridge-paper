#!/usr/bin/env python3
"""Focused regression for the observed four-neighbor coplanarity blind spot.

Reads preserved p002/p202 coordinates; does not rebuild or relax any case.
Synthetic maps check only invariance, deformation recovery and rank handling
needed to interpret those real neighborhoods and saved relaxed endpoints.
"""
import json
from pathlib import Path
import tempfile
import traceback

import numpy as np

from local_crystal_geometry import paired_neighborhood, tetrahedral_geometry


ROOT = Path(__file__).resolve().parents[1]


def saved_host(phase):
    path = ROOT / "benchmarks/nanosheet/si_sige_matched_phase_curved_v1/product" / (
        "coherent_zero_twist_concave_" + phase) / "raw.extxyz"
    rows = [line.split() for line in path.read_text().splitlines()[2:]]
    xyz = np.array([row[1:4] for row in rows], dtype=float)
    keys = [(row[4], *map(int, row[6:10])) for row in rows]
    host = keys.index(("SiGe", 3, 0, 1, -1))
    distances = np.linalg.norm(xyz - xyz[host], axis=1)
    neighbors = np.flatnonzero((distances > 0) & (distances <= 2.7))
    assert len(neighbors) == 4
    return xyz[neighbors] - xyz[host]


def run():
    checks = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    bad_vectors, good_vectors = saved_host("p002"), saved_host("p202")
    bad, good = tetrahedral_geometry(bad_vectors), tetrahedral_geometry(good_vectors)
    check("saved_p002_four_neighbors_are_coplanar", bad["affine_rank"] == 2
          and bad["geometry_status"] == "COPLANAR_OR_LOWER_DIMENSION"
          and bad["center_barycentric_coordinates"] is None)
    check("saved_p002_volume_and_angles_reproduce_failure", bad["neighbor_tetrahedron_volume_A3"] < 1e-12
          and max(bad["angles_degrees"]) > 179.99999)
    check("saved_p202_has_full_tetrahedron", good["affine_rank"] == 3
          and good["angular_order_q"] > 0.999
          and abs(good["neighbor_tetrahedron_volume_A3"] - 6.814750) < 1e-6)
    weights = np.array(good["center_barycentric_coordinates"])
    check("barycentric_equations", np.allclose(weights @ good_vectors, 0, atol=1e-13)
          and abs(weights.sum() - 1) < 1e-13)

    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    rotated = paired_neighborhood(good_vectors, good_vectors @ rotation.T)
    check("rigid_rotation_has_no_stretch", np.allclose(rotated["deformation"]["F"], rotation, atol=1e-13)
          and np.allclose(rotated["deformation"]["singular_values"], 1, atol=1e-13)
          and rotated["maximum_absolute_angle_change_degrees"] < 1e-10)
    transform = np.array([[1.08, .16, -.03], [0., .93, .07], [.02, 0., 1.04]])
    affine = paired_neighborhood(good_vectors, good_vectors @ transform.T)
    check("affine_shear_recovers_column_vector_F", np.allclose(affine["deformation"]["F"], transform, atol=1e-13)
          and abs(affine["deformation"]["determinant"] - np.linalg.det(transform)) < 1e-13
          and affine["deformation"]["residual_rms_A"] < 1e-13)
    changed = good_vectors @ transform.T
    changed[0] += [.02, -.01, .03]
    nonaffine = paired_neighborhood(good_vectors, changed)
    d = nonaffine["deformation"]
    check("nonaffine_residual_is_observable", d["residual_rms_A"] > 0
          and np.isclose(d["residual_sum_squares_A2"], 4 * d["Dmin2_mean_A2"])
          and np.isclose(d["residual_rms_A"]**2, d["Dmin2_mean_A2"]))
    rank_bad = paired_neighborhood(bad_vectors, bad_vectors @ transform.T)
    check("planar_reference_has_no_unique_3D_F", rank_bad["reference_rank"] == 2
          and rank_bad["deformation"]["status"] == "NOT_IDENTIFIABLE"
          and all(v is None for k, v in rank_bad["deformation"].items() if k != "status"))
    # One and two surviving source edges occur at real finite cuts; neither
    # supports a unique three-dimensional strain tensor.
    for count in (1, 2):
        small = paired_neighborhood(good_vectors[:count], good_vectors[:count])
        check(f"{count}_edge_cut_is_not_identifiable", small["deformation"]["status"] == "NOT_IDENTIFIABLE")
    # The current spherical construction contains retained TiN hosts with no
    # retained native source edges. Keep their absence explicit in the kernel.
    native_path = ROOT / "benchmarks/nanosheet/spherical_tin_registry_control_v1/product/g0_tn/tin-neighbors.json"
    native = json.loads(native_path.read_text())
    zero_host = next(a for a in native["retained_hosts"] if a["retained_first_shell_degree"] == 0)
    zero_edges = [p for p in native["retained_raw_id_pairs"] if zero_host["raw_id"] in p]
    assert not zero_edges
    empty = paired_neighborhood(np.empty((0, 3)), [])
    check("saved_zero_native_neighbor_host_is_explicitly_unidentifiable",
          empty["neighbor_count"] == empty["reference_rank"] == empty["current_rank"] == 0
          and all(empty[k] == [] for k in (
              "reference_lengths_A", "current_lengths_A", "length_ratios", "relative_length_changes",
              "angle_pairs_zero_based", "reference_angles_degrees", "current_angles_degrees", "angle_changes_degrees"))
          and empty["maximum_absolute_angle_change_degrees"] is None
          and empty["normalized_gram_rms_change"] is None
          and empty["deformation"]["status"] == "NOT_IDENTIFIABLE"
          and all(v is None for k, v in empty["deformation"].items() if k != "status"))
    collapsed = paired_neighborhood(good_vectors, good_vectors * [1., 1., 0.])
    check("rank3_reference_can_expose_current_collapse", collapsed["reference_rank"] == 3
          and collapsed["current_rank"] == 2
          and abs(collapsed["deformation"]["determinant"]) < 1e-13)

    # A planar neighbor set away from the center has vector rank three but
    # affine rank two; testing only vector rank would miss this degeneracy.
    offset_plane = np.array([[1., 1., 1.], [-1., 1., 1.], [-1., -1., 1.], [1., -1., 1.]])
    offset = tetrahedral_geometry(offset_plane)
    check("affine_rank_is_independent_of_vector_rank", offset["vector_rank"] == 3
          and offset["affine_rank"] == 2 and offset["center_barycentric_coordinates"] is None)
    # Observed g1_tn HfO2 O1050 has three nearly dependent reference edges.
    # Its full-rank F is sensitive; a near-zero residual cannot validate it.
    observed_path = ROOT / "benchmarks/nanosheet/local_crystal_quality_v1/run-001/spherical-neighborhoods.jsonl"
    with observed_path.open() as observed_file:
        observed = next(r for r in map(json.loads, observed_file)
                        if r["case_id"] == "g1_tn" and r["id"] == 1050)
    batch = ROOT / "benchmarks/nanosheet/spherical_tin_registry_grace_v1"
    initial = json.loads((batch / "cases/g1_tn/input/junction.json").read_text())
    final = json.loads((batch / "optimized/g1_tn-step150.json").read_text())
    initial_by_id = {a["id"]: np.array(a["xyz_A"]) for a in initial["atoms"]}
    final_by_id = {a["id"]: np.array(a["xyz_A"]) for a in final["atoms"]}
    initial_vectors = np.array([initial_by_id[i] - initial_by_id[1050] for i in observed["neighbor_ids"]])
    final_vectors = np.array([final_by_id[i] - final_by_id[1050] for i in observed["neighbor_ids"]])
    sensitive = paired_neighborhood(initial_vectors, final_vectors)
    check("saved_three_edge_HfO2_fit_reports_sensitivity_and_zero_residual_dof",
          sensitive["reference_rank"] == 3 and sensitive["neighbor_count"] == 3
          and sensitive["residual_degrees_of_freedom"] == 0
          and abs(sensitive["reference_condition_number"] - 39.804) < .001
          and np.isclose(sensitive["inverse_reference_gain_per_A"],
                         1.0 / sensitive["reference_smallest_singular_value_A"])
          and np.allclose(sensitive["deformation"]["F"], observed["measurement"]["deformation"]["F"], atol=1e-13)
          and sensitive["deformation"]["singular_values"][0] > 16
          and sensitive["deformation"]["residual_rms_A"] < 1e-12)
    for name, call in (
        ("nonfinite_rejected", lambda: paired_neighborhood(good_vectors, good_vectors * np.nan)),
        ("zero_vector_rejected", lambda: tetrahedral_geometry(np.zeros((4, 3)))),
        ("nonfour_tetrahedral_request_rejected", lambda: tetrahedral_geometry(good_vectors[:3])),
    ):
        try:
            call()
        except ValueError:
            checks.append(name)
        else:
            raise AssertionError(name)
    result = {"status": "PASS_LOCAL_CRYSTAL_GEOMETRY_REGRESSION", "checks": checks,
              "check_count": len(checks), "observed_failure_fixture": bad,
              "compatible_phase_fixture": good, "new_atom_states": 0, "engine_calls": 0}
    json.dumps(result, allow_nan=False)
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(run(), indent=2, allow_nan=False))
    except Exception:
        failure_dir = Path(tempfile.mkdtemp(prefix="bravais-local-crystal-geometry-failure-"))
        failure = {"status": "FAIL_LOCAL_CRYSTAL_GEOMETRY_REGRESSION", "traceback": traceback.format_exc()}
        (failure_dir / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        print(json.dumps({**failure, "preserved_failure": str(failure_dir / "failure.json")}, indent=2))
        raise
