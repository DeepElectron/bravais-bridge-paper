#!/usr/bin/env python3
"""Focused analytic, transform, identity, and fail-closed tests for CSG mapping."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPEC = importlib.util.spec_from_file_location("csg_atom_mapping", HERE / "csg_atom_mapping.py")
assert SPEC and SPEC.loader
mapper = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = mapper
SPEC.loader.exec_module(mapper)

IDENTITY = np.eye(4)


def transform(translation=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
    return {
        "translation_A": list(translation),
        "rotation_rad": list(rotation),
        "scale": list(scale),
    }


class CsgAtomMappingTest(unittest.TestCase):
    def assert_states(self, primitive, points, expected, guard=1.0e-8):
        states, _margin = mapper.primitive_state(
            primitive, np.asarray(points, dtype=float), guard, IDENTITY
        )
        self.assertEqual(states.tolist(), expected)

    def test_threejs_xyz_matrix_and_trs(self):
        rotation = mapper.euler_xyz_matrix([math.pi / 2.0, 0.0, 0.0])
        observed = rotation @ np.asarray([0.0, 1.0, 0.0])
        np.testing.assert_allclose(observed, [0.0, 0.0, 1.0], atol=1.0e-14)
        matrix = mapper.trs_matrix(transform((4.0, 5.0, 6.0), (0.0, 0.0, math.pi / 2.0), (2.0, 3.0, 4.0)))
        observed = matrix[:3, :3] @ np.asarray([1.0, 0.0, 0.0]) + matrix[:3, 3]
        np.testing.assert_allclose(observed, [4.0, 7.0, 6.0], atol=1.0e-14)

    def test_box_cylinder_frustum(self):
        self.assert_states(
            {"kind": "box", "size_A": [2.0, 4.0, 6.0]},
            [[0, 0, 0], [2, 0, 0], [1, 0, 0]],
            [1, -1, 0],
        )
        self.assert_states(
            {"kind": "cylinder", "axis": "x", "radius_A": 2.0, "depth_A": 4.0, "radial_segments": 8},
            [[0, 0, 0], [0, 3, 0], [2, 0, 0]],
            [1, -1, 0],
        )
        self.assert_states(
            {"kind": "frustum", "axis": "z", "start_radius_A": 1.0, "end_radius_A": 2.0, "depth_A": 4.0, "radial_segments": 8},
            [[0, 0, -1.9], [1.8, 0, -1.9], [1.8, 0, 1.9]],
            [1, -1, 1],
        )

    def test_capsule_tapered_capsule_and_torus(self):
        self.assert_states(
            {"kind": "capsule", "axis": "z", "width_A": 6.0, "height_A": 2.0, "depth_A": 4.0, "curve_segments": 8},
            [[2.5, 0, 0], [0, 2, 0], [3, 0, 0]],
            [1, -1, 0],
        )
        tapered = {
            "kind": "tapered_capsule", "axis": "x", "start": {"width_A": 6.0, "height_A": 2.0},
            "end": {"width_A": 2.0, "height_A": 2.0}, "depth_A": 4.0,
            "twist_rad": math.pi / 2.0, "curve_segments": 8,
        }
        self.assert_states(tapered, [[-1.9, 2.5, 0], [1.9, 2.5, 0], [0, 0, 0]], [1, -1, 1])
        self.assert_states(
            {"kind": "torus", "axis": "x", "major_radius_A": 3.0, "tube_radius_A": 1.0, "radial_segments": 8, "tubular_segments": 8},
            [[0, 3, 0], [0, 0, 0], [1, 3, 0]],
            [1, -1, 0],
        )

    def test_ordered_csg_preserves_step_order_and_operand_trs(self):
        geometry = {
            "kind": "ordered_csg",
            "kernel": copy.deepcopy(mapper.scene_v2.CSG_KERNEL),
            "steps": [
                {"id": "base", "operation": "base", "primitive": {"kind": "box", "size_A": [4.0, 4.0, 4.0]}, "transform": transform()},
                {"id": "hole", "operation": "difference", "primitive": {"kind": "cylinder", "axis": "z", "radius_A": 1.0, "depth_A": 6.0, "radial_segments": 8}, "transform": transform()},
                {"id": "add", "operation": "union", "primitive": {"kind": "box", "size_A": [1.0, 1.0, 1.0]}, "transform": transform((4.0, 0.0, 0.0))},
            ],
        }
        points = np.asarray([[0, 0, 0], [1.5, 0, 0], [4, 0, 0]], dtype=float)
        states, _signature, step_ids = mapper.evaluate_geometry(geometry, points, IDENTITY, 1.0e-8)
        self.assertEqual(step_ids, ["base", "hole", "add"])
        self.assertEqual(states.tolist(), [-1, 1, 1])
        reordered = copy.deepcopy(geometry)
        reordered["steps"][1]["operation"] = "union"
        reordered["steps"][2]["operation"] = "difference"
        states, _signature, _steps = mapper.evaluate_geometry(reordered, points, IDENTITY, 1.0e-8)
        self.assertNotEqual(states.tolist(), [-1, 1, 1])

    def test_parent_nonuniform_scale_and_child_rotation_preserve_shear(self):
        scene = {
            "nodes": [
                {"id": "root", "parent": None, "transform": transform(scale=(2.0, 1.0, 1.0))},
                {"id": "child", "parent": "root", "transform": transform(rotation=(0.0, 0.0, math.pi / 4.0))},
            ]
        }
        matrices = mapper.node_world_matrices(scene, 1.0e8)
        columns = matrices["child"][:3, :3]
        self.assertNotAlmostEqual(float(np.dot(columns[:, 0], columns[:, 1])), 0.0)
        with self.assertRaises(mapper.MappingError):
            mapper.node_world_matrices(
                {"nodes": [{"id": "bad", "parent": None, "transform": transform(scale=(1.0e-12, 1.0, 1.0))}]},
                1.0e8,
            )

    def test_uid_excludes_region_and_coordinates(self):
        first = mapper.durable_uid("ns", "source", "a" * 64, (1, 2, 3), "basis")
        second = mapper.durable_uid("ns", "source", "a" * 64, (1, 2, 3), "basis")
        changed = mapper.durable_uid("ns", "source", "a" * 64, (1, 2, 4), "basis")
        self.assertEqual(first, second)
        self.assertNotEqual(first, changed)
        self.assertRegex(first, r"^atom-[0-9a-f]{64}$")

    def test_recipe_rejects_unreported_lattice_change(self):
        recipe_path = ROOT / "benchmarks/nanosheet/threejs-gaa-contact-spacer-atomization-recipe-v1.json"
        source_path = ROOT / "benchmarks/nanosheet/material-templates/gaa-construction-site-sources-v1.json"
        scene_path = ROOT / "benchmarks/nanosheet/threejs-gaa-contact-spacer-canonical-v2.json"
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        source_document = json.loads(source_path.read_text(encoding="utf-8"))
        scene = json.loads(scene_path.read_text(encoding="utf-8"))
        sources = mapper.validate_site_sources(source_document)
        channel = next(row for row in recipe["region_fills"] if row["region_id"] == "channel")
        channel["world_lattice_vectors_A"][0][0] += 0.1
        with self.assertRaises(mapper.MappingError):
            mapper.validate_recipe(recipe, scene, sources)

    def test_golden_mapping_replay_when_fixture_exists(self):
        recipe = ROOT / "benchmarks/nanosheet/threejs-gaa-contact-spacer-atomization-recipe-v1.json"
        if not recipe.exists():
            self.skipTest("GAA atomization fixture not generated yet")
        atom_map_a, extxyz_a, ledger_a, document = mapper.build_mapping(ROOT, recipe)
        atom_map_b, extxyz_b, ledger_b, _document = mapper.build_mapping(ROOT, recipe)
        self.assertEqual((atom_map_a, extxyz_a, ledger_a), (atom_map_b, extxyz_b, ledger_b))
        self.assertEqual(document["scene_ref"]["sha256"], "14acb5836fc4d23f5cd6ecbc378f28a6c86f364fb55ba149868fb411d9a771f4")
        self.assertTrue(document["coverage"]["region_coverage_complete"])
        self.assertEqual(document["ownership_audit"]["ambiguous_boundary_count"], 0)
        self.assertEqual({row["id"] for row in document["regions"]}, {"channel", "contacts", "gate", "spacers"})


if __name__ == "__main__":
    unittest.main()
