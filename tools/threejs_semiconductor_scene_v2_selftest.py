#!/usr/bin/env python3
"""Focused mutation and compatibility tests for the v2 semantic scene."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPEC = importlib.util.spec_from_file_location(
    "threejs_semiconductor_scene_v2", HERE / "threejs_semiconductor_scene_v2.py"
)
assert SPEC and SPEC.loader
scene_tool = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = scene_tool
SPEC.loader.exec_module(scene_tool)

FIXTURE = (
    ROOT / "benchmarks/nanosheet/threejs-gaa-contact-spacer-canonical-v2.json"
)
V1_FIXTURE = (
    ROOT / "benchmarks/nanosheet/threejs-ibm-nanostack-capsule-canonical-v1.json"
)


def fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


class ThreejsSemiconductorSceneV2Test(unittest.TestCase):
    def assert_rejected(self, mutation) -> None:
        value = fixture()
        mutation(value)
        with self.assertRaises(scene_tool.SceneError):
            scene_tool.validate_scene(value)

    def test_fixture_is_canonical_and_exercises_declared_surface(self) -> None:
        value = fixture()
        self.assertEqual(scene_tool.canonical_scene_bytes(value), FIXTURE.read_bytes())
        summary = scene_tool.scene_summary(value)
        self.assertEqual(summary["primitive_counts"], {
            "box": 2,
            "capsule": 2,
            "cylinder": 1,
            "frustum": 2,
            "tapered_capsule": 1,
            "torus": 2,
        })
        self.assertEqual(summary["csg_operation_counts"], {
            "base": 3,
            "difference": 1,
            "intersection": 1,
            "union": 4,
        })
        self.assertEqual(summary["nonidentity_node_transform_count"], 2)

    def test_order_and_kernel_mutations_reject(self) -> None:
        def first_not_base(value):
            value["nodes"][1]["geometry"]["steps"][0]["operation"] = "union"

        def later_base(value):
            value["nodes"][5]["geometry"]["steps"][1]["operation"] = "base"

        def kernel_drift(value):
            value["nodes"][5]["geometry"]["kernel"]["version"] = "latest"

        for mutation in (first_not_base, later_base, kernel_drift):
            self.assert_rejected(mutation)

    def test_primitive_and_transform_mutations_reject(self) -> None:
        def negative_scale(value):
            value["nodes"][3]["transform"]["scale"][1] = -1.0

        def inverted_torus(value):
            primitive = value["nodes"][6]["geometry"]["steps"][0]["primitive"]
            primitive["tube_radius_A"] = primitive["major_radius_A"]

        def impossible_capsule(value):
            value["nodes"][0]["geometry"]["end"]["width_A"] = 5.0

        for mutation in (negative_scale, inverted_torus, impossible_capsule):
            self.assert_rejected(mutation)

    def test_v1_remains_accepted_by_v1_and_rejected_as_v2(self) -> None:
        old_scene = json.loads(V1_FIXTURE.read_text(encoding="utf-8"))
        scene_tool.v1.validate_scene(old_scene)
        with self.assertRaises(scene_tool.SceneError):
            scene_tool.validate_scene(old_scene)


if __name__ == "__main__":
    unittest.main()
