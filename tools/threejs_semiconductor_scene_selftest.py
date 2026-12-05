#!/usr/bin/env python3
"""Focused mutation tests for threejs_semiconductor_scene.py."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "threejs_semiconductor_scene", HERE / "threejs_semiconductor_scene.py"
)
assert SPEC and SPEC.loader
scene_tool = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = scene_tool
SPEC.loader.exec_module(scene_tool)


DEPTH_A = 42.24287730613588


def transform() -> dict:
    return {
        "translation_A": [0.0, 0.0, 0.0],
        "rotation_rad": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
    }


def material(mid: str, physical: str, representation: str, colour: str) -> dict:
    return {
        "id": mid,
        "physical": {"material_id": physical, "representation": representation},
        "display": {"base_color_srgb": colour, "opacity": 1.0},
    }


def layer(
    node_id: str,
    material_id: str,
    outer: tuple[float, float],
    inner: tuple[float, float] | None,
) -> dict:
    return {
        "id": node_id,
        "parent": "device-root",
        "kind": "region",
        "material_id": material_id,
        "transform": transform(),
        "geometry": {
            "kind": "capsule_extrusion",
            "axis": "z",
            "center_A": [97.04, 54.64, 0.0],
            "outer": {"width_A": outer[0], "height_A": outer[1]},
            "inner": None if inner is None else {"width_A": inner[0], "height_A": inner[1]},
            "depth_A": DEPTH_A,
        },
    }


def valid_scene() -> dict:
    return {
        "schema": scene_tool.SCHEMA,
        "scene_id": "four-layer-capsule-v2-d4p224",
        "units": {"length": "angstrom", "angle": "radian"},
        "coordinate_frame": {
            "handedness": "right",
            "up_axis": "+y",
            "forward_axis": "+z",
        },
        "cell": {
            "vectors_A": [[194.08, 0.0, 0.0], [0.0, 109.28, 0.0], [0.0, 0.0, DEPTH_A]],
            "pbc": [False, False, True],
        },
        "materials": [
            material("mat-si", "Si", "CRYSTALLINE_CONSTRUCTION_FIXTURE", "#8A8A8A"),
            material("mat-il", "SiO2", "PREASSEMBLED_GLASS_CONSTRUCTION_FIXTURE", "#6EA4FF"),
            material("mat-high-k", "HfO2", "GEOMETRIC_PLACEHOLDER", "#E5C65A"),
            material("mat-gate", "TiN", "GEOMETRIC_PLACEHOLDER", "#B87333"),
        ],
        "nodes": [
            {"id": "device-root", "parent": None, "kind": "group", "transform": transform()},
            layer("si-core", "mat-si", (120.0, 40.732), None),
            layer("il-oxide", "mat-il", (127.188, 47.92), (120.0, 40.732)),
            layer("high-k", "mat-high-k", (158.336, 76.672), (127.188, 47.92)),
            layer("metal-gate", "mat-gate", (178.336, 96.672), (158.336, 76.672)),
        ],
        "nested_capsule_stacks": [
            {
                "id": "gaa-stack",
                "axis": "z",
                "periodic_axis": "z",
                "layer_node_ids": ["si-core", "il-oxide", "high-k", "metal-gate"],
            }
        ],
    }


class ThreejsSemiconductorSceneTest(unittest.TestCase):
    def assert_rejected(self, mutation) -> None:
        value = copy.deepcopy(valid_scene())
        mutation(value)
        with self.assertRaises(scene_tool.SceneError):
            scene_tool.validate_scene(value)

    def test_valid_scene_summary_and_canonical_order(self) -> None:
        value = valid_scene()
        scene_tool.validate_scene(value)
        scrambled = copy.deepcopy(value)
        scrambled["materials"].reverse()
        scrambled["nodes"].reverse()
        scrambled["materials"][0]["display"]["base_color_srgb"] = "#B87333"
        self.assertEqual(
            scene_tool.canonical_scene_bytes(value),
            scene_tool.canonical_scene_bytes(scrambled),
        )
        summary = scene_tool.scene_summary(value)
        self.assertEqual(summary["node_count"], 5)
        self.assertEqual(summary["region_node_count"], 4)
        self.assertEqual(summary["nested_capsule_stacks"][0]["layer_count"], 4)
        self.assertEqual(summary["pbc"], [False, False, True])
        self.assertGreater(summary["cell_volume_A3"], 0.0)

    def test_unit_cell_pbc_mutations_reject(self) -> None:
        mutations = {
            "nanometre unit": lambda value: value["units"].__setitem__("length", "nanometer"),
            "degree angle": lambda value: value["units"].__setitem__("angle", "degree"),
            "numeric pbc": lambda value: value["cell"].__setitem__("pbc", [0, 0, 1]),
            "singular cell": lambda value: value["cell"].__setitem__("vectors_A", [[1, 0, 0], [2, 0, 0], [0, 0, 1]]),
            "period disabled": lambda value: value["cell"].__setitem__("pbc", [False, False, False]),
            "period mismatch": lambda value: value["cell"]["vectors_A"][2].__setitem__(2, DEPTH_A + 1.0),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                self.assert_rejected(mutation)

    def test_id_parent_and_cycle_mutations_reject(self) -> None:
        def duplicate(value):
            value["nodes"][2]["id"] = "si-core"

        def missing_parent(value):
            value["nodes"][1]["parent"] = "absent"

        def cycle(value):
            value["nodes"][0]["parent"] = "si-core"

        def unstable_id(value):
            value["nodes"][1]["id"] = "Si Core"

        def nonidentity_transform(value):
            value["nodes"][0]["transform"]["translation_A"][0] = 100.0

        def epsilon_transform(value):
            value["nodes"][0]["transform"]["translation_A"][0] = 5.0e-10

        for name, mutation in {
            "duplicate id": duplicate,
            "missing parent": missing_parent,
            "cycle": cycle,
            "unstable id": unstable_id,
            "nonidentity transform": nonidentity_transform,
            "epsilon transform": epsilon_transform,
        }.items():
            with self.subTest(name=name):
                self.assert_rejected(mutation)

    def test_nested_capsule_mutations_reject(self) -> None:
        def wrong_order(value):
            value["nested_capsule_stacks"][0]["layer_node_ids"] = [
                "si-core", "high-k", "il-oxide", "metal-gate"
            ]

        def broken_interface(value):
            value["nodes"][2]["geometry"]["inner"]["width_A"] += 0.1

        def off_center(value):
            value["nodes"][3]["geometry"]["center_A"][0] += 0.1

        def wrong_axis(value):
            value["nodes"][3]["geometry"]["axis"] = "x"

        def second_core(value):
            value["nodes"][2]["geometry"]["inner"] = None

        def unsupported_geometry(value):
            value["nodes"][2]["geometry"]["kind"] = "arbitrary_mesh"

        for name, mutation in {
            "wrong layer order": wrong_order,
            "broken inner/outer boundary": broken_interface,
            "nonconcentric layer": off_center,
            "axis drift": wrong_axis,
            "second solid core": second_core,
            "unsupported geometry": unsupported_geometry,
        }.items():
            with self.subTest(name=name):
                self.assert_rejected(mutation)

    def test_material_physical_display_mutations_reject(self) -> None:
        def physical_has_colour(value):
            value["materials"][0]["physical"]["base_color_srgb"] = "#ffffff"

        def display_has_phase(value):
            value["materials"][0]["display"]["phase"] = "diamond"

        def top_level_colour(value):
            value["materials"][0]["color"] = "#ffffff"

        def missing_physical_identity(value):
            del value["materials"][0]["physical"]["material_id"]

        def node_display_override(value):
            value["nodes"][1]["roughness"] = 0.2

        for name, mutation in {
            "physical/display leak": physical_has_colour,
            "display/physical leak": display_has_phase,
            "ambiguous top-level colour": top_level_colour,
            "missing physical id": missing_physical_identity,
            "node display override": node_display_override,
        }.items():
            with self.subTest(name=name):
                self.assert_rejected(mutation)

    def test_nonfinite_and_duplicate_json_keys_reject(self) -> None:
        bad = valid_scene()
        bad["nodes"][1]["geometry"]["depth_A"] = float("nan")
        with self.assertRaises(scene_tool.SceneError):
            scene_tool.validate_scene(bad)
        duplicate = b'{"schema":"one","schema":"two"}\n'
        with self.assertRaises(scene_tool.SceneError):
            scene_tool.parse_json_bytes(duplicate)
        overflow = valid_scene()
        overflow["cell"]["vectors_A"][0][0] = 1.0e308
        overflow["cell"]["vectors_A"][1][1] = 1.0e308
        with self.assertRaises(scene_tool.SceneError):
            scene_tool.validate_scene(overflow)
        malformed_axis = valid_scene()
        malformed_axis["coordinate_frame"]["up_axis"] = []
        with self.assertRaises(scene_tool.SceneError):
            scene_tool.validate_scene(malformed_axis)
        huge_integer = valid_scene()
        huge_integer["nodes"][1]["geometry"]["depth_A"] = 10**10000
        with self.assertRaises(scene_tool.SceneError):
            scene_tool.validate_scene(huge_integer)
        malformed_kind = valid_scene()
        malformed_kind["nodes"][1]["kind"] = {}
        with self.assertRaises(scene_tool.SceneError):
            scene_tool.validate_scene(malformed_kind)
        malformed_material_ref = valid_scene()
        malformed_material_ref["nodes"][1]["material_id"] = []
        with self.assertRaises(scene_tool.SceneError):
            scene_tool.validate_scene(malformed_material_ref)

    def test_cli_canonicalize_validate_summary_and_mutation_reject(self) -> None:
        with tempfile.TemporaryDirectory(prefix="threejs-scene-selftest-") as temporary:
            root = Path(temporary)
            source = root / "scene.json"
            canonical = root / "canonical.json"
            source.write_text(json.dumps(valid_scene()), encoding="utf-8")
            command = [sys.executable, str(HERE / "threejs_semiconductor_scene.py")]

            valid = subprocess.run(
                command + ["validate", str(source), "--json"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(valid.stdout)["status"], "VALID")
            noncanonical = subprocess.run(
                command + ["validate", str(source), "--require-canonical"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(noncanonical.returncode, 2)
            subprocess.run(
                command + ["canonicalize", str(source), "--output", str(canonical)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                command + ["validate", str(canonical), "--require-canonical"],
                check=True,
                capture_output=True,
                text=True,
            )
            summary = subprocess.run(
                command + ["summary", str(canonical)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(summary.stdout)["scientific_credit"], "CONSTRUCTION_SEMANTICS_ONLY")

            mutated = valid_scene()
            mutated["nested_capsule_stacks"][0]["layer_node_ids"].reverse()
            mutation_path = root / "mutated.json"
            mutation_path.write_text(json.dumps(mutated), encoding="utf-8")
            rejected = subprocess.run(
                command + ["validate", str(mutation_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("INVALID:", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
