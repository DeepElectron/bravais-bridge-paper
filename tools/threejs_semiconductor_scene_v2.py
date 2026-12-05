#!/usr/bin/env python3
"""Validate and canonicalize ordered-CSG Three.js semiconductor scenes.

Version 2 keeps the physical/display separation, explicit units, cell, and
stable scene hierarchy of v1 while admitting a small analytic primitive set,
left-fold CSG programs, and positive parent/local TRS transforms.  It does not
execute Three.js, generate atoms, or grant numerical or physical credit.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

try:  # Package import when used as tools.threejs_semiconductor_scene_v2.
    from . import threejs_semiconductor_scene as v1
except ImportError:  # Direct executable and focused self-test import.
    import threejs_semiconductor_scene as v1


SCHEMA = "bravais-bridge/threejs-semiconductor-scene@2"
SUMMARY_SCHEMA = "bravais-bridge/threejs-semiconductor-scene-summary@2"
CSG_KERNEL = {
    "name": "three-bvh-csg",
    "version": "0.0.18",
    "evaluation": "ordered_left_fold",
}
PRIMITIVE_KINDS = {
    "box",
    "capsule",
    "cylinder",
    "frustum",
    "tapered_capsule",
    "torus",
}
CSG_OPERATIONS = {"base", "union", "difference", "intersection"}
SceneError = v1.SceneError


def _fail(message: str) -> None:
    raise SceneError(message)


def _positive_vector(value: Any, label: str) -> list[float]:
    vector = v1._vector(value, 3, label)
    if any(component <= 0.0 for component in vector):
        _fail(f"{label} entries must be greater than zero")
    return vector


def _segment_count(value: Any, label: str, *, minimum: int = 3) -> int:
    if type(value) is not int or not minimum <= value <= 512:
        _fail(f"{label} must be an integer within [{minimum},512]")
    return value


def _validate_transform(value: Any, label: str) -> dict[str, Any]:
    transform = v1._mapping(value, label)
    v1._required(transform, {"translation_A", "rotation_rad", "scale"}, label)
    v1._vector(transform["translation_A"], 3, f"{label}.translation_A")
    v1._vector(transform["rotation_rad"], 3, f"{label}.rotation_rad")
    _positive_vector(transform["scale"], f"{label}.scale")
    return transform


def _validate_capsule_boundary(value: Any, label: str) -> dict[str, Any]:
    boundary = v1._mapping(value, label)
    v1._required(boundary, {"width_A", "height_A"}, label)
    width = v1._number(boundary["width_A"], f"{label}.width_A", positive=True)
    height = v1._number(boundary["height_A"], f"{label}.height_A", positive=True)
    if width + v1.ABS_TOL < height:
        _fail(f"{label} requires width_A >= height_A")
    return boundary


def _validate_primitive(value: Any, label: str) -> dict[str, Any]:
    primitive = v1._mapping(value, label)
    kind = primitive.get("kind")
    if type(kind) is not str or kind not in PRIMITIVE_KINDS:
        _fail(f"{label}.kind must be one of {sorted(PRIMITIVE_KINDS)}")

    if kind == "box":
        v1._required(primitive, {"kind", "size_A"}, label)
        _positive_vector(primitive["size_A"], f"{label}.size_A")
    elif kind == "cylinder":
        v1._required(
            primitive,
            {"kind", "axis", "radius_A", "depth_A", "radial_segments"},
            label,
        )
        v1._axis_name(primitive["axis"], f"{label}.axis")
        v1._number(primitive["radius_A"], f"{label}.radius_A", positive=True)
        v1._number(primitive["depth_A"], f"{label}.depth_A", positive=True)
        _segment_count(primitive["radial_segments"], f"{label}.radial_segments", minimum=8)
    elif kind == "frustum":
        v1._required(
            primitive,
            {
                "kind",
                "axis",
                "start_radius_A",
                "end_radius_A",
                "depth_A",
                "radial_segments",
            },
            label,
        )
        v1._axis_name(primitive["axis"], f"{label}.axis")
        v1._number(
            primitive["start_radius_A"], f"{label}.start_radius_A", positive=True
        )
        v1._number(primitive["end_radius_A"], f"{label}.end_radius_A", positive=True)
        v1._number(primitive["depth_A"], f"{label}.depth_A", positive=True)
        _segment_count(primitive["radial_segments"], f"{label}.radial_segments", minimum=8)
    elif kind == "capsule":
        v1._required(
            primitive,
            {"kind", "axis", "width_A", "height_A", "depth_A", "curve_segments"},
            label,
        )
        v1._axis_name(primitive["axis"], f"{label}.axis")
        _validate_capsule_boundary(primitive, label)
        v1._number(primitive["depth_A"], f"{label}.depth_A", positive=True)
        _segment_count(primitive["curve_segments"], f"{label}.curve_segments", minimum=4)
    elif kind == "tapered_capsule":
        v1._required(
            primitive,
            {
                "kind",
                "axis",
                "start",
                "end",
                "depth_A",
                "twist_rad",
                "curve_segments",
            },
            label,
        )
        v1._axis_name(primitive["axis"], f"{label}.axis")
        _validate_capsule_boundary(primitive["start"], f"{label}.start")
        _validate_capsule_boundary(primitive["end"], f"{label}.end")
        v1._number(primitive["depth_A"], f"{label}.depth_A", positive=True)
        v1._number(primitive["twist_rad"], f"{label}.twist_rad")
        _segment_count(primitive["curve_segments"], f"{label}.curve_segments", minimum=4)
    elif kind == "torus":
        v1._required(
            primitive,
            {
                "kind",
                "axis",
                "major_radius_A",
                "tube_radius_A",
                "radial_segments",
                "tubular_segments",
            },
            label,
        )
        v1._axis_name(primitive["axis"], f"{label}.axis")
        major = v1._number(
            primitive["major_radius_A"], f"{label}.major_radius_A", positive=True
        )
        tube = v1._number(
            primitive["tube_radius_A"], f"{label}.tube_radius_A", positive=True
        )
        if major <= tube:
            _fail(f"{label}.major_radius_A must exceed tube_radius_A")
        _segment_count(primitive["radial_segments"], f"{label}.radial_segments", minimum=8)
        _segment_count(primitive["tubular_segments"], f"{label}.tubular_segments", minimum=8)
    return primitive


def _validate_geometry(value: Any, label: str) -> dict[str, Any]:
    geometry = v1._mapping(value, label)
    if geometry.get("kind") in PRIMITIVE_KINDS:
        return _validate_primitive(geometry, label)
    if geometry.get("kind") != "ordered_csg":
        _fail(f"{label}.kind must be an admitted primitive or 'ordered_csg'")

    v1._required(geometry, {"kind", "kernel", "steps"}, label)
    kernel = v1._mapping(geometry["kernel"], f"{label}.kernel")
    v1._required(kernel, set(CSG_KERNEL), f"{label}.kernel")
    for field, expected in CSG_KERNEL.items():
        if kernel[field] != expected:
            _fail(f"{label}.kernel.{field} must be exactly {expected!r}")

    steps = v1._array(geometry["steps"], f"{label}.steps", nonempty=True)
    if len(steps) < 2:
        _fail(f"{label}.steps must contain a base and at least one ordered operation")
    seen_ids: set[str] = set()
    for index, raw in enumerate(steps):
        step_label = f"{label}.steps[{index}]"
        step = v1._mapping(raw, step_label)
        v1._required(step, {"id", "operation", "primitive", "transform"}, step_label)
        step_id = v1._stable_id(step["id"], f"{step_label}.id")
        if step_id in seen_ids:
            _fail(f"{label}.steps contains duplicate id {step_id!r}")
        seen_ids.add(step_id)
        operation = step["operation"]
        if type(operation) is not str or operation not in CSG_OPERATIONS:
            _fail(f"{step_label}.operation must be one of {sorted(CSG_OPERATIONS)}")
        if index == 0 and operation != "base":
            _fail(f"{label}.steps[0].operation must be exactly 'base'")
        if index > 0 and operation == "base":
            _fail(f"{step_label}.operation cannot be 'base' after the first step")
        _validate_primitive(step["primitive"], f"{step_label}.primitive")
        _validate_transform(step["transform"], f"{step_label}.transform")
    return geometry


def _validate_nodes(
    scene: dict[str, Any], materials: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    rows = v1._array(scene.get("nodes"), "nodes", nonempty=True)
    result: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(rows):
        label = f"nodes[{index}]"
        node = v1._mapping(raw, label)
        v1._required(node, {"id", "parent", "kind", "transform"}, label)
        node_id = v1._stable_id(node["id"], f"{label}.id")
        if node_id in result:
            _fail(f"duplicate node id: {node_id}")
        parent = node["parent"]
        if parent is not None:
            v1._stable_id(parent, f"node {node_id}.parent")
            if parent == node_id:
                _fail(f"node {node_id} cannot parent itself")
        kind = node["kind"]
        if type(kind) is not str or kind not in {"group", "region"}:
            _fail(f"node {node_id}.kind must be 'group' or 'region'")
        _validate_transform(node["transform"], f"node {node_id}.transform")
        if kind == "region":
            v1._required(node, {"material_id", "geometry"}, f"node {node_id}")
            material_id = node["material_id"]
            if type(material_id) is not str or material_id not in materials:
                _fail(f"node {node_id} references unknown material {material_id!r}")
            _validate_geometry(node["geometry"], f"node {node_id}.geometry")
        elif "material_id" in node or "geometry" in node:
            _fail(f"group node {node_id} must not carry region geometry or material_id")
        if set(node) & v1.DISPLAY_KEYS:
            _fail(f"node {node_id} must reference display styling through material_id")
        result[node_id] = node

    for node_id, node in result.items():
        parent = node["parent"]
        if parent is not None and parent not in result:
            _fail(f"node {node_id} references missing parent {parent!r}")

    state: dict[str, int] = {}

    def visit(node_id: str, path: list[str]) -> None:
        mark = state.get(node_id, 0)
        if mark == 1:
            _fail("node parent cycle: " + " -> ".join(path + [node_id]))
        if mark == 2:
            return
        state[node_id] = 1
        parent = result[node_id]["parent"]
        if parent is not None:
            visit(parent, path + [node_id])
        state[node_id] = 2

    for node_id in sorted(result):
        visit(node_id, [])
    roots = sorted(node_id for node_id, node in result.items() if node["parent"] is None)
    if len(roots) != 1:
        _fail(f"scene must have exactly one root node; found {roots}")
    return result


def validate_scene(scene: Any) -> dict[str, Any]:
    """Validate *scene* and return it unchanged."""
    document = v1._mapping(scene, "scene")
    v1._required(
        document,
        {
            "schema",
            "scene_id",
            "units",
            "coordinate_frame",
            "cell",
            "materials",
            "nodes",
        },
        "scene",
    )
    if document["schema"] != SCHEMA:
        _fail(f"scene.schema must be exactly {SCHEMA!r}")
    v1._stable_id(document["scene_id"], "scene.scene_id")
    v1._validate_units(document)
    v1._validate_cell(document)
    materials = v1._validate_materials(document)
    _validate_nodes(document, materials)
    return document


def _normalize_numbers(value: Any) -> Any:
    if type(value) is float:
        if not math.isfinite(value):
            _fail("canonical JSON forbids non-finite numbers")
        return 0.0 if value == 0.0 else value
    if type(value) is list:
        return [_normalize_numbers(item) for item in value]
    if type(value) is dict:
        return {key: _normalize_numbers(item) for key, item in value.items()}
    return value


def normalize_scene(scene: Any) -> dict[str, Any]:
    validate_scene(scene)
    result = _normalize_numbers(copy.deepcopy(scene))
    result["materials"] = sorted(result["materials"], key=lambda row: row["id"])
    result["nodes"] = sorted(result["nodes"], key=lambda row: row["id"])
    for material in result["materials"]:
        material["display"]["base_color_srgb"] = material["display"][
            "base_color_srgb"
        ].lower()
    validate_scene(result)
    return result


def canonical_json_bytes(value: Any) -> bytes:
    try:
        rendered = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise SceneError(f"value is not canonical JSON data: {exc}") from exc
    return (rendered + "\n").encode("utf-8")


def canonical_scene_bytes(scene: Any) -> bytes:
    return canonical_json_bytes(normalize_scene(scene))


def _reject_constant(value: str) -> None:
    _fail(f"JSON constant {value!r} is not finite")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def parse_json_bytes(raw: bytes, label: str = "scene") -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SceneError(f"{label} is not UTF-8: {exc}") from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise SceneError(f"{label} is not valid JSON: {exc}") from exc
    return validate_scene(value)


def load_scene(path: Path) -> tuple[dict[str, Any], bytes]:
    path = path.expanduser()
    if path.is_symlink() or not path.is_file():
        _fail(f"scene path must be a regular non-symlink file: {path}")
    raw = path.read_bytes()
    return parse_json_bytes(raw, str(path)), raw


def load_canonical_scene(path: Path) -> tuple[dict[str, Any], bytes, str]:
    """Load a canonical v2 scene and return its exact bytes and SHA-256."""
    scene, raw = load_scene(path)
    canonical = canonical_scene_bytes(scene)
    if raw != canonical:
        _fail(f"scene bytes are valid but not canonical: {path}")
    return scene, canonical, hashlib.sha256(canonical).hexdigest()


def _is_identity_transform(transform: dict[str, Any]) -> bool:
    return (
        [float(value) for value in transform["translation_A"]] == [0.0, 0.0, 0.0]
        and [float(value) for value in transform["rotation_rad"]] == [0.0, 0.0, 0.0]
        and [float(value) for value in transform["scale"]] == [1.0, 1.0, 1.0]
    )


def scene_summary(scene: Any) -> dict[str, Any]:
    document = normalize_scene(scene)
    _matrix, pbc, volume = v1._validate_cell(document)
    primitive_counts: dict[str, int] = {}
    operation_counts: dict[str, int] = {}
    csg_program_count = 0
    operand_transform_count = 0
    for node in document["nodes"]:
        if node["kind"] != "region":
            continue
        geometry = node["geometry"]
        if geometry["kind"] == "ordered_csg":
            csg_program_count += 1
            for step in geometry["steps"]:
                kind = step["primitive"]["kind"]
                primitive_counts[kind] = primitive_counts.get(kind, 0) + 1
                operation = step["operation"]
                operation_counts[operation] = operation_counts.get(operation, 0) + 1
                if not _is_identity_transform(step["transform"]):
                    operand_transform_count += 1
        else:
            kind = geometry["kind"]
            primitive_counts[kind] = primitive_counts.get(kind, 0) + 1
    canonical = canonical_scene_bytes(document)
    return {
        "schema": SUMMARY_SCHEMA,
        "scene_id": document["scene_id"],
        "scene_sha256": hashlib.sha256(canonical).hexdigest(),
        "node_count": len(document["nodes"]),
        "region_node_count": sum(node["kind"] == "region" for node in document["nodes"]),
        "material_count": len(document["materials"]),
        "root_node_id": next(
            node["id"] for node in document["nodes"] if node["parent"] is None
        ),
        "cell_volume_A3": volume,
        "pbc": pbc,
        "primitive_counts": dict(sorted(primitive_counts.items())),
        "csg_program_count": csg_program_count,
        "csg_operation_counts": dict(sorted(operation_counts.items())),
        "nonidentity_node_transform_count": sum(
            not _is_identity_transform(node["transform"]) for node in document["nodes"]
        ),
        "nonidentity_csg_operand_transform_count": operand_transform_count,
        "scientific_credit": "CONSTRUCTION_SEMANTICS_ONLY",
        "nonclaims": [
            "No Three.js execution, atom generation, numerical engine, or physical validation was performed.",
            "CSG display tessellation is not an atomistic boundary or a material-valid interface.",
        ],
    }


def _write_new(path: Path, payload: bytes) -> None:
    path = path.expanduser()
    if path.is_symlink():
        _fail(f"refusing to write through symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise SceneError(f"refusing to overwrite existing output: {path}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _cmd_validate(args: argparse.Namespace) -> int:
    scene, raw = load_scene(args.scene)
    canonical = canonical_scene_bytes(scene)
    if args.require_canonical and raw != canonical:
        _fail("scene bytes are valid but not canonical")
    result = {
        "schema": "bravais-bridge/threejs-semiconductor-scene-validation@2",
        "status": "VALID",
        "scene_id": scene["scene_id"],
        "canonical": raw == canonical,
        "canonical_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    if args.json:
        sys.stdout.buffer.write(canonical_json_bytes(result))
    else:
        print(f"VALID {scene['scene_id']} canonical={str(raw == canonical).lower()}")
    return 0


def _cmd_canonicalize(args: argparse.Namespace) -> int:
    scene, raw = load_scene(args.scene)
    canonical = canonical_scene_bytes(scene)
    if args.check:
        if raw != canonical:
            _fail("scene bytes are valid but not canonical")
        return 0
    if args.output is None:
        sys.stdout.buffer.write(canonical)
    else:
        _write_new(args.output, canonical)
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    scene, _raw = load_scene(args.scene)
    sys.stdout.buffer.write(canonical_json_bytes(scene_summary(scene)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="validate one v2 semantic scene")
    validate.add_argument("scene", type=Path)
    validate.add_argument("--require-canonical", action="store_true")
    validate.add_argument("--json", action="store_true")
    validate.set_defaults(func=_cmd_validate)

    canonicalize = subparsers.add_parser("canonicalize", help="emit stable canonical JSON")
    canonicalize.add_argument("scene", type=Path)
    output_group = canonicalize.add_mutually_exclusive_group()
    output_group.add_argument("--output", "-o", type=Path)
    output_group.add_argument("--check", action="store_true")
    canonicalize.set_defaults(func=_cmd_canonicalize)

    summary = subparsers.add_parser("summary", help="emit a construction-only summary")
    summary.add_argument("scene", type=Path)
    summary.set_defaults(func=_cmd_summary)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (SceneError, OSError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
