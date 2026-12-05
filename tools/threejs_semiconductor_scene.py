#!/usr/bin/env python3
"""Validate and canonicalize a semantic Three.js semiconductor scene.

The contract is deliberately smaller than a renderer scene.  It records the
construction semantics that must survive a Three.js factory or GLB export:
explicit Angstrom/radian units, one stable acyclic node hierarchy, a full cell
and PBC tuple, physical materials separated from display styling, and one or
more ordered concentric capsule stacks.

This module uses only the Python standard library.  It does not execute
JavaScript, inspect a render, infer chemistry from colours, or grant numerical
or physical credit.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any


SCHEMA = "bravais-bridge/threejs-semiconductor-scene@1"
SUMMARY_SCHEMA = "bravais-bridge/threejs-semiconductor-scene-summary@1"
SUPPORTED_GEOMETRY_KINDS = {"capsule_extrusion"}
STABLE_ID = re.compile(r"^[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*$")
PHYSICAL_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:+-]*$")
HEX_COLOUR = re.compile(r"^#[0-9A-Fa-f]{6}$")
AXES = {"x": 0, "y": 1, "z": 2}
SIGNED_AXES = {"x", "+x", "-x", "y", "+y", "-y", "z", "+z", "-z"}
ABS_TOL = 1.0e-9

DISPLAY_KEYS = {
    "baseColor",
    "base_color_srgb",
    "color",
    "colour",
    "metalness",
    "opacity",
    "roughness",
}
PHYSICAL_KEYS = {
    "chemical_formula",
    "elements",
    "material_id",
    "phase",
    "potential",
    "representation",
    "stoichiometry",
}


class SceneError(ValueError):
    """A scene violates the semantic transport contract."""


def _fail(message: str) -> None:
    raise SceneError(message)


def _is_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    if not _is_number(value):
        _fail(f"{label} must be a finite JSON number")
    result = float(value)
    if positive and result <= 0.0:
        _fail(f"{label} must be greater than zero")
    return result


def _vector(value: Any, size: int, label: str) -> list[float]:
    if type(value) is not list or len(value) != size:
        _fail(f"{label} must be an array of {size} finite numbers")
    return [_number(item, f"{label}[{index}]") for index, item in enumerate(value)]


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        _fail(f"{label} must be a JSON object")
    return value


def _array(value: Any, label: str, *, nonempty: bool = False) -> list[Any]:
    if type(value) is not list:
        _fail(f"{label} must be a JSON array")
    if nonempty and not value:
        _fail(f"{label} must not be empty")
    return value


def _required(mapping: dict[str, Any], keys: set[str], label: str) -> None:
    missing = sorted(keys - set(mapping))
    if missing:
        _fail(f"{label} missing required fields: {', '.join(missing)}")


def _stable_id(value: Any, label: str) -> str:
    if type(value) is not str or STABLE_ID.fullmatch(value) is None:
        _fail(f"{label} must be a stable lowercase semantic id")
    return value


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1.0e-12, abs_tol=ABS_TOL)


def _vector_close(left: list[float], right: list[float]) -> bool:
    return len(left) == len(right) and all(_close(a, b) for a, b in zip(left, right))


def _determinant_3x3(matrix: list[list[float]]) -> float:
    a, b, c = matrix
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _axis_name(value: Any, label: str) -> str:
    if type(value) is not str or value not in AXES:
        _fail(f"{label} must be one of x, y, z")
    return value


def _signed_axis(value: Any, label: str) -> str:
    if type(value) is not str or value not in SIGNED_AXES:
        _fail(f"{label} must be a signed x, y, or z axis")
    return value


def _validate_units(scene: dict[str, Any]) -> None:
    units = _mapping(scene.get("units"), "units")
    _required(units, {"length", "angle"}, "units")
    if units["length"] != "angstrom":
        _fail("units.length must be exactly 'angstrom'")
    if units["angle"] != "radian":
        _fail("units.angle must be exactly 'radian'")

    frame = _mapping(scene.get("coordinate_frame"), "coordinate_frame")
    _required(frame, {"handedness", "up_axis", "forward_axis"}, "coordinate_frame")
    if frame["handedness"] != "right":
        _fail("coordinate_frame.handedness must be exactly 'right'")
    up = _signed_axis(frame["up_axis"], "coordinate_frame.up_axis")
    forward = _signed_axis(frame["forward_axis"], "coordinate_frame.forward_axis")
    if up.lstrip("+-") == forward.lstrip("+-"):
        _fail("coordinate_frame up_axis and forward_axis must be distinct")


def _validate_cell(scene: dict[str, Any]) -> tuple[list[list[float]], list[bool], float]:
    cell = _mapping(scene.get("cell"), "cell")
    _required(cell, {"vectors_A", "pbc"}, "cell")
    rows = _array(cell["vectors_A"], "cell.vectors_A")
    if len(rows) != 3:
        _fail("cell.vectors_A must contain exactly three lattice vectors")
    matrix = [_vector(row, 3, f"cell.vectors_A[{index}]") for index, row in enumerate(rows)]
    determinant = _determinant_3x3(matrix)
    if not math.isfinite(determinant) or determinant <= ABS_TOL:
        _fail("cell.vectors_A must define a non-singular right-handed cell")
    pbc = _array(cell["pbc"], "cell.pbc")
    if len(pbc) != 3 or any(type(value) is not bool for value in pbc):
        _fail("cell.pbc must be exactly three JSON booleans")
    return matrix, pbc, determinant


def _validate_materials(scene: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = _array(scene.get("materials"), "materials", nonempty=True)
    result: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(rows):
        material = _mapping(raw, f"materials[{index}]")
        _required(material, {"id", "physical", "display"}, f"materials[{index}]")
        material_id = _stable_id(material["id"], f"materials[{index}].id")
        if material_id in result:
            _fail(f"duplicate material id: {material_id}")
        leaked = (set(material) - {"id", "physical", "display", "provenance"}) & (
            DISPLAY_KEYS | PHYSICAL_KEYS
        )
        if leaked:
            _fail(f"material {material_id} mixes physical/display fields at top level: {sorted(leaked)}")

        physical = _mapping(material["physical"], f"material {material_id}.physical")
        display = _mapping(material["display"], f"material {material_id}.display")
        _required(physical, {"material_id", "representation"}, f"material {material_id}.physical")
        _required(display, {"base_color_srgb"}, f"material {material_id}.display")
        display_leaks = sorted(set(physical) & DISPLAY_KEYS)
        physical_leaks = sorted(set(display) & PHYSICAL_KEYS)
        if display_leaks:
            _fail(f"material {material_id}.physical contains display fields: {display_leaks}")
        if physical_leaks:
            _fail(f"material {material_id}.display contains physical fields: {physical_leaks}")
        for field in ("material_id", "representation"):
            value = physical[field]
            if type(value) is not str or PHYSICAL_TOKEN.fullmatch(value) is None:
                _fail(f"material {material_id}.physical.{field} must be a nonempty token")
        colour = display["base_color_srgb"]
        if type(colour) is not str or HEX_COLOUR.fullmatch(colour) is None:
            _fail(f"material {material_id}.display.base_color_srgb must be #RRGGBB")
        for field in ("opacity", "roughness", "metalness"):
            if field in display:
                value = _number(display[field], f"material {material_id}.display.{field}")
                if not 0.0 <= value <= 1.0:
                    _fail(f"material {material_id}.display.{field} must be within [0,1]")
        result[material_id] = material
    return result


def _validate_transform(value: Any, label: str) -> None:
    transform = _mapping(value, label)
    _required(transform, {"translation_A", "rotation_rad", "scale"}, label)
    translation = _vector(transform["translation_A"], 3, f"{label}.translation_A")
    rotation = _vector(transform["rotation_rad"], 3, f"{label}.rotation_rad")
    scale = _vector(transform["scale"], 3, f"{label}.scale")
    if any(item <= 0.0 for item in scale):
        _fail(f"{label}.scale entries must be greater than zero")
    if translation != [0.0, 0.0, 0.0]:
        _fail(f"{label}.translation_A must be identity in the v1 profile")
    if rotation != [0.0, 0.0, 0.0]:
        _fail(f"{label}.rotation_rad must be identity in the v1 profile")
    if scale != [1.0, 1.0, 1.0]:
        _fail(f"{label}.scale must be identity in the v1 profile")


def _validate_nodes(
    scene: dict[str, Any], materials: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    rows = _array(scene.get("nodes"), "nodes", nonempty=True)
    result: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(rows):
        node = _mapping(raw, f"nodes[{index}]")
        _required(node, {"id", "parent", "kind", "transform"}, f"nodes[{index}]")
        node_id = _stable_id(node["id"], f"nodes[{index}].id")
        if node_id in result:
            _fail(f"duplicate node id: {node_id}")
        parent = node["parent"]
        if parent is not None:
            _stable_id(parent, f"node {node_id}.parent")
            if parent == node_id:
                _fail(f"node {node_id} cannot parent itself")
        kind = node["kind"]
        if type(kind) is not str or kind not in {"group", "region"}:
            _fail(f"node {node_id}.kind must be 'group' or 'region'")
        _validate_transform(node["transform"], f"node {node_id}.transform")
        if kind == "region":
            _required(node, {"material_id", "geometry"}, f"node {node_id}")
            if type(node["material_id"]) is not str or node["material_id"] not in materials:
                _fail(f"node {node_id} references unknown material {node['material_id']!r}")
            geometry = _mapping(node["geometry"], f"node {node_id}.geometry")
            if type(geometry.get("kind")) is not str or not geometry["kind"]:
                _fail(f"node {node_id}.geometry.kind must be a nonempty string")
            if geometry["kind"] not in SUPPORTED_GEOMETRY_KINDS:
                _fail(
                    f"node {node_id}.geometry.kind {geometry['kind']!r} is not admitted "
                    "by the v1 static analytic profile"
                )
        elif "material_id" in node or "geometry" in node:
            _fail(f"group node {node_id} must not carry region geometry or material_id")
        if set(node) & DISPLAY_KEYS:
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


def _capsule_geometry(node: dict[str, Any]) -> dict[str, Any]:
    node_id = node["id"]
    geometry = _mapping(node.get("geometry"), f"node {node_id}.geometry")
    if geometry.get("kind") != "capsule_extrusion":
        _fail(f"nested capsule node {node_id} must use geometry.kind 'capsule_extrusion'")
    _required(geometry, {"axis", "center_A", "outer", "inner", "depth_A"}, f"node {node_id}.geometry")
    _axis_name(geometry["axis"], f"node {node_id}.geometry.axis")
    _vector(geometry["center_A"], 3, f"node {node_id}.geometry.center_A")
    _number(geometry["depth_A"], f"node {node_id}.geometry.depth_A", positive=True)
    for boundary_name in ("outer", "inner"):
        boundary = geometry[boundary_name]
        if boundary_name == "inner" and boundary is None:
            continue
        value = _mapping(boundary, f"node {node_id}.geometry.{boundary_name}")
        _required(value, {"width_A", "height_A"}, f"node {node_id}.geometry.{boundary_name}")
        width = _number(value["width_A"], f"node {node_id}.geometry.{boundary_name}.width_A", positive=True)
        height = _number(value["height_A"], f"node {node_id}.geometry.{boundary_name}.height_A", positive=True)
        if width + ABS_TOL < height:
            _fail(f"node {node_id}.geometry.{boundary_name} requires width_A >= height_A")
    inner, outer = geometry["inner"], geometry["outer"]
    if inner is not None:
        if not (
            float(inner["width_A"]) < float(outer["width_A"])
            and float(inner["height_A"]) < float(outer["height_A"])
        ):
            _fail(f"node {node_id} inner capsule must be strictly inside its outer capsule")
    return geometry


def _validate_capsule_stacks(
    scene: dict[str, Any],
    nodes: dict[str, dict[str, Any]],
    cell: list[list[float]],
    pbc: list[bool],
) -> list[dict[str, Any]]:
    rows = _array(scene.get("nested_capsule_stacks"), "nested_capsule_stacks", nonempty=True)
    seen_stack_ids: set[str] = set()
    used_layer_ids: set[str] = set()
    for index, raw in enumerate(rows):
        stack = _mapping(raw, f"nested_capsule_stacks[{index}]")
        _required(stack, {"id", "axis", "periodic_axis", "layer_node_ids"}, f"nested_capsule_stacks[{index}]")
        stack_id = _stable_id(stack["id"], f"nested_capsule_stacks[{index}].id")
        if stack_id in seen_stack_ids:
            _fail(f"duplicate nested capsule stack id: {stack_id}")
        seen_stack_ids.add(stack_id)
        axis = _axis_name(stack["axis"], f"stack {stack_id}.axis")
        layer_ids = _array(stack["layer_node_ids"], f"stack {stack_id}.layer_node_ids", nonempty=True)
        if len(layer_ids) < 2:
            _fail(f"stack {stack_id} must contain at least a core and one shell")
        if any(type(layer_id) is not str for layer_id in layer_ids):
            _fail(f"stack {stack_id}.layer_node_ids must contain strings")
        if len(set(layer_ids)) != len(layer_ids):
            _fail(f"stack {stack_id}.layer_node_ids contains duplicates")
        overlap = used_layer_ids & set(layer_ids)
        if overlap:
            _fail(f"capsule layer nodes cannot belong to multiple stacks: {sorted(overlap)}")
        used_layer_ids.update(layer_ids)
        for layer_id in layer_ids:
            if layer_id not in nodes:
                _fail(f"stack {stack_id} references missing node {layer_id!r}")
            if nodes[layer_id]["kind"] != "region":
                _fail(f"stack {stack_id} layer {layer_id} must be a region node")

        geometries = [_capsule_geometry(nodes[layer_id]) for layer_id in layer_ids]
        first = geometries[0]
        if first["inner"] is not None:
            _fail(f"stack {stack_id} first layer must be a solid core with inner=null")
        first_parent = nodes[layer_ids[0]]["parent"]
        first_center = [float(value) for value in first["center_A"]]
        first_depth = float(first["depth_A"])
        previous_outer = first["outer"]
        for layer_index, (layer_id, geometry) in enumerate(zip(layer_ids, geometries)):
            if geometry["axis"] != axis:
                _fail(f"stack {stack_id} layer {layer_id} axis differs from stack axis")
            if nodes[layer_id]["parent"] != first_parent:
                _fail(f"stack {stack_id} layers must share one parent node")
            if not _vector_close([float(value) for value in geometry["center_A"]], first_center):
                _fail(f"stack {stack_id} layers must be concentric")
            if not _close(float(geometry["depth_A"]), first_depth):
                _fail(f"stack {stack_id} layers must have identical extrusion depth")
            if layer_index == 0:
                continue
            inner = geometry["inner"]
            if inner is None:
                _fail(f"stack {stack_id} shell layer {layer_id} must declare inner dimensions")
            if not (
                _close(float(inner["width_A"]), float(previous_outer["width_A"]))
                and _close(float(inner["height_A"]), float(previous_outer["height_A"]))
            ):
                _fail(f"stack {stack_id} layer {layer_id} inner boundary must equal prior outer boundary")
            outer = geometry["outer"]
            if not (
                float(outer["width_A"]) > float(previous_outer["width_A"])
                and float(outer["height_A"]) > float(previous_outer["height_A"])
            ):
                _fail(f"stack {stack_id} outer dimensions must strictly increase in layer order")
            previous_outer = outer

        periodic_axis = stack["periodic_axis"]
        if periodic_axis is None:
            if pbc[AXES[axis]]:
                _fail(f"stack {stack_id} is finite but cell.pbc is true on its extrusion axis")
        else:
            periodic_axis = _axis_name(periodic_axis, f"stack {stack_id}.periodic_axis")
            if periodic_axis != axis:
                _fail(f"stack {stack_id}.periodic_axis must equal its extrusion axis")
            lattice_index = AXES[periodic_axis]
            if not pbc[lattice_index]:
                _fail(f"stack {stack_id} periodic axis is not enabled in cell.pbc")
            period = math.sqrt(sum(value * value for value in cell[lattice_index]))
            if not _close(first_depth, period):
                _fail(f"stack {stack_id} depth_A must equal its periodic cell-vector length")
    return rows


def validate_scene(scene: Any) -> dict[str, Any]:
    """Validate *scene* and return it unchanged, or raise :class:`SceneError`."""
    document = _mapping(scene, "scene")
    _required(
        document,
        {
            "schema",
            "scene_id",
            "units",
            "coordinate_frame",
            "cell",
            "materials",
            "nodes",
            "nested_capsule_stacks",
        },
        "scene",
    )
    if document["schema"] != SCHEMA:
        _fail(f"scene.schema must be exactly {SCHEMA!r}")
    _stable_id(document["scene_id"], "scene.scene_id")
    _validate_units(document)
    cell, pbc, _volume = _validate_cell(document)
    materials = _validate_materials(document)
    nodes = _validate_nodes(document, materials)
    _validate_capsule_stacks(document, nodes, cell, pbc)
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
    """Return a semantically ordered deep copy suitable for canonical JSON."""
    validate_scene(scene)
    result = _normalize_numbers(copy.deepcopy(scene))
    result["materials"] = sorted(result["materials"], key=lambda row: row["id"])
    result["nodes"] = sorted(result["nodes"], key=lambda row: row["id"])
    result["nested_capsule_stacks"] = sorted(
        result["nested_capsule_stacks"], key=lambda row: row["id"]
    )
    for material in result["materials"]:
        material["display"]["base_color_srgb"] = material["display"]["base_color_srgb"].lower()
    validate_scene(result)
    return result


def canonical_json_bytes(value: Any) -> bytes:
    """Encode already-normalized JSON as stable, readable UTF-8 bytes."""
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


def scene_summary(scene: Any) -> dict[str, Any]:
    document = normalize_scene(scene)
    matrix, pbc, volume = _validate_cell(document)
    del matrix
    nodes = {node["id"]: node for node in document["nodes"]}
    representations: dict[str, int] = {}
    for material in document["materials"]:
        representation = material["physical"]["representation"]
        representations[representation] = representations.get(representation, 0) + 1
    stack_rows = []
    for stack in document["nested_capsule_stacks"]:
        layer_ids = stack["layer_node_ids"]
        outer = nodes[layer_ids[-1]]["geometry"]["outer"]
        stack_rows.append(
            {
                "id": stack["id"],
                "axis": stack["axis"],
                "periodic_axis": stack["periodic_axis"],
                "layer_count": len(layer_ids),
                "layer_node_ids": list(layer_ids),
                "outer_width_A": outer["width_A"],
                "outer_height_A": outer["height_A"],
                "depth_A": nodes[layer_ids[0]]["geometry"]["depth_A"],
            }
        )
    canonical = canonical_scene_bytes(document)
    return {
        "schema": SUMMARY_SCHEMA,
        "scene_id": document["scene_id"],
        "scene_sha256": hashlib.sha256(canonical).hexdigest(),
        "node_count": len(document["nodes"]),
        "region_node_count": sum(node["kind"] == "region" for node in document["nodes"]),
        "material_count": len(document["materials"]),
        "material_representation_counts": dict(sorted(representations.items())),
        "root_node_id": next(node["id"] for node in document["nodes"] if node["parent"] is None),
        "cell_volume_A3": volume,
        "pbc": pbc,
        "nested_capsule_stacks": stack_rows,
        "scientific_credit": "CONSTRUCTION_SEMANTICS_ONLY",
        "nonclaims": [
            "No Three.js execution, mesh integrity, numerical engine, or physical validation was performed.",
            "Display material fields do not define chemical or phase identity.",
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
        "schema": "bravais-bridge/threejs-semiconductor-scene-validation@1",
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

    validate = subparsers.add_parser("validate", help="validate one semantic scene")
    validate.add_argument("scene", type=Path)
    validate.add_argument("--require-canonical", action="store_true")
    validate.add_argument("--json", action="store_true", help="emit a machine-readable result")
    validate.set_defaults(func=_cmd_validate)

    canonicalize = subparsers.add_parser("canonicalize", help="emit stable canonical JSON")
    canonicalize.add_argument("scene", type=Path)
    output_group = canonicalize.add_mutually_exclusive_group()
    output_group.add_argument("--output", "-o", type=Path, help="write a new file; never overwrite")
    output_group.add_argument("--check", action="store_true", help="only require existing bytes to be canonical")
    canonicalize.set_defaults(func=_cmd_canonicalize)

    summary = subparsers.add_parser("summary", help="emit a construction-only scene summary")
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
