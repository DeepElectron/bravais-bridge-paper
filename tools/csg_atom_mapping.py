#!/usr/bin/env python3
"""Build deterministic atom/region/interface lineage from canonical v2 CSG scenes.

The mapper evaluates analytic scene membership; it never consumes the Three.js
triangle mesh.  Outputs carry construction lineage only and grant no material,
relaxation, MLIP, VASP, or physical-phase credit.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
from typing import Any, Iterable

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPEC = importlib.util.spec_from_file_location(
    "threejs_semiconductor_scene_v2", HERE / "threejs_semiconductor_scene_v2.py"
)
assert SPEC and SPEC.loader
scene_v2 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = scene_v2
SPEC.loader.exec_module(scene_v2)

RECIPE_SCHEMA = "bravais-bridge/csg-atomization-recipe@1"
SITE_SOURCE_SCHEMA = "bravais-bridge/csg-atom-site-sources@1"
LEDGER_SCHEMA = "bravais-bridge/csg-atom-lineage-ledger@1"
ATOM_MAP_SCHEMA = "bravais-bridge/csg-atom-map-row@1"
MAPPER_REVISION = "analytic-csg-membership-v1"
HEX256 = set("0123456789abcdef")


class MappingError(ValueError):
    """Raised when construction mapping cannot be reproduced safely."""


def fail(message: str) -> None:
    raise MappingError(message)


def canonical_json_bytes(value: Any) -> bytes:
    return scene_v2.canonical_json_bytes(value)


def compact_json_bytes(value: Any) -> bytes:
    try:
        rendered = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise MappingError(f"value is not finite JSON: {exc}") from exc
    return (rendered + "\n").encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def atom_ids_sha256(ids: Iterable[int]) -> str:
    values = list(ids)
    return sha256_bytes((" ".join(str(value) for value in values) + "\n").encode("ascii"))


def atom_uids_sha256(uids: Iterable[str]) -> str:
    values = list(uids)
    return sha256_bytes(("\n".join(values) + "\n").encode("ascii"))


def exact_keys(value: dict[str, Any], wanted: set[str], label: str) -> None:
    actual = set(value)
    if actual != wanted:
        fail(f"{label} keys differ: missing={sorted(wanted-actual)} extra={sorted(actual-wanted)}")


def obj(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        fail(f"{label} must be an object")
    return value


def arr(value: Any, label: str, *, nonempty: bool = False) -> list[Any]:
    if type(value) is not list or (nonempty and not value):
        fail(f"{label} must be {'a nonempty ' if nonempty else 'an '}array")
    return value


def text(value: Any, label: str) -> str:
    if type(value) is not str or not value:
        fail(f"{label} must be a nonempty string")
    return value


def finite(value: Any, label: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        fail(f"{label} must be finite")
    result = float(value)
    if positive and result <= 0.0:
        fail(f"{label} must be positive")
    if nonnegative and result < 0.0:
        fail(f"{label} must be nonnegative")
    return result


def integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        fail(f"{label} must be an integer >= {minimum}")
    return value


def vector3(value: Any, label: str) -> np.ndarray:
    row = arr(value, label)
    if len(row) != 3:
        fail(f"{label} must have length 3")
    return np.asarray([finite(item, f"{label}[{index}]") for index, item in enumerate(row)])


def matrix3(value: Any, label: str) -> np.ndarray:
    rows = arr(value, label)
    if len(rows) != 3:
        fail(f"{label} must have three rows")
    matrix = np.stack([vector3(row, f"{label}[{index}]") for index, row in enumerate(rows)])
    determinant = float(np.linalg.det(matrix))
    if not math.isfinite(determinant) or determinant <= 0.0:
        fail(f"{label} must be right-handed and nonsingular")
    return matrix


def normalized_relative_path(value: Any, label: str) -> str:
    raw = text(value, label)
    path = PurePosixPath(raw)
    if "\\" in raw or path.is_absolute() or path.as_posix() != raw or any(
        part in {"", ".", ".."} for part in path.parts
    ):
        fail(f"{label} must be a normalized repository-relative path")
    return raw


def regular_path(root: Path, relative: str, label: str) -> Path:
    candidate = root.joinpath(*PurePosixPath(relative).parts)
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise MappingError(f"{label} does not exist: {relative}: {exc}") from exc
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise MappingError(f"{label} escapes repository root: {relative}") from exc
    if candidate.is_symlink() or not resolved.is_file():
        fail(f"{label} must be a regular non-symlink file")
    return resolved


def parse_canonical_json(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink() or not path.is_file():
        fail(f"{label} must be a regular non-symlink file: {path}")
    raw = path.read_bytes()
    value = scene_v2.parse_json_bytes(raw, label) if label == "scene" else _parse_json(raw, label)
    if canonical_json_bytes(value) != raw:
        fail(f"{label} is not canonical JSON: {path}")
    return obj(value, label), raw


def _parse_json(raw: bytes, label: str) -> Any:
    def reject_constant(value: str) -> None:
        fail(f"{label} contains non-finite constant {value!r}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                fail(f"{label} contains duplicate key {key!r}")
            result[key] = value
        return result

    try:
        return json.loads(
            raw.decode("utf-8"), object_pairs_hook=unique_object, parse_constant=reject_constant
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MappingError(f"{label} is not canonical UTF-8 JSON: {exc}") from exc


def verify_ref(root: Path, ref: Any, label: str, keys: set[str]) -> tuple[dict[str, Any], Path]:
    row = obj(ref, label)
    exact_keys(row, keys, label)
    relative = normalized_relative_path(row["path"], f"{label}.path")
    digest = text(row["sha256"], f"{label}.sha256")
    if len(digest) != 64 or any(character not in HEX256 for character in digest):
        fail(f"{label}.sha256 must be lowercase SHA-256")
    path = regular_path(root, relative, label)
    if sha256_file(path) != digest:
        fail(f"{label} SHA-256 drift")
    return row, path


def euler_xyz_matrix(rotation: Iterable[float]) -> np.ndarray:
    """Return the exact Three.js Euler XYZ rotation matrix for column vectors."""
    x, y, z = [float(value) for value in rotation]
    a, b = math.cos(x), math.sin(x)
    c, d = math.cos(y), math.sin(y)
    e, f = math.cos(z), math.sin(z)
    return np.asarray(
        [
            [c * e, -c * f, d],
            [a * f + b * e * d, a * e - b * f * d, -b * c],
            [b * f - a * e * d, b * e + a * f * d, a * c],
        ],
        dtype=float,
    )


def trs_matrix(transform: dict[str, Any]) -> np.ndarray:
    translation = vector3(transform["translation_A"], "transform.translation_A")
    rotation = vector3(transform["rotation_rad"], "transform.rotation_rad")
    scale = vector3(transform["scale"], "transform.scale")
    matrix = np.eye(4)
    matrix[:3, :3] = euler_xyz_matrix(rotation) @ np.diag(scale)
    matrix[:3, 3] = translation
    return matrix


def node_world_matrices(scene: dict[str, Any], condition_max: float) -> dict[str, np.ndarray]:
    nodes = {node["id"]: node for node in scene["nodes"]}
    result: dict[str, np.ndarray] = {}

    def resolve(node_id: str) -> np.ndarray:
        if node_id in result:
            return result[node_id]
        node = nodes[node_id]
        local = trs_matrix(node["transform"])
        world = local if node["parent"] is None else resolve(node["parent"]) @ local
        condition = float(np.linalg.cond(world[:3, :3]))
        if not math.isfinite(condition) or condition > condition_max:
            fail(f"node {node_id} affine condition number {condition} exceeds {condition_max}")
        result[node_id] = world
        return world

    for node_id in sorted(nodes):
        resolve(node_id)
    return result


def axis_coordinates(points: np.ndarray, axis: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if axis == "x":
        return points[:, 0], points[:, 1], points[:, 2]
    if axis == "y":
        return points[:, 1], points[:, 0], points[:, 2]
    if axis == "z":
        return points[:, 2], points[:, 0], points[:, 1]
    fail(f"unsupported axis {axis!r}")


def _stadium_margin(u: np.ndarray, v: np.ndarray, width: np.ndarray, height: np.ndarray) -> np.ndarray:
    radius = height / 2.0
    half_segment = (width - height) / 2.0
    nearest_u = np.clip(u, -half_segment, half_segment)
    return radius - np.sqrt((u - nearest_u) ** 2 + v**2)


def primitive_signed_margin(primitive: dict[str, Any], points: np.ndarray) -> np.ndarray:
    kind = primitive["kind"]
    if kind == "box":
        half = np.asarray(primitive["size_A"], dtype=float) / 2.0
        return np.min(half[None, :] - np.abs(points), axis=1)

    axis = primitive["axis"]
    axial, u, v = axis_coordinates(points, axis)
    if kind == "torus":
        major = float(primitive["major_radius_A"])
        tube = float(primitive["tube_radius_A"])
        return tube - np.sqrt((np.sqrt(u**2 + v**2) - major) ** 2 + axial**2)

    depth = float(primitive["depth_A"])
    axial_margin = depth / 2.0 - np.abs(axial)
    if kind == "cylinder":
        side = float(primitive["radius_A"]) - np.sqrt(u**2 + v**2)
    elif kind == "frustum":
        fraction = (axial + depth / 2.0) / depth
        radius = (
            (1.0 - fraction) * float(primitive["start_radius_A"])
            + fraction * float(primitive["end_radius_A"])
        )
        side = radius - np.sqrt(u**2 + v**2)
    elif kind == "capsule":
        width = np.full_like(u, float(primitive["width_A"]))
        height = np.full_like(u, float(primitive["height_A"]))
        side = _stadium_margin(u, v, width, height)
    elif kind == "tapered_capsule":
        fraction = np.clip((axial + depth / 2.0) / depth, 0.0, 1.0)
        angle = fraction * float(primitive["twist_rad"])
        cosine, sine = np.cos(angle), np.sin(angle)
        untwisted_u = cosine * u + sine * v
        untwisted_v = -sine * u + cosine * v
        width = (
            (1.0 - fraction) * float(primitive["start"]["width_A"])
            + fraction * float(primitive["end"]["width_A"])
        )
        height = (
            (1.0 - fraction) * float(primitive["start"]["height_A"])
            + fraction * float(primitive["end"]["height_A"])
        )
        side = _stadium_margin(untwisted_u, untwisted_v, width, height)
    else:
        fail(f"unsupported primitive {kind!r}")
    return np.minimum(axial_margin, side)


def primitive_state(
    primitive: dict[str, Any], points: np.ndarray, world_guard_A: float, local_to_world: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    inverse = np.linalg.inv(local_to_world)
    local = points @ inverse[:3, :3].T + inverse[:3, 3]
    margin = primitive_signed_margin(primitive, local)
    smallest_stretch = float(np.min(np.linalg.svd(local_to_world[:3, :3], compute_uv=False)))
    local_guard = world_guard_A / smallest_stretch
    states = np.where(margin > local_guard, 1, np.where(margin < -local_guard, -1, 0))
    return states.astype(np.int8), margin


def primitive_local_aabb(primitive: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    kind = primitive["kind"]
    if kind == "box":
        half = np.asarray(primitive["size_A"], dtype=float) / 2.0
        return -half, half
    axis = primitive["axis"]
    if kind == "torus":
        axial_half = float(primitive["tube_radius_A"])
        transverse = float(primitive["major_radius_A"]) + axial_half
    else:
        axial_half = float(primitive["depth_A"]) / 2.0
        if kind == "cylinder":
            transverse = float(primitive["radius_A"])
        elif kind == "frustum":
            transverse = max(float(primitive["start_radius_A"]), float(primitive["end_radius_A"]))
        elif kind == "capsule":
            transverse = max(float(primitive["width_A"]), float(primitive["height_A"])) / 2.0
        elif kind == "tapered_capsule":
            transverse = max(
                float(primitive["start"]["width_A"]),
                float(primitive["start"]["height_A"]),
                float(primitive["end"]["width_A"]),
                float(primitive["end"]["height_A"]),
            ) / 2.0
        else:
            fail(f"unsupported primitive {kind!r}")
    half = np.asarray([transverse, transverse, transverse], dtype=float)
    half[{"x": 0, "y": 1, "z": 2}[axis]] = axial_half
    return -half, half


def transform_aabb(bounds: tuple[np.ndarray, np.ndarray], matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = bounds
    corners = np.asarray(list(itertools.product(*zip(lower, upper))), dtype=float)
    transformed = corners @ matrix[:3, :3].T + matrix[:3, 3]
    return np.min(transformed, axis=0), np.max(transformed, axis=0)


def combine_aabb(
    left: tuple[np.ndarray, np.ndarray], right: tuple[np.ndarray, np.ndarray], operation: str
) -> tuple[np.ndarray, np.ndarray]:
    if operation == "union":
        return np.minimum(left[0], right[0]), np.maximum(left[1], right[1])
    if operation == "difference":
        return left
    if operation == "intersection":
        lower, upper = np.maximum(left[0], right[0]), np.minimum(left[1], right[1])
        if np.any(lower >= upper):
            fail("ordered CSG has an empty conservative intersection AABB")
        return lower, upper
    fail(f"unsupported CSG operation {operation!r}")


def geometry_local_aabb(geometry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if geometry["kind"] != "ordered_csg":
        return primitive_local_aabb(geometry)
    bounds: tuple[np.ndarray, np.ndarray] | None = None
    for step in geometry["steps"]:
        transformed = transform_aabb(primitive_local_aabb(step["primitive"]), trs_matrix(step["transform"]))
        bounds = transformed if bounds is None else combine_aabb(bounds, transformed, step["operation"])
    assert bounds is not None
    return bounds


def _tri_not(states: np.ndarray) -> np.ndarray:
    return -states


def _tri_and(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.where((left == -1) | (right == -1), -1, np.where((left == 1) & (right == 1), 1, 0))


def _tri_or(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.where((left == 1) | (right == 1), 1, np.where((left == -1) & (right == -1), -1, 0))


def evaluate_geometry(
    geometry: dict[str, Any], world_points: np.ndarray, region_world: np.ndarray, guard_A: float
) -> tuple[np.ndarray, tuple[Any, ...], list[str]]:
    if geometry["kind"] != "ordered_csg":
        states, _margin = primitive_state(geometry, world_points, guard_A, region_world)
        signature = (geometry["kind"], tuple(int(value) for value in states))
        return states, signature, ["$direct"]

    step_states: list[np.ndarray] = []
    accumulators: list[np.ndarray] = []
    step_ids: list[str] = []
    accumulator: np.ndarray | None = None
    for step in geometry["steps"]:
        operand_world = region_world @ trs_matrix(step["transform"])
        states, _margin = primitive_state(step["primitive"], world_points, guard_A, operand_world)
        step_states.append(states)
        step_ids.append(step["id"])
        if accumulator is None:
            accumulator = states
        elif step["operation"] == "union":
            accumulator = _tri_or(accumulator, states)
        elif step["operation"] == "difference":
            accumulator = _tri_and(accumulator, _tri_not(states))
        elif step["operation"] == "intersection":
            accumulator = _tri_and(accumulator, states)
        else:
            fail(f"unsupported CSG operation {step['operation']!r}")
        accumulators.append(accumulator.copy())
    assert accumulator is not None
    signature = (
        tuple(step_ids),
        tuple(tuple(int(value) for value in row) for row in step_states),
        tuple(tuple(int(value) for value in row) for row in accumulators),
    )
    return accumulator, signature, step_ids


def validate_site_sources(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    exact_keys(document, {"schema", "sources"}, "site sources")
    if document["schema"] != SITE_SOURCE_SCHEMA:
        fail(f"site sources schema must be {SITE_SOURCE_SCHEMA!r}")
    result: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(arr(document["sources"], "site sources.sources", nonempty=True)):
        source = obj(raw, f"site sources.sources[{index}]")
        exact_keys(
            source,
            {
                "id", "source_status", "physical_phase_evidence", "relaxed",
                "reference_lattice_vectors_A", "basis", "declared_composition",
                "parameter_provenance",
            },
            f"site source {index}",
        )
        source_id = text(source["id"], f"site source {index}.id")
        if source_id in result:
            fail(f"duplicate site source {source_id!r}")
        if source["source_status"] not in {"CONSTRUCTION_TEMPLATE_ONLY", "SYNTHETIC_MAPPING_FIXTURE"}:
            fail(f"site source {source_id} has inadmissible source_status")
        if source["physical_phase_evidence"] is not False or source["relaxed"] is not False:
            fail(f"site source {source_id} cannot claim physical phase or relaxation")
        matrix3(source["reference_lattice_vectors_A"], f"site source {source_id}.lattice")
        composition = obj(source["declared_composition"], f"site source {source_id}.composition")
        if not composition or any(type(key) is not str or type(value) is not int or value <= 0 for key, value in composition.items()):
            fail(f"site source {source_id} composition must contain positive integer counts")
        observed: dict[str, int] = {}
        basis_ids: set[str] = set()
        for basis_index, basis_raw in enumerate(arr(source["basis"], f"site source {source_id}.basis", nonempty=True)):
            basis = obj(basis_raw, f"site source {source_id}.basis[{basis_index}]")
            exact_keys(basis, {"id", "species", "fractional_position"}, f"site source {source_id} basis")
            basis_id = text(basis["id"], f"site source {source_id}.basis.id")
            if basis_id in basis_ids:
                fail(f"site source {source_id} repeats basis id {basis_id!r}")
            basis_ids.add(basis_id)
            species = text(basis["species"], f"site source {source_id}.basis.species")
            fractional = vector3(basis["fractional_position"], f"site source {source_id}.basis.fractional")
            if np.any(fractional < 0.0) or np.any(fractional >= 1.0):
                fail(f"site source {source_id} basis positions must be in [0,1)")
            observed[species] = observed.get(species, 0) + 1
        if observed != composition:
            fail(f"site source {source_id} basis composition {observed} != declared {composition}")
        text(source["parameter_provenance"], f"site source {source_id}.parameter_provenance")
        result[source_id] = source
    return result


def validate_recipe(document: dict[str, Any], scene: dict[str, Any], sources: dict[str, dict[str, Any]]) -> None:
    exact_keys(
        document,
        {
            "schema", "recipe_id", "mapping_namespace", "scene_ref", "site_sources_ref",
            "cell_origin_A", "numeric_policy", "region_fills", "ownership_policy",
            "region_graph", "outputs", "credit_limits",
        },
        "recipe",
    )
    if document["schema"] != RECIPE_SCHEMA:
        fail(f"recipe.schema must be {RECIPE_SCHEMA!r}")
    text(document["recipe_id"], "recipe.recipe_id")
    text(document["mapping_namespace"], "recipe.mapping_namespace")
    vector3(document["cell_origin_A"], "recipe.cell_origin_A")
    policy = obj(document["numeric_policy"], "recipe.numeric_policy")
    exact_keys(
        policy,
        {
            "float_model", "geometry_boundary_guard_A", "cutoff_guard_A",
            "coordinate_quantum_A", "matrix_condition_number_max", "commensurability_tolerance_A",
            "duplicate_position_tolerance_A", "candidate_chunk_size", "max_raw_candidates",
            "max_final_atoms", "max_csg_steps", "max_discard_fraction_per_region",
        },
        "recipe.numeric_policy",
    )
    if policy["float_model"] != "IEEE754_BINARY64":
        fail("numeric_policy.float_model must be IEEE754_BINARY64")
    for name in (
        "geometry_boundary_guard_A", "cutoff_guard_A", "coordinate_quantum_A",
        "matrix_condition_number_max", "commensurability_tolerance_A",
        "duplicate_position_tolerance_A",
    ):
        finite(policy[name], f"numeric_policy.{name}", positive=True)
    for name in ("candidate_chunk_size", "max_raw_candidates", "max_final_atoms", "max_csg_steps"):
        integer(policy[name], f"numeric_policy.{name}", minimum=1)
    discard = finite(policy["max_discard_fraction_per_region"], "numeric_policy.max_discard_fraction_per_region", nonnegative=True)
    if discard > 1.0:
        fail("max_discard_fraction_per_region must be <= 1")

    materials = {row["id"]: row for row in scene["materials"]}
    regions = {row["id"]: row for row in scene["nodes"] if row["kind"] == "region"}
    fills: set[str] = set()
    source_placements: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for index, raw in enumerate(arr(document["region_fills"], "recipe.region_fills", nonempty=True)):
        fill = obj(raw, f"recipe.region_fills[{index}]")
        exact_keys(
            fill,
            {
                "region_id", "scene_material_id", "site_source_id", "world_lattice_vectors_A",
                "world_origin_A", "orientation_status", "imposed_strain_matrix",
                "imposed_strain_status", "expected_nonempty",
            },
            f"region fill {index}",
        )
        region_id = text(fill["region_id"], f"region fill {index}.region_id")
        if region_id not in regions or region_id in fills:
            fail(f"region fill {index} has unknown or duplicate region {region_id!r}")
        fills.add(region_id)
        if fill["scene_material_id"] != regions[region_id]["material_id"]:
            fail(f"region fill {region_id} material binding drift")
        source_id = text(fill["site_source_id"], f"region fill {region_id}.site_source_id")
        if source_id not in sources:
            fail(f"region fill {region_id} references missing site source {source_id!r}")
        elements = set(materials[fill["scene_material_id"]]["physical"]["elements"])
        if not set(sources[source_id]["declared_composition"]).issubset(elements):
            fail(f"region fill {region_id} source species exceed scene material elements")
        world_lattice = matrix3(fill["world_lattice_vectors_A"], f"region fill {region_id}.world_lattice")
        world_origin = vector3(fill["world_origin_A"], f"region fill {region_id}.world_origin")
        strain = matrix3(fill["imposed_strain_matrix"], f"region fill {region_id}.strain")
        text(fill["orientation_status"], f"region fill {region_id}.orientation_status")
        strain_status = text(fill["imposed_strain_status"], f"region fill {region_id}.imposed_strain_status")
        if strain_status == "NONE_MAPPING_FIXTURE":
            reference = matrix3(
                sources[source_id]["reference_lattice_vectors_A"],
                f"site source {source_id}.reference_lattice",
            )
            if not np.array_equal(strain, np.eye(3)) or not np.array_equal(world_lattice, reference):
                fail(f"region fill {region_id} claims no strain but changes its source lattice")
        placement = source_placements.get(source_id)
        if placement is None:
            source_placements[source_id] = (world_lattice, world_origin)
        elif not np.array_equal(placement[0], world_lattice) or not np.array_equal(placement[1], world_origin):
            fail(
                f"site source {source_id} is reused with a different world lattice/origin; "
                "durable UID namespace would alias distinct sites"
            )
        if fill["expected_nonempty"] is not True:
            fail(f"region fill {region_id} must require nonempty output")
    if fills != set(regions):
        fail(f"recipe region fill coverage differs: missing={sorted(set(regions)-fills)} extra={sorted(fills-set(regions))}")

    ownership = obj(document["ownership_policy"], "recipe.ownership_policy")
    exact_keys(
        ownership,
        {
            "default_overlap_action", "pair_overlap_rules", "cross_region_minimum_separation_A",
            "same_region_minimum_separation_A", "unlisted_overlap_action",
            "unlisted_close_contact_action",
        },
        "recipe.ownership_policy",
    )
    if ownership["default_overlap_action"] != "reject" or ownership["unlisted_overlap_action"] != "reject" or ownership["unlisted_close_contact_action"] != "reject":
        fail("ownership policy must fail closed for unlisted conflicts")
    finite(ownership["cross_region_minimum_separation_A"], "ownership cross separation", positive=True)
    finite(ownership["same_region_minimum_separation_A"], "ownership same separation", positive=True)
    seen_pairs: set[tuple[str, str]] = set()
    for index, raw in enumerate(arr(ownership["pair_overlap_rules"], "pair_overlap_rules")):
        rule = obj(raw, f"pair_overlap_rules[{index}]")
        exact_keys(rule, {"regions", "winner_region", "selectors", "reason"}, f"pair rule {index}")
        pair = tuple(sorted(text(item, f"pair rule {index}.regions") for item in arr(rule["regions"], f"pair rule {index}.regions")))
        if len(pair) != 2 or pair[0] == pair[1] or not set(pair).issubset(regions):
            fail(f"pair rule {index} must name two distinct regions")
        if pair in seen_pairs:
            fail(f"duplicate pair overlap rule {pair}")
        seen_pairs.add(pair)
        if rule["winner_region"] not in pair:
            fail(f"pair rule {pair} winner is not in pair")
        selectors = obj(rule["selectors"], f"pair rule {pair}.selectors")
        if set(selectors) != set(pair):
            fail(f"pair rule {pair} selectors must cover both regions")
        for region_id, selector_rows in selectors.items():
            for selector in arr(selector_rows, f"pair rule {pair}.{region_id}.selectors", nonempty=True):
                text(selector, f"pair rule {pair}.{region_id}.selector")
        text(rule["reason"], f"pair rule {pair}.reason")

    all_pairs = set(itertools.combinations(sorted(regions), 2))
    graph_pairs: set[tuple[str, str]] = set()
    for index, raw in enumerate(arr(document["region_graph"], "recipe.region_graph", nonempty=True)):
        edge = obj(raw, f"region_graph[{index}]")
        kind = edge.get("kind")
        expected = {
            "interface": {"kind", "id", "regions", "selectors", "neighbor_cutoff_A", "minimum_atoms_per_side", "minimum_neighbor_pairs"},
            "declared_gap": {"kind", "id", "regions", "minimum_distance_A", "maximum_distance_A"},
            "disconnected": {"kind", "id", "regions", "minimum_distance_A"},
        }
        if kind not in expected:
            fail(f"region_graph[{index}].kind is invalid")
        exact_keys(edge, expected[kind], f"region_graph[{index}]")
        pair = tuple(sorted(text(item, f"region_graph[{index}].regions") for item in arr(edge["regions"], f"region_graph[{index}].regions")))
        if len(pair) != 2 or pair not in all_pairs or pair in graph_pairs:
            fail(f"region_graph[{index}] pair is invalid or duplicate")
        graph_pairs.add(pair)
        text(edge["id"], f"region_graph[{index}].id")
        if kind == "interface":
            finite(edge["neighbor_cutoff_A"], f"region_graph[{index}].cutoff", positive=True)
            integer(edge["minimum_atoms_per_side"], f"region_graph[{index}].minimum_atoms_per_side", minimum=1)
            integer(edge["minimum_neighbor_pairs"], f"region_graph[{index}].minimum_neighbor_pairs", minimum=1)
            selectors = obj(edge["selectors"], f"region_graph[{index}].selectors")
            if set(selectors) != set(pair):
                fail(f"interface {edge['id']} selectors must cover pair")
        else:
            minimum = finite(edge["minimum_distance_A"], f"region_graph[{index}].minimum", nonnegative=True)
            if kind == "declared_gap" and finite(edge["maximum_distance_A"], f"region_graph[{index}].maximum", positive=True) < minimum:
                fail(f"declared gap {edge['id']} maximum is less than minimum")
    if graph_pairs != all_pairs:
        fail(f"region_graph must cover every unordered pair: missing={sorted(all_pairs-graph_pairs)}")

    outputs = obj(document["outputs"], "recipe.outputs")
    exact_keys(outputs, {"atom_map", "extxyz", "ledger"}, "recipe.outputs")
    for key, value in outputs.items():
        normalized_relative_path(value, f"recipe.outputs.{key}")
    credit = obj(document["credit_limits"], "recipe.credit_limits")
    exact_keys(credit, {"mapping", "numerical", "physical", "decision"}, "recipe.credit_limits")
    if credit["mapping"] != "CONSTRUCTION_MEMBERSHIP_ONLY" or any(
        credit[key] != "NONE" for key in ("numerical", "physical", "decision")
    ):
        fail("recipe credit must remain construction mapping only")


def selectors_match(trace_members: set[str], selectors: list[str]) -> bool:
    return bool(trace_members.intersection(selectors))


def pair_rule_map(recipe: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        tuple(sorted(rule["regions"])): rule
        for rule in recipe["ownership_policy"]["pair_overlap_rules"]
    }


def cell_contains(points: np.ndarray, origin: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    fractional = (points - origin[None, :]) @ np.linalg.inv(vectors)
    return np.all((fractional >= 0.0) & (fractional < 1.0), axis=1)


def source_digest(source: dict[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(source))


def durable_uid(namespace: str, source_id: str, digest: str, tile: tuple[int, int, int], site_id: str) -> str:
    payload = canonical_json_bytes([namespace, source_id, digest, list(tile), site_id])
    return "atom-" + sha256_bytes(payload)


def build_mapping(root: Path, recipe_path: Path) -> tuple[bytes, bytes, bytes, dict[str, Any]]:
    recipe, recipe_raw = parse_canonical_json(recipe_path, "recipe")
    exact_keys(obj(recipe["scene_ref"], "recipe.scene_ref"), {"path", "sha256", "scene_id", "scene_schema", "require_canonical"}, "recipe.scene_ref")
    scene_ref, scene_path = verify_ref(root, recipe["scene_ref"], "recipe.scene_ref", {"path", "sha256", "scene_id", "scene_schema", "require_canonical"})
    if scene_ref["require_canonical"] is not True or scene_ref["scene_schema"] != scene_v2.SCHEMA:
        fail("mapper admits only canonical v2 scenes")
    scene, scene_raw, scene_digest = scene_v2.load_canonical_scene(scene_path)
    if scene_digest != scene_ref["sha256"] or scene["scene_id"] != scene_ref["scene_id"]:
        fail("recipe scene identity drift")

    source_ref, source_path = verify_ref(root, recipe["site_sources_ref"], "recipe.site_sources_ref", {"path", "sha256", "schema"})
    source_document, source_raw = parse_canonical_json(source_path, "site sources")
    if source_ref["schema"] != SITE_SOURCE_SCHEMA:
        fail("site source ref schema drift")
    sources = validate_site_sources(source_document)
    validate_recipe(recipe, scene, sources)

    policy = recipe["numeric_policy"]
    guard = float(policy["geometry_boundary_guard_A"])
    condition_max = float(policy["matrix_condition_number_max"])
    world = node_world_matrices(scene, condition_max)
    regions = {node["id"]: node for node in scene["nodes"] if node["kind"] == "region"}
    fills = {row["region_id"]: row for row in recipe["region_fills"]}
    cell_origin = vector3(recipe["cell_origin_A"], "recipe.cell_origin_A")
    cell_vectors = matrix3(scene["cell"]["vectors_A"], "scene.cell.vectors_A")
    if any(scene["cell"]["pbc"]):
        fail("v1 mapper currently requires nonperiodic scene cells; PBC recipes fail closed")

    rules = pair_rule_map(recipe)
    trace_definitions: dict[tuple[Any, ...], str] = {}
    trace_rows: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    raw_counts: dict[str, int] = {}
    discarded_overlap: dict[str, list[str]] = {region_id: [] for region_id in regions}
    ambiguous: list[str] = []

    def trace_for(region_id: str, point: np.ndarray) -> tuple[int, str, set[str]]:
        node = regions[region_id]
        states, signature, step_ids = evaluate_geometry(
            node["geometry"], point[None, :], world[region_id], guard
        )
        if signature not in trace_definitions:
            trace_id = f"trace-{len(trace_definitions)+1:04d}"
            trace_definitions[signature] = trace_id
            if node["geometry"]["kind"] == "ordered_csg":
                primitive_states = [int(row[0]) for row in signature[1]]
                accumulators = [int(row[0]) for row in signature[2]]
                operations = [step["operation"] for step in node["geometry"]["steps"]]
            else:
                primitive_states = [int(states[0])]
                accumulators = [int(states[0])]
                operations = ["direct"]
            trace_rows[trace_id] = {
                "id": trace_id,
                "region_id": region_id,
                "step_ids": step_ids,
                "operations": operations,
                "primitive_states": primitive_states,
                "accumulator_states": accumulators,
                "atom_ids": [],
                "atom_ids_sha256": atom_ids_sha256([]),
            }
        trace_id = trace_definitions[signature]
        row = trace_rows[trace_id]
        members = {
            step_id for step_id, state in zip(row["step_ids"], row["primitive_states"]) if state == 1
        }
        return int(states[0]), trace_id, members

    source_sha = {source_id: source_digest(source) for source_id, source in sources.items()}
    for region_id in sorted(regions):
        fill = fills[region_id]
        source = sources[fill["site_source_id"]]
        lattice = matrix3(fill["world_lattice_vectors_A"], f"fill {region_id}.world_lattice")
        origin = vector3(fill["world_origin_A"], f"fill {region_id}.world_origin")
        local_bounds = geometry_local_aabb(regions[region_id]["geometry"])
        world_bounds = transform_aabb(local_bounds, world[region_id])
        corners = np.asarray(list(itertools.product(*zip(world_bounds[0], world_bounds[1]))), dtype=float)
        fractional_corners = (corners - origin[None, :]) @ np.linalg.inv(lattice)
        lower = np.floor(np.min(fractional_corners, axis=0)).astype(int) - 1
        upper = np.ceil(np.max(fractional_corners, axis=0)).astype(int) + 1
        estimate = int(np.prod(upper - lower + 1)) * len(source["basis"])
        raw_counts[region_id] = estimate
        if sum(raw_counts.values()) > int(policy["max_raw_candidates"]):
            fail("raw candidate estimate exceeds numeric_policy.max_raw_candidates")

        for i in range(int(lower[0]), int(upper[0]) + 1):
            for j in range(int(lower[1]), int(upper[1]) + 1):
                for k in range(int(lower[2]), int(upper[2]) + 1):
                    tile = (i, j, k)
                    for basis in source["basis"]:
                        fractional = np.asarray(tile, dtype=float) + np.asarray(basis["fractional_position"], dtype=float)
                        position = origin + fractional @ lattice
                        if not bool(cell_contains(position[None, :], cell_origin, cell_vectors)[0]):
                            continue
                        target_state, trace_id, target_members = trace_for(region_id, position)
                        if target_state == 0:
                            ambiguous.append(f"{region_id}:{tile}:{basis['id']}")
                            continue
                        if target_state != 1:
                            continue
                        overlapping: list[tuple[str, str, set[str]]] = []
                        for other_id in sorted(set(regions) - {region_id}):
                            other_state, other_trace, other_members = trace_for(other_id, position)
                            if other_state == 0:
                                ambiguous.append(f"{other_id}:{tile}:{basis['id']}")
                            elif other_state == 1:
                                overlapping.append((other_id, other_trace, other_members))
                        discarded = False
                        for other_id, _other_trace, other_members in overlapping:
                            pair = tuple(sorted((region_id, other_id)))
                            rule = rules.get(pair)
                            if rule is None:
                                fail(f"unlisted continuous region overlap at {position.tolist()}: {pair}")
                            selectors = rule["selectors"]
                            if not selectors_match(target_members, selectors[region_id]) or not selectors_match(other_members, selectors[other_id]):
                                fail(f"overlap {pair} does not match declared CSG selectors")
                            if rule["winner_region"] != region_id:
                                candidate_uid = durable_uid(
                                    recipe["mapping_namespace"], source["id"], source_sha[source["id"]], tile, basis["id"]
                                )
                                discarded_overlap[region_id].append(candidate_uid)
                                discarded = True
                                break
                        if discarded:
                            continue
                        uid = durable_uid(
                            recipe["mapping_namespace"], source["id"], source_sha[source["id"]], tile, basis["id"]
                        )
                        candidates.append(
                            {
                                "atom_uid": uid,
                                "species": basis["species"],
                                "position_A": position,
                                "region_id": region_id,
                                "site_source_id": source["id"],
                                "source_site_id": basis["id"],
                                "source_tile_index": tile,
                                "source_unwrapped_position_A": position.copy(),
                                "geometry_node_id": region_id,
                                "csg_trace_id": trace_id,
                                "trace_members": target_members,
                            }
                        )

    if ambiguous:
        fail(f"{len(ambiguous)} candidates fall in geometry boundary guard; first={ambiguous[0]}")
    if not candidates:
        fail("mapping produced no atoms")
    by_region = {region_id: [row for row in candidates if row["region_id"] == region_id] for region_id in regions}
    for region_id, rows in by_region.items():
        if not rows:
            fail(f"region {region_id} produced no atoms")
        discarded = len(discarded_overlap[region_id])
        if discarded / (discarded + len(rows)) > float(policy["max_discard_fraction_per_region"]):
            fail(f"region {region_id} overlap discard fraction exceeds policy")

    # Deterministic close-contact pruning.  Same-region collisions always fail;
    # cross-region collisions may only remove the loser named by a pair rule.
    positions = np.stack([row["position_A"] for row in candidates])
    same_cutoff = float(recipe["ownership_policy"]["same_region_minimum_separation_A"])
    cross_cutoff = float(recipe["ownership_policy"]["cross_region_minimum_separation_A"])
    removal: set[int] = set()
    for left, right in sorted(cKDTree(positions).query_pairs(max(same_cutoff, cross_cutoff))):
        distance = float(np.linalg.norm(positions[left] - positions[right]))
        left_region, right_region = candidates[left]["region_id"], candidates[right]["region_id"]
        if left_region == right_region:
            if distance < same_cutoff:
                fail(f"same-region atom collision in {left_region}: {distance} A")
            continue
        if distance >= cross_cutoff:
            continue
        pair = tuple(sorted((left_region, right_region)))
        rule = rules.get(pair)
        if rule is None:
            fail(f"unlisted cross-region close contact {pair}: {distance} A")
        if (
            not selectors_match(candidates[left]["trace_members"], rule["selectors"][left_region])
            or not selectors_match(candidates[right]["trace_members"], rule["selectors"][right_region])
        ):
            fail(f"cross-region close contact {pair} does not match declared CSG selectors")
        loser = right if rule["winner_region"] == left_region else left
        removal.add(loser)
    if removal:
        for index in sorted(removal):
            row = candidates[index]
            discarded_overlap[row["region_id"]].append(row["atom_uid"])
        candidates = [row for index, row in enumerate(candidates) if index not in removal]

    candidates.sort(
        key=lambda row: (
            row["site_source_id"], row["source_tile_index"], row["source_site_id"], row["atom_uid"]
        )
    )
    uids = [row["atom_uid"] for row in candidates]
    if len(set(uids)) != len(uids):
        fail("durable atom UID collision or duplicate source site")
    if len(candidates) > int(policy["max_final_atoms"]):
        fail("final atom count exceeds numeric_policy.max_final_atoms")
    quantum = float(policy["coordinate_quantum_A"])
    for atom_id, row in enumerate(candidates, 1):
        row["atom_id"] = atom_id
        quantized = np.round(row["position_A"] / quantum) * quantum
        if float(np.max(np.abs(quantized - row["position_A"]))) > quantum:
            fail("coordinate quantization error exceeds policy")
        row["position_A"] = quantized
        row["source_unwrapped_position_A"] = np.round(row["source_unwrapped_position_A"] / quantum) * quantum
        row["interface_ids"] = []

    # Interface and gap audit over final atoms.
    by_region = {region_id: [row for row in candidates if row["region_id"] == region_id] for region_id in regions}
    interface_rows: list[dict[str, Any]] = []
    pair_minimums: dict[tuple[str, str], float] = {}
    for edge in recipe["region_graph"]:
        region_a, region_b = edge["regions"]
        rows_a, rows_b = by_region[region_a], by_region[region_b]
        pos_a = np.stack([row["position_A"] for row in rows_a])
        pos_b = np.stack([row["position_A"] for row in rows_b])
        tree_a, tree_b = cKDTree(pos_a), cKDTree(pos_b)
        nearest = float(min(np.min(tree_b.query(pos_a)[0]), np.min(tree_a.query(pos_b)[0])))
        pair_minimums[tuple(sorted((region_a, region_b)))] = nearest
        if edge["kind"] == "declared_gap":
            if not float(edge["minimum_distance_A"]) <= nearest <= float(edge["maximum_distance_A"]):
                fail(f"declared gap {edge['id']} observed nearest distance {nearest} A outside bounds")
            continue
        if edge["kind"] == "disconnected":
            if nearest < float(edge["minimum_distance_A"]):
                fail(f"disconnected pair {edge['id']} is only {nearest} A apart")
            continue

        selected_a = [index for index, row in enumerate(rows_a) if selectors_match(row["trace_members"], edge["selectors"][region_a])]
        selected_b = [index for index, row in enumerate(rows_b) if selectors_match(row["trace_members"], edge["selectors"][region_b])]
        if not selected_a or not selected_b:
            fail(f"interface {edge['id']} selectors produce an empty side")
        sub_a = np.stack([rows_a[index]["position_A"] for index in selected_a])
        sub_b = np.stack([rows_b[index]["position_A"] for index in selected_b])
        neighbors = cKDTree(sub_a).query_ball_tree(cKDTree(sub_b), float(edge["neighbor_cutoff_A"]))
        pairs: list[tuple[int, int, float]] = []
        side_a: set[int] = set()
        side_b: set[int] = set()
        for local_a, right_indices in enumerate(neighbors):
            for local_b in right_indices:
                atom_a = rows_a[selected_a[local_a]]
                atom_b = rows_b[selected_b[local_b]]
                distance = float(np.linalg.norm(atom_a["position_A"] - atom_b["position_A"]))
                pairs.append((atom_a["atom_id"], atom_b["atom_id"], distance))
                side_a.add(atom_a["atom_id"])
                side_b.add(atom_b["atom_id"])
        if len(side_a) < int(edge["minimum_atoms_per_side"]) or len(side_b) < int(edge["minimum_atoms_per_side"]) or len(pairs) < int(edge["minimum_neighbor_pairs"]):
            fail(f"interface {edge['id']} lacks required atoms or neighbor pairs")
        pair_lines = [f"{a} {b} {distance:.12f}" for a, b, distance in sorted(pairs)]
        pair_digest = sha256_bytes(("\n".join(pair_lines) + "\n").encode("ascii"))
        side_a_ids, side_b_ids = sorted(side_a), sorted(side_b)
        for atom_id in side_a_ids + side_b_ids:
            candidates[atom_id - 1]["interface_ids"].append(edge["id"])
        interface_rows.append(
            {
                "id": edge["id"],
                "regions": edge["regions"],
                "status": "CONSTRUCTION_NEIGHBOR_ADJACENCY_ONLY",
                "neighbor_cutoff_A": edge["neighbor_cutoff_A"],
                "sides": {
                    region_a: {"atom_ids": side_a_ids, "atom_ids_sha256": atom_ids_sha256(side_a_ids)},
                    region_b: {"atom_ids": side_b_ids, "atom_ids_sha256": atom_ids_sha256(side_b_ids)},
                },
                "union_atom_ids": sorted(side_a | side_b),
                "union_atom_ids_sha256": atom_ids_sha256(sorted(side_a | side_b)),
                "neighbor_pair_count": len(pairs),
                "neighbor_pairs_sha256": pair_digest,
                "minimum_pair_distance_A": round(min(row[2] for row in pairs), 12),
                "maximum_pair_distance_A": round(max(row[2] for row in pairs), 12),
            }
        )

    for row in candidates:
        row["interface_ids"].sort()
        trace_rows[row["csg_trace_id"]]["atom_ids"].append(row["atom_id"])
    for trace in trace_rows.values():
        trace["atom_ids_sha256"] = atom_ids_sha256(trace["atom_ids"])

    atom_map_rows: list[dict[str, Any]] = []
    for row in candidates:
        atom_map_rows.append(
            {
                "schema": ATOM_MAP_SCHEMA,
                "atom_id": row["atom_id"],
                "atom_uid": row["atom_uid"],
                "species": row["species"],
                "position_A": [round(float(value), 10) for value in row["position_A"]],
                "region_id": row["region_id"],
                "interface_ids": row["interface_ids"],
                "site_source_id": row["site_source_id"],
                "source_site_id": row["source_site_id"],
                "source_tile_index": list(row["source_tile_index"]),
                "source_unwrapped_position_A": [round(float(value), 10) for value in row["source_unwrapped_position_A"]],
                "geometry_node_id": row["geometry_node_id"],
                "csg_trace_id": row["csg_trace_id"],
                "lineage_status": "CONSTRUCTION_MEMBERSHIP_ONLY",
            }
        )
    atom_map_bytes = b"".join(compact_json_bytes(row) for row in atom_map_rows)

    extxyz_lines = [
        str(len(candidates)),
        (
            'Lattice="' + " ".join(f"{value:.10f}" for value in cell_vectors.reshape(-1))
            + '" Properties=species:S:1:pos:R:3:atom_id:I:1:atom_uid:S:1:region:S:1:'
              'interfaces:S:1:source_site:S:1 pbc="F F F" '
              'credit="CONSTRUCTION_MEMBERSHIP_ONLY"'
        ),
    ]
    for row in atom_map_rows:
        interfaces = ",".join(row["interface_ids"]) or "-"
        source_site = f"{row['site_source_id']}:{row['source_site_id']}:{','.join(str(v) for v in row['source_tile_index'])}"
        extxyz_lines.append(
            f"{row['species']} {row['position_A'][0]:.10f} {row['position_A'][1]:.10f} {row['position_A'][2]:.10f} "
            f"{row['atom_id']} {row['atom_uid']} {row['region_id']} {interfaces} {source_site}"
        )
    extxyz_bytes = ("\n".join(extxyz_lines) + "\n").encode("utf-8")

    script_ref = {
        "path": str(Path(__file__).resolve().relative_to(root.resolve())),
        "sha256": sha256_file(Path(__file__).resolve()),
    }
    environment_path = root / "contracts/environment-lock.json"
    environment_ref = {
        "path": str(environment_path.relative_to(root)),
        "sha256": sha256_file(environment_path),
    }
    region_rows = []
    for region_id in sorted(regions):
        rows = [row for row in atom_map_rows if row["region_id"] == region_id]
        ids = [row["atom_id"] for row in rows]
        region_uids = [row["atom_uid"] for row in rows]
        region_rows.append(
            {
                "id": region_id,
                "material_id": regions[region_id]["material_id"],
                "n_atoms": len(rows),
                "atom_ids": ids,
                "atom_ids_sha256": atom_ids_sha256(ids),
                "atom_uids": region_uids,
                "atom_uids_sha256": atom_uids_sha256(region_uids),
                "site_source_id": fills[region_id]["site_source_id"],
                "csg_trace_class_ids": sorted({row["csg_trace_id"] for row in rows}),
            }
        )

    outputs = recipe["outputs"]
    ledger = {
        "schema": LEDGER_SCHEMA,
        "mapping_id": recipe["recipe_id"],
        "status": "VALID_CONSTRUCTION_ATOM_MAPPING",
        "scene_ref": scene_ref,
        "recipe_ref": {
            "path": str(recipe_path.resolve().relative_to(root.resolve())),
            "sha256": sha256_bytes(recipe_raw),
            "schema": RECIPE_SCHEMA,
        },
        "site_sources_ref": source_ref,
        "generator_ref": script_ref,
        "environment_ref": environment_ref,
        "artifacts": {
            "atom_map": {"path": outputs["atom_map"], "sha256": sha256_bytes(atom_map_bytes), "bytes": len(atom_map_bytes), "rows": len(atom_map_rows)},
            "extxyz": {"path": outputs["extxyz"], "sha256": sha256_bytes(extxyz_bytes), "bytes": len(extxyz_bytes), "atoms": len(atom_map_rows)},
        },
        "coordinate_model": {
            "cell_origin_A": recipe["cell_origin_A"],
            "cell_vectors_A": scene["cell"]["vectors_A"],
            "pbc": scene["cell"]["pbc"],
            "transform_convention": "THREE_INTRINSIC_XYZ__PARENT_WORLD_TIMES_LOCAL_TRS",
            "numeric_policy": policy,
            "tapered_capsule_membership": "ANALYTIC_SLICE_INTERPOLATION_NOT_DISPLAY_RULED_MESH",
        },
        "site_sources": [
            {
                "id": source_id,
                "sha256": source_sha[source_id],
                "source_status": sources[source_id]["source_status"],
                "physical_phase_evidence": False,
                "relaxed": False,
                "declared_composition": sources[source_id]["declared_composition"],
            }
            for source_id in sorted(sources)
        ],
        "atoms": {
            "total": len(atom_map_rows),
            "atom_id_range": [1, len(atom_map_rows)],
            "atom_ids_sha256": atom_ids_sha256(range(1, len(atom_map_rows) + 1)),
            "atom_uids_sha256": atom_uids_sha256([row["atom_uid"] for row in atom_map_rows]),
            "atom_map_rows_sha256": sha256_bytes(atom_map_bytes),
            "unique_atom_ids": True,
            "unique_atom_uids": True,
        },
        "regions": region_rows,
        "interfaces": sorted(interface_rows, key=lambda row: row["id"]),
        "csg_trace_classes": sorted(trace_rows.values(), key=lambda row: row["id"]),
        "ownership_audit": {
            "raw_candidate_estimates_by_region": raw_counts,
            "kept_candidates_by_region": {row["id"]: row["n_atoms"] for row in region_rows},
            "discarded_candidates_by_region": {
                region_id: {
                    "count": len(discarded_overlap[region_id]),
                    "atom_uids_sha256": atom_uids_sha256(sorted(discarded_overlap[region_id])),
                }
                for region_id in sorted(regions)
            },
            "ambiguous_boundary_count": 0,
            "unlisted_overlap_count": 0,
            "unlisted_close_contact_count": 0,
            "pair_minimum_distances_A": {
                "__".join(pair): round(distance, 12) for pair, distance in sorted(pair_minimums.items())
            },
        },
        "coverage": {
            "all_atom_ids_contiguous": True,
            "region_coverage_complete": sum(row["n_atoms"] for row in region_rows) == len(atom_map_rows),
            "region_overlap_atom_ids": [],
            "missing_atom_ids": [],
            "atom_rows_reverse_maps_match": True,
            "interface_reverse_maps_match": True,
        },
        "replay": {
            "canonical_scene_sha256": sha256_bytes(scene_raw),
            "canonical_recipe_sha256": sha256_bytes(recipe_raw),
            "site_sources_sha256": sha256_bytes(source_raw),
            "generator_sha256": script_ref["sha256"],
            "analytic_evaluator_revision": MAPPER_REVISION,
        },
        "credit": {
            "mapping": "CONSTRUCTION_MEMBERSHIP_ONLY",
            "numerical": "NONE",
            "physical": "NONE",
            "decision": "NONE",
        },
        "nonclaims": [
            "Three.js display triangles were not used as atom ownership authority.",
            "Synthetic construction site sources are not physical phases or relaxed structures.",
            "No MLIP, VASP, relaxation, interface chemistry, or process validation was performed.",
        ],
    }
    ledger_bytes = canonical_json_bytes(ledger)
    return atom_map_bytes, extxyz_bytes, ledger_bytes, ledger


def write_new(path: Path, payload: bytes) -> None:
    if path.is_symlink():
        fail(f"refusing to write through symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise MappingError(f"refusing to overwrite existing output: {path}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def command_build(args: argparse.Namespace) -> int:
    recipe, _raw = parse_canonical_json(args.recipe, "recipe")
    atom_map, extxyz, ledger, _document = build_mapping(args.root, args.recipe)
    outputs = recipe["outputs"]
    paths = {
        "atom_map": args.root / outputs["atom_map"],
        "extxyz": args.root / outputs["extxyz"],
        "ledger": args.root / outputs["ledger"],
    }
    if any(path.exists() or path.is_symlink() for path in paths.values()):
        fail("one or more mapping outputs already exist; build never overwrites")
    written: list[Path] = []
    try:
        for name, payload in (("atom_map", atom_map), ("extxyz", extxyz), ("ledger", ledger)):
            write_new(paths[name], payload)
            written.append(paths[name])
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    print(f"BUILT atoms={len(extxyz.splitlines())-2} mapping={paths['ledger'].relative_to(args.root)}")
    return 0


def command_check(args: argparse.Namespace) -> int:
    recipe, _raw = parse_canonical_json(args.recipe, "recipe")
    atom_map, extxyz, ledger, document = build_mapping(args.root, args.recipe)
    outputs = recipe["outputs"]
    expected = {"atom_map": atom_map, "extxyz": extxyz, "ledger": ledger}
    for name, payload in expected.items():
        path = regular_path(args.root, outputs[name], f"mapping output {name}")
        if path.read_bytes() != payload:
            fail(f"mapping output {name} differs from deterministic replay")
    print(f"VALID atoms={document['atoms']['total']} regions={len(document['regions'])} interfaces={len(document['interfaces'])}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("recipe", type=Path)
    build.set_defaults(func=command_build)
    check = subparsers.add_parser("check")
    check.add_argument("recipe", type=Path)
    check.set_defaults(func=command_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.root = args.root.resolve()
    args.recipe = args.recipe.resolve()
    try:
        return int(args.func(args))
    except (MappingError, scene_v2.SceneError, OSError, np.linalg.LinAlgError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
