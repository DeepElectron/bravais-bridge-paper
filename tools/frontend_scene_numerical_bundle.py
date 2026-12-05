#!/usr/bin/env python3
"""Validate the numerical-outcome bundle required for every frontend scene.

The bundle is deliberately small: each canonical Three.js scene is hash-bound
to exactly two typed records, one full-scene MLIP static outcome and one local
VASP coupon outcome.  A result may be VALID, NO_GO, or BLOCKED, but neither
record may be omitted or represented by an untyped free-form claim.

This tool uses only the Python standard library.  It verifies canonical JSON,
scene-inventory completeness, regular-file identity, and status/code
consistency; it does not execute a numerical engine or award physical credit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any

try:
    from . import threejs_semiconductor_scene as scene_v1
    from . import threejs_semiconductor_scene_v2 as scene_v2
except ImportError:
    import threejs_semiconductor_scene as scene_v1
    import threejs_semiconductor_scene_v2 as scene_v2


SCHEMA = "bravais-bridge/frontend-scene-numerical-bundle-index@1"
VALID_SCENE_SCHEMAS = {
    "bravais-bridge/threejs-semiconductor-scene@1",
    "bravais-bridge/threejs-semiconductor-scene@2",
}
REQUIRED_OUTCOMES = ["full_scene_mlip_static", "local_vasp_coupons"]
LEDGER_SCHEMA = "bravais-bridge/csg-atom-lineage-ledger@1"
ATOM_MAP_ROW_SCHEMA = "bravais-bridge/csg-atom-map-row@1"
MAPPING_STATUSES = {"MAPPED", "LEGACY_MAPPED", "BLOCKED"}
STATUS_PREFIX = {
    "VALID": "VALID_",
    "NO_GO": "NO_GO_",
    "BLOCKED": "BLOCKED_",
}
HEX256 = re.compile(r"[0-9a-f]{64}\Z")
STABLE_ID = re.compile(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*\Z")
CODE = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\Z")


class BundleError(ValueError):
    """Raised when the bundle cannot support the declared audit claim."""


def _fail(message: str) -> None:
    raise BundleError(message)


def _object(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        _fail(f"{label} must be an object")
    return value


def _array(value: Any, label: str, *, nonempty: bool = False) -> list[Any]:
    if type(value) is not list or (nonempty and not value):
        qualifier = "a nonempty array" if nonempty else "an array"
        _fail(f"{label} must be {qualifier}")
    return value


def _exact_keys(value: dict[str, Any], wanted: set[str], label: str) -> None:
    actual = set(value)
    if actual != wanted:
        _fail(
            f"{label} keys differ: missing={sorted(wanted - actual)} "
            f"extra={sorted(actual - wanted)}"
        )


def _text(value: Any, label: str, *, nonempty: bool = True) -> str:
    if type(value) is not str or (nonempty and not value.strip()):
        _fail(f"{label} must be a nonempty string")
    return value


def _stable_id(value: Any, label: str) -> str:
    text = _text(value, label)
    if not STABLE_ID.fullmatch(text):
        _fail(f"{label} is not a stable identifier")
    return text


def _sha256(value: Any, label: str) -> str:
    text = _text(value, label)
    if not HEX256.fullmatch(text):
        _fail(f"{label} must be a lowercase SHA-256 digest")
    return text


def _finite_json(value: Any, label: str = "document") -> None:
    if type(value) is float and not math.isfinite(value):
        _fail(f"{label} contains a non-finite number")
    if type(value) is list:
        for index, item in enumerate(value):
            _finite_json(item, f"{label}[{index}]")
    elif type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                _fail(f"{label} contains a non-string object key")
            _finite_json(item, f"{label}.{key}")


def canonical_json_bytes(value: Any) -> bytes:
    """Render the repository's stable, human-readable canonical JSON form."""
    _finite_json(value)
    try:
        rendered = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise BundleError(f"document is not canonical JSON data: {exc}") from exc
    return (rendered + "\n").encode("utf-8")


def compact_json_line_bytes(value: Any) -> bytes:
    _finite_json(value)
    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ) + "\n"
    ).encode("utf-8")


def atom_ids_sha256(values: list[int]) -> str:
    payload = (" ".join(str(value) for value in values) + "\n").encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def atom_uids_sha256(values: list[str]) -> str:
    payload = ("\n".join(values) + "\n").encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _reject_constant(value: str) -> None:
    _fail(f"JSON constant {value!r} is not finite")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def parse_json_bytes(raw: bytes, label: str) -> Any:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BundleError(f"{label} is not UTF-8: {exc}") from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise BundleError(f"{label} is not valid JSON: {exc}") from exc
    _finite_json(value, label)
    return value


def _relative_path(value: Any, label: str) -> str:
    text = _text(value, label)
    if "\\" in text:
        _fail(f"{label} must use POSIX separators")
    path = PurePosixPath(text)
    if path.is_absolute() or text != path.as_posix() or any(
        part in {"", ".", ".."} for part in path.parts
    ):
        _fail(f"{label} must be a normalized repository-relative path")
    return text


def _regular_file(root: Path, relative: str, label: str) -> Path:
    root = root.resolve()
    candidate = root.joinpath(*PurePosixPath(relative).parts)
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise BundleError(f"{label} does not resolve to a file: {relative}: {exc}") from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise BundleError(f"{label} escapes the repository root: {relative}") from exc
    if candidate.is_symlink() or not resolved.is_file():
        _fail(f"{label} must be a regular non-symlink file: {relative}")
    return resolved


def _verify_ref(
    value: Any,
    label: str,
    root: Path,
    *,
    expected_keys: set[str],
) -> tuple[dict[str, Any], Path]:
    ref = _object(value, label)
    _exact_keys(ref, expected_keys, label)
    relative = _relative_path(ref["path"], f"{label}.path")
    expected = _sha256(ref["sha256"], f"{label}.sha256")
    path = _regular_file(root, relative, label)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        _fail(f"{label} SHA-256 drift: expected {expected}, observed {actual}")
    return ref, path


def _validate_scene_ref(
    value: Any, label: str, root: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    ref, path = _verify_ref(
        value,
        label,
        root,
        expected_keys={"path", "sha256", "scene_id", "scene_schema"},
    )
    scene_id = _stable_id(ref["scene_id"], f"{label}.scene_id")
    scene_schema = _text(ref["scene_schema"], f"{label}.scene_schema")
    if scene_schema not in VALID_SCENE_SCHEMAS:
        _fail(f"{label}.scene_schema is not an admitted Three.js scene schema")
    raw = path.read_bytes()
    scene = _object(parse_json_bytes(raw, str(path)), label)
    if scene_schema == scene_v1.SCHEMA:
        try:
            scene_v1.validate_scene(scene)
            expected_canonical = scene_v1.canonical_scene_bytes(scene)
        except scene_v1.SceneError as exc:
            raise BundleError(f"{label} fails normative v1 scene validation: {exc}") from exc
    else:
        try:
            scene_v2.validate_scene(scene)
            expected_canonical = scene_v2.canonical_scene_bytes(scene)
        except scene_v2.SceneError as exc:
            raise BundleError(f"{label} fails normative v2 scene validation: {exc}") from exc
    if expected_canonical != raw:
        _fail(f"{label}.path is not canonical under its normative scene validator")
    if scene.get("schema") != scene_schema:
        _fail(f"{label}.scene_schema does not match the scene document")
    if scene.get("scene_id") != scene_id:
        _fail(f"{label}.scene_id does not match the scene document")
    return ref, scene


def _validate_artifact(value: Any, label: str, root: Path) -> dict[str, Any]:
    ref, _path = _verify_ref(
        value,
        label,
        root,
        expected_keys={"path", "sha256", "role"},
    )
    _stable_id(ref["role"], f"{label}.role")
    return ref


def _validate_ledger_artifacts(
    ledger: dict[str, Any], label: str, root: Path
) -> tuple[str, set[str]]:
    if ledger.get("schema") != LEDGER_SCHEMA:
        _fail(f"{label} ledger schema must be exactly {LEDGER_SCHEMA!r}")
    if ledger.get("status") != "VALID_CONSTRUCTION_ATOM_MAPPING":
        _fail(f"{label} ledger is not a valid construction mapping")
    mapping_id = _stable_id(ledger.get("mapping_id"), f"{label}.mapping_id")
    generator_ref, _generator_path = _verify_ref(
        ledger.get("generator_ref"), f"{label}.generator_ref", root,
        expected_keys={"path", "sha256"},
    )
    recipe_ref, _recipe_path = _verify_ref(
        ledger.get("recipe_ref"), f"{label}.recipe_ref", root,
        expected_keys={"path", "sha256", "schema"},
    )
    sources_ref, _sources_path = _verify_ref(
        ledger.get("site_sources_ref"), f"{label}.site_sources_ref", root,
        expected_keys={"path", "sha256", "schema"},
    )
    environment_ref, _environment_path = _verify_ref(
        ledger.get("environment_ref"), f"{label}.environment_ref", root,
        expected_keys={"path", "sha256"},
    )
    if recipe_ref["schema"] != "bravais-bridge/csg-atomization-recipe@1":
        _fail(f"{label} recipe schema drift")
    if sources_ref["schema"] != "bravais-bridge/csg-atom-site-sources@1":
        _fail(f"{label} site-source schema drift")
    replay = _object(ledger.get("replay"), f"{label}.replay")
    if (
        replay.get("canonical_recipe_sha256") != recipe_ref["sha256"]
        or replay.get("site_sources_sha256") != sources_ref["sha256"]
        or replay.get("generator_sha256") != generator_ref["sha256"]
    ):
        _fail(f"{label} replay/source reference digests differ")
    artifacts = _object(ledger.get("artifacts"), f"{label}.artifacts")
    if set(artifacts) != {"atom_map", "extxyz"}:
        _fail(f"{label}.artifacts must contain atom_map and extxyz")

    paths: set[str] = set()
    payloads: dict[str, bytes] = {}
    observed_count: int | None = None
    for name in ("atom_map", "extxyz"):
        row = _object(artifacts[name], f"{label}.artifacts.{name}")
        count_key = "rows" if name == "atom_map" else "atoms"
        _exact_keys(row, {"path", "sha256", "bytes", count_key}, f"{label}.artifacts.{name}")
        relative = _relative_path(row["path"], f"{label}.artifacts.{name}.path")
        digest = _sha256(row["sha256"], f"{label}.artifacts.{name}.sha256")
        path = _regular_file(root, relative, f"{label}.artifacts.{name}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest or len(raw) != row["bytes"]:
            _fail(f"{label}.artifacts.{name} identity drift")
        count = row[count_key]
        if type(count) is not int or count <= 0:
            _fail(f"{label}.artifacts.{name} count must be positive")
        if observed_count is None:
            observed_count = count
        elif observed_count != count:
            _fail(f"{label} atom_map and extxyz counts differ")
        payloads[name] = raw
        paths.add(relative)
    assert observed_count is not None

    expected_atom_keys = {
        "schema", "atom_id", "atom_uid", "species", "position_A", "region_id",
        "interface_ids", "site_source_id", "source_site_id", "source_tile_index",
        "source_unwrapped_position_A", "geometry_node_id", "csg_trace_id",
        "lineage_status",
    }
    atom_rows: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    for index, line in enumerate(payloads["atom_map"].splitlines(keepends=True), 1):
        value = _object(parse_json_bytes(line, f"{label} atom-map row {index}"), f"{label} atom-map row {index}")
        _exact_keys(value, expected_atom_keys, f"{label} atom-map row {index}")
        if compact_json_line_bytes(value) != line:
            _fail(f"{label} atom-map row {index} is not canonical compact JSON")
        if value["schema"] != ATOM_MAP_ROW_SCHEMA or value["atom_id"] != index:
            _fail(f"{label} atom-map row {index} schema/atom_id drift")
        uid = value["atom_uid"]
        if type(uid) is not str or not re.fullmatch(r"atom-[0-9a-f]{64}", uid) or uid in seen_uids:
            _fail(f"{label} atom-map row {index} has invalid/duplicate atom_uid")
        seen_uids.add(uid)
        _stable_id(value["region_id"], f"{label} atom-map row {index}.region_id")
        _stable_id(value["csg_trace_id"], f"{label} atom-map row {index}.csg_trace_id")
        if value["lineage_status"] != "CONSTRUCTION_MEMBERSHIP_ONLY":
            _fail(f"{label} atom-map row {index} lineage status drift")
        position = _array(value["position_A"], f"{label} atom-map row {index}.position_A")
        if len(position) != 3 or any(type(item) not in {int, float} or not math.isfinite(float(item)) for item in position):
            _fail(f"{label} atom-map row {index} position is not finite vector3")
        interfaces = _array(value["interface_ids"], f"{label} atom-map row {index}.interface_ids")
        if interfaces != sorted(set(interfaces)) or any(type(item) is not str for item in interfaces):
            _fail(f"{label} atom-map row {index} interface IDs are not sorted unique strings")
        atom_rows.append(value)
    if len(atom_rows) != observed_count:
        _fail(f"{label} atom-map row count differs from ledger")

    coordinate = _object(ledger.get("coordinate_model"), f"{label}.coordinate_model")
    vectors = _array(coordinate.get("cell_vectors_A"), f"{label}.coordinate_model.cell_vectors_A")
    if len(vectors) != 3 or any(type(row) is not list or len(row) != 3 for row in vectors):
        _fail(f"{label} coordinate cell vectors must be 3x3")
    if coordinate.get("pbc") != [False, False, False]:
        _fail(f"{label} v1 EXTXYZ validator admits only nonperiodic mappings")
    extxyz_lines = payloads["extxyz"].decode("utf-8").splitlines()
    if len(extxyz_lines) != observed_count + 2 or extxyz_lines[0] != str(observed_count):
        _fail(f"{label} EXTXYZ header/row count differs from ledger")
    expected_header = (
        'Lattice="' + " ".join(f"{float(value):.10f}" for row in vectors for value in row)
        + '" Properties=species:S:1:pos:R:3:atom_id:I:1:atom_uid:S:1:region:S:1:'
          'interfaces:S:1:source_site:S:1 pbc="F F F" '
          'credit="CONSTRUCTION_MEMBERSHIP_ONLY"'
    )
    if extxyz_lines[1] != expected_header:
        _fail(f"{label} EXTXYZ schema/cell header drift")
    for row, observed in zip(atom_rows, extxyz_lines[2:]):
        interfaces = ",".join(row["interface_ids"]) or "-"
        source_site = (
            f"{row['site_source_id']}:{row['source_site_id']}:"
            + ",".join(str(value) for value in row["source_tile_index"])
        )
        expected = (
            f"{row['species']} {float(row['position_A'][0]):.10f} "
            f"{float(row['position_A'][1]):.10f} {float(row['position_A'][2]):.10f} "
            f"{row['atom_id']} {row['atom_uid']} {row['region_id']} {interfaces} {source_site}"
        )
        if observed != expected:
            _fail(f"{label} EXTXYZ atom row {row['atom_id']} differs from atom map")

    ids = [row["atom_id"] for row in atom_rows]
    uids = [row["atom_uid"] for row in atom_rows]
    atoms = _object(ledger.get("atoms"), f"{label}.atoms")
    if (
        atoms.get("total") != observed_count
        or atoms.get("atom_id_range") != [1, observed_count]
        or atoms.get("atom_ids_sha256") != atom_ids_sha256(ids)
        or atoms.get("atom_uids_sha256") != atom_uids_sha256(uids)
        or atoms.get("atom_map_rows_sha256") != hashlib.sha256(payloads["atom_map"]).hexdigest()
        or atoms.get("unique_atom_ids") is not True
        or atoms.get("unique_atom_uids") is not True
    ):
        _fail(f"{label} ledger atom identity/digest drift")

    expected_regions: dict[str, list[dict[str, Any]]] = {}
    expected_interfaces: dict[str, list[dict[str, Any]]] = {}
    expected_traces: dict[str, list[int]] = {}
    for row in atom_rows:
        expected_regions.setdefault(row["region_id"], []).append(row)
        expected_traces.setdefault(row["csg_trace_id"], []).append(row["atom_id"])
        for interface_id in row["interface_ids"]:
            expected_interfaces.setdefault(interface_id, []).append(row)

    regions = _array(ledger.get("regions"), f"{label}.regions", nonempty=True)
    observed_region_ids: set[str] = set()
    for index, raw_region in enumerate(regions):
        region = _object(raw_region, f"{label}.regions[{index}]")
        region_id = _stable_id(region.get("id"), f"{label}.regions[{index}].id")
        if region_id in observed_region_ids or region_id not in expected_regions:
            _fail(f"{label} has duplicate/unreferenced reverse region {region_id!r}")
        observed_region_ids.add(region_id)
        rows = expected_regions[region_id]
        region_ids = [row["atom_id"] for row in rows]
        region_uids = [row["atom_uid"] for row in rows]
        if (
            region.get("n_atoms") != len(rows)
            or region.get("atom_ids") != region_ids
            or region.get("atom_ids_sha256") != atom_ids_sha256(region_ids)
            or region.get("atom_uids") != region_uids
            or region.get("atom_uids_sha256") != atom_uids_sha256(region_uids)
            or region.get("csg_trace_class_ids") != sorted({row["csg_trace_id"] for row in rows})
        ):
            _fail(f"{label} reverse region {region_id} differs from atom rows")
    if observed_region_ids != set(expected_regions):
        _fail(f"{label} reverse region inventory is incomplete")

    interfaces = _array(ledger.get("interfaces"), f"{label}.interfaces")
    observed_interface_ids: set[str] = set()
    for index, raw_interface in enumerate(interfaces):
        interface = _object(raw_interface, f"{label}.interfaces[{index}]")
        interface_id = _text(interface.get("id"), f"{label}.interfaces[{index}].id")
        if interface_id in observed_interface_ids or interface_id not in expected_interfaces:
            _fail(f"{label} has duplicate/unreferenced reverse interface {interface_id!r}")
        observed_interface_ids.add(interface_id)
        pair = _array(interface.get("regions"), f"{label}.interfaces[{index}].regions")
        if len(pair) != 2 or len(set(pair)) != 2:
            _fail(f"{label} interface {interface_id} must bind two regions")
        rows = expected_interfaces[interface_id]
        union_ids = sorted(row["atom_id"] for row in rows)
        if (
            interface.get("union_atom_ids") != union_ids
            or interface.get("union_atom_ids_sha256") != atom_ids_sha256(union_ids)
        ):
            _fail(f"{label} interface {interface_id} union reverse map differs")
        sides = _object(interface.get("sides"), f"{label}.interface {interface_id}.sides")
        if set(sides) != set(pair):
            _fail(f"{label} interface {interface_id} side inventory differs")
        for region_id in pair:
            side_ids = sorted(row["atom_id"] for row in rows if row["region_id"] == region_id)
            side = _object(sides[region_id], f"{label}.interface {interface_id}.{region_id}")
            if side.get("atom_ids") != side_ids or side.get("atom_ids_sha256") != atom_ids_sha256(side_ids):
                _fail(f"{label} interface {interface_id} side {region_id} differs")
    if observed_interface_ids != set(expected_interfaces):
        _fail(f"{label} reverse interface inventory is incomplete")

    traces = _array(ledger.get("csg_trace_classes"), f"{label}.csg_trace_classes", nonempty=True)
    observed_trace_ids: set[str] = set()
    for index, raw_trace in enumerate(traces):
        trace = _object(raw_trace, f"{label}.csg_trace_classes[{index}]")
        trace_id = _stable_id(trace.get("id"), f"{label}.csg_trace_classes[{index}].id")
        if trace_id in observed_trace_ids:
            _fail(f"{label} repeats CSG trace {trace_id!r}")
        observed_trace_ids.add(trace_id)
        trace_ids = expected_traces.get(trace_id, [])
        if trace.get("atom_ids") != trace_ids or trace.get("atom_ids_sha256") != atom_ids_sha256(trace_ids):
            _fail(f"{label} CSG trace {trace_id} reverse map differs")
    if not set(expected_traces).issubset(observed_trace_ids):
        _fail(f"{label} CSG trace inventory omits atom-row traces")

    coverage = _object(ledger.get("coverage"), f"{label}.coverage")
    required_true = {
        "all_atom_ids_contiguous", "region_coverage_complete",
        "atom_rows_reverse_maps_match", "interface_reverse_maps_match",
    }
    if any(coverage.get(key) is not True for key in required_true):
        _fail(f"{label} ledger coverage is incomplete")
    if coverage.get("region_overlap_atom_ids") != [] or coverage.get("missing_atom_ids") != []:
        _fail(f"{label} ledger reports overlap or missing atom IDs")
    return mapping_id, paths


def _validate_atom_mapping(
    value: Any,
    label: str,
    root: Path,
    scene_ref: dict[str, Any],
) -> dict[str, Any]:
    mapping = _object(value, label)
    status = _text(mapping.get("status"), f"{label}.status")
    if status not in MAPPING_STATUSES:
        _fail(f"{label}.status must be one of {sorted(MAPPING_STATUSES)}")
    if status == "MAPPED":
        _exact_keys(mapping, {"status", "ledger"}, label)
        ledger_ref, ledger_path = _verify_ref(
            mapping["ledger"], f"{label}.ledger", root,
            expected_keys={"path", "sha256", "ledger_schema", "mapping_id"},
        )
        if ledger_ref["ledger_schema"] != LEDGER_SCHEMA:
            _fail(f"{label}.ledger_schema must be {LEDGER_SCHEMA!r}")
        raw = ledger_path.read_bytes()
        ledger = _object(parse_json_bytes(raw, str(ledger_path)), f"{label}.ledger")
        if canonical_json_bytes(ledger) != raw:
            _fail(f"{label}.ledger is not canonical JSON")
        mapping_id, artifact_paths = _validate_ledger_artifacts(ledger, f"{label}.ledger", root)
        if mapping_id != ledger_ref["mapping_id"]:
            _fail(f"{label}.mapping_id differs from ledger")
        bound_scene = _object(ledger.get("scene_ref"), f"{label}.ledger.scene_ref")
        if (
            bound_scene.get("path") != scene_ref["path"]
            or bound_scene.get("sha256") != scene_ref["sha256"]
            or bound_scene.get("scene_id") != scene_ref["scene_id"]
            or bound_scene.get("scene_schema") != scene_ref["scene_schema"]
        ):
            _fail(f"{label}.ledger binds a different scene")
        checked = dict(mapping)
        checked["_validated_artifact_paths"] = artifact_paths | {ledger_ref["path"]}
        return checked

    _exact_keys(mapping, {"status", "code", "summary", "artifacts"}, label)
    code = _text(mapping["code"], f"{label}.code")
    _text(mapping["summary"], f"{label}.summary")
    artifacts = _array(mapping["artifacts"], f"{label}.artifacts", nonempty=True)
    for index, artifact in enumerate(artifacts):
        _validate_artifact(artifact, f"{label}.artifacts[{index}]", root)
    if status == "BLOCKED" and code != "BLOCKED_NO_ATOM_MAPPING":
        _fail(f"{label} BLOCKED mapping must use BLOCKED_NO_ATOM_MAPPING")
    if status == "LEGACY_MAPPED":
        if code != "MAPPED_LEGACY_ORDER_BOUND" or scene_ref["scene_schema"] != scene_v1.SCHEMA:
            _fail(f"{label} legacy mapping is admitted only for v1 with MAPPED_LEGACY_ORDER_BOUND")
    return mapping


def _validate_outcome(value: Any, label: str, root: Path) -> dict[str, Any]:
    outcome = _object(value, label)
    _exact_keys(outcome, {"artifacts", "code", "status", "summary"}, label)
    status = _text(outcome["status"], f"{label}.status")
    if status not in STATUS_PREFIX:
        _fail(f"{label}.status must be one of {sorted(STATUS_PREFIX)}")
    code = _text(outcome["code"], f"{label}.code")
    if not CODE.fullmatch(code):
        _fail(f"{label}.code must be an uppercase typed code")
    if not code.startswith(STATUS_PREFIX[status]):
        _fail(f"{label}.code {code!r} is inconsistent with status {status!r}")
    _text(outcome["summary"], f"{label}.summary")
    artifacts = _array(outcome["artifacts"], f"{label}.artifacts", nonempty=True)
    identities: set[tuple[str, str]] = set()
    for index, raw in enumerate(artifacts):
        artifact = _validate_artifact(raw, f"{label}.artifacts[{index}]", root)
        identity = (artifact["path"], artifact["role"])
        if identity in identities:
            _fail(f"{label}.artifacts repeats path/role {identity!r}")
        identities.add(identity)
    return outcome


def _inventory_paths(root: Path, pattern: str) -> set[str]:
    normalized = _relative_path(pattern, "scene_inventory_glob")
    if not any(character in normalized for character in "*?["):
        _fail("scene_inventory_glob must contain a glob metacharacter")
    paths: set[str] = set()
    for candidate in root.glob(normalized):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        resolved = candidate.resolve()
        try:
            relative = resolved.relative_to(root.resolve()).as_posix()
        except ValueError as exc:
            raise BundleError(
                f"scene_inventory_glob resolved outside the repository: {candidate}"
            ) from exc
        paths.add(relative)
    if not paths:
        _fail("scene_inventory_glob matched no canonical scene files")
    return paths


def validate_bundle_index(value: Any, root: Path) -> dict[str, Any]:
    """Validate a parsed bundle index against the repository rooted at *root*."""
    document = _object(value, "bundle index")
    _exact_keys(
        document,
        {"schema", "scene_inventory_glob", "required_outcomes", "bundles"},
        "bundle index",
    )
    if document["schema"] != SCHEMA:
        _fail(f"bundle index.schema must be exactly {SCHEMA!r}")
    if document["required_outcomes"] != REQUIRED_OUTCOMES:
        _fail(f"required_outcomes must be exactly {REQUIRED_OUTCOMES!r}")
    pattern = _relative_path(document["scene_inventory_glob"], "scene_inventory_glob")
    bundles = _array(document["bundles"], "bundles", nonempty=True)

    bundle_ids: set[str] = set()
    scene_ids: set[str] = set()
    scene_paths: set[str] = set()
    for index, raw in enumerate(bundles):
        label = f"bundles[{index}]"
        bundle = _object(raw, label)
        _exact_keys(bundle, {"atom_mapping", "bundle_id", "outcomes", "scene"}, label)
        bundle_id = _stable_id(bundle["bundle_id"], f"{label}.bundle_id")
        if bundle_id in bundle_ids:
            _fail(f"duplicate bundle_id {bundle_id!r}")
        bundle_ids.add(bundle_id)

        scene_ref, _scene = _validate_scene_ref(bundle["scene"], f"{label}.scene", root)
        if scene_ref["scene_id"] in scene_ids:
            _fail(f"duplicate scene_id {scene_ref['scene_id']!r}")
        if scene_ref["path"] in scene_paths:
            _fail(f"duplicate scene path {scene_ref['path']!r}")
        scene_ids.add(scene_ref["scene_id"])
        scene_paths.add(scene_ref["path"])
        mapping = _validate_atom_mapping(
            bundle["atom_mapping"], f"{label}.atom_mapping", root, scene_ref
        )

        outcomes = _object(bundle["outcomes"], f"{label}.outcomes")
        _exact_keys(outcomes, set(REQUIRED_OUTCOMES), f"{label}.outcomes")
        checked = {
            kind: _validate_outcome(
                outcomes[kind], f"{label}.outcomes.{kind}", root
            )
            for kind in REQUIRED_OUTCOMES
        }
        atom_mapping_blocks = {
            kind for kind, outcome in checked.items()
            if outcome["code"] == "BLOCKED_NO_ATOM_MAPPING"
        }
        if mapping["status"] == "BLOCKED":
            if atom_mapping_blocks != set(REQUIRED_OUTCOMES):
                _fail(f"{label}: blocked mapping must block both numerical outcomes")
            for kind, outcome in checked.items():
                if outcome["status"] != "BLOCKED" or not any(
                    artifact["path"] == scene_ref["path"] for artifact in outcome["artifacts"]
                ):
                    _fail(f"{label}.outcomes.{kind} must bind the unmapped scene")
        else:
            if atom_mapping_blocks:
                _fail(f"{label}: mapped scene cannot use BLOCKED_NO_ATOM_MAPPING")
            if mapping["status"] == "MAPPED":
                ledger_path = bundle["atom_mapping"]["ledger"]["path"]
                for kind, outcome in checked.items():
                    if not any(
                        artifact["path"] == ledger_path for artifact in outcome["artifacts"]
                    ):
                        _fail(f"{label}.outcomes.{kind} must bind the validated lineage ledger")

    inventory = _inventory_paths(root, pattern)
    if scene_paths != inventory:
        _fail(
            "canonical scene coverage differs: "
            f"missing={sorted(inventory - scene_paths)} "
            f"extra={sorted(scene_paths - inventory)}"
        )
    return document


def load_bundle_index(path: Path, root: Path) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink() or not path.is_file():
        _fail(f"bundle index must be a regular non-symlink file: {path}")
    raw = path.read_bytes()
    value = parse_json_bytes(raw, str(path))
    return validate_bundle_index(value, root), raw


def _cmd_validate(args: argparse.Namespace) -> int:
    document, raw = load_bundle_index(args.index, args.root)
    canonical = canonical_json_bytes(document)
    if args.require_canonical and raw != canonical:
        _fail("bundle index bytes are valid but not canonical")
    result = {
        "schema": "bravais-bridge/frontend-scene-numerical-bundle-validation@1",
        "status": "VALID",
        "bundle_count": len(document["bundles"]),
        "scene_count": len(document["bundles"]),
        "outcome_count": len(document["bundles"]) * len(REQUIRED_OUTCOMES),
        "canonical": raw == canonical,
        "canonical_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    if args.json:
        sys.stdout.buffer.write(canonical_json_bytes(result))
    else:
        print(
            f"VALID scenes={result['scene_count']} "
            f"outcomes={result['outcome_count']} canonical={str(result['canonical']).lower()}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root used to resolve and hash artifact paths",
    )
    parser.add_argument("--require-canonical", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _cmd_validate(args)
    except (BundleError, OSError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
