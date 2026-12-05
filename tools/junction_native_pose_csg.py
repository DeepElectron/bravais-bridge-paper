#!/usr/bin/env python3
"""Native source/CAD conversion with explicit rigid world poses and slot fates.

This public entry reuses the junction_modeling constructor for finite rigid-source
CSG clipping with full native cells and explicit fractional phases.
Input basis positions are native source positions; no placed-model oracle is
accepted. Source replacements must be explicitly declared in the configuration.
"""
from collections import Counter
from copy import deepcopy
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

try:
    from . import csg_atom_mapping as csg
    from .junction_modeling import construct_candidate, check
except ImportError:
    import csg_atom_mapping as csg
    from junction_modeling import construct_candidate, check


def construct_native_csg_recipe(scene, recipe, sources_by_region, *, limits, source_poses_by_region=None,
                                source_maps_by_region=None):
    """Return raw sources, policy ledger and model from explicit native inputs.

    sources_by_region[r] contains material, source and, for a replacement,
    replacement_of and variant. Limits supply enumeration/atom bounds per region.
    source_poses_by_region supplies explicit numerical proper rotations and
    optional fractional_phase (default zero). Phase is in the native cell;
    world_origin_A remains a world translation. Identity zero-phase poses
    preserve legacy coordinate arithmetic.
    source_maps_by_region optionally declares a framed signed-circular native
    source map and its supported annular-sector CSG. Such regions use the same
    ownership policy below after mapping and rechecking actual world CAD.
    UNKNOWN membership and unexplained missing own-IN neighbours are rejected.
    Coordinate arithmetic and continuous-then-simultaneous-close ownership are
    preserved. This function does not discover source graphs or qualify chemistry.
    """
    fills = recipe["region_fills"]
    regions = [row["region_id"] for row in fills]
    check(regions and len(set(regions)) == len(regions), "Unique region fills required")
    check(set(regions) == set(sources_by_region) == set(limits), "Explicit source and limits for each region")
    poses = {} if source_poses_by_region is None else source_poses_by_region
    check(isinstance(poses, dict) and set(poses) <= set(regions), "Pose keys must name declared regions")
    maps = {} if source_maps_by_region is None else source_maps_by_region
    check(isinstance(maps, dict) and set(maps) <= set(regions), "Source map keys must name declared regions")
    check(not set(maps) & set(poses), "A region must declare either a source map or a rigid pose")
    nodes = {node["id"]: node for node in scene["nodes"]}
    materials = {record["id"]: record for record in scene["materials"]}
    cell = deepcopy(scene["cell"])
    origin = np.asarray(recipe["cell_origin_A"], dtype=float)
    vectors = np.asarray(cell["vectors_A"], dtype=float)
    check(cell["pbc"] == [False]*3, "Only explicit finite FFF cells are supported")
    check(origin.shape == (3,) and vectors.shape == (3, 3) and
          np.isfinite(origin).all() and np.isfinite(vectors).all() and
          np.linalg.det(vectors) > 0, "Finite proper cell and origin required")
    numeric = recipe["numeric_policy"]
    check("boundary_ownership" not in numeric, "Directional boundary ownership is unsupported; UNKNOWN rejects")
    guard, cap = float(numeric["geometry_boundary_guard_A"]), float(numeric["max_discard_fraction_per_region"])
    check(np.isfinite([guard, cap]).all() and guard >= 0 and 0 <= cap < 1,
          "Finite boundary guard and discard fraction required")
    world = csg.node_world_matrices(scene, numeric["matrix_condition_number_max"])
    policy = recipe["ownership_policy"]
    check(all(policy[key] == "reject" for key in
              ("default_overlap_action", "unlisted_overlap_action", "unlisted_close_contact_action")),
          "Unlisted overlap/contact must reject")
    same, cross = (float(policy[key]) for key in
                   ("same_region_minimum_separation_A", "cross_region_minimum_separation_A"))
    check(np.isfinite([same, cross]).all() and min(same, cross) > 0, "Positive finite separation thresholds")
    rules = {}
    for rule in policy["pair_overlap_rules"]:
        pair = tuple(sorted(rule["regions"]))
        check(len(pair) == 2 and pair[0] != pair[1] and set(pair) <= set(regions)
              and pair not in rules and rule["winner_region"] in pair
              and set(rule["selectors"]) == set(pair), "Explicit unique pair rule and selectors required")
        rules[pair] = rule

    raw, slotmap, crop_readout, source_windows = {}, {}, {}, {}
    for fill in fills:
        region = fill["region_id"]
        check(region in nodes and nodes[region]["kind"] == "region", "Fill must name a scene region")
        check(fill["scene_material_id"] == nodes[region]["material_id"] and
              fill["scene_material_id"] in materials, "Fill must bind the declared scene material")
        check(np.array_equal(fill["imposed_strain_matrix"], np.eye(3)),
              "Native CSG entry supports identity strain only")
        if region in maps:
            try:
                from .native_curved_csg import construct_mapped_region
            except ImportError:
                from native_curved_csg import construct_mapped_region
            atoms, slots, readout, window = construct_mapped_region(
                nodes[region], world[region], fill, sources_by_region[region], maps[region],
                material_record=materials[fill["scene_material_id"]], limits=limits[region],
                guard_A=guard, cell_origin_A=origin, cell_vectors_A=vectors)
            raw[region], slotmap[region], crop_readout[region], source_windows[region] = atoms, slots, readout, window
            continue
        record = sources_by_region[region]
        material, source = record["material"], deepcopy(record["source"])
        pose = poses.get(region, {"rotation_matrix": np.eye(3).tolist()})
        check(isinstance(pose, dict) and "rotation_matrix" in pose and
              set(pose) <= {"rotation_matrix", "fractional_phase"},
              "Pose requires rotation_matrix and optional fractional_phase only")
        q = np.asarray(pose["rotation_matrix"], dtype=float)
        phase = np.asarray(pose.get("fractional_phase", [0, 0, 0]), dtype=float)
        check(phase.shape == (3,) and np.isfinite(phase).all(),
              "Finite three-component native fractional phase required")
        rotation_roundoff = 32*np.finfo(float).eps
        check(q.shape == (3, 3) and np.isfinite(q).all() and
              np.max(np.abs(q.T@q-np.eye(3))) <= rotation_roundoff and
              abs(np.linalg.det(q)-1) <= rotation_roundoff,
              "Numerically proper rigid source rotation required")
        identity_pose = np.array_equal(q, np.eye(3))
        check(isinstance(material, str) and material, "Explicit source material required")
        if source["source_id"] != fill["site_source_id"]:
            check(record.get("replacement_of") == fill["site_source_id"] and record.get("variant"),
                  "Source replacement requires explicit original ID and variant")
        else:
            check(np.array_equal(q@np.asarray(source["cell_columns_A"], dtype=float), fill["world_lattice_vectors_A"]),
                  "Declared rotated world source cell mismatch")
        basis = np.asarray(source["basis_cartesian_A"], dtype=float)
        lattice = np.asarray(source["cell_columns_A"], dtype=float)
        basis_ids, species = source["basis_ids"], source["basis_species"]
        check(basis.shape == (len(basis_ids), 3) and len(basis_ids) > 0 and
              len(species) == len(basis_ids) and len(set(basis_ids)) == len(basis_ids) and
              np.isfinite(basis).all() and lattice.shape == (3, 3) and np.isfinite(lattice).all()
              and np.linalg.det(lattice) > 0, "Finite native basis and cell required")
        check(set(species) <= set(materials[fill["scene_material_id"]]["physical"]["elements"]),
              "Source species must belong to the declared scene material")
        check(len(source["neighbor_slots"]) == len(basis_ids), "Fixed graph must cover complete native basis")
        for slots in source["neighbor_slots"]:
            for slot in slots:
                check(type(slot["basis_row"]) is int and 1 <= slot["basis_row"] <= len(basis_ids)
                      and len(slot["tile_offset"]) == 3 and all(type(v) is int for v in slot["tile_offset"]),
                      "Valid fixed source target/image required")
        offset = np.asarray(fill["world_origin_A"], dtype=float)
        check(offset.shape == (3,) and np.isfinite(offset).all(), "Finite source origin required")
        # Preserve basis+origin before the public constructor adds native tiles.
        if identity_pose:
            source["basis_cartesian_A"] = (basis+offset).tolist()
        # Non-I sources stay native: constructor returns relative world points.
        # Add the declared world translation after Q; never rotate the pivot.
        geometry = nodes[region]["geometry"]
        lower, upper = csg.transform_aabb(csg.geometry_local_aabb(geometry), world[region])
        corners = np.asarray(list(itertools.product(*zip(lower, upper))))
        check(np.all(csg.cell_contains(corners, origin, vectors)), "Complete crop bound must fit original finite cell")

        class OneRoleDomain:
            def __init__(self):
                self.materials = [material]
                self.membership_calls, self.points = 0, 0

            def bounds(self, requested):
                check(requested == material, "One native role per crop")
                return np.column_stack((lower, upper)) if identity_pose else np.column_stack((lower-offset, upper-offset))

            def membership(self, points):
                p = np.asarray(points, dtype=float).reshape(-1, 3)
                self.membership_calls += 1
                self.points += len(p)
                points_world = p if identity_pose else p+offset
                states, _, _ = csg.evaluate_geometry(geometry, points_world, world[region], guard, None)
                check(not np.any(states == 0), "Own crop UNKNOWN; no directional snapping")
                return {material: states == 1}

        domain = OneRoleDomain()
        enumeration_trace = []
        atoms, slots, construction = construct_candidate(
            {material: source}, {material: q}, {material: phase}, domain,
            max_enumerated_sites=limits[region]["max_enumerated_sites"],
            max_atoms=limits[region]["max_atoms"], enumeration_trace=enumeration_trace)
        if not identity_pose:
            for atom in atoms:
                atom["xyz_A"] = (np.asarray(atom["xyz_A"])+offset).tolist()
            for host_slots in slots.values():
                for slot in host_slots:
                    slot["position_A"] = (np.asarray(slot["position_A"])+offset).tolist()
        check(np.all(csg.cell_contains(np.asarray([a["xyz_A"] for a in atoms]), origin, vectors)),
              "All raw host atoms must fit original finite cell")
        raw[region], slotmap[region] = atoms, slots
        crop_readout[region] = dict(**construction, source_slots=sum(map(len, slots.values())),
            membership_calls=domain.membership_calls, membership_points=domain.points,
            transformed_AABB_A=[lower.tolist(), upper.tolist()],
            source_rotation_matrix=q.tolist(), world_source_origin_A=offset.tolist(),
            source_fractional_phase=phase.tolist(),
            source_enumeration_ranges=enumeration_trace,
            rotation_Gram_max_abs=float(np.max(np.abs(q.T@q-np.eye(3)))),
            placement="world_origin + Q*(native_basis + native_cell*tile + native_cell*phase)",
            identity_legacy_arithmetic_preserved=bool(identity_pose and np.array_equal(phase, np.zeros(3))))

    return _apply_native_csg_ownership(scene, recipe, sources_by_region, raw=raw, slotmap=slotmap,
        crop_readout=crop_readout, source_windows=source_windows, world=world)


def _apply_native_csg_ownership(scene, recipe, sources_by_region, *, raw, slotmap,
                                crop_readout, source_windows, world):
    """Apply the existing continuous/simultaneous-close policy to native crops.

    Internal shared policy body. Callers must supply fresh validated native
    own-CAD crops and their complete original slot/parent-window evidence.
    This does not generate, reposition or repair atoms.
    """
    regions = [row["region_id"] for row in recipe["region_fills"]]
    nodes = {node["id"]: node for node in scene["nodes"]}
    cell = deepcopy(scene["cell"])
    origin = np.asarray(recipe["cell_origin_A"], dtype=float)
    numeric = recipe["numeric_policy"]
    guard = float(numeric["geometry_boundary_guard_A"])
    cap = float(numeric["max_discard_fraction_per_region"])
    policy = recipe["ownership_policy"]
    check(all(policy[key] == "reject" for key in
              ("default_overlap_action", "unlisted_overlap_action", "unlisted_close_contact_action")),
          "Unlisted overlap/contact must reject")
    same, cross = (float(policy[key]) for key in
                   ("same_region_minimum_separation_A", "cross_region_minimum_separation_A"))
    check(np.isfinite([same, cross]).all() and min(same, cross) > 0, "Positive finite separation thresholds")
    rules = {}
    for rule in policy["pair_overlap_rules"]:
        pair = tuple(sorted(rule["regions"]))
        check(len(pair) == 2 and pair[0] != pair[1] and set(pair) <= set(regions)
              and pair not in rules and rule["winner_region"] in pair
              and set(rule["selectors"]) == set(pair), "Explicit unique pair rule and selectors required")
        rules[pair] = rule

    hosts = [(r, a) for r in regions for a in raw[r]]
    points = np.asarray([a["xyz_A"] for r, a in hosts])
    traces = {}
    for region in regions:
        states, signature, ids = csg.evaluate_geometry(nodes[region]["geometry"], points, world[region], guard, None)
        primitive = signature[1] if nodes[region]["geometry"]["kind"] == "ordered_csg" else [states]
        traces[region] = [(int(states[i]), {ident for ident, state in zip(ids, primitive) if state[i] == 1})
                          for i in range(len(hosts))]
    index = {(r, a["id"]): i for i, (r, a) in enumerate(hosts)}

    def match(region, host_region, atom, selectors):
        return csg.selectors_match(traces[region][index[host_region, atom["id"]]][1], selectors)

    continuous = {r: set() for r in regions}
    for i, (region, atom) in enumerate(hosts):
        check(traces[region][i][0] == 1, "Own host remains IN")
        for other in regions:
            if other == region:
                continue
            state = traces[other][i][0]
            check(state != 0, "Foreign host final UNKNOWN")
            if state != 1:
                continue
            rule = rules.get(tuple(sorted((region, other))))
            check(rule is not None and match(region, region, atom, rule["selectors"][region])
                  and match(other, region, atom, rule["selectors"][other]), "Unlisted overlap or selector mismatch")
            if rule["winner_region"] != region:
                continuous[region].add(atom["id"])
    check(all(len(continuous[r])/len(raw[r]) <= cap and len(continuous[r]) < len(raw[r]) for r in regions),
          "Pre-close continuous discard cap/nonempty required")
    pre = [(r, a) for r in regions for a in raw[r] if a["id"] not in continuous[r]]
    p = np.asarray([a["xyz_A"] for r, a in pre])
    close, near = {r: set() for r in regions}, []
    for i, j in sorted(cKDTree(p).query_pairs(max(same, cross))):
        ra, aa = pre[i]
        rb, ab = pre[j]
        distance = float(np.linalg.norm(p[i]-p[j]))
        if ra == rb:
            check(distance >= same, "Same-region atom collision: "+ra)
            continue
        if distance >= cross:
            continue
        rule = rules.get(tuple(sorted((ra, rb))))
        check(rule is not None and match(ra, ra, aa, rule["selectors"][ra])
              and match(rb, rb, ab, rule["selectors"][rb]), "Unlisted close contact or selector mismatch")
        loser = (rb, ab) if rule["winner_region"] == ra else (ra, aa)
        close[loser[0]].add(loser[1]["id"])
        near.append([ra, aa["id"], rb, ab["id"], distance, loser[0], loser[1]["id"]])
    # All original pre-close triggers participate, including marked losers.
    check(all(len(continuous[r] | close[r])/len(raw[r]) <= cap for r in regions),
          "Final combined ownership/close discard fraction exceeds cap")
    active = sorted([(r, a) for r, a in hosts if a["id"] not in continuous[r] and a["id"] not in close[r]],
                    key=lambda item: (item[1]["source_id"], item[1]["tile"], item[1]["basis_id"]))
    check(all(any(r == wanted for r, a in active) for wanted in regions), "Each final region must remain nonempty")
    check(len(active) <= numeric["max_final_atoms"], "Final atom count exceeds declared recipe budget")
    gid = {(r, a["id"]): i for i, (r, a) in enumerate(active, 1)}
    final_atoms = [dict(global_id=i, region=r, original_public_id=a["id"],
                        **{k: v for k, v in a.items() if k != "id"}) for i, (r, a) in enumerate(active, 1)]

    def disposition(region, ident):
        if ident in continuous[region]:
            return "CONTINUOUS_CAD_OWNERSHIP_EXCLUDED"
        if ident in close[region]:
            return "DECLARED_CLOSE_POLICY_EXCLUDED"
        return "RETAINED"

    fate = []
    for r, a in hosts:
        for j, slot in enumerate(slotmap[r][a["id"]]):
            target, hd = slot["present_id"], disposition(r, a["id"])
            check(target is not None or slot["inside_regions"] == [], "Unresolved own-IN missing source neighbour")
            if hd != "RETAINED":
                status = "HOST_"+hd
            elif target is None:
                check(slot["inside_regions"] == [], "Unresolved own-IN missing source neighbour")
                status = "ORIGINAL_OWN_CAD_BOUNDARY_CUT"
            elif disposition(r, target) != "RETAINED":
                status = "SOURCE_NEIGHBOR_"+disposition(r, target)
            else:
                status = "RETAINED_ORIGINAL_SOURCE_SITE"
            fate.append([r, a["id"], j, target, gid.get((r, a["id"])), gid.get((r, target)), status])
    ledger = dict(continuous_excluded_ids={r: sorted(continuous[r]) for r in regions},
                  close_excluded_ids={r: sorted(close[r]) for r in regions}, ordered_source_slot_fates=fate,
                  original_host_dispositions=[[r, a["id"], gid.get((r, a["id"])), disposition(r, a["id"])]
                                              for r, a in hosts], original_close_triggers=near,
                  counts=dict(Counter(r+":"+status for r, _, _, _, _, _, status in fate)))
    snapshot = dict(atoms=raw, source_slots={r: {str(k): v for k, v in slotmap[r].items()} for r in regions},
                    crop_readout=crop_readout, no_saved_placed_atom_positions_used=True)
    if source_windows:
        snapshot["source_window_evidence"] = source_windows
        # Supplement the unchanged policy ledger with the earlier CAD clip.
        # Original parent-window IDs and slot order survive every stage.
        policy_fates = {(r, host, j): status for r, host, j, _, _, _, status in fate}
        full_fates = []
        for r, window in source_windows.items():
            retained = {a["id"] for a in raw[r]}
            for atom in window["atoms"]:
                host = atom["id"]
                for j, slot in enumerate(window["source_slots"][str(host)]):
                    target = slot["present_id"]
                    status = policy_fates.get((r, host, j), "HOST_TARGET_CSG_CLIP_EXCLUDED")
                    if status == "ORIGINAL_OWN_CAD_BOUNDARY_CUT" and target is not None:
                        status = "SOURCE_NEIGHBOR_TARGET_CSG_CLIP_EXCLUDED"
                    full_fates.append([r, host, j, target, target if target in retained else None,
                                       gid.get((r, host)), gid.get((r, target)), status])
        ledger["source_window_ordered_slot_fates"] = full_fates
        ledger["source_window_slot_fate_columns"] = ["region", "window_host_id", "slot_index",
            "window_present_target_id", "target_CSG_present_id", "final_host_global_id",
            "final_target_global_id", "status"]
    model = dict(atoms=final_atoms, cell=cell, cell_origin_A=origin.tolist(), periodicity=cell["pbc"],
                 explicit_anchor_ids=[], physical_credit="NONE", measured_device_correspondence=False,
                 construction=dict(mode="POSED_NATIVE_CSG_EXPLICIT_SOURCE_AND_RECIPE_OWNERSHIP",
                     coordinate_quantization_applied=False, effective_ownership_and_pruning_applied=True),
                 assessment=dict(source_graphs="FIXED_INPUT_NOT_DISCOVERED", anchors="NONE_DECLARED",
                     spacing="DECLARED_SAME_AND_CROSS_CUTOFF_POLICY_APPLIED_NO_MIC",
                     region_graph="NOT_ASSESSED", stoichiometry="READOUT_ONLY", chemistry="NOT_ASSESSED",
                     numerical_execution="NOT_ASSESSED", physical_stability="NOT_ASSESSED"))
    result = dict(status="POSED_NATIVE_CSG_CONSTRUCTION_AND_OWNERSHIP_COMPLETE", case_count=1,
                  decision_counts={"CONSTRUCTION_ONLY": 1}, crop_readout=crop_readout,
                  enumerated_sites=sum(v["enumerated_sites"] for v in crop_readout.values()),
                  raw_atoms=len(hosts), final_atoms=len(active), source_slots=len(fate),
                  active_role_atoms=dict(Counter(r for r, a in active)),
                  source_replacements={r: {k: v for k, v in sources_by_region[r].items() if k != "source"}
                                       for r in regions},
                  cut_counts={name: {r: len(v) for r, v in ledger[name].items()}
                              for name in ("continuous_excluded_ids", "close_excluded_ids")},
                  engine_calls=0, source_graph_search_calls=0, saved_atom_XYZ_used_in_construction=False,
                  physical_credit="NONE", limits=["Finite rigid-source native-cell CSG clipping with explicit fractional phase; no universal floating-enumeration coverage certificate.",
                      "Declared source replacements and fixed graphs; no coherent bend or termination repair.",
                      "Construction/policy result is not whole-device physical or convergence qualification."])
    if source_windows:
        model["construction"].update(mode="NATIVE_CSG_WITH_DECLARED_FRAMED_SIGNED_SOURCE_MAPS",
            source_map_regions=list(source_windows), source_lattice_semantics=
            "Mapped-region fill cells describe world straight-preimage reference cells; a nonlinear bend has no constant world lattice cell")
        result.update(mapped_source_regions=list(source_windows),
            source_window_atoms=sum(len(w["atoms"]) for w in source_windows.values()),
            source_window_slots=len(full_fates))
        result["limits"] = [
            "Declared framed signed-circular maps use cold native parent windows and supported actual annular-sector CSG; remaining regions retain the original rigid path.",
            "Canonical real-geometry support containment is conditional on the declared map; finite world host/ghost predicates are observed with UNKNOWN rejection, not a universal floating coverage proof.",
            "Original fixed source graphs and both CAD/policy cuts are recorded; no termination repair, chemistry, force or physical convergence qualification."]
    return dict(model=model, raw_components=snapshot, ownership_ledger=ledger, result=result)


def model_extxyz(model):
    """Export exact declared finite cell/origin and .17g unquantized coordinates."""
    atoms = model["atoms"]
    lattice = np.asarray(model["cell"]["vectors_A"], dtype=float)
    check(model["periodicity"] == [False]*3, "FFF export only")
    header = 'Lattice="'+' '.join(format(v, '.17g') for v in lattice.flat)+'" Origin="'+\
        ' '.join(format(v, '.17g') for v in model["cell_origin_A"])+\
        '" Properties=species:S:1:pos:R:3:material:S:1:id:I:1:basis_row:I:1:tx:I:1:ty:I:1:tz:I:1 pbc="F F F"'
    lines = [str(len(atoms)), header]
    lines += [' '.join([a["species"], *(format(v, '.17g') for v in a["xyz_A"]), a["material"], str(a["global_id"]),
                       str(a["basis_row"]), *(str(v) for v in a["tile"])]) for a in atoms]
    return '\n'.join(lines)+'\n'


def run_pipeline(config, output):
    """Public one-recipe entry. Fresh outputs preserve prior evidence and failures."""
    start = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        payload = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
        with (output/name).open("xb") as stream:
            stream.write(payload)
        return dict(file=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())

    save("config.json", config)
    try:
        product = construct_native_csg_recipe(config["scene"], config["recipe"], config["sources_by_region"],
                                              limits=config["limits_by_region"], source_poses_by_region=config.get("source_poses_by_region"),
                                              source_maps_by_region=config.get("source_maps_by_region"))
        raw = save("raw-components.json", product["raw_components"])
        ledger = save("ownership-ledger.json", product["ownership_ledger"])
        product["model"]["construction"].update(raw_component_snapshot=raw, source_ledger_reference=ledger)
        model = save("model.json", product["model"])
        xyz = model_extxyz(product["model"]).encode()
        with (output/"model.extxyz").open("xb") as stream:
            stream.write(xyz)
        product["result"].update(elapsed_seconds=time.monotonic()-start,
            payload_receipts=dict(raw=raw, ledger=ledger, model=model,
                extxyz=dict(file="model.extxyz", bytes=len(xyz), sha256=hashlib.sha256(xyz).hexdigest())))
        save("results.json", product["result"])
        return product["result"]
    except Exception as exc:
        save("failure.json", dict(status="POSED_NATIVE_CSG_CONSTRUCTION_FAILED_PRESERVED", type=type(exc).__name__,
             message=str(exc), elapsed_seconds=time.monotonic()-start, physical_credit="NONE"))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_pipeline(json.loads(args.config.read_text()), args.output)
    print(json.dumps({k: result[k] for k in ("status", "case_count", "decision_counts", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
