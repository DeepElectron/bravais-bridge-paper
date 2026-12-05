#!/usr/bin/env python3
"""Source lattices -> finite CAD candidates -> explicit geometric selection.

Cells contain column vectors. A domain adapter supplies world bounds and
point membership for each material. Source construction is finite and
nonperiodic. An explicitly requested planar or signed-circular reconstruction may then select
contacts and move atoms within declared CAD/source constraints. A separate
opt-in convex source bend maps a straight preimage and every source ghost;
legacy reconstruction does not admit that mode. No interaction engine starts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surface_lattice_match import search_surface_matches
from junction_candidate_quality import screen_candidate
from source_neighborhoods import periodic_source_from_edges, finite_source_neighborhoods, source_slot_records


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_poscar(path, source_id, shell_cutoff_A, allowed_species_pairs=None):
    """Read positive-scale POSCAR and explicitly declared periodic distance shell."""
    path = Path(path)
    lines = path.read_text().splitlines()
    scale = float(lines[1])
    check(scale > 0, "Positive POSCAR scale required")
    cell = np.asarray([list(map(float, line.split()[:3])) for line in lines[2:5]]).T * scale
    species = [s for s, count in zip(lines[5].split(), map(int, lines[6].split())) for _ in range(count)]
    row = 7
    if lines[row].lower().startswith("s"):
        row += 1
    direct = lines[row].lower().startswith("d")
    check(direct or lines[row].lower().startswith(("c", "k")), "POSCAR coordinate mode")
    basis = np.asarray([list(map(float, line.split()[:3])) for line in lines[row+1:row+1+len(species)]])
    basis = basis @ cell.T if direct else basis * scale
    result = {"source_id": source_id, "cell_columns_A": cell.tolist(), "basis_cartesian_A": basis.tolist(),
              "basis_species": species, "basis_ids": [f"site-{i+1:04d}" for i in range(len(species))],
              "source_receipt": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
              "reference_shell_cutoff_A": shell_cutoff_A,
              "reference_shell_allowed_species_pairs": allowed_species_pairs}
    result["neighbor_slots"] = periodic_source_slots(result, shell_cutoff_A, allowed_species_pairs)
    return result


def periodic_source_slots(source, cutoff_A, allowed_species_pairs=None):
    """Complete finite periodic image enumeration from reciprocal component bounds.

    If ||C(n+delta)|| <= r then |n_k+delta_k| <= r ||row_k(C^-1)||.
    Integer ranges include one outward guard and are tested in Cartesian space.
    """
    cell, basis = np.asarray(source["cell_columns_A"]), np.asarray(source["basis_cartesian_A"])
    check(cell.shape == (3, 3) and np.isfinite(cell).all() and np.linalg.det(cell) > 0, "Proper finite source cell")
    check(basis.shape == (len(source["basis_species"]), 3) and np.isfinite(basis).all(), "Source basis/species size")
    check(math.isfinite(cutoff_A) and cutoff_A > 0, "Positive source shell radius required")
    inverse = np.linalg.inv(cell)
    component_radius = cutoff_A * np.linalg.norm(inverse, axis=1)
    allowed = None if allowed_species_pairs is None else {tuple(sorted(v)) for v in allowed_species_pairs}
    result = []
    for i, p in enumerate(basis):
        slots = []
        for j, q in enumerate(basis):
            if allowed is not None and tuple(sorted((source["basis_species"][i], source["basis_species"][j]))) not in allowed:
                continue
            delta = inverse @ (q - p)
            lo = np.floor(-component_radius - delta).astype(int) - 1
            hi = np.ceil(component_radius - delta).astype(int) + 1
            for offset in itertools.product(*(range(int(a), int(b)+1) for a, b in zip(lo, hi))):
                if i == j and offset == (0, 0, 0):
                    continue
                vector = q + cell @ offset - p
                if np.linalg.norm(vector) <= cutoff_A:
                    slots.append({"basis_row": j+1, "tile_offset": list(offset), "vector_A": vector.tolist()})
        result.append(slots)
    return result


class CurvedLayers:
    """Contiguous extruded flat or signed-circular layers in a declared frame."""
    def __init__(self, geometry, shape):
        self.g, self.shape = geometry, shape
        self.materials = list(geometry["normal_bounds_A"])
        self.frame = np.asarray(geometry.get("frame_columns", np.eye(3)), dtype=float)
        self.origin = np.asarray(geometry.get("origin_A", [0, 0, 0]), dtype=float)
        check(np.allclose(self.frame.T @ self.frame, np.eye(3), atol=1e-12, rtol=0)
              and np.linalg.det(self.frame) > 0, "Geometry frame must be a proper rotation")
        intervals = sorted(geometry["normal_bounds_A"].values())
        check(all(a < b for a, b in intervals) and all(intervals[i][1] == intervals[i+1][0] for i in range(len(intervals)-1)),
              "Curved layers require nonoverlapping contiguous normal intervals")
        check(shape["sigma"] in (-1, 0, 1), "Signed curvature mode")

    def coordinates(self, points):
        x, y, z = ((np.asarray(points).reshape(-1, 3)-self.origin) @ self.frame).T
        x = x.copy()
        if self.shape["sigma"] == 0:
            s, u = y.copy(), z.copy()
        else:
            r, k = self.shape["radius_A"], self.shape["sigma"]
            s = r * np.arctan2(y, r+k*z)
            u = k * (np.hypot(y, r+k*z)-r)
        for values, bounds in ((x, (0, self.g["extrusion_X_A"])),
                               (s, (-self.g["reference_arc_length_A"]/2, self.g["reference_arc_length_A"]/2)),
                               (u, sorted({v for bounds in self.g["normal_bounds_A"].values() for v in bounds}))):
            for bound in bounds:
                values[np.abs(values-bound) <= self.g["boundary_snap_A"]] = bound
        return x, s, u

    def membership(self, points):
        x, s, u = self.coordinates(points)
        common = ((x >= 0) & (x < self.g["extrusion_X_A"]) & (s >= -self.g["reference_arc_length_A"]/2)
                  & (s < self.g["reference_arc_length_A"]/2))
        return {m: common & (u >= lo) & (u < hi) for m, (lo, hi) in self.g["normal_bounds_A"].items()}

    def bounds(self, material):
        lo, hi = self.g["normal_bounds_A"][material]
        half = self.g["reference_arc_length_A"]/2
        if self.shape["sigma"] == 0:
            box = np.array([[0, self.g["extrusion_X_A"]], [-half, half], [lo, hi]])
        else:
            r, k = self.shape["radius_A"], self.shape["sigma"]
            angle = half/r
            check(0 < angle < math.pi/2 and min(r+k*lo, r+k*hi) > 0, "Regular signed circular layer domain required")
            yz = np.array([(rr*math.sin(t), k*(rr*math.cos(t)-r)) for rr in (r+k*lo, r+k*hi) for t in (-angle, 0, angle)])
            box = np.array([[0, self.g["extrusion_X_A"]], [yz[:, 0].min(), yz[:, 0].max()], [yz[:, 1].min(), yz[:, 1].max()]])
        corners = np.asarray(list(itertools.product(*box))) @ self.frame.T + self.origin
        return np.column_stack((corners.min(axis=0), corners.max(axis=0)))


class CSGRegions:
    """Use the repository's existing analytic CSG membership, never a mesh."""
    def __init__(self, scene, material_region_ids, *, guard_A, boundary_direction_world, cell_origin_A, condition_max=1e8):
        import csg_atom_mapping as mapper
        self.mapper, self.scene = mapper, scene
        check(not any(scene["cell"]["pbc"]), "Current CSG adapter requires finite FFF domains")
        self.regions = {n["id"]: n for n in scene["nodes"] if n["kind"] == "region"}
        self.mapping = material_region_ids
        self.materials = list(material_region_ids)
        self.world = mapper.node_world_matrices(scene, condition_max)
        self.cell_origin = np.asarray(cell_origin_A, dtype=float)
        self.cell_vectors = np.asarray(scene["cell"]["vectors_A"], dtype=float)
        self.guard, self.direction = guard_A, np.asarray(boundary_direction_world, dtype=float)
        check(self.direction.shape == (3,) and np.isfinite(self.direction).all() and np.linalg.norm(self.direction) > 0,
              "Explicit CSG directional boundary convention required")
        self.direction /= np.linalg.norm(self.direction)

    def membership(self, points):
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        in_cell = self.mapper.cell_contains(p, self.cell_origin, self.cell_vectors)
        result = {}
        for m, ids in self.mapping.items():
            inside = np.zeros(len(p), dtype=bool)
            for region_id in ids:
                states, _, _ = self.mapper.evaluate_geometry(self.regions[region_id]["geometry"], p,
                    self.world[region_id], self.guard, self.direction)
                check(not np.any(states == 0), f"Unresolved CSG boundary in {region_id}")
                inside |= states == 1
            result[m] = inside & in_cell
        return result

    def bounds(self, material):
        boxes = [self.mapper.transform_aabb(self.mapper.geometry_local_aabb(self.regions[r]["geometry"]), self.world[r])
                 for r in self.mapping[material]]
        return np.column_stack((np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)))


def readback_source_slots(source, *, material, saved_atoms, lineage_rows,
                          position_of, regions_at, complete_domain_population):
    """Read one material's source slots on saved atoms without construction.

    The caller binds complete_domain_population to the same source, placement,
    CAD and complete raw-lineage evidence. Saved IDs/xyz are never regenerated.
    This is source accounting, not a quality screen or reconstructed model.
    Other materials' slots and new cross-material contacts remain unspecified.
    """
    finite = finite_source_neighborhoods(source, material=material,
        lineage_rows=lineage_rows, position_of=position_of, regions_at=regions_at,
        complete_domain_population=complete_domain_population)
    atoms = {a["id"]: a for a in saved_atoms if a["material"] == material}
    check(len(atoms) == sum(a["material"] == material for a in saved_atoms), "Distinct saved material atom IDs required")
    check(set(atoms) == {h["id"] for h in finite["hosts"]}, "Saved material and retained lineage populations differ")
    basis_rows = {b: i+1 for i, b in enumerate(source["basis_ids"])}
    enriched = []
    for host in finite["hosts"]:
        atom = atoms[host["id"]]
        check(atom["parent_raw_id"] == host["raw_id"] and atom["species"] == host["species"],
              "Saved atom identity differs from source lineage")
        item = deepcopy(atom); key = host["source_key"]
        item.update(source_id=key[1], basis_id=key[2], basis_row=basis_rows[key[2]],
                    tile=list(key[3:]), source_key=list(key))
        enriched.append(item)
    return {**finite, "atoms": enriched, "material_scope": material,
            "readback_only": True, "quality_eligibility_assessed": False,
            "constructor_calls": 0, "optimizer_calls": 0, "engine_calls": 0}


def construct_candidate(sources, transforms, phases, domain, *, max_enumerated_sites, max_atoms,
                        enumeration_trace=None):
    """Enumerate every eligible source identity; preserve all coordinates."""
    atoms, enumeration = [], 0
    for material, source in sources.items():
        cell, basis = np.asarray(source["cell_columns_A"]), np.asarray(source["basis_cartesian_A"])
        f = np.asarray(transforms.get(material, np.eye(3)), dtype=float)
        phi = np.asarray(phases.get(material, [0, 0, 0]), dtype=float)
        check(f.shape == (3, 3) and np.isfinite(f).all() and np.linalg.det(f) > 0, "Proper placement transform required")
        check(phi.shape == (3,) and np.isfinite(phi).all(), "Finite fractional placement phase required")
        corners = np.asarray(list(itertools.product(*domain.bounds(material))))
        effective = f @ cell
        for row, base in enumerate(basis):
            offset = f @ (base + cell @ phi)
            fraction = (corners-offset) @ np.linalg.inv(effective).T
            low, high = np.floor(fraction.min(axis=0)).astype(int)-1, np.ceil(fraction.max(axis=0)).astype(int)+1
            estimate = math.prod(int(b-a+1) for a, b in zip(low, high))
            enumeration += estimate
            check(enumeration <= max_enumerated_sites, "Complete enumeration exceeds declared candidate budget")
            if enumeration_trace is not None:
                enumeration_trace.append(dict(material=material, source_id=source["source_id"],
                    basis_id=source["basis_ids"][row], basis_row=row+1,
                    tile_min=low.tolist(), tile_max=high.tolist(), enumerated_sites=estimate))
            tiles = np.asarray(list(itertools.product(*(range(int(a), int(b)+1) for a, b in zip(low, high)))), dtype=int)
            points = (base + tiles @ cell.T + cell @ phi) @ f.T
            memberships = domain.membership(points)
            check(material in memberships, "Placement material absent from domain")
            check(not np.any(sum(v.astype(int) for v in memberships.values()) > 1), "Overlapping material ownership requires an explicit resolved domain adapter")
            for tile, p in zip(tiles[memberships[material]], points[memberships[material]]):
                key = [material, source["source_id"], source["basis_ids"][row], *map(int, tile)]
                atoms.append({"id": len(atoms)+1, "material": material, "species": source["basis_species"][row],
                              "source_id": source["source_id"], "basis_id": source["basis_ids"][row], "basis_row": row+1,
                              "tile": tile.tolist(), "source_key": key, "xyz_A": p.tolist()})
                check(len(atoms) <= max_atoms, "Constructed candidate exceeds declared atom budget")
    check(atoms and all(any(a["material"] == m for a in atoms) for m in sources), "Each material must contain atoms")
    lookup = {tuple(a["source_key"]): a["id"] for a in atoms}
    check(len(lookup) == len(atoms), "Source identity collision")
    slots = {}
    basis_indices = {m: {b: i for i, b in enumerate(s["basis_ids"])} for m, s in sources.items()}
    for a in atoms:
        material = a["material"]
        source, f, phi = sources[material], np.asarray(transforms.get(material, np.eye(3))), np.asarray(phases.get(material, [0, 0, 0]))
        cell, basis = np.asarray(source["cell_columns_A"]), np.asarray(source["basis_cartesian_A"])
        basis_index = basis_indices[material]
        def position_of(target_basis, target_tile):
            # Preserve the original constructor's operation order and floats.
            p = f @ (basis[basis_index[target_basis]] + cell @ np.asarray(target_tile) + cell @ phi)
            return p
        def regions_at(p):
            membership = domain.membership([p])
            return [m for m, mask in membership.items() if mask[0]]
        slots[a["id"]] = source_slot_records(source, material=material,
            basis_row=a["basis_row"], tile=a["tile"], position_of=position_of,
            regions_at=regions_at, present_id_for_key=lambda key: lookup.get(tuple(key)))
    return atoms, slots, {"enumerated_sites": enumeration, "atoms": len(atoms),
                         "construction_mode": "global_source_affine_then_analytic_CAD_clip", "periodicity": [False]*3}


def _convex_bend_map(points, radius):
    """Map raw (x,s,u) points; snapping belongs only to CAD membership."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    theta, radial = points[:, 1]/radius, radius+points[:, 2]
    check(np.isfinite(points).all() and np.all(radial > 0) and np.all(abs(theta) < math.pi),
          "Every bend atom and ghost must lie on the positive-radius principal inverse sheet")
    sine, cosine, stretch = np.sin(theta), np.cos(theta), radial/radius
    mapped = np.column_stack((points[:, 0], radial*sine, radial*cosine-radius))
    jacobian = np.zeros((len(points), 3, 3))
    jacobian[:, 0, 0] = 1.
    jacobian[:, 1, 1], jacobian[:, 2, 1] = stretch*cosine, -stretch*sine
    jacobian[:, 1, 2], jacobian[:, 2, 2] = sine, cosine
    inverse = np.column_stack((mapped[:, 0], radius*np.arctan2(mapped[:, 1], radius+mapped[:, 2]),
                               np.hypot(mapped[:, 1], radius+mapped[:, 2])-radius))
    return mapped, jacobian, inverse, radial, theta


def construct_coherent_convex_bend(sources, transforms, phases, domain, *,
                                  max_enumerated_sites, max_atoms, surface_planes=None):
    """One fresh straight crop followed by the prescribed atom-and-ghost map."""
    check(isinstance(domain, CurvedLayers) and domain.shape["sigma"] == 1,
          "Coherent convex bend requires convex curved_layers")
    check(set(sources) == {"Si", "SiGe"} and set(domain.g["normal_bounds_A"]) == set(sources)
          and all(set(s["basis_species"]) <= {"Si", "Ge"} for s in sources.values()),
          "Coherent convex bend is scoped to Si/SiGe sources")
    check(np.array_equal(domain.frame, np.eye(3)) and np.array_equal(domain.origin, [0, 0, 0])
          and domain.g.get("pbc") == [False]*3,
          "Coherent convex bend requires an explicit identity-frame zero-origin FFF domain")
    radius = float(domain.shape["radius_A"])
    check(math.isfinite(radius) and radius > 0 and domain.g["extrusion_X_A"] > 0,
          "Positive finite bend radius and extrusion required")
    check(domain.g["normal_bounds_A"]["Si"][1] == domain.g["normal_bounds_A"]["SiGe"][0],
          "Coherent convex bend requires Si below SiGe with one shared interface")
    target_bounds = {m: domain.bounds(m).tolist() for m in sources}
    straight = CurvedLayers(deepcopy(domain.g), {**domain.shape, "sigma": 0})
    atoms, slots, construction = construct_candidate(sources, transforms, phases, straight,
        max_enumerated_sites=max_enumerated_sites, max_atoms=max_atoms)
    check(all(len(slots[a["id"]]) == 4 for a in atoms), "Coherent bend requires four original source slots per host")
    points = np.asarray([a["xyz_A"] for a in atoms])
    ghosts = [(a["id"], k, s) for a in atoms for k, s in enumerate(slots[a["id"]])]
    ghost_points = np.asarray([s["position_A"] for _, _, s in ghosts])
    mapped, jac, inverse, radial, theta = _convex_bend_map(points, radius)
    ghost_mapped, ghost_jac, ghost_inverse, ghost_radial, ghost_theta = _convex_bend_map(ghost_points, radius)
    atom_membership, ghost_membership = domain.membership(mapped), domain.membership(ghost_mapped)
    pre_membership = straight.membership(points)
    by_id = {a["id"]: k for k, a in enumerate(atoms)}
    lookup = {tuple(a["source_key"]): a["id"] for a in atoms}
    native = set(); ghost_measurements = []; ghost_changes = []; strict_ghost_changes = []

    def raw_membership(point):
        x, s, u = point; half = domain.g["reference_arc_length_A"]/2
        common = 0 <= x < domain.g["extrusion_X_A"] and -half <= s < half
        return [m for m, (lo, hi) in domain.g["normal_bounds_A"].items() if common and lo <= u < hi]

    def pair_measurement(first, second, current_first, current_second, host_jac, material):
        delta, current = second-first, current_second-current_first
        source_delta = np.linalg.solve(np.asarray(transforms.get(material, np.eye(3))), delta)
        source_length, pre_length, mapped_length = np.linalg.norm(source_delta), np.linalg.norm(delta), np.linalg.norm(current)
        check(source_length > 0 and pre_length > 0, "Nonzero finite bend source pair required")
        exact = delta[0]**2+delta[2]**2+4*(radius+first[2])*(radius+second[2])*math.sin(delta[1]/(2*radius))**2
        return {"source_POSCAR_length_A": float(source_length), "prebend_length_A": float(pre_length),
                "mapped_length_A": float(mapped_length), "prebend_to_source_ratio": float(pre_length/source_length),
                "mapped_to_source_ratio": float(mapped_length/source_length), "mapped_to_prebend_ratio": float(mapped_length/pre_length),
                "finite_chord_squared_A2": float(exact), "finite_identity_residual_A2": float(current@current-exact),
                "host_J_prediction_squared_A2": float(np.linalg.norm(host_jac@delta)**2),
                "finite_minus_host_J_squared_A2": float(current@current-np.linalg.norm(host_jac@delta)**2)}

    for k, atom in enumerate(atoms):
        check(atom_membership[atom["material"]][k], "Mapped retained atom loses its original CAD ownership")
        atom["prebend_xyz_A"] = atom["xyz_A"]
        atom["prebend_inside_regions"] = [m for m, mask in pre_membership.items() if mask[k]]
        atom["xyz_A"] = mapped[k].tolist()
        atom["bend_geometry"] = {"raw_inverse_A": inverse[k].tolist(), "Jacobian": jac[k].tolist(),
                                  "determinant": float(radial[k]/radius), "strict_unsnapped_inside_regions": raw_membership(inverse[k])}
    for k, (host, slot_index, slot) in enumerate(ghosts):
        h = by_id[host]; present = slot["present_id"]
        if present is not None:
            check(lookup.get(tuple(slot["neighbor_key"])) == present
                  and np.linalg.norm(ghost_mapped[k]-mapped[by_id[present]]) <= 1e-9,
                  "Mapped present ghost must match its unchanged retained source key and coordinate")
            native.add(tuple(sorted((host, present))))
        old_inside = list(slot["inside_regions"])
        inside = [m for m, mask in ghost_membership.items() if mask[k]]
        raw_inside = raw_membership(ghost_inverse[k])
        if inside != old_inside: ghost_changes.append({"host_atom_id": host, "source_slot_zero_based": slot_index})
        if raw_inside != old_inside: strict_ghost_changes.append({"host_atom_id": host, "source_slot_zero_based": slot_index})
        slot["prebend_position_A"], slot["prebend_inside_regions"] = slot["position_A"], old_inside
        slot["position_A"], slot["inside_regions"] = ghost_mapped[k].tolist(), inside
        slot["bend_geometry"] = {"raw_inverse_A": ghost_inverse[k].tolist(), "Jacobian": ghost_jac[k].tolist(),
                                  "determinant": float(ghost_radial[k]/radius), "strict_unsnapped_inside_regions": raw_inside}
        ghost_measurements.append(pair_measurement(points[h], ghost_points[k], mapped[h], ghost_mapped[k], jac[h], atoms[h]["material"]))
    native_rows = [{"atom_ids": [i, j], **pair_measurement(points[by_id[i]], points[by_id[j]], mapped[by_id[i]],
                   mapped[by_id[j]], jac[by_id[i]], atoms[by_id[i]]["material"])} for i, j in sorted(native)]

    def pair_summary(rows):
        if not rows: return {"count": 0}
        ranges = {key: [min(row[key] for row in rows), max(row[key] for row in rows)] for key in
                  ("source_POSCAR_length_A", "prebend_length_A", "mapped_length_A", "prebend_to_source_ratio", "mapped_to_source_ratio", "mapped_to_prebend_ratio")}
        return {"count": len(rows), **ranges,
                "maximum_finite_identity_residual_A2": max(abs(row["finite_identity_residual_A2"]) for row in rows),
                "maximum_finite_minus_host_J_squared_A2": max(abs(row["finite_minus_host_J_squared_A2"]) for row in rows)}

    plane_diagnostics = {}
    if surface_planes is not None:
        check(set(surface_planes) == set(sources), "Explicit bend Miller diagnostics require both materials")
        for material, specification in surface_planes.items():
            miller = np.asarray(specification["miller"], dtype=float)
            check(miller.shape == (3,) and np.isfinite(miller).all() and np.any(miller)
                  and np.array_equal(miller, np.rint(miller)), "Explicit nonzero integer Miller diagnostic required")
            placed = np.linalg.solve((np.asarray(transforms.get(material, np.eye(3)))@np.asarray(sources[material]["cell_columns_A"])).T, miller)
            placed /= np.linalg.norm(placed)
            diagnostics = {"declared_miller": miller.astype(int).tolist(), "placed_reference_normal": placed.tolist()}
            for label, indexes, coordinates, jacobians in (
                    ("atoms", [k for k, a in enumerate(atoms) if a["material"] == material], mapped, jac),
                    ("ghosts", [k for k, (h, _, _) in enumerate(ghosts) if atoms[by_id[h]]["material"] == material], ghost_mapped, ghost_jac)):
                rhs = np.broadcast_to(placed, (len(indexes), 3))[:, :, None]
                normals = np.linalg.solve(jacobians[indexes].transpose(0, 2, 1), rhs)[:, :, 0]
                normals /= np.linalg.norm(normals, axis=1)[:, None]
                q = coordinates[indexes]; r = np.hypot(q[:, 1], radius+q[:, 2])
                cad = np.column_stack((np.zeros(len(q)), q[:, 1]/r, (radius+q[:, 2])/r))
                diagnostics[label] = {"count": len(indexes),
                    "maximum_mapped_normal_to_CAD_angle_degrees": float(np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", normals, cad), -1., 1.))).max()),
                    "maximum_unbent_normal_to_CAD_angle_degrees_at_bent_positions": float(np.degrees(np.arccos(np.clip(cad@placed, -1., 1.))).max())}
            plane_diagnostics[material] = diagnostics
    construction.update(construction_mode="coherent_convex_circular_bend", geometry=deepcopy(domain.g),
        CAD_shape=deepcopy(domain.shape), bounds_A=target_bounds,
        straight_preimage={"geometry": deepcopy(straight.g), "CAD_shape": deepcopy(straight.shape),
                           "bounds_A": {m: straight.bounds(m).tolist() for m in sources}}, qualified=False,
        bend_geometry={"map": "Phi(x,s,u)=(x,(R+u)sin(s/R),(R+u)cos(s/R)-R)", "radius_A": radius,
            "reference_surface": "u=0; prescribed geometry, not stress-derived neutral surface",
            "source_ghost_slot_count": len(ghosts), "finite_native_pair_count": len(native_rows),
            "native_pair_measurements": native_rows, "native_pair_summary": pair_summary(native_rows),
            "source_ghost_pair_summary": pair_summary(ghost_measurements),
            "maximum_atom_raw_inverse_error_A": float(abs(inverse-points).max()),
            "maximum_ghost_raw_inverse_error_A": float(abs(ghost_inverse-ghost_points).max()),
            "atom_determinant_range": [float(radial.min()/radius), float(radial.max()/radius)],
            "ghost_determinant_range": [float(ghost_radial.min()/radius), float(ghost_radial.max()/radius)],
            "atom_theta_range_radians": [float(theta.min()), float(theta.max())],
            "ghost_theta_range_radians": [float(ghost_theta.min()), float(ghost_theta.max())],
            "ghost_snapped_membership_changes": ghost_changes, "ghost_strict_unsnapped_membership_changes": strict_ghost_changes,
            "Miller_diagnostics": plane_diagnostics,
            "limits": "One unchanged straight-preimage inventory and all source ghosts; no affine-clip inventory comparison, selected graph, legacy reconstruction or physical qualification. Finite chords differ from host-J tangent predictions; Miller covectors are explicit geometric diagnostics, not chemical primitive periods or periodic closure. Snap applies only to membership."})
    return atoms, slots, construction


def matched_variants(sources, settings):
    """Enumerate all proper surface matches and embed the map in an explicit frame."""
    film, substrate = settings["film"], settings["substrate"]
    frame = np.asarray(settings["frame_columns"], dtype=float)
    check(np.allclose(frame.T @ frame, np.eye(3), atol=1e-12, rtol=0) and np.linalg.det(frame) > 0, "Proper matching frame")
    bases = {}
    plane_settings = settings.get("surface_planes")
    native_columns, rotations, plane_witnesses = {}, {}, {}
    if plane_settings is not None:
        from crystal_surface_plane import build_surface_plane
        check(set(plane_settings) == {film, substrate}, "Declare a Miller plane for both matched materials")
        for m in (film, substrate):
            specification = plane_settings[m]
            witness = build_surface_plane(sources[m], specification["miller"],
                target_frame_columns=frame,
                native_inplane_direction=specification.get("roll_direction"))
            plane_witnesses[m] = witness
            native_columns[m] = np.asarray(witness["nativechemicalsurface_columns_A"], dtype=float)
            rotations[m] = np.asarray(witness["rotation_native_to_world"], dtype=float)
    for m in (film, substrate):
        columns = native_columns[m] if plane_settings is not None else np.asarray(settings["surface_columns_A"][m], dtype=float)
        check(columns.shape == (3, 2), "Two declared chemical surface translations required")
        cell, basis = np.asarray(sources[m]["cell_columns_A"]), np.asarray(sources[m]["basis_cartesian_A"])
        fraction = basis @ np.linalg.inv(cell).T
        sp = np.asarray(sources[m]["basis_species"])
        for t in columns.T:
            shifted = fraction + np.linalg.solve(cell, t)
            for row, p in enumerate(shifted):
                delta = fraction-p
                delta -= np.rint(delta)
                check(np.count_nonzero((np.max(abs(delta), axis=1) <= 1e-10) & (sp == sp[row])) == 1,
                      f"Surface translation fails chemical motif preservation for {m}")
        local = frame.T @ rotations[m] @ columns if plane_settings is not None else frame.T @ columns
        check(np.max(abs(local[2])) <= 1e-10, "Surface vectors must lie in declared matching plane")
        bases[m] = local[:2]
    result = search_surface_matches(bases[film], bases[substrate], **settings["search"],
        source_metadata={m: sources[m]["source_id"] for m in (film, substrate)})
    if plane_settings is not None:
        result["surface_plane_witnesses"] = plane_witnesses
        result["construction_transform_order"] = {
            film: "world_matching_deformation @ rotation_native_to_world",
            substrate: "rotation_native_to_world"}
    variants = []
    for i, record in enumerate(result["records"]):
        if not record["hard_pass"]:
            continue
        local = np.eye(3)
        local[:2, :2] = record["deformation_2x2"]
        f = frame @ local @ frame.T
        if plane_settings is None:
            check(np.max(abs(f @ np.asarray(settings["surface_columns_A"][film]) @ record["film_matrix"] -
                             np.asarray(settings["surface_columns_A"][substrate]) @ record["substrate_matrix"])) <= 1e-9,
                  "Surface correspondence failed three-dimensional affine closure")
            variants.append({"id": f"match-{i:04d}", "transforms": {film: f.tolist()}, "matching_record_index": i})
        else:
            placed = {film: f @ rotations[film], substrate: rotations[substrate]}
            residual = np.max(abs(placed[film] @ native_columns[film] @ record["film_matrix"] -
                                  placed[substrate] @ native_columns[substrate] @ record["substrate_matrix"]))
            check(residual <= 1e-9, "Miller-plane surface correspondence failed three-dimensional affine closure")
            variants.append({"id": f"match-{i:04d}", "transforms": {m: placed[m].tolist() for m in (film, substrate)},
                "matching_record_index": i, "surface_planes": {m: plane_settings[m] for m in (film, substrate)},
                "affine_closure_residual_A": float(residual)})
    return result, variants


def extxyz(atoms, padding_A=6):
    xyz = np.asarray([a["xyz_A"] for a in atoms])
    origin, lengths = xyz.min(axis=0)-padding_A, np.ptp(xyz, axis=0)+2*padding_A
    header = 'Lattice="'+' '.join(format(v, '.17g') for v in np.diag(lengths).flat)+'" Origin="'+ ' '.join(format(v, '.17g') for v in origin)+'" Properties=species:S:1:pos:R:3:material:S:1:id:I:1:basis_row:I:1:tx:I:1:ty:I:1:tz:I:1 pbc="F F F"'
    lines = [str(len(atoms)), header]
    lines += [' '.join([a["species"], *(format(v, '.17g') for v in a["xyz_A"]), a["material"], str(a["id"]),
                       str(a["basis_row"]), *(str(v) for v in a["tile"])]) for a in atoms]
    return '\n'.join(lines)+'\n'


def config_from_poscar_recipe(recipe, base_dir):
    """Resolve declared POSCARs and one fixed surface relation, without a search.

    This opt-in reuses the source-recipe fields. Serialized phases are unchanged;
    no cached atoms, transforms, target graph or optimizer seed is accepted here.
    """
    from crystal_surface_plane import build_surface_plane
    from surface_lattice_match import deformation_metrics, determinant_int, relation_key
    check(not any(k in recipe for k in ("sources", "placement_variants", "matching")),
          "POSCAR recipe requires fresh sources and fixed correspondence")
    base_dir = Path(base_dir)
    sources = {}
    for material, record in recipe["materials"].items():
        path = base_dir / record["poscar"]
        if "sha256" in record:
            check(hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"],
                  "Declared POSCAR hash differs: " + material)
        sources[material] = read_poscar(path, record["source_id"], record["shell_cutoff_A"],
                                        record.get("allowed_species_pairs"))
    declared = recipe["selected_surface_correspondence"]
    frame = np.asarray(declared["frame_columns"], dtype=float)
    witnesses, local = {}, {}
    for material, specification in declared["surface_planes"].items():
        witness = build_surface_plane(sources[material], specification["miller"],
            target_frame_columns=frame, native_inplane_direction=specification["roll_direction"])
        witnesses[material] = witness
        local[material] = (frame.T @ np.asarray(witness["rotation_native_to_world"]) @
                          np.asarray(witness["nativechemicalsurface_columns_A"]))[:2]
    film, substrate = declared["film"], declared["substrate"]
    check(set(sources) == set(witnesses) == {film, substrate},
          "Fixed correspondence requires the declared two source planes")
    fm, sm = np.asarray(declared["film_matrix"]), np.asarray(declared["substrate_matrix"])
    check(np.array_equal(fm, np.rint(fm)) and np.array_equal(sm, np.rint(sm)),
          "Integer correspondence required")
    film_index, substrate_index = determinant_int(fm), determinant_int(sm)
    check(0 < film_index <= declared["max_film_index"] and
          0 < substrate_index <= declared["max_substrate_index"], "Correspondence index outside declared domain")
    exact_relation = relation_key(fm, sm)
    check(exact_relation == tuple(tuple(v) for v in declared["exact_relation_key"]),
          "Fixed integer relation changed")
    deformation = (local[substrate] @ sm) @ np.linalg.inv(local[film] @ fm)
    metrics = deformation_metrics(deformation)
    check(metrics["maximum_absolute_principal_strain"] <= declared["max_principal_strain"] and
          metrics["stretch_shear"] <= declared["max_stretch_shear"] and
          abs(metrics["twist_deg"]) <= declared["max_twist_deg"],
          "Fixed relation fails declared matching limits")
    world = np.eye(3); world[:2, :2] = deformation
    world = frame @ world @ frame.T
    transforms = {film: world @ np.asarray(witnesses[film]["rotation_native_to_world"]),
                  substrate: np.asarray(witnesses[substrate]["rotation_native_to_world"])}
    closure = (transforms[film] @ np.asarray(witnesses[film]["nativechemicalsurface_columns_A"]) @ fm -
               transforms[substrate] @ np.asarray(witnesses[substrate]["nativechemicalsurface_columns_A"]) @ sm)
    error = float(np.max(abs(closure)))
    check(error <= 1e-9, "Fresh fixed-relation three-dimensional closure failed")
    config = {key: deepcopy(recipe[key]) for key in ("domains", "phase_assignments", "quality", "budget")}
    config["sources"] = sources
    config["placement_variants"] = [{"id": declared.get("id", "fixed-surface-correspondence"),
        "transforms": {material: value.tolist() for material, value in transforms.items()},
        "surface_planes": deepcopy(declared["surface_planes"]),
        "fixed_correspondence": {"film_index": film_index, "substrate_index": substrate_index,
            "exact_relation_key": exact_relation, "affine_closure_residual_A": error},
        "source_plane_witnesses": witnesses, "deformation_metrics": metrics}]
    if "reconstruction" in recipe:
        config["reconstruction"] = deepcopy(recipe["reconstruction"])
    return config


def qualify_truebend_readback(source_path, domain, quality, reconstructed, budget):
    """Admit only an independently checked, serialized formal endpoint."""
    from junction_endpoint_readback import audit
    result = deepcopy(reconstructed)
    root = Path(result["final_model_path"]).parent if "final_model_path" in result else None
    result["geometry_clear"] = False
    result["independent_endpoint_calls"] = 0
    if root is None:
        return result
    formal = root / "embedding" / "optimizer-return.json"
    independent = None
    if formal.exists():
        try:
            # Both slot maps must undergo the same JSON key conversion.
            source = json.loads(Path(source_path).read_text())
            endpoint = json.loads(Path(result["final_model_path"]).read_text())
            raw = json.loads(formal.read_text())
            write_json(root / "independent-started.json", {"independent_endpoint_calls": 1})
            result["independent_endpoint_calls"] = 1
            independent = audit(source, endpoint, domain, quality, raw,
                                time.process_time() + budget["independent_CPU_seconds"])
            write_json(root / "independent-endpoint.json", independent)
            result["independent_readback"] = {"status": independent["status"], "passed": independent["passed"],
                "counts": independent["counts"], "raw_path": str((root / "independent-endpoint.json").resolve())}
        except Exception as exc:
            failure = {"type": type(exc).__name__, "message": str(exc)}
            write_json(root / "independent-endpoint-exception.json", failure)
            result["independent_exception"] = failure
    admitted = bool(result.get("formal_solver_success") and result.get("producer_geometry_clear") and
                    independent and independent["passed"] and "independent_exception" not in result)
    result.update(status="TRUEBEND_INDEPENDENT_GEOMETRIC_ENDPOINT" if admitted else "TRUEBEND_LOCAL_ATTEMPT_NOT_QUALIFIED",
                  geometry_clear=admitted, independent_readback_required=not admitted,
                  physical_acceptance="NOT_ASSESSED")
    write_json(root / "public-admission.json", result)
    return result


def run_pipeline(config, output):
    """Public finite construction entry: explicit sources, domains and placements."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    sources, variants = config["sources"], list(config.get("placement_variants", []))
    matches = None
    if config.get("matching"):
        matches, matched = matched_variants(sources, config["matching"])
        variants.extend(matched)
    check(variants, "No placements satisfy the declared matching limits")
    domains = config["domains"]
    phases = config["phase_assignments"]
    for name, records in (("placement", variants), ("domain", domains), ("phase", phases)):
        ids = [record["id"] for record in records]
        check(ids and len(set(ids)) == len(ids), f"Unique nonempty {name} IDs required")
        check(all(isinstance(i, str) and i and all(c.isalnum() or c in "-_" for c in i) for i in ids),
              f"Plain {name} IDs required for output paths")
    total = len(variants)*len(domains)*len(phases)
    check(total <= config["budget"]["max_cases"], f"Complete candidate product {total} exceeds declared case budget")
    write_json(output/"config.json", config)
    results = []
    for variant, domain_spec, phase in itertools.product(variants, domains, phases):
        cid = f"{variant['id']}_{domain_spec['id']}_{phase['id']}"
        if domain_spec["kind"] == "curved_layers":
            domain = CurvedLayers(domain_spec["geometry"], domain_spec["shape"])
        elif domain_spec["kind"] == "csg":
            domain = CSGRegions(domain_spec["scene"], domain_spec["material_region_ids"], **domain_spec["numeric"])
        else:
            raise ValueError("Unknown analytic domain adapter")
        mode = domain_spec.get("construction_mode", "global_source_affine_then_analytic_CAD_clip")
        check(mode in ("global_source_affine_then_analytic_CAD_clip", "coherent_convex_circular_bend"),
              "Unsupported explicit construction_mode")
        bent = mode == "coherent_convex_circular_bend"
        kwargs = {"max_enumerated_sites": config["budget"]["max_enumerated_sites_per_case"],
                  "max_atoms": config["budget"]["max_atoms_per_case"]}
        if bent:
            atoms, slots, construction = construct_coherent_convex_bend(sources, variant.get("transforms", {}),
                phase["phases"], domain, surface_planes=variant.get("surface_planes"), **kwargs)
        else:
            atoms, slots, construction = construct_candidate(sources, variant.get("transforms", {}), phase["phases"], domain, **kwargs)
        quality = screen_candidate(atoms, slots, **config["quality"])
        if bent:
            by_id = {a["id"]: a for a in atoms}
            native = {tuple(sorted((a["id"], s["present_id"]))) for a in atoms for s in slots[a["id"]] if s["present_id"] is not None}
            for edge in quality["graph"]["edges"]:
                i, j = edge["atom_ids"]
                edge["source_relation"] = ("reference_native" if tuple(sorted((i, j))) in native else
                    "same_material_nonnative" if by_id[i]["material"] == by_id[j]["material"] else "cross_material")
            quality["graph"]["source_relation_scope"] = "Original source stencil relation; no selected graph or chemical bond qualification"
        path = output/"cases"/cid
        path.mkdir(parents=True)
        raw = extxyz(atoms)
        (path/"raw.extxyz").write_text(raw)
        model = {"case_id": cid, "atoms": atoms, "source_slots": slots,
            "transforms": variant.get("transforms", {}), "phases": phase["phases"], "construction": construction, "quality": quality}
        write_json(path/"model.json", model)
        record = {"case_id": cid, "placement": variant, "domain_id": domain_spec["id"], "phase_assignment": phase,
                        "raw_path": str((path/"raw.extxyz").relative_to(output)),
                        "model_path": str((path/"model.json").relative_to(output)),
                        "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(), "construction": construction,
                        "decision": quality["decision"], "summary": quality["summary"]}
        truebend_repair = (bent and config.get("reconstruction", {}).get("motion", {}).get("truebend_local_repair")
                           == "native_preserving_single_embedding")
        if config.get("reconstruction") and bent and not truebend_repair:
            reconstructed = {"status": "UNSUPPORTED_RECONSTRUCTION_INPUT", "reason": "Legacy reconstruction is unvalidated for coherent_convex_circular_bend",
                "geometry_clear": False, "optimizer_calls": 0, "MILP_calls": 0, "engine_calls": 0}
            write_json(path/"reconstruction-unsupported.json", reconstructed)
            record["reconstruction"], record["source_decision"] = reconstructed, quality["decision"]
        elif config.get("reconstruction"):
            from junction_reconstruction import prepare_problem, reconstruct_candidate
            settings = config["reconstruction"]
            # Unsupported scientific scope is a recorded outcome. Exceptions
            # during an actual solve remain visible, with its raw stage outputs.
            try:
                prepare_problem(model, domain_spec, config["quality"], settings["motion"])
            except ValueError as exc:
                reconstructed = {"status": "UNSUPPORTED_RECONSTRUCTION_INPUT", "reason": str(exc),
                    "geometry_clear": False, "optimizer_calls": 0, "MILP_calls": 0, "engine_calls": 0}
                write_json(path/"reconstruction-unsupported.json", reconstructed)
            else:
                reconstructed = reconstruct_candidate(model, domain_spec, config["quality"], settings["motion"],
                    path/"reconstruction", settings["budget"])
            if truebend_repair:
                reconstructed = qualify_truebend_readback(path/"model.json", domain_spec, config["quality"],
                                                           reconstructed, settings["budget"])
            record["reconstruction"] = reconstructed
            record["source_decision"] = quality["decision"]
            if reconstructed.get("geometry_clear"):
                final = json.loads(Path(reconstructed["final_model_path"]).read_text())
                final_raw = extxyz(final["atoms"])
                (path/"reconstructed.extxyz").write_text(final_raw)
                record.update(decision=final["quality"]["decision"], summary=final["quality"]["summary"],
                    selected_model_path=str(Path(reconstructed["final_model_path"]).relative_to(output)),
                    selected_raw_path=str((path/"reconstructed.extxyz").relative_to(output)),
                    selected_raw_sha256=hashlib.sha256(final_raw.encode()).hexdigest())
            else:
                record["decision"] = reconstructed["status"]
        results.append(record)
    result = {"status": "COMPLETE_DECLARED_CANDIDATE_PRODUCT", "cases": results, "matching": matches,
              "case_count": total, "decision_counts": dict(Counter(c["decision"] for c in results)),
              "elapsed_seconds": time.monotonic()-start, "engine_calls": 0,
              "coordinate_postprocessing": sum(c.get("reconstruction", {}).get("optimizer_calls", 0) for c in results),
              "limits": ["Only declared finite domains and phase/placement product.",
                         "Optional reconstruction covers identity-frame planar or signed-circular Si/SiGe tetrahedral sources only.",
                         "Eligibility covers declared geometric rules, not physical stability or guaranteed engine convergence."]}
    write_json(output/"results.json", result)
    return result


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if "materials" in config and "selected_surface_correspondence" in config:
        config = config_from_poscar_recipe(config, args.config.resolve().parent)
    result = run_pipeline(config, args.output)
    print(json.dumps({k: result[k] for k in ("status", "case_count", "decision_counts", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
