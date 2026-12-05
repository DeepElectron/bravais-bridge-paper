"""Prescribed signed-circular bending of explicit, variable-degree material sources.

This source constructor maps a fresh straight inventory and every source
ghost. It selects no new contacts and performs no quality, reconstruction,
interaction-engine or physical-admission step. Cells use column vectors.
"""
from collections import Counter
from copy import deepcopy
import math
import hashlib
import json

import numpy as np

try:
    from .junction_modeling import CurvedLayers, construct_candidate, _convex_bend_map, check
except ImportError:
    from junction_modeling import CurvedLayers, construct_candidate, _convex_bend_map, check


def _signed_circular_bend_map(points, radius, sigma):
    """Map all raw atoms/ghosts on one positive-radius principal sheet."""
    check(sigma in (-1, 1), 'Signed circular source map requires sigma +/-1')
    if sigma == 1:
        return _convex_bend_map(points, radius)
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    theta, radial = points[:, 1]/radius, radius-points[:, 2]
    check(np.isfinite(points).all() and np.all(radial > 0) and np.all(abs(theta) < math.pi),
          'Every bend atom and ghost must lie on the positive-radius principal inverse sheet')
    sine, cosine, stretch = np.sin(theta), np.cos(theta), radial/radius
    mapped = np.column_stack((points[:, 0], radial*sine, -(radial*cosine-radius)))
    jacobian = np.zeros((len(points), 3, 3))
    jacobian[:, 0, 0] = 1.
    jacobian[:, 1, 1], jacobian[:, 2, 1] = stretch*cosine, stretch*sine
    jacobian[:, 1, 2], jacobian[:, 2, 2] = -sine, cosine
    inverse = np.column_stack((mapped[:, 0], radius*np.arctan2(mapped[:, 1], radius-mapped[:, 2]),
                               -(np.hypot(mapped[:, 1], radius-mapped[:, 2])-radius)))
    return mapped, jacobian, inverse, radial, theta


def construct_prescribed_convex_bend(sources, transforms, phases, domain, *,
                                    max_enumerated_sites, max_atoms):
    """Existing sigma=+1 variable-source API, operations and outputs retained."""
    check(list(sources) and isinstance(domain, CurvedLayers) and domain.shape['sigma'] == 1,
          'Prescribed convex bend requires explicit sources and convex CurvedLayers')
    return _construct_prescribed_circular_bend(sources, transforms, phases, domain,
        max_enumerated_sites=max_enumerated_sites, max_atoms=max_atoms)


def construct_prescribed_signed_circular_bend(sources, transforms, phases, domain, *,
        max_enumerated_sites, max_atoms, surface_planes=None):
    """One fresh signed-circular source inventory and every original ghost.

    Surface-plane transport is an optional raw geometric diagnostic, not an
    acceptance threshold, local lattice rotation, new matching search or physics.
    """
    return _construct_prescribed_circular_bend(sources, transforms, phases, domain,
        max_enumerated_sites=max_enumerated_sites, max_atoms=max_atoms,
        surface_planes=surface_planes)


def construct_prescribed_framed_signed_circular_bend(sources, transforms, phases, domain, *,
        max_enumerated_sites, max_atoms, surface_planes=None):
    """Cold native bend in local coordinates, placed in a declared world frame.

    Sources, placement transforms and fractional phases are BEND-LOCAL inputs.
    ``domain.frame`` contains local-to-world columns Q; its origin is world O.
    The prescribed real field is O+Q Phi(Q.T (p-O)), with analytical Jacobian
    Q J Q.T. Numerical Q is accepted at the native-CSG entry's existing
    32*eps proper-rotation tolerance, not as an exactly orthogonal dyadic matrix.
    Every local diagnostic is retained under an explicitly local field. World
    lengths, inverse readback, memberships and normals are measured anew.

    This API constructs once from native sources, never from placed atoms. It
    adds no CSG ownership policy, contact selection, relaxation or physical
    admission. A positive existing membership snap is required: one quarter of
    it is the numerical placement-resolution guard, not a new physical cutoff.
    """
    check(isinstance(domain, CurvedLayers), 'Framed bend requires CurvedLayers')
    q, origin = np.asarray(domain.frame, dtype=float), np.asarray(domain.origin, dtype=float)
    check(q.shape == (3, 3) and origin.shape == (3,) and np.isfinite(q).all()
          and np.isfinite(origin).all() and np.linalg.det(q) > 0
          and np.allclose(q.T@q, np.eye(3), atol=32*np.finfo(float).eps, rtol=0)
          and abs(float(np.linalg.det(q))-1.) <= 32*np.finfo(float).eps,
          'Finite numerically proper rigid frame and finite world origin required')
    snap = float(domain.g['boundary_snap_A'])
    check(math.isfinite(snap) and snap > 0, 'Framed bend requires positive declared membership snap')
    resolution = snap/4
    check(resolution > 0, 'Framed placement resolution underflow')
    check(float(np.max(np.spacing(np.abs(origin)))) <= resolution,
          'World origin cannot resolve the declared placement resolution')
    local_geometry = deepcopy(domain.g)
    local_geometry.update(frame_columns=np.eye(3).tolist(), origin_A=[0., 0., 0.])
    local_domain = CurvedLayers(local_geometry, deepcopy(domain.shape))
    # The existing scientific body and both legacy APIs remain unchanged.
    atoms, slots, construction = construct_prescribed_signed_circular_bend(
        sources, transforms, phases, local_domain,
        max_enumerated_sites=max_enumerated_sites, max_atoms=max_atoms,
        surface_planes=surface_planes)
    local_bend = construction['bend_geometry']
    local_atom = np.asarray([a['xyz_A'] for a in atoms])
    local_pre = np.asarray([a['prebend_xyz_A'] for a in atoms])
    ghosts = [(a['id'], j, s) for a in atoms for j, s in enumerate(slots[a['id']])]
    local_ghost = np.asarray([s['position_A'] for _, _, s in ghosts]).reshape(-1, 3)
    local_ghost_pre = np.asarray([s['prebend_position_A'] for _, _, s in ghosts]).reshape(-1, 3)
    by_id = {a['id']: i for i, a in enumerate(atoms)}
    original_keys = [deepcopy(a['source_key']) for a in atoms]
    original_slots = [(host, j, deepcopy(s['neighbor_key']), s['present_id']) for host, j, s in ghosts]
    placement_diagnostics = {}

    def place(points, label):
        world = points@q.T+origin
        check(np.isfinite(world).all(), 'Nonfinite framed coordinates: '+label)
        roundtrip = (world-origin)@q
        error = float(np.max(np.abs(roundtrip-points))) if len(points) else 0.
        ulp = float(np.max(np.spacing(np.abs(world)))) if len(points) else 0.
        placement_diagnostics[label] = dict(count=len(points),
            maximum_local_roundtrip_component_error_A=error,
            maximum_world_coordinate_ULP_A=ulp)
        check(ulp <= resolution and error <= resolution,
              'World placement loses declared local resolution: '+label+
              ' (roundtrip='+repr(error)+', ULP='+repr(ulp)+', guard='+repr(resolution)+')')
        return world

    world_atom, world_pre = place(local_atom, 'atoms'), place(local_pre, 'prebend_atoms')
    world_ghost = place(local_ghost, 'ghosts')
    world_ghost_pre = place(local_ghost_pre, 'prebend_ghosts')
    straight_world = CurvedLayers(deepcopy(domain.g), {**domain.shape, 'sigma': 0})
    unsnapped_geometry = deepcopy(domain.g); unsnapped_geometry['boundary_snap_A'] = 0.
    unsnapped = CurvedLayers(unsnapped_geometry, deepcopy(domain.shape))
    sigma, radius = domain.shape['sigma'], float(domain.shape['radius_A'])
    inverse_errors, determinant_rows, normal_rows = [], [], {}

    def owners(membership, index):
        return [m for m, mask in membership.items() if bool(mask[index])]

    memberships = domain.membership(world_atom)
    local_memberships = local_domain.membership(local_atom)
    ghost_memberships = domain.membership(world_ghost)
    raw_memberships = unsnapped.membership(world_atom)
    raw_ghost_memberships = unsnapped.membership(world_ghost)
    pre_memberships = straight_world.membership(world_pre)
    ghost_pre_memberships = straight_world.membership(world_ghost_pre)
    raw_inverse_atom_local = np.column_stack(unsnapped.coordinates(world_atom))
    raw_inverse_ghost_local = np.column_stack(unsnapped.coordinates(world_ghost))
    raw_inverse_atom_world = raw_inverse_atom_local@q.T+origin
    raw_inverse_ghost_world = raw_inverse_ghost_local@q.T+origin
    check(np.isfinite(raw_inverse_atom_world).all() and np.isfinite(raw_inverse_ghost_world).all(),
          'Framed inverse readback is nonfinite')
    reference_normals, reference_plane_diagnostics = {}, {}
    if surface_planes is not None:
        for material, item in local_bend['surface_plane_transport_diagnostics'].items():
            value = q@np.asarray(item['placed_reference_normal'])
            reference_normals[material] = value/np.linalg.norm(value)
            represented_cell = q@np.asarray(transforms.get(material, np.eye(3)))@np.asarray(sources[material]['cell_columns_A'])
            reciprocal = np.linalg.solve(represented_cell.T, np.asarray(surface_planes[material]['miller'], dtype=float))
            reciprocal /= np.linalg.norm(reciprocal)
            reference_plane_diagnostics[material] = dict(
                nominal_rigid_reference_unit_normal_world=reference_normals[material].tolist(),
                represented_world_cell_reciprocal_unit_normal=reciprocal.tolist(),
                maximum_component_discrepancy=float(np.max(np.abs(reference_normals[material]-reciprocal))),
                convention='Nominal rigid Q n_local is transported by Q J Q.T; finite-Q reciprocal-normal discrepancy is diagnostic, not exact equality')
            normal_rows[material] = []

    def geometry(local_record, world_point, pre, inverse_local, inverse_world, material, identity, raw_owners):
        jacobian = q@np.asarray(local_record['Jacobian'])@q.T
        inverse_error = float(np.max(np.abs(inverse_world-pre)))
        local_inverse_error = float(np.max(np.abs(inverse_local-local_record['raw_inverse_A'])))
        check(inverse_error <= resolution and local_inverse_error <= resolution,
              'World inverse loses declared local resolution: '+str(identity))
        inverse_errors.append(inverse_error)
        determinant = float(np.linalg.det(jacobian)); determinant_rows.append(determinant)
        check(math.isfinite(determinant) and determinant > 0, 'Framed Jacobian must remain positive')
        row = dict(coordinate_frame='WORLD', Jacobian=jacobian.tolist(),
            Jacobian_convention='Q @ J_local_at_original_prebend @ Q.T; analytical field diagnostic, not derivative of rounded evaluation',
            determinant=determinant, raw_inverse_A=inverse_world.tolist(),
            raw_inverse_bend_local_A=inverse_local.tolist(),
            strict_unsnapped_inside_regions=raw_owners,
            maximum_world_inverse_component_error_A=inverse_error,
            maximum_local_inverse_change_after_world_roundtrip_A=local_inverse_error)
        if material in reference_normals:
            normal = np.linalg.solve(jacobian.T, reference_normals[material])
            normal /= np.linalg.norm(normal)
            actual_local = (world_point-origin)@q
            cad_local = np.array([0., sigma*actual_local[1], radius+sigma*actual_local[2]])
            check(np.linalg.norm(cad_local) > 0, 'World CAD normal at circular axis is undefined')
            cad = q@(cad_local/np.linalg.norm(cad_local)); cad /= np.linalg.norm(cad)
            witness = dict(identity=identity, xyz_A=world_point.tolist(),
                mapped_Miller_unit_normal_world=normal.tolist(), CAD_unit_normal_world=cad.tolist(),
                component_residual=float(np.max(np.abs(normal-cad))),
                angle_degrees=float(np.degrees(np.arccos(np.clip(normal@cad, -1., 1.)))))
            row['surface_plane_world'] = witness
            normal_rows[material].append(witness)
        return row

    for k, atom in enumerate(atoms):
        actual, old = owners(memberships, k), owners(local_memberships, k)
        check(actual == old == [atom['material']], 'Framed host CAD ownership differs: '+str(atom['id']))
        check(owners(pre_memberships, k) == atom['prebend_inside_regions'], 'Framed straight host membership differs')
        local_record = atom.pop('bend_geometry')
        atom.update(bend_local_xyz_A=local_atom[k].tolist(), prebend_local_xyz_A=local_pre[k].tolist(),
                    xyz_A=world_atom[k].tolist(), prebend_xyz_A=world_pre[k].tolist(),
                    inside_regions=actual, bend_local_geometry=local_record)
        atom['bend_geometry'] = geometry(local_record, world_atom[k], world_pre[k],
            raw_inverse_atom_local[k], raw_inverse_atom_world[k], atom['material'],
            dict(atom_id=atom['id'], source_key=deepcopy(atom['source_key'])), owners(raw_memberships, k))
    ghost_measures = []
    present_residual = 0.

    def pair_measure(first, second, first_pre, second_pre, jacobian, reference_length, local_mapped_length):
        delta, delta_pre = second-first, second_pre-first_pre
        mapped_length, pre_length = float(np.linalg.norm(delta)), float(np.linalg.norm(delta_pre))
        check(mapped_length > 0 and pre_length > 0, 'Framed placement collapsed a source vector')
        return dict(metric_frame='WORLD represented coordinate differences; native source reference is an unchanged scalar length',
            source_reference_length_A=reference_length, prebend_length_A=pre_length, mapped_length_A=mapped_length,
            prebend_to_source_ratio=pre_length/reference_length,
            mapped_to_source_ratio=mapped_length/reference_length, mapped_to_prebend_ratio=mapped_length/pre_length,
            mapped_to_source_relative_change=mapped_length/reference_length-1.,
            world_squared_distance_minus_local_measured_squared_A2=float(delta@delta-local_mapped_length**2),
            world_host_J_prediction_squared_A2=float(np.linalg.norm(jacobian@delta_pre)**2))

    for k, (host, j, slot) in enumerate(ghosts):
        h = by_id[host]; material = atoms[h]['material']
        actual = owners(ghost_memberships, k)
        check(actual == slot['inside_regions'], 'Framed ghost CAD membership differs: '+str((host, j)))
        check(owners(ghost_pre_memberships, k) == slot['prebend_inside_regions'], 'Framed straight ghost membership differs')
        local_record = slot.pop('bend_geometry')
        slot.update(bend_local_position_A=local_ghost[k].tolist(), prebend_local_position_A=local_ghost_pre[k].tolist(),
                    position_A=world_ghost[k].tolist(), prebend_position_A=world_ghost_pre[k].tolist(),
                    inside_regions=actual, bend_local_geometry=local_record,
                    source_reference_vector_frame='NATIVE source Cartesian; unchanged original input vector')
        slot['bend_geometry'] = geometry(local_record, world_ghost[k], world_ghost_pre[k],
            raw_inverse_ghost_local[k], raw_inverse_ghost_world[k], material,
            dict(host_atom_id=host, source_slot_zero_based=j, neighbor_key=deepcopy(slot['neighbor_key'])),
            owners(raw_ghost_memberships, k))
        measured = pair_measure(world_atom[h], world_ghost[k], world_pre[h], world_ghost_pre[k],
            np.asarray(atoms[h]['bend_geometry']['Jacobian']), local_record['source_reference_length_A'],
            local_record['mapped_length_A'])
        slot['bend_geometry'].update(measured)
        ghost_measures.append(dict(material=material, host_atom_id=host, source_slot_zero_based=j, **measured))
        if slot['present_id'] is not None:
            residual = float(np.max(np.abs(world_ghost[k]-world_atom[by_id[slot['present_id']]])))
            present_residual = max(present_residual, residual)
            check(residual <= resolution, 'Framed present ghost differs from retained source target')

    native_rows = []
    for row in local_bend['native_pair_measurements']:
        i, j = [by_id[v] for v in row['atom_ids']]
        native_rows.append(dict(atom_ids=deepcopy(row['atom_ids']), material=row['material'],
            source_keys=deepcopy(row['source_keys']), **pair_measure(world_atom[i], world_atom[j],
                world_pre[i], world_pre[j], np.asarray(atoms[i]['bend_geometry']['Jacobian']),
                row['source_reference_length_A'], row['mapped_length_A'])))

    def summary(rows):
        fields = ('source_reference_length_A', 'prebend_length_A', 'mapped_length_A',
                  'prebend_to_source_ratio', 'mapped_to_source_ratio', 'mapped_to_prebend_ratio',
                  'mapped_to_source_relative_change')
        return dict(count=len(rows), metric_frame='WORLD lengths; unchanged native scalar reference',
            **({key: [min(r[key] for r in rows), max(r[key] for r in rows)] for key in fields} if rows else {}))

    check([a['source_key'] for a in atoms] == original_keys and
          [(host, j, s['neighbor_key'], s['present_id']) for host, j, s in ghosts] == original_slots,
          'Framed construction changed source identity or slot order')
    construction.update(construction_mode='prescribed_framed_variable_source_signed_circular_bend',
        geometry=deepcopy(domain.g), CAD_shape=deepcopy(domain.shape),
        bounds_A={m: domain.bounds(m).tolist() for m in sources},
        straight_preimage=dict(geometry=deepcopy(straight_world.g), CAD_shape=deepcopy(straight_world.shape),
            bounds_A={m: straight_world.bounds(m).tolist() for m in sources}),
        bend_local_geometry=local_bend,
        coordinate_semantics=dict(native_inputs='BEND_LOCAL source cells/transforms/phases',
            positions='WORLD xyz_A/position_A/prebend_xyz_A/prebend_position_A',
            local_positions='bend_local_* and prebend_local_*',
            local_diagnostics='bend_local_geometry; unchanged old local-body diagnostics',
            world_field='O + Q Phi(Q.T (p-O)); exact-isometry identities require exact proper Q'),
        bend_geometry=dict(coordinate_frame='WORLD', sigma=sigma, radius_A=radius,
            frame_columns=q.tolist(), origin_A=origin.tolist(),
            frame_orthogonality_component_residual=float(np.max(np.abs(q.T@q-np.eye(3)))),
            frame_determinant=float(np.linalg.det(q)), numerical_proper_rotation_atol=32*np.finfo(float).eps,
            placement_resolution_guard_A=resolution, placement_diagnostics=placement_diagnostics,
            maximum_world_inverse_component_error_A=max(inverse_errors),
            maximum_world_present_ghost_component_residual_A=present_residual,
            world_Jacobian_determinant_range=[min(determinant_rows), max(determinant_rows)],
            atom_count=len(atoms), source_ghost_slot_count=len(ghosts), finite_native_pair_count=len(native_rows),
            native_pair_measurements=native_rows, native_pair_summary=summary(native_rows),
            native_pair_summary_by_material={m: summary([r for r in native_rows if r['material'] == m]) for m in sources},
            source_ghost_pair_summary_by_material={m: summary([r for r in ghost_measures if r['material'] == m]) for m in sources},
            source_identity_slot_order_present_ID_and_reciprocity_preserved=True,
            world_host_and_ghost_and_prebend_memberships_equal_local=True,
            world_reference_plane_diagnostics=reference_plane_diagnostics,
            surface_plane_world_diagnostics={m: dict(count=len(rows),
                maximum_component_residual=max(r['component_residual'] for r in rows),
                maximum_angle_degrees=max(r['angle_degrees'] for r in rows),
                maximum_component_witness=max(rows, key=lambda r: r['component_residual'])) for m, rows in normal_rows.items()},
            limits='One prescribed framed circular map, finite observed arithmetic. Numerical rotation is not exact dyadic isometry. World membership is re-evaluated; no CSG ownership, source strain repair, chemistry, engine or physical admission.'))
    return atoms, slots, construction


def _construct_prescribed_circular_bend(sources, transforms, phases, domain, *,
        max_enumerated_sites, max_atoms, surface_planes=None):
    """Common source/ghost construction; positive branch retains old arithmetic."""
    materials = list(sources)
    check(materials and isinstance(domain, CurvedLayers) and domain.shape['sigma'] in (-1, 1),
          'Prescribed signed circular bend requires explicit sources and signed CurvedLayers')
    sigma = domain.shape['sigma']
    check(set(domain.g['normal_bounds_A']) == set(sources), 'Every source requires its own declared normal band')
    check(np.array_equal(domain.frame, np.eye(3)) and np.array_equal(domain.origin, [0,0,0])
          and domain.g.get('pbc') == [False]*3,
          'Prescribed circular bend requires identity-frame zero-origin FFF CAD')
    radius = float(domain.shape['radius_A'])
    check(math.isfinite(radius) and radius > 0 and domain.g['extrusion_X_A'] > 0,
          'Positive finite bend radius and extrusion required')
    source_degrees = {}
    for material, source in sources.items():
        ids = source['basis_ids']; n = len(ids)
        check(n and len(set(ids)) == n and len(source['neighbor_slots']) == n,
              'Complete unique source basis and original slot lists required')
        directed = set()
        for row, slots in enumerate(source['neighbor_slots']):
            for slot in slots:
                neighbor, image = slot['basis_row']-1, tuple(slot['tile_offset'])
                check(0 <= neighbor < n and len(image) == 3 and all(type(v) is int for v in image),
                      'Source slot requires a valid basis row and integer image')
                edge = (row, neighbor, image)
                check(edge not in directed and not (row == neighbor and image == (0,0,0)),
                      'Duplicate or zero source slot')
                directed.add(edge)
        check(all((j,i,tuple(-v for v in image)) in directed for i,j,image in directed),
              'Source graph must retain every reciprocal periodic slot')
        degrees = {basis:len(source['neighbor_slots'][i]) for i,basis in enumerate(ids)}
        if 'coordination_targets_by_basis' in source:
            check(source['coordination_targets_by_basis'] == degrees, 'Declared source degrees differ from explicit slots')
        source_degrees[material] = degrees
    target_bounds = {m:domain.bounds(m).tolist() for m in materials}
    straight = CurvedLayers(deepcopy(domain.g), {**domain.shape, 'sigma':0})
    atoms, slots, construction = construct_candidate(sources, transforms, phases, straight,
        max_enumerated_sites=max_enumerated_sites, max_atoms=max_atoms)
    pre_keys = [deepcopy(a['source_key']) for a in atoms]
    for atom in atoms:
        check(len(slots[atom['id']]) == source_degrees[atom['material']][atom['basis_id']],
              'Fresh host did not retain its own original source degree')
    points = np.asarray([a['xyz_A'] for a in atoms])
    ghosts = [(a['id'],k,s) for a in atoms for k,s in enumerate(slots[a['id']])]
    ghost_points = np.asarray([s['position_A'] for _,_,s in ghosts]).reshape(-1,3)
    mapped, jac, inverse, radial, theta = _signed_circular_bend_map(points, radius, sigma)
    ghost_mapped, ghost_jac, ghost_inverse, ghost_radial, ghost_theta = _signed_circular_bend_map(ghost_points, radius, sigma)
    pre_membership = straight.membership(points)
    membership, ghost_membership = domain.membership(mapped), domain.membership(ghost_mapped)
    by_id = {a['id']:k for k,a in enumerate(atoms)}
    lookup = {tuple(a['source_key']):a['id'] for a in atoms}
    half, width = domain.g['reference_arc_length_A']/2, domain.g['extrusion_X_A']

    def raw_membership(preimage):
        x,s,u = preimage
        common = 0 <= x < width and -half <= s < half
        return [m for m,(lo,hi) in domain.g['normal_bounds_A'].items() if common and lo <= u < hi]

    def measure(first, second, bent_first, bent_second, host_jac, source_vector):
        delta, current = second-first, bent_second-bent_first
        reference_length = float(np.linalg.norm(source_vector))
        pre_length, mapped_length = float(np.linalg.norm(delta)), float(np.linalg.norm(current))
        check(reference_length > 0 and pre_length > 0, 'Nonzero finite declared source pair required')
        if sigma == 1:
            finite = delta[0]**2+delta[2]**2+4*(radius+first[2])*(radius+second[2])*math.sin(delta[1]/(2*radius))**2
        else:
            finite = delta[0]**2+delta[2]**2+4*(radius-first[2])*(radius-second[2])*math.sin(delta[1]/(2*radius))**2
        return dict(source_reference_length_A=reference_length,prebend_length_A=pre_length,
            mapped_length_A=mapped_length,prebend_to_source_ratio=pre_length/reference_length,
            mapped_to_source_ratio=mapped_length/reference_length,mapped_to_prebend_ratio=mapped_length/pre_length,
            mapped_to_source_relative_change=mapped_length/reference_length-1.,
            finite_chord_squared_A2=float(finite),finite_identity_residual_A2=float(current@current-finite),
            host_J_prediction_squared_A2=float(np.linalg.norm(host_jac@delta)**2),
            finite_minus_host_J_squared_A2=float(current@current-np.linalg.norm(host_jac@delta)**2))

    native = {}; ghost_rows = []; snapped_changes = []; unsnapped_changes = []
    ownership_failures = []; original_cut_counts = Counter(); bent_cut_counts = Counter()
    present_directed = set(); maximum_present_ghost_residual = 0.
    for k, atom in enumerate(atoms):
        if not membership[atom['material']][k]:
            ownership_failures.append(atom['id'])
        atom['prebend_xyz_A'] = atom['xyz_A']
        atom['prebend_inside_regions'] = [m for m,mask in pre_membership.items() if mask[k]]
        atom['xyz_A'] = mapped[k].tolist()
        atom['source_coordination_target'] = len(slots[atom['id']])
        atom['bend_geometry'] = dict(raw_inverse_A=inverse[k].tolist(),Jacobian=jac[k].tolist(),
            determinant=float(radial[k]/radius),strict_unsnapped_inside_regions=raw_membership(inverse[k]))
    for k,(host,slot_index,slot) in enumerate(ghosts):
        h = by_id[host]; atom = atoms[h]; material = atom['material']
        original_slot = sources[material]['neighbor_slots'][atom['basis_row']-1][slot_index]
        source_vector = np.asarray(original_slot['vector_A'])
        old_regions = list(slot['inside_regions']); old_key = deepcopy(slot['neighbor_key']); present = slot['present_id']
        inside = [m for m,mask in ghost_membership.items() if mask[k]]
        raw_inside = raw_membership(ghost_inverse[k])
        if old_regions != inside:
            snapped_changes.append(dict(host_atom_id=host,source_slot_zero_based=slot_index,prebend=old_regions,bent=inside))
        if old_regions != raw_inside:
            unsnapped_changes.append(dict(host_atom_id=host,source_slot_zero_based=slot_index,prebend=old_regions,bent=raw_inside))
        disposition = 'RETAINED_SOURCE_NEIGHBOR' if present is not None else ('MATERIAL_INTERFACE_CUT' if old_regions else 'OUTSIDE_OCCUPIED_CAD')
        bent_disposition = 'RETAINED_SOURCE_NEIGHBOR' if present is not None else ('MATERIAL_INTERFACE_CUT' if inside else 'OUTSIDE_OCCUPIED_CAD')
        original_cut_counts[(material,disposition)] += 1; bent_cut_counts[(material,bent_disposition)] += 1
        if present is not None:
            check(lookup.get(tuple(old_key)) == present, 'Present source key differs from retained identity')
            residual = float(np.linalg.norm(ghost_mapped[k]-mapped[by_id[present]]))
            maximum_present_ghost_residual = max(maximum_present_ghost_residual,residual)
            check(residual <= 1e-9, 'Mapped present ghost differs from unchanged retained site')
            present_directed.add((host,present))
            pair = tuple(sorted((host,present)))
            if pair not in native:
                j = by_id[present]
                native[pair] = dict(atom_ids=list(pair),material=material,
                    source_keys=[deepcopy(atoms[by_id[i]]['source_key']) for i in pair],
                    **measure(points[h],points[j],mapped[h],mapped[j],jac[h],source_vector))
        measurement = measure(points[h],ghost_points[k],mapped[h],ghost_mapped[k],jac[h],source_vector)
        slot['prebend_position_A'],slot['prebend_inside_regions'] = slot['position_A'],old_regions
        slot['position_A'],slot['inside_regions'] = ghost_mapped[k].tolist(),inside
        slot['source_reference_vector_A'] = source_vector.tolist()
        slot['source_disposition'],slot['bent_source_disposition'] = disposition,bent_disposition
        slot['bend_geometry'] = dict(raw_inverse_A=ghost_inverse[k].tolist(),Jacobian=ghost_jac[k].tolist(),
            determinant=float(ghost_radial[k]/radius),strict_unsnapped_inside_regions=raw_inside,**measurement)
        check(slot['neighbor_key'] == old_key and slot['present_id'] == present, 'Source identity or present ID changed')
        ghost_rows.append(dict(host_atom_id=host,source_slot_zero_based=slot_index,material=material,**measurement))
    check(all((j,i) in present_directed for i,j in present_directed), 'Retained native source relation lost reciprocity')
    check(len(present_directed) == 2*len(native) and [a['source_key'] for a in atoms] == pre_keys,
          'Retained native count or original host identities changed')

    def summary(rows):
        if not rows:
            return {'count':0}
        keys = ('source_reference_length_A','prebend_length_A','mapped_length_A','prebend_to_source_ratio',
                'mapped_to_source_ratio','mapped_to_prebend_ratio','mapped_to_source_relative_change')
        return dict(count=len(rows),**{key:[min(r[key] for r in rows),max(r[key] for r in rows)] for key in keys},
            maximum_finite_identity_residual_A2=max(abs(r['finite_identity_residual_A2']) for r in rows),
            maximum_finite_minus_host_J_squared_A2=max(abs(r['finite_minus_host_J_squared_A2']) for r in rows))

    native_rows = [native[pair] for pair in sorted(native)]
    construction.update(construction_mode=('prescribed_variable_source_convex_bend' if sigma == 1 else 'prescribed_variable_source_signed_circular_bend'),qualified=False,
        constructor_invocations=1,geometry=deepcopy(domain.g),CAD_shape=deepcopy(domain.shape),bounds_A=target_bounds,
        straight_preimage=dict(geometry=deepcopy(straight.g),CAD_shape=deepcopy(straight.shape),
            bounds_A={m:straight.bounds(m).tolist() for m in materials}),
        source_degrees_by_basis=source_degrees,
        graph_credit='Original material-specific source-distance relations only; no new contacts or chemical bonds',
        quality_screened=False,physical_credit='NONE',engine_credit='NONE',
        bend_geometry=dict(map='Phi(x,s,u)=(x,(R+u)sin(s/R),(R+u)cos(s/R)-R)',radius_A=radius,
            reference_surface='u=0 is prescribed, not a stress-derived neutral surface',
            atom_count=len(atoms),source_ghost_slot_count=len(ghosts),finite_native_pair_count=len(native),
            native_pair_measurements=native_rows,native_pair_summary=summary(native_rows),
            native_pair_summary_by_material={m:summary([r for r in native_rows if r['material'] == m]) for m in materials},
            source_ghost_pair_summary_by_material={m:summary([r for r in ghost_rows if r['material'] == m]) for m in materials},
            maximum_atom_raw_inverse_error_A=float(abs(inverse-points).max()),
            maximum_ghost_raw_inverse_error_A=float(abs(ghost_inverse-ghost_points).max()) if ghosts else None,
            maximum_mapped_present_ghost_residual_A=maximum_present_ghost_residual,
            atom_determinant_range=[float(radial.min()/radius),float(radial.max()/radius)],
            ghost_determinant_range=[float(ghost_radial.min()/radius),float(ghost_radial.max()/radius)] if ghosts else None,
            atom_theta_range_radians=[float(theta.min()),float(theta.max())],
            ghost_theta_range_radians=[float(ghost_theta.min()),float(ghost_theta.max())] if ghosts else None,
            mapped_ownership_failures=ownership_failures,
            source_dispositions_before={m:{d:v for (mm,d),v in original_cut_counts.items() if mm == m} for m in materials},
            source_dispositions_after={m:{d:v for (mm,d),v in bent_cut_counts.items() if mm == m} for m in materials},
            ghost_snapped_membership_changes=snapped_changes,ghost_strict_unsnapped_membership_changes=unsnapped_changes,
            source_identity_slot_order_present_ID_and_reciprocity_preserved=True,
            limits='Finite convex identity-frame source map only. All ghosts mapped even outside occupied CAD. Snap changes membership only. Inverse/J/finite-chord metrics are binary64 diagnostics, not rigorous transcendental bounds. No pair floor, global contacts, chemical coordination, periodic closure, relaxation or physical admission inferred.'))
    if sigma == -1:
        construction['bend_geometry'].update(sigma=sigma,
            map='Phi_sigma(x,s,u)=(x,(R+sigma*u)sin(s/R),sigma*((R+sigma*u)cos(s/R)-R))',
            limits='Finite signed-circular identity-frame source map only. All ghosts mapped even outside occupied CAD. Positive R+sigma*u and |s/R|<pi hold for atoms/ghosts; occupied CAD half-angle<pi/2. Snap changes membership only. Inverse/J/finite-chord metrics are binary64 diagnostics, not rigorous transcendental bounds. No pair floor, global contacts, chemical coordination, periodic closure, relaxation or physical admission inferred.')
    if surface_planes is not None:
        check(set(surface_planes) == set(sources), 'Explicit Miller diagnostics require all source materials')
        plane_diagnostics = {}
        for material, specification in surface_planes.items():
            miller = np.asarray(specification['miller'], dtype=float)
            check(miller.shape == (3,) and np.isfinite(miller).all() and np.any(miller)
                  and np.array_equal(miller, np.rint(miller)), 'Explicit nonzero integer Miller diagnostic required')
            placed = np.linalg.solve((np.asarray(transforms.get(material, np.eye(3)))@np.asarray(sources[material]['cell_columns_A'])).T, miller)
            placed /= np.linalg.norm(placed)
            diagnostics = dict(declared_miller=miller.astype(int).tolist(), placed_reference_normal=placed.tolist(),
                formula='normalize(J^-T (F C)^-T h); source and chemical motif are not reflected',
                acceptance_threshold=None, physical_credit='NONE')
            for label, indexes, coordinates, jacobians in (
                    ('atoms', [k for k,a in enumerate(atoms) if a['material'] == material], mapped, jac),
                    ('ghosts', [k for k,(host,_,_) in enumerate(ghosts) if atoms[by_id[host]]['material'] == material], ghost_mapped, ghost_jac)):
                rhs = np.broadcast_to(placed, (len(indexes),3))[:, :, None]
                normals = np.linalg.solve(jacobians[indexes].transpose(0,2,1), rhs)[:, :, 0]
                normals /= np.linalg.norm(normals, axis=1)[:, None]
                q = coordinates[indexes]; rr = np.hypot(q[:,1], radius+sigma*q[:,2])
                cad = np.column_stack((np.zeros(len(q)), sigma*q[:,1]/rr, (radius+sigma*q[:,2])/rr))
                angles = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',normals,cad),-1.,1.)))
                unbent = np.degrees(np.arccos(np.clip(cad@placed,-1.,1.)))
                residual = np.max(np.abs(normals-cad),axis=1)
                worst = int(np.argmax(angles)); residual_worst = int(np.argmax(residual))
                def witness(j):
                    index = indexes[j]
                    identity = dict(atom_id=atoms[index]['id'],source_key=deepcopy(atoms[index]['source_key'])) if label == 'atoms' else dict(
                        host_atom_id=ghosts[index][0],source_slot_zero_based=ghosts[index][1],neighbor_key=deepcopy(ghosts[index][2]['neighbor_key']))
                    return dict(identity=identity,xyz_A=q[j].tolist(),mapped_unit_normal=normals[j].tolist(),
                        CAD_unit_normal=cad[j].tolist(),angle_degrees=float(angles[j]),maximum_component_residual=float(residual[j]))
                digest = hashlib.sha256()
                for j in range(len(indexes)):
                    digest.update((json.dumps(witness(j),sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
                diagnostics[label] = dict(count=len(indexes),maximum_mapped_normal_to_CAD_angle_degrees=float(angles.max()),
                    maximum_unbent_normal_to_CAD_angle_degrees_at_bent_positions=float(unbent.max()),
                    maximum_mapped_normal_to_CAD_component_residual=float(residual.max()),
                    angle_maximum_witness=witness(worst),component_maximum_witness=witness(residual_worst),
                    complete_ordered_witness_stream_SHA256=digest.hexdigest(),
                    stream_encoding='Source atom order or source host/slot order; sorted-key compact JSON witness plus LF.')
            plane_diagnostics[material] = diagnostics
        construction['bend_geometry']['surface_plane_transport_diagnostics'] = plane_diagnostics
    return atoms,slots,construction
