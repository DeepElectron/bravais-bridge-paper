"""Cold framed native source maps for the existing CSG ownership entry.

This module supplies raw own-CAD hosts and original source slots, not another
ownership engine. Its first supported target is the explicit four-operand
annular sector below. General CSG pullback bounds are not inferred.
"""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import itertools
import math

import numpy as np

try:
    from . import csg_atom_mapping as csg
    from .junction_modeling import CurvedLayers, check
    from .source_bend import construct_prescribed_framed_signed_circular_bend
except ImportError:
    import csg_atom_mapping as csg
    from junction_modeling import CurvedLayers, check
    from source_bend import construct_prescribed_framed_signed_circular_bend


def _proper_rotation(value, label):
    q = np.asarray(value, dtype=float)
    eps = 32*np.finfo(float).eps
    check(q.shape == (3, 3) and np.isfinite(q).all()
          and np.max(np.abs(q.T@q-np.eye(3))) <= eps
          and abs(float(np.linalg.det(q))-1) <= eps,
          label+" must be a numerical proper rotation at 32 eps")
    return q


def _annular_sector_support(actual, mapping, material, region_world):
    """Bind actual operands to a restricted analytical support argument.

    For exact rotations the cylinders impose x and radial limits, and the two
    box faces impose |theta| <= alpha. The other faces cannot cut that sector.
    All input operand parameters are compared, not trusted description bounds.
    This is not an interval enclosure of all floating predicate evaluations.
    """
    g, shape, target = mapping["geometry"], mapping["shape"], mapping["target_annular_sector"]
    check(set(target) == {"x_bounds_A", "normal_bounds_A", "half_arc_A", "wedge_box_half_size_A"},
          "Explicit annular-sector support keys required")
    check(set(g["normal_bounds_A"]) == {material} and g.get("pbc") == [False]*3,
          "Each mapped region requires its own single-material FFF source window")
    q = _proper_rotation(g["frame_columns"], "Source-map world frame")
    origin = np.asarray(g["origin_A"], dtype=float)
    check(origin.shape == (3,) and np.isfinite(origin).all(), "Finite world map origin required")
    expected_world = np.eye(4)
    expected_world[:3, :3], expected_world[:3, 3] = q, origin
    check(np.array_equal(region_world, expected_world), "Source-map frame must equal actual CSG region world transform")
    sigma, radius = shape["sigma"], float(shape["radius_A"])
    check(sigma in (-1, 1) and math.isfinite(radius) and radius > 0, "Signed regular circular map required")
    x = np.asarray(target["x_bounds_A"], dtype=float)
    u = np.asarray(target["normal_bounds_A"], dtype=float)
    support_u = np.asarray(g["normal_bounds_A"][material], dtype=float)
    arc, h = float(target["half_arc_A"]), float(target["wedge_box_half_size_A"])
    width, support_arc = float(g["extrusion_X_A"]), float(g["reference_arc_length_A"])/2
    snap = float(g["boundary_snap_A"])
    check(x.shape == u.shape == support_u.shape == (2,) and
          np.isfinite(np.r_[x, u, support_u, arc, h, width, support_arc, snap]).all(),
          "Finite two-endpoint support intervals required")
    margins = dict(x_lower_A=float(x[0]), x_upper_A=float(width-x[1]),
                   normal_lower_A=float(u[0]-support_u[0]), normal_upper_A=float(support_u[1]-u[1]),
                   reference_arc_each_end_A=float(support_arc-arc))
    check(x[0] < x[1] and u[0] < u[1] and snap > 0
          and min(margins.values()) > snap
          and 0 < arc <= support_arc < radius*math.pi/2
          and min(radius+sigma*support_u) > 0,
          "Target sector must be strictly inside a regular declared parent window beyond its membership snap")
    alpha = arc/radius
    radial = radius+sigma*u
    outer, inner = float(max(radial)), float(min(radial))
    depth, mid = float(x[1]-x[0]), float((x[0]+x[1])/2)
    check(h > max(outer, depth/2), "Wedge box other faces must lie outside the entire cylinder support")
    center = [mid, 0., -sigma*radius]

    def step(ident, operation, primitive, position, angle=0.):
        return dict(id=ident, operation=operation, primitive=primitive,
                    transform=dict(translation_A=position, rotation_rad=[angle, 0., 0.], scale=[1., 1., 1.]))

    expected = dict(kind="ordered_csg", steps=[
        step("outer", "union", dict(kind="cylinder", axis="x", radius_A=outer, depth_A=depth), center),
        step("inner", "difference", dict(kind="cylinder", axis="x", radius_A=inner, depth_A=depth), center),
        step("wedge_positive", "intersection", dict(kind="box", size_A=[2*h]*3),
             [mid, h*math.cos(alpha), -sigma*radius+sigma*h*math.sin(alpha)], -math.pi/2+sigma*alpha),
        step("wedge_negative", "intersection", dict(kind="box", size_A=[2*h]*3),
             [mid, -h*math.cos(alpha), -sigma*radius+sigma*h*math.sin(alpha)], math.pi/2-sigma*alpha)])
    check(actual == expected,
          "Unsupported curved CSG: actual ordered operands/transforms must equal the canonical annular sector")
    return dict(kind="CANONICAL_ANNULAR_SECTOR_CONDITIONAL_SUPPORT", actual_operands_verified=True,
        world_frame_exact_parameter_binding=True, target=deepcopy(target), support_margins_A=margins,
        inner_radius_A=inner, outer_radius_A=outer, half_angle_rad=alpha,
        minimum_unused_wedge_face_clearance_A=float(min(h-outer, h-depth/2)),
        analytical_statement="Under the real prescribed rigid-frame circular map, the actual canonical sector pullback is contained strictly in the declared source window",
        numerical_scope="Finite trigonometric and matrix parameters are verified; no uniform floating CSG predicate enclosure or universal enumeration completeness proof. Every generated world host and ghost is re-evaluated; UNKNOWN rejects")


def _translated_sector_world_aabb(geometry, region_world, sigma):
    """Enclose the bound canonical sector using its represented world operands.

    This specializes translations only. It uses exact arithmetic on the saved
    binary64 inverse coefficients; other frames retain the generic CSG bound.
    It encloses the real inequalities represented by those coefficients, not
    every possible floating evaluation of a predicate. Generated IN hosts and
    ghosts are separately checked against this enclosure below.
    """
    if not np.array_equal(region_world[:3, :3], np.eye(3)):
        return None
    steps = geometry["steps"]  # The preceding support check binds all four.
    matrices = [region_world @ csg.trs_matrix(step["transform"]) for step in steps]
    inverses = [np.linalg.inv(matrix) for matrix in matrices]
    outer, inner = steps[0]["primitive"], steps[1]["primitive"]
    center = matrices[0][:3, 3]
    check(outer["axis"] == inner["axis"] == "x"
          and outer["depth_A"] == inner["depth_A"]
          and np.array_equal(matrices[0][:3, :3], np.eye(3))
          and np.array_equal(inverses[0][:3, :3], np.eye(3))
          and np.array_equal(inverses[0][:3, 3], -center)
          and np.array_equal(inverses[0], inverses[1]),
          "Translated sector bound requires identical axial cylinder inverses")

    def exact(value):
        return Fraction.from_float(float(value))

    def ratio(value):
        return [value.numerator, value.denominator]

    def outward(value, lower):
        result = float(value)
        represented = exact(result)
        if (lower and represented > value) or (not lower and represented < value):
            result = math.nextafter(result, -math.inf if lower else math.inf)
        check(math.isfinite(result), "Sector enclosure must remain finite")
        return result

    cx, cy, cz = map(exact, center)
    ro, ri = exact(outer["radius_A"]), exact(inner["radius_A"])
    depth = exact(outer["depth_A"])
    check(ro > ri > 0 and depth > 0, "Positive nested sector cylinders required")
    faces = []
    lines = []
    for index in (2, 3):
        row = inverses[index][2]
        check(row[0] == 0 and row[1] != 0,
              "Sector near-face bound requires a transverse nonzero Y coefficient")
        h = exact(steps[index]["primitive"]["size_A"][2])/2
        ay, az, offset = map(exact, row[1:])
        rhs = -h-(ay*cy+az*cz+offset)
        lines.append((rhs/ay, -sigma*az/ay))
        faces.append(dict(step_id=steps[index]["id"],
            inverse_world_row_binary64=row.tolist(), half_size_exact=ratio(h),
            inequality="aY*(Y-cY) + sigma*aZ*w >= rhs; w=sigma*(Z-cZ)",
            aY_exact=ratio(ay), aZ_exact=ratio(az), rhs_exact=ratio(rhs)))
    check(exact(inverses[2][2, 1]) > 0 and exact(inverses[3][2, 1]) < 0,
          "Canonical positive/negative faces must give lower/upper Y lines")
    l0, l1 = lines[0]
    u0, u1 = lines[1]
    check(l1 < 0 < u1, "Sector lines must open toward positive signed radius")
    b = max(abs(l0), abs(u0))
    m = max(abs(l1), abs(u1))
    norm_upper = 1+m*m/2
    q = (ri-b)/norm_upper
    cone_min = (l0-u0)/(u1-l1)
    check(0 < q < ro and cone_min > -q,
          "Inner radius and wedge cone must exclude the opposite radial branch")
    # |dY| <= B+M|w|. Triangle inequality and sqrt(1+M^2)<=1+M^2/2
    # give Ri <= B+(1+M^2/2)|w|. The cone excludes w<=-q, hence w>=q.
    ymax = b+m*ro
    zends = sorted((cz+sigma*q, cz+sigma*ro))
    lower_exact = [cx-depth/2, cy-ymax, zends[0]]
    upper_exact = [cx+depth/2, cy+ymax, zends[1]]
    lower = np.asarray([outward(value, True) for value in lower_exact])
    upper = np.asarray([outward(value, False) for value in upper_exact])
    certificate = dict(
        method="REPRESENTED_TRANSLATION_CANONICAL_SECTOR_RATIONAL_ENCLOSURE",
        world_operand_matrices_binary64=[matrix.tolist() for matrix in matrices],
        world_operand_inverses_binary64=[inverse.tolist() for inverse in inverses],
        near_faces=faces, signed_radius_sigma=sigma,
        exact=dict(center=[ratio(value) for value in (cx, cy, cz)],
            outer_radius=ratio(ro), inner_radius=ratio(ri), depth=ratio(depth),
            lower_Y_line=[ratio(l0), ratio(l1)], upper_Y_line=[ratio(u0), ratio(u1)],
            B=ratio(b), M=ratio(m), norm_upper=ratio(norm_upper),
            signed_radius_lower=ratio(q), cone_signed_radius_lower=ratio(cone_min),
            transverse_half_width=ratio(ymax),
            world_lower=[ratio(value) for value in lower_exact],
            world_upper=[ratio(value) for value in upper_exact]),
        world_outward_rounded_AABB_A=[lower.tolist(), upper.tolist()],
        proof="Outer/inner share axial inequalities. Outer IN and inner OUT require radial norm >= Ri. Near faces imply L(w)<=dY<=U(w), w>=cone_min and |dY|<=B+M|w|. Ri<=B+sqrt(1+M^2)|w|<=B+(1+M^2/2)|w| gives |w|>=q. cone_min>-q excludes the negative branch. Outer radius gives w<=Ro. Remaining operand faces can only shrink the set.",
        scope="Exact rational enclosure of the real inequalities represented by these saved binary64 world inverse coefficients, for the validated canonical sector and exact translation frame. No universal enclosure of floating predicate evaluations. Every generated IN host/ghost is checked against the resulting bound; source enumeration, CAD predicates and guards are unchanged.")
    return lower, upper, certificate


def _fraction_dot(left, right):
    return sum((a*b for a, b in zip(left, right)), Fraction(0))


def _fraction_inverse3(matrix, label):
    """Invert a represented 3x3 matrix with exact Fraction elimination."""
    rows = [list(row)+[Fraction(i == j) for j in range(3)]
            for i, row in enumerate(matrix)]
    for column in range(3):
        pivot = next((i for i in range(column, 3) if rows[i][column]), None)
        check(pivot is not None, label+" must be exactly nonsingular")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        divisor = rows[column][column]
        rows[column] = [value/divisor for value in rows[column]]
        for i in range(3):
            if i != column:
                multiplier = rows[i][column]
                rows[i] = [value-multiplier*other
                           for value, other in zip(rows[i], rows[column])]
    return [row[3:] for row in rows]


def _framed_sector_world_aabb(geometry, region_world, sigma):
    """Enclose a nonidentity frame in the actual common cylinder coordinates.

    All matrix coefficients below are exact represented Fractions. The inverse
    of the cylinder predicate's saved inverse is computed exactly, rather than
    replaced by the numerical proper rotation or a second numerical inverse.
    """
    steps = geometry["steps"]  # The preceding support check binds all four.
    matrices = [region_world @ csg.trs_matrix(step["transform"]) for step in steps]
    inverses = [np.linalg.inv(matrix) for matrix in matrices]
    outer, inner = steps[0]["primitive"], steps[1]["primitive"]
    check(outer["axis"] == inner["axis"] == "x"
          and outer["depth_A"] == inner["depth_A"]
          and np.array_equal(inverses[0], inverses[1]),
          "Framed sector bound requires identical axial cylinder inverses")

    def exact(value):
        return Fraction.from_float(float(value))

    def ratio(value):
        return [value.numerator, value.denominator]

    def outward(value, lower):
        result = float(value)
        if (lower and exact(result) > value) or (not lower and exact(result) < value):
            result = math.nextafter(result, -math.inf if lower else math.inf)
        check(math.isfinite(result), "Framed sector enclosure must remain finite")
        return result

    c = [[exact(value) for value in row] for row in inverses[0][:3, :3]]
    d = [exact(value) for value in inverses[0][:3, 3]]
    a = _fraction_inverse3(c, "Represented common cylinder inverse")
    offset = [-_fraction_dot(row, d) for row in a]
    ro, ri = exact(outer["radius_A"]), exact(inner["radius_A"])
    depth = exact(outer["depth_A"])
    check(ro > ri > 0 and depth > 0, "Positive nested framed sector cylinders required")
    half_depth = depth/2
    faces, lines = [], []
    for index in (2, 3):
        row = inverses[index][2]
        r = [exact(value) for value in row[:3]]
        transformed = [_fraction_dot(r, [a[j][i] for j in range(3)]) for i in range(3)]
        beta = exact(row[3])-_fraction_dot(transformed, d)
        h = exact(steps[index]["primitive"]["size_A"][2])/2
        ax, ay, az = transformed
        check(ay != 0, "Framed sector near face requires a nonzero cylinder-Y coefficient")
        rhs = -h-beta
        lines.append((rhs/ay, -ax/ay, -sigma*az/ay))
        faces.append(dict(step_id=steps[index]["id"], inverse_world_row_binary64=row.tolist(),
            cylinder_frame_coefficients_exact=[ratio(value) for value in transformed],
            cylinder_frame_offset_exact=ratio(beta), half_size_exact=ratio(h), rhs_exact=ratio(rhs)))
    check(Fraction(*faces[0]["cylinder_frame_coefficients_exact"][1]) > 0
          and Fraction(*faces[1]["cylinder_frame_coefficients_exact"][1]) < 0,
          "Framed positive/negative faces must give lower/upper cylinder-Y lines")
    (l0, lx, lw), (u0, ux, uw) = lines
    check(lw < 0 < uw, "Framed sector cone must open toward positive signed radius")
    lower_intercept, upper_intercept = l0-half_depth*abs(lx), u0+half_depth*abs(ux)
    b = max(abs(lower_intercept), abs(upper_intercept))
    m = max(abs(lw), abs(uw))
    norm_upper = 1+m*m/2
    q = (ri-b)/norm_upper
    cone_min = (lower_intercept-upper_intercept)/(uw-lw)
    check(0 < q < ro and cone_min > -q,
          "Framed inner radius and X-relaxed cone must exclude the opposite radial branch")
    transverse = b+m*ro
    local_lower = [-half_depth, -transverse, q]
    local_upper = [half_depth, transverse, ro]
    vertices = []
    for x, y, w in itertools.product(*zip(local_lower, local_upper)):
        cylinder = [x, y, sigma*w]
        vertices.append([_fraction_dot(row, cylinder)+v for row, v in zip(a, offset)])
    lower_exact = [min(vertex[i] for vertex in vertices) for i in range(3)]
    upper_exact = [max(vertex[i] for vertex in vertices) for i in range(3)]
    lower = np.asarray([outward(value, True) for value in lower_exact])
    upper = np.asarray([outward(value, False) for value in upper_exact])
    certificate = dict(method="REPRESENTED_COMMON_CYLINDER_FRAME_RATIONAL_ENCLOSURE",
        world_operand_matrices_binary64=[matrix.tolist() for matrix in matrices],
        world_operand_inverses_binary64=[inverse.tolist() for inverse in inverses],
        near_faces=faces, signed_radius_sigma=sigma,
        exact=dict(common_inverse_linear=[[ratio(value) for value in row] for row in c],
            common_inverse_offset=list(map(ratio, d)),
            cylinder_to_world_linear=[[ratio(value) for value in row] for row in a],
            cylinder_to_world_offset=list(map(ratio, offset)),
            outer_radius=ratio(ro), inner_radius=ratio(ri), depth=ratio(depth),
            lower_Y_line=list(map(ratio, lines[0])), upper_Y_line=list(map(ratio, lines[1])),
            X_relaxed_lower_Y_intercept=ratio(lower_intercept),
            X_relaxed_upper_Y_intercept=ratio(upper_intercept),
            B=ratio(b), M=ratio(m), norm_upper=ratio(norm_upper),
            signed_radius_lower=ratio(q), cone_signed_radius_lower=ratio(cone_min),
            transverse_half_width=ratio(transverse),
            cylinder_X_Y_signed_radius_lower=list(map(ratio, local_lower)),
            cylinder_X_Y_signed_radius_upper=list(map(ratio, local_upper)),
            world_vertices=[[ratio(value) for value in vertex] for vertex in vertices],
            world_lower=list(map(ratio, lower_exact)), world_upper=list(map(ratio, upper_exact))),
        world_outward_rounded_AABB_A=[lower.tolist(), upper.tolist()],
        proof="The shared cylinder inverse gives |x|<=depth/2 and Ri<=sqrt(y^2+w^2)<=Ro. Exact inversion changes each actual near face to a line in x,w. Bounding x relaxes both Y intercepts, including the cone lower bound. The same triangle inequality gives |w|>=q; cone_min>-q excludes the negative branch. The resulting cylinder-frame box maps affinely to the eight saved exact world vertices. Remaining operand faces can only shrink the set.",
        scope="Real inequalities represented by the saved binary64 world inverse coefficients, with exact rational coordinate inversion. No universal enclosure of floating predicate evaluations. Every generated IN host/ghost is separately checked against the world AABB and common-frame box. Exact world vertices, rather than world-AABB corners, establish closed represented-cell containment.")
    return lower, upper, certificate


def construct_mapped_region(node, region_world, fill, record, mapping, *, material_record,
                            limits, guard_A, cell_origin_A, cell_vectors_A):
    """Return own-CAD hosts/slots and the complete earlier source-window record.

    Native sources, explicit local placements, local fractional phases, and
    local Miller indices are the only atom-generation inputs. A placement is
    either the existing proper rotation or a complete positive-determinant
    affine transform; native cells, basis positions and slots remain unchanged.
    The fill adds no second imposed strain. No previously placed model is
    accepted. The caller applies its original continuous/close policy afterward.
    """
    common_keys = {"kind", "geometry", "shape", "fractional_phase",
                   "surface_plane", "target_annular_sector"}
    check(isinstance(mapping, dict) and set(mapping) in (
          common_keys | {"local_rotation_matrix"},
          common_keys | {"local_affine_transform_matrix"})
          and mapping["kind"] == "prescribed_framed_signed_circular", "Explicit supported source map required")
    material, source = record["material"], deepcopy(record["source"])
    check(isinstance(material, str) and material, "Explicit native material required")
    source_cell = np.asarray(source["cell_columns_A"], dtype=float)
    basis = np.asarray(source["basis_cartesian_A"], dtype=float)
    ids, species = source["basis_ids"], source["basis_species"]
    check(len(ids) > 0 and basis.shape == (len(ids), 3) and len(species) == len(ids)
          and len(set(ids)) == len(ids) and np.isfinite(basis).all()
          and source_cell.shape == (3, 3) and np.isfinite(source_cell).all()
          and np.linalg.det(source_cell) > 0, "Complete finite native source basis and proper cell required")
    check(set(species) <= set(material_record["physical"]["elements"]),
          "Source species must belong to declared scene material")
    for rows in source["neighbor_slots"]:
        for row in rows:
            check(type(row["basis_row"]) is int and 1 <= row["basis_row"] <= len(ids)
                  and len(row["tile_offset"]) == 3 and all(type(v) is int for v in row["tile_offset"]),
                  "Native graph requires valid fixed target/image slots")
    affine_placement = "local_affine_transform_matrix" in mapping
    if affine_placement:
        f = np.asarray(mapping["local_affine_transform_matrix"], dtype=float)
        check(f.shape == (3, 3) and np.isfinite(f).all(),
              "Bend-local source affine transform must be a finite 3x3 matrix")
        determinant = float(np.linalg.det(f))
        check(math.isfinite(determinant) and determinant > 0,
              "Bend-local source affine transform must have a finite positive determinant")
        placement_readout = dict(source_placement_transform_matrix=f.tolist(),
            source_placement_coordinate_frame="BEND_LOCAL", source_placement_kind="AFFINE")
    else:
        f = _proper_rotation(mapping["local_rotation_matrix"], "Bend-local source rotation")
        placement_readout = dict(source_rotation_matrix=f.tolist(),
            source_rotation_coordinate_frame="BEND_LOCAL")
    phase = np.asarray(mapping["fractional_phase"], dtype=float)
    check(phase.shape == (3,) and np.isfinite(phase).all(), "Finite native fractional phase required")
    support = _annular_sector_support(node["geometry"], mapping, material, region_world)
    q, origin = region_world[:3, :3], region_world[:3, 3]
    check(np.array_equal(fill["world_origin_A"], origin), "Fill origin must equal framed source origin")
    check(np.array_equal(fill["world_lattice_vectors_A"], q@f@source_cell),
          "Fill lattice must bind the represented world straight-preimage reference Q F C")
    if source["source_id"] != fill["site_source_id"]:
        check(record.get("replacement_of") == fill["site_source_id"] and record.get("variant"),
              "Source replacement requires explicit original ID and variant")
    sector_bound = _translated_sector_world_aabb(node["geometry"], region_world, mapping["shape"]["sigma"])
    framed_bound = sector_bound is None
    if framed_bound:
        sector_bound = _framed_sector_world_aabb(node["geometry"], region_world, mapping["shape"]["sigma"])
    if sector_bound is None:
        lower, upper = csg.transform_aabb(csg.geometry_local_aabb(node["geometry"]), region_world)
        bound_readout = dict(bounds_method="GENERIC_ORDERED_CSG_CONSERVATIVE_AABB")
    else:
        lower, upper, certificate = sector_bound
        bound_readout = dict(bounds_method=certificate["method"], represented_sector_bound=certificate)
    if framed_bound:
        # The public cell API stores world edge vectors in rows. Its column
        # matrix is therefore vectors.T, with the exact inverse used here.
        exact_cell_columns = [[Fraction.from_float(float(cell_vectors_A[j, i]))
                               for j in range(3)] for i in range(3)]
        exact_cell_inverse = _fraction_inverse3(exact_cell_columns, "Represented cell columns")
        exact_cell_origin = [Fraction.from_float(float(value)) for value in cell_origin_A]
        vertices = [[Fraction(*value) for value in vertex]
                    for vertex in certificate["exact"]["world_vertices"]]
        fractions = [[_fraction_dot(row, [v-o for v, o in zip(vertex, exact_cell_origin)])
                      for row in exact_cell_inverse] for vertex in vertices]
        check(all(0 <= value <= 1 for row in fractions for value in row),
              "Complete framed crop enclosure must fit the closed represented finite cell")
        minimum_margin = min(min(v, 1-v) for row in fractions for v in row)
        certificate["represented_cell_enclosure"] = dict(
            cell_origin_exact=[[v.numerator, v.denominator] for v in exact_cell_origin],
            cell_columns_exact=[[[v.numerator, v.denominator] for v in row] for row in exact_cell_columns],
            cell_columns_inverse_exact=[[[v.numerator, v.denominator] for v in row] for row in exact_cell_inverse],
            exact_vertex_fractional_coordinates=[[[v.numerator, v.denominator] for v in row] for row in fractions],
            minimum_fractional_face_margin_exact=[minimum_margin.numerator, minimum_margin.denominator],
            closed_cell_enclosure=True,
            finite_generated_point_cell_policy="Original csg.cell_contains half-open binary64 check")
    else:
        corners = np.asarray(list(itertools.product(*zip(lower, upper))))
        check(np.all(csg.cell_contains(corners, cell_origin_A, cell_vectors_A)),
              "Complete curved crop bound must fit original finite cell")
    domain = CurvedLayers(deepcopy(mapping["geometry"]), deepcopy(mapping["shape"]))
    atoms, slots, construction = construct_prescribed_framed_signed_circular_bend(
        {material: source}, {material: f}, {material: phase}, domain,
        max_enumerated_sites=limits["max_enumerated_sites"], max_atoms=limits["max_atoms"],
        surface_planes={material: mapping["surface_plane"]})
    # Preserve the full parent population before evaluating any target-CAD cut.
    window = dict(atoms=deepcopy(atoms), source_slots={str(k): deepcopy(v) for k, v in slots.items()},
                  construction=construction, support=support)
    host_points = np.asarray([a["xyz_A"] for a in atoms])
    ghosts = [(a["id"], j, slot) for a in atoms for j, slot in enumerate(slots[a["id"]])]
    ghost_points = np.asarray([s["position_A"] for _, _, s in ghosts]).reshape(-1, 3)
    states, _, _ = csg.evaluate_geometry(node["geometry"], host_points, region_world, guard_A, None)
    ghost_states, _, _ = csg.evaluate_geometry(node["geometry"], ghost_points, region_world, guard_A, None)
    check(not np.any(states == 0) and not np.any(ghost_states == 0),
          "Mapped host/ghost target CSG UNKNOWN; no directional snapping")
    if sector_bound is not None:
        check(np.all((host_points[states == 1] >= lower) & (host_points[states == 1] <= upper))
              and np.all((ghost_points[ghost_states == 1] >= lower) & (ghost_points[ghost_states == 1] <= upper)),
              "Actual generated IN hosts/ghosts must fit represented sector enclosure")
    if framed_bound:
        exact = certificate["exact"]
        common_linear = [[Fraction(*v) for v in row] for row in exact["common_inverse_linear"]]
        common_offset = [Fraction(*v) for v in exact["common_inverse_offset"]]
        frame_lower = [Fraction(*v) for v in exact["cylinder_X_Y_signed_radius_lower"]]
        frame_upper = [Fraction(*v) for v in exact["cylinder_X_Y_signed_radius_upper"]]
        in_points = np.concatenate((host_points[states == 1], ghost_points[ghost_states == 1]))
        for point in in_points:
            world_exact = [Fraction.from_float(float(v)) for v in point]
            cylinder = [_fraction_dot(row, world_exact)+v for row, v in zip(common_linear, common_offset)]
            cylinder[2] *= mapping["shape"]["sigma"]
            check(all(lo <= v <= hi for v, lo, hi in zip(cylinder, frame_lower, frame_upper)),
                  "Actual generated IN hosts/ghosts must fit exact common-cylinder-frame enclosure")
        check(np.all(csg.cell_contains(in_points, cell_origin_A, cell_vectors_A)),
              "All actual generated IN hosts/ghosts must fit original finite cell policy")
    retained = {a["id"] for a, state in zip(atoms, states) if state == 1}
    check(retained, "Mapped own-CAD region must remain nonempty")
    host_state = {a["id"]: int(state) for a, state in zip(atoms, states)}
    window["target_CSG_host_dispositions"] = [[a["id"], int(state),
        "RETAINED_FOR_OWNERSHIP" if state == 1 else "TARGET_CSG_CLIP_EXCLUDED"] for a, state in zip(atoms, states)]
    window["target_CSG_ordered_slot_dispositions"] = []
    for (host, j, slot), state in zip(ghosts, ghost_states):
        original_target = slot["present_id"]
        check(state != 1 or original_target in retained,
              "Own-CSG-IN source ghost has no retained source-window target; support/enumeration incomplete")
        if original_target is not None:
            check(int(state) == host_state[original_target], "Host and source ghost actual CSG classifications disagree")
        window["target_CSG_ordered_slot_dispositions"].append([host, j, original_target, int(state),
            original_target if state == 1 else None,
            "RETAINED_ORIGINAL_SOURCE_SITE" if state == 1 else
            ("TARGET_CSG_CLIP_EXCLUDED" if original_target is not None else "ORIGINAL_SOURCE_WINDOW_BOUNDARY_CUT")])
        slot["source_window_present_id"] = original_target
        slot["source_window_inside_regions"] = slot["inside_regions"]
        slot["inside_regions"] = [material] if state == 1 else []
        slot["present_id"] = original_target if state == 1 else None
        slot["target_CSG_state"] = int(state)
    cropped = [a for a in atoms if a["id"] in retained]
    for atom in cropped:
        atom["source_window_inside_regions"] = atom["inside_regions"]
        atom["inside_regions"] = [material]
        atom["target_CSG_state"] = 1
    cropped_slots = {a["id"]: slots[a["id"]] for a in cropped}
    check(np.all(csg.cell_contains(np.asarray([a["xyz_A"] for a in cropped]), cell_origin_A, cell_vectors_A)),
          "All mapped raw host atoms must fit original finite cell")
    readout = dict(enumerated_sites=construction["enumerated_sites"], atoms=len(cropped),
        construction_mode="COLD_NATIVE_FRAMED_SIGNED_BEND_THEN_ACTUAL_CSG_CLIP", periodicity=[False]*3,
        source_window_atoms=len(atoms), source_window_slots=len(ghosts),
        target_CSG_clipped_atoms=len(atoms)-len(cropped), source_slots=sum(map(len, cropped_slots.values())),
        target_CSG_host_state_counts=dict(Counter(map(int, states))),
        target_CSG_ghost_state_counts=dict(Counter(map(int, ghost_states))),
        transformed_AABB_A=[lower.tolist(), upper.tolist()], **placement_readout,
        source_fractional_phase=phase.tolist(),
        world_source_origin_A=origin.tolist(), world_straight_preimage_cell_columns_A=(q@f@source_cell).tolist(),
        placement="O + Q Phi(F*(native_basis + native_cell*tile + native_cell*phase))",
        scalar_diagnostics="Original local and world bend measurements describe complete parent window; target CSG state counts describe actual world crop",
        support=support, **bound_readout, saved_placed_coordinates_used=False,
        original_source_ID_and_slot_order_preserved=True, source_window_evidence_preserved=True)
    if affine_placement:
        readout["placement"] = "O + Q Phi(T*(native_basis + native_cell*tile + native_cell*phase))"
    return cropped, cropped_slots, readout, window
