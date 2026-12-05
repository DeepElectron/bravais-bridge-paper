#!/usr/bin/env python3
"""R1-only initial crystal cores and effective-material CAD measurements.

No constructor, engine, network, or future result is used to select the cores.
`measure_final(xyz_by_id, initial_report)` is the read-only final-state API.
The command writes only a fresh initial-core.json beside this source.

Distances are WORLD Cartesian Euclidean distances. Membership level functions
are never reported as distances. Bounds are binary64 numerical enclosures with
an explicit 1e-8 A arithmetic allowance, not an interval-arithmetic certificate.
Unknown threshold cases remain None and are never dropped from a denominator.
"""
import argparse
from collections import Counter
import hashlib
import heapq
import itertools
import json
import math
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PARENT = HERE.parent
CONFIG = PARENT / 'gaa-spacer-joint-origin-001/attempt-001/public-output/config.json'
METADATA = PARENT / 'gaa-joint4441-force-step-grace-001/input/candidate-metadata.json'
ATOMIC = HERE / 'input/candidate.atomic.data'
PINS = {
    CONFIG: (148065, 'a2e194f03943c205e21c897b367c24ba3e1aa6b824467d4bbc363a3d0873b2bc'),
    METADATA: (1692389, '56a78188713d63d886a51ab82f16bc47ea5151d822cc2f74dd31f1fc41ea5ac5'),
    ATOMIC: (281804, '54eee38729e6db0112a5053df6d5cd2a69cab3e0d786b803d4ac1ad75ed8d2ac'),
}
PAD = 1e-8
DISTANCE_TOL = 1e-5
CORE_LIMIT = 5.0
CROSSING_LIMIT = 1.5
ROLES = ('channel', 'contacts', 'gate', 'spacers')


def require(value, message):
    if not value:
        raise ValueError(message)


def pin(path):
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def rotation(angles):
    # Original Three.js Euler XYZ, column-vector convention.
    x, y, z = angles
    a, b, c, d, e, f = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    return np.array([[c*e, -c*f, d], [a*f+b*e*d, a*e-b*f*d, -b*c],
                     [b*f-a*e*d, b*e+a*f*d, a*c]])


def trs(t):
    m = np.eye(4)
    m[:3, :3] = rotation(t['rotation_rad']) @ np.diag(t['scale'])
    m[:3, 3] = t['translation_A']
    return m


class Primitive:
    def __init__(self, name, primitive, matrix):
        self.name, self.p, self.m = name, primitive, matrix
        self.a, self.t = matrix[:3, :3], matrix[:3, 3]
        self.inv = np.linalg.inv(self.a)
        self.smax = float(np.linalg.svd(self.a, compute_uv=False)[0])
        self.inverse_norm = float(np.linalg.svd(self.inv, compute_uv=False)[0])
        axis = primitive.get('axis', 'x')
        self.axes = {'x': (0, 1, 2), 'y': (1, 0, 2), 'z': (2, 0, 1)}[axis]

    def local(self, x):
        return self.inv @ (np.asarray(x)-self.t)

    def world(self, x):
        return self.a @ np.asarray(x)+self.t

    def point(self, axial, radial, theta):
        q = np.zeros(3)
        ia, iu, iv = self.axes
        q[ia], q[iu], q[iv] = axial, radial*math.cos(theta), radial*math.sin(theta)
        return self.world(q)

    def level(self, x):
        q, p = self.local(x), self.p
        kind = p['kind']
        if kind == 'box':
            return float(np.min(np.asarray(p['size_A'])/2-np.abs(q)))
        axial, u, v = q[list(self.axes)]
        if kind == 'torus':
            return p['tube_radius_A']-math.hypot(math.hypot(u, v)-p['major_radius_A'], axial)
        cap = p['depth_A']/2-abs(axial)
        if kind in ('cylinder', 'frustum'):
            frac = (axial+p['depth_A']/2)/p['depth_A']
            radius = p['radius_A'] if kind == 'cylinder' else (1-frac)*p['start_radius_A']+frac*p['end_radius_A']
            side = radius-math.hypot(u, v)
        else:
            require(kind in ('capsule', 'tapered_capsule'), 'Unsupported R1 primitive')
            if kind == 'tapered_capsule':
                frac = float(np.clip((axial+p['depth_A']/2)/p['depth_A'], 0, 1))
                angle = frac*p['twist_rad']
                u, v = math.cos(angle)*u+math.sin(angle)*v, -math.sin(angle)*u+math.cos(angle)*v
                width = (1-frac)*p['start']['width_A']+frac*p['end']['width_A']
                height = (1-frac)*p['start']['height_A']+frac*p['end']['height_A']
            else:
                width, height = p['width_A'], p['height_A']
            side = height/2-math.hypot(u-float(np.clip(u, -(width-height)/2, (width-height)/2)), v)
        return min(cap, side)

    def lipschitz(self, center, world_radius):
        # Valid on the stated world ball; only used to bound level variation.
        p, kind = self.p, self.p['kind']
        local_L = 1.0
        if kind == 'frustum':
            local_L = math.hypot(1, (p['end_radius_A']-p['start_radius_A'])/p['depth_A'])
        elif kind == 'tapered_capsule':
            q = self.local(center)
            _, iu, iv = self.axes
            radial_max = math.hypot(q[iu], q[iv])+self.inverse_norm*world_radius
            depth = p['depth_A']
            rh = abs(p['end']['height_A']-p['start']['height_A'])/(2*depth)
            sh = abs((p['end']['width_A']-p['end']['height_A'])-
                     (p['start']['width_A']-p['start']['height_A']))/(2*depth)
            local_L = math.hypot(1, rh+sh+abs(p['twist_rad'])*radial_max/depth)
        return local_L*self.inverse_norm

    def box(self):
        p, kind = self.p, self.p['kind']
        if kind == 'box':
            half = np.asarray(p['size_A'])/2
        else:
            ia, iu, iv = self.axes
            half = np.zeros(3)
            if kind == 'torus':
                half[ia] = p['tube_radius_A']
                half[iu] = half[iv] = p['major_radius_A']+p['tube_radius_A']
            else:
                half[ia] = p['depth_A']/2
                if kind in ('cylinder', 'frustum'):
                    r = p.get('radius_A', max(p.get('start_radius_A', 0), p.get('end_radius_A', 0)))
                    half[iu] = half[iv] = r
                elif kind == 'capsule':
                    half[iu], half[iv] = p['width_A']/2, p['height_A']/2
                else:
                    # Rotation of the tapered stadium is enclosed by its width radius.
                    half[iu] = half[iv] = max(p['start']['width_A'], p['end']['width_A'])/2
        vertices = np.array([self.world(half*np.array(signs)) for signs in itertools.product((-1, 1), repeat=3)])
        return np.min(vertices, axis=0)-PAD, np.max(vertices, axis=0)+PAD


def segment_distance(x, a, b):
    v = b-a
    den = float(v@v)
    u = float(np.clip(((x-a)@v)/den, 0, 1)) if den else 0.0
    return float(np.linalg.norm(x-(a+u*v)))


def polygon_distance(x, vertices):
    # Convex planar ruled quad, including a degenerate cap-rim segment.
    a, b, c, d = vertices
    normal = np.cross(b-a, d-a)
    norm = float(np.linalg.norm(normal))
    edges = [(vertices[i], vertices[(i+1) % 4]) for i in range(4)]
    best = min(segment_distance(x, u, v) for u, v in edges)
    if norm < 1e-14:
        return best
    normal /= norm
    height = float((x-a)@normal)
    projection = x-height*normal
    tests = [float(np.cross(v-u, projection-u)@normal) for u, v in edges]
    if min(tests) >= -PAD or max(tests) <= PAD:
        return abs(height)
    return best


def angular_surface_distance(primitive, x, amin, amax, rmin, rmax, tol=DISTANCE_TOL, max_nodes=4096):
    """Global angular branch bounds for a ruled cone or ellipse rim.

    For each angle the axial/generator coordinate is minimized analytically.
    The arc is enclosed within R*sigma_max*(1-cos(half_angle)) of its convex
    chord quad. This gives a geometric lower bound in WORLD Euclidean metric.
    """
    ia, iu, iv = primitive.axes
    rm = (rmin+rmax)/2
    slope = (rmax-rmin)/(amax-amin) if amax != amin else 0.0
    mid = (amin+amax)/2

    def evaluate(theta):
        if amin == amax:
            q = primitive.point(amin, rmin, theta)
        else:
            radial = np.zeros(3)
            radial[iu], radial[iv] = math.cos(theta), math.sin(theta)
            axial = np.zeros(3)
            axial[ia] = 1.0
            direction = primitive.a@(axial+slope*radial)
            base = primitive.point(mid, rm, theta)
            delta = float(np.clip(((x-base)@direction)/(direction@direction), amin-mid, amax-mid))
            q = base+delta*direction
        return float(np.linalg.norm(x-q)), q

    best, witness, heap, serial = math.inf, None, [], 0

    def add(lo, hi):
        nonlocal best, witness, serial
        for theta in (lo, (lo+hi)/2, hi):
            value, q = evaluate(theta)
            if value < best:
                best, witness = value, q
        vertices = [primitive.point(amin, rmin, lo), primitive.point(amax, rmax, lo),
                    primitive.point(amax, rmax, hi), primitive.point(amin, rmin, hi)]
        error = max(rmin, rmax)*primitive.smax*(1-math.cos((hi-lo)/2))
        lower = max(0.0, polygon_distance(x, vertices)-error-PAD)
        serial += 1
        heapq.heappush(heap, (lower, serial, lo, hi))

    for j in range(16):
        add(j*math.tau/16, (j+1)*math.tau/16)
    nodes = 16
    while heap and best+PAD-heap[0][0] > tol and nodes < max_nodes:
        lower, _, lo, hi = heapq.heappop(heap)
        if lower >= best+PAD-tol:
            continue
        middle = (lo+hi)/2
        add(lo, middle)
        add(middle, hi)
        nodes += 2
    lower = min(best-PAD, heap[0][0]) if heap else max(0.0, best-tol-PAD)
    return dict(lower_A=max(0.0, lower), upper_A=best+PAD, witness_world_A=witness.tolist(),
                nodes=nodes, converged=(best+PAD-lower <= tol), method='WORLD_RULED_SURFACE_CHORD_BOUNDS')


def cap_distance(primitive, x, axial, radius):
    ia, iu, iv = primitive.axes
    center = primitive.point(axial, 0, 0)
    local_normal = np.zeros(3)
    local_normal[ia] = 1
    normal = primitive.inv.T@local_normal
    normal /= np.linalg.norm(normal)
    height = float((x-center)@normal)
    projection = x-height*normal
    local = primitive.local(projection)
    if math.hypot(local[iu], local[iv]) <= radius-PAD:
        value = abs(height)
        return dict(lower_A=max(0, value-PAD), upper_A=value+PAD,
                    witness_world_A=projection.tolist(), nodes=0, converged=True, method='WORLD_PLANE_PROJECTION_INSIDE_CAP')
    return angular_surface_distance(primitive, x, axial, axial, radius, radius)


def convex_component_distance(primitive, x, inside):
    p = primitive.p
    half = p['depth_A']/2
    r0 = p['radius_A'] if p['kind'] == 'cylinder' else p['start_radius_A']
    r1 = p['radius_A'] if p['kind'] == 'cylinder' else p['end_radius_A']
    surfaces = [angular_surface_distance(primitive, x, -half, half, r0, r1),
                cap_distance(primitive, x, -half, r0), cap_distance(primitive, x, half, r1)]
    result = dict(lower_A=min(v['lower_A'] for v in surfaces), upper_A=min(v['upper_A'] for v in surfaces),
        nodes=sum(v['nodes'] for v in surfaces), component=primitive.name,
        metric='WORLD_EUCLIDEAN_TO_BOUNDARY' if inside else 'WORLD_EUCLIDEAN_TO_CLOSED_COMPONENT',
        method='GLOBAL_RULED_SIDE_AND_FILLED_CAPS', numerical_allowance_A=PAD)
    result['converged'] = result['upper_A']-result['lower_A'] <= DISTANCE_TOL
    result['witness_world_A'] = min(surfaces, key=lambda v: v['upper_A'])['witness_world_A']
    return result


class R1Geometry:
    def __init__(self, config):
        scene = config['scene']
        nodes = {n['id']: n for n in scene['nodes']}
        worlds = {}

        def world(name):
            if name not in worlds:
                n = nodes[name]
                local = trs(n['transform'])
                worlds[name] = local if n['parent'] is None else world(n['parent'])@local
            return worlds[name]

        self.primitives, self.region_steps = {}, {}
        for role in ROLES:
            node, steps = nodes[role], []
            geom = node['geometry']
            if geom['kind'] != 'ordered_csg':
                entries = [dict(id='$direct', operation='base', primitive=geom)]
            else:
                entries = geom['steps']
            for step in entries:
                m = world(role)
                if 'transform' in step:
                    m = m@trs(step['transform'])
                name = role+'/'+step['id']
                self.primitives[name] = Primitive(name, step['primitive'], m)
                steps.append((step['operation'], name))
            self.region_steps[role] = steps
        self.contacts = [self.primitives[k] for _, k in self.region_steps['contacts']]
        require([p.name.split('/')[-1] for p in self.contacts] == ['source-frustum', 'drain-frustum', 'gate-via'], 'Frozen R1 contacts')
        require(nodes['device-frame']['transform']['scale'] == [1.0, 1.05, .95], 'Frozen parent scales')
        require(config['recipe']['ownership_policy']['pair_overlap_rules'][0]['winner_region'] == 'contacts'
                and config['recipe']['ownership_policy']['pair_overlap_rules'][1]['winner_region'] == 'contacts'
                and config['recipe']['ownership_policy']['pair_overlap_rules'][2]['winner_region'] == 'spacers', 'Original ownership')
        self.boxes = {}
        for role in ROLES:
            positive = [self.primitives[k].box() for op, k in self.region_steps[role] if op in ('base', 'union')]
            self.boxes[role] = (np.min([v[0] for v in positive], axis=0), np.max([v[1] for v in positive], axis=0))

    def raw_level(self, role, x):
        value = None
        for op, key in self.region_steps[role]:
            q = self.primitives[key].level(x)
            if op == 'base':
                value = q
            elif op == 'union':
                value = max(value, q)
            elif op == 'intersection':
                value = min(value, q)
            else:
                require(op == 'difference', 'Frozen CSG operation')
                value = min(value, -q)
        return value

    def level(self, role, x):
        own = self.raw_level(role, x)
        if role == 'channel':
            return min(own, -self.raw_level('contacts', x))
        if role == 'gate':
            return min(own, -self.raw_level('contacts', x), -self.raw_level('spacers', x))
        return own

    def lipschitz(self, role, center, radius):
        roles = [role]+(['contacts'] if role == 'channel' else ['contacts', 'spacers'] if role == 'gate' else [])
        return max(self.primitives[k].lipschitz(center, radius) for r in roles for _, k in self.region_steps[r])

    def contact_distance(self, x, boundary):
        inside = [p for p in self.contacts if p.level(x) > PAD]
        if boundary:
            require(len(inside) == 1, 'Exactly one disjoint contact component contains initial site')
            return convex_component_distance(inside[0], x, True)
        if inside:
            return dict(lower_A=0.0, upper_A=0.0, converged=True, method='STRICT_EFFECTIVE_CAD_INTERIOR', nodes=0)
        values = [convex_component_distance(p, x, False) for p in self.contacts]
        return dict(lower_A=min(v['lower_A'] for v in values), upper_A=min(v['upper_A'] for v in values),
                    converged=all(v['converged'] for v in values), method='DISTANCE_TO_DISJOINT_CONTACT_UNION',
                    nodes=sum(v['nodes'] for v in values))

    def gate_upper_bound(self):
        # A shape-specific Euclidean covering proof, not a signed-margin metric.
        # Device-local G0 is |x|<=16, 9<=rho<=15, rho=dist((y,z),[-4,4]x{0}).
        # Riser is |x|<=9, |y|<=7, 12<=z<=24. Via is a radius6 cylinder in
        # contact-frame Rx(.04) coordinates, axial coordinate v in[16,38].
        # Let r=4.75. rho<=13.75 gives inner-hole witness <=r. Otherwise an
        # outer stadium witness outside riser gives <=1.25. Remaining points
        # have |x|<=9, |y|<=7, z>13.4. If z<=15, distances to complement
        # witnesses (sgn(x)9,y,15) and (x,sgn(y)7,15) >r would force
        # |x|<4.528, |y|<2.528. Then u=cos(.04)y+sin(.04)z satisfies
        # sqrt(x*x+u*u)<5.504<6 and v=-sin(.04)y+cos(.04)z>13.285;
        # p cannot have v>=16 (it would belong to via), so projection to the
        # via bottom disk is <2.715 away. For z>=15, side witnesses force
        # |x|<4.25,|y|<2.25, giving radial<5.327 and v>14.895; the same via
        # witness is <1.105 away. Contradiction covers every gate point.
        # Subtracting spacer/other ownership can only enlarge the complement.
        # Device maximum stretch1.05 gives world bound4.9875<5.
        return dict(lower_A=0.0, upper_A=4.9875+PAD,
                    method='ANALYTIC_EFFECTIVE_GATE_COMPLEMENT_COVER_WORLD_STRETCH_UPPER_BOUND',
                    converged=None)

    def outside_distance(self, role, x, inside_witness, max_nodes=8192):
        """Global spatial exclusion bounds; may return unresolved threshold.

        AABBs only bound the search. The objective is Euclidean distance and
        boxes are excluded using the ORIGINAL effective CSG level and a valid
        local Lipschitz bound. No AABB distance is reported as CAD distance.
        """
        level = self.level(role, x)
        if level > PAD:
            return dict(lower_A=0.0, upper_A=0.0, converged=True, nodes=0, method='STRICT_EFFECTIVE_CAD_INTERIOR')
        if abs(level) <= PAD:
            return dict(lower_A=0.0, upper_A=None, converged=False, nodes=0, method='MEMBERSHIP_NUMERICALLY_UNRESOLVED')
        if role == 'contacts':
            return self.contact_distance(x, False)
        require(self.level(role, inside_witness) > PAD, 'Certified initial interior witness required')
        best = float(np.linalg.norm(x-inside_witness))+PAD
        low, high = self.boxes[role]
        low, high = np.maximum(low, x-best), np.minimum(high, x+best)
        queue, serial, nodes = [], 0, 0

        def add(lo, hi):
            nonlocal serial, best, nodes
            if np.any(lo > hi):
                return
            lower = float(np.linalg.norm(np.maximum(np.maximum(lo-x, x-hi), 0)))
            if lower >= best-DISTANCE_TOL:
                return
            center = (lo+hi)/2
            radius = float(np.linalg.norm((hi-lo)/2))
            v = self.level(role, center)
            L = self.lipschitz(role, center, radius)
            nodes += 1
            if v+L*radius < -PAD:
                return
            projection = np.clip(x, lo, hi)
            for q in (center, projection):
                if self.level(role, q) > PAD:
                    best = min(best, float(np.linalg.norm(x-q))+PAD)
            serial += 1
            heapq.heappush(queue, (max(0, lower-PAD), serial, lo, hi))

        add(low, high)
        while queue and nodes < max_nodes:
            lower = queue[0][0]
            if lower > CROSSING_LIMIT+PAD or best <= CROSSING_LIMIT-PAD or best-lower <= DISTANCE_TOL:
                break
            _, _, lo, hi = heapq.heappop(queue)
            axis = int(np.argmax(hi-lo))
            middle = (lo[axis]+hi[axis])/2
            first, second = hi.copy(), lo.copy()
            first[axis], second[axis] = middle, middle
            add(lo, first)
            add(second, hi)
        lower = min(best-DISTANCE_TOL-PAD, queue[0][0]) if queue else max(0, best-DISTANCE_TOL-PAD)
        return dict(lower_A=max(0.0, lower), upper_A=best, converged=best-lower <= DISTANCE_TOL,
                    nodes=nodes, method='WORLD_EUCLIDEAN_EFFECTIVE_CSG_SPATIAL_EXCLUSION_BOUNDS')


def threshold(bounds, limit):
    if bounds['lower_A'] > limit:
        return True
    if bounds['upper_A'] is not None and bounds['upper_A'] <= limit:
        return False
    return None


def neighbor_shells(config):
    answer = {}
    for role, expected in [('channel', 4), ('contacts', 8), ('gate', 6)]:
        source = config['sources_by_region'][role]['source']
        cell = np.asarray(source['cell_columns_A'], dtype=float)
        basis = np.asarray(source['basis_cartesian_A'], dtype=float)
        species = source['basis_species']
        require(np.max(np.abs(cell-np.eye(3)*cell[0, 0])) < 1e-12, 'R1 cubic source cell')
        per_basis = []
        for i, p in enumerate(basis):
            distances = []
            for tile in itertools.product(range(-2, 3), repeat=3):
                for j, q in enumerate(basis):
                    if tile == (0, 0, 0) and i == j:
                        continue
                    distance = float(np.linalg.norm(q+cell@np.asarray(tile)-p))
                    distances.append((distance, species[j]))
            distances.sort()
            first = distances[0][0]
            second = next(d for d, _ in distances if d > first+1e-8)
            neighbors = [s for d, s in distances if abs(d-first) < 1e-8]
            require(len(neighbors) == expected, 'Expected declared source first-shell multiplicity')
            if role == 'gate':
                require(all(s != species[i] for s in neighbors), 'TiN source first shell must be unlike species')
            per_basis.append([first, second])
        require(np.max(np.ptp(np.asarray(per_basis), axis=0)) < 1e-10, 'Source basis shell agreement')
        first, second = per_basis[0]
        answer[role] = dict(material=config['sources_by_region'][role]['material'], source_id=source['source_id'],
            cubic_lattice_parameter_A=float(cell[0, 0]), first_shell_A=first, second_shell_A=second,
            cutoff_A=(first+second)/2, expected_coordination=expected,
            shell_definition='First two distinct distances in the complete SAME-MATERIAL source, all basis species; midpoint fixed before relaxation',
            counting_filter='Same material and unlike species only' if role == 'gate' else 'Same material, any species',
            enumeration='Every source basis host, complete [-2,2]^3 conventional cells; shell multiplicities and cubic motif checked',
            provenance='Pinned config.sources_by_region.'+role+'.source.{cell_columns_A,basis_cartesian_A,basis_species}')
    return answer


def coordination(atoms, xyz, shells, core_ids):
    result = {}
    byid = {a['engine_id']: a for a in atoms}
    for role, spec in shells.items():
        ids = [a['engine_id'] for a in atoms if a['region'] == role]
        points = np.asarray([xyz[i] for i in ids])
        trees = cKDTree(points)
        counts = dict.fromkeys(ids, 0)
        for i, j in trees.query_pairs(spec['cutoff_A'], eps=0):
            a, b = ids[i], ids[j]
            if role == 'gate' and byid[a]['species'] == byid[b]['species']:
                continue
            counts[a] += 1
            counts[b] += 1
        core = core_ids[role]
        rows = [dict(engine_id=i, coordination=counts[i]) for i in core]
        correct = sum(counts[i] == spec['expected_coordination'] for i in core)
        result[role] = dict(core_count=len(core), core_rows=rows,
            correct_bulk_coordination_count=correct, fraction=correct/len(core) if core else None,
            status='MEASURED' if core else 'N/A_EMPTY_CRYSTAL_CORE', all_material_neighbor_histogram=dict(Counter(counts.values())))
    return result


def interface_readout(definitions, xyz):
    """Fixed initial cohorts, current cross-role neighbors; no chemical bond claim."""
    answer = {}
    for name, definition in definitions.items():
        pools = definition['neighbor_pool_ids_by_side']
        cohorts = definition['initial_interface_atom_ids_by_side']
        cutoff = definition['neighbor_cutoff_A']
        histograms, pairs = [], 0
        for side in (0, 1):
            tree = cKDTree(np.asarray([xyz[i] for i in pools[1-side]]))
            counts = [len(tree.query_ball_point(xyz[i], cutoff, eps=0)) for i in cohorts[side]]
            histograms.append(dict(Counter(counts)))
            if side == 0:
                pairs = sum(counts)
        width = dict(status='N/A_NO_SHARED_ORIGINAL_CAD_BOUNDARY')
        if definition['reference_plane'] is not None:
            plane = definition['reference_plane']
            origin, normal = np.asarray(plane['origin_world_A']), np.asarray(plane['unit_normal_world'])
            values = [np.asarray([(xyz[i]-origin)@normal for i in cohort]) for cohort in cohorts]
            if all(len(v) for v in values):
                all_values = np.concatenate(values)
                width = dict(status='MEASURED_FIXED_NORMAL_PROJECTION',
                    occupied_90pct_projection_span_A=float(np.quantile(all_values, .95)-np.quantile(all_values, .05)),
                    signed_90pct_overlap_A=float(np.quantile(values[0], .95)-np.quantile(values[1], .05)),
                    projection_quantiles_A_by_side=[{str(q): float(np.quantile(v, q)) for q in (.05, .5, .95)} for v in values],
                    formulas=dict(s_i='dot(world_xyz_i-fixed_plane_origin, fixed_world_unit_normal)',
                        occupied_90pct_projection_span='Q0.95(s_side0 union s_side1)-Q0.05(s_side0 union s_side1)',
                        signed_90pct_overlap='Q0.95(s_side0)-Q0.05(s_side1)', quantile_method='numpy.quantile linear interpolation'),
                    semantics='Fixed initial interfacial cohorts projected on the declared cap-plane world unit normal; positive signed overlap means projection overlap, negative means gap. Not an intrinsic curved-interface or chemical mixing width.')
        answer[name] = dict(initial_interface_atom_counts_by_side=list(map(len, cohorts)),
            current_cross_role_neighbor_histogram_by_side=histograms,
            current_cross_role_pairs_from_initial_side0_cohort=pairs, width=width,
            chemical_coordination_credit='NONE_6A_RECIPE_NEIGHBOR_DIAGNOSTIC', acceptance_threshold=None)
    return answer


def initial_interfaces(config, geom, atoms, xyz):
    # Original recipe has exactly these three declared interface predicates, all6A.
    declared = {e['id']: e for e in config['recipe']['region_graph'] if e['kind'] == 'interface'}
    require(set(declared) == {'channel__contacts', 'contacts__gate', 'gate__spacers'}, 'Frozen R1 interface graph')
    require(all(e['neighbor_cutoff_A'] == 6.0 for e in declared.values()), 'Original recipe6A neighborhood')
    definitions = {}
    specs = [
        ('channel__source', 'channel__contacts', 'channel', 'contacts', None, 'source-frustum', 'source-frustum', 12, -1),
        ('channel__drain', 'channel__contacts', 'channel', 'contacts', None, 'drain-frustum', 'drain-frustum', -12, 1),
        ('via__gate', 'contacts__gate', 'contacts', 'gate', 'gate-via', None, 'gate-via', -11, -1),
        ('gate__left_spacer', 'gate__spacers', 'gate', 'spacers', None, 'left-spacer', None, None, None),
        ('gate__right_spacer', 'gate__spacers', 'gate', 'spacers', None, 'right-spacer', None, None, None),
    ]
    for name, edge, left, right, lsel, rsel, plane_key, axial, direction in specs:
        pools = []
        for role, selector in [(left, lsel), (right, rsel)]:
            ids = [a['engine_id'] for a in atoms if a['region'] == role]
            if selector:
                primitive = geom.primitives[role+'/'+selector]
                ids = [i for i in ids if primitive.level(xyz[i]) > PAD]
            require(ids, 'Nonempty original interface selector pool')
            pools.append(ids)
        tree = cKDTree(np.asarray([xyz[i] for i in pools[1]]))
        pairs = [(i, pools[1][j]) for i in pools[0] for j in tree.query_ball_point(xyz[i], 6.0, eps=0)]
        cohorts = [sorted({p[side] for p in pairs}) for side in (0, 1)]
        plane = None
        if plane_key:
            primitive = geom.primitives['contacts/'+plane_key]
            local_normal = np.zeros(3)
            local_normal[primitive.axes[0]] = direction
            normal = primitive.inv.T@local_normal
            normal /= np.linalg.norm(normal)
            plane = dict(origin_world_A=primitive.point(axial, 0, 0).tolist(), unit_normal_world=normal.tolist(),
                source='Original contacts/'+plane_key+' inner/bottom cap plane; fixed before optimization',
                local_axial_coordinate_A=axial)
        definitions[name] = dict(recipe_interface_id=edge, roles_by_side=[left, right],
            original_source_selectors=[lsel or 'whole_original_role', rsel or 'whole_original_role'],
            neighbor_cutoff_A=6.0, neighbor_cutoff_source='Pinned config.recipe.region_graph.'+edge+'.neighbor_cutoff_A',
            neighbor_pool_ids_by_side=pools, initial_interface_atom_ids_by_side=cohorts,
            original_cross_role_pair_count=len(pairs), reference_plane=plane,
            width_status='NORMAL_PROJECTION_DIAGNOSTIC' if plane else 'N/A_CAD_GAP_NOT_SHARED_BOUNDARY',
            cohort_selection='All initial atoms in original selector pools having an opposite-role original atom within the existing6A recipe cutoff; freeze IDs before consuming final coordinates')
    return definitions


def load_sources():
    receipts = {}
    for p, expected in PINS.items():
        r = pin(p)
        require((r['bytes'], r['sha256']) == expected, 'Frozen R1 input changed: '+str(p))
        receipts[p.name] = r
    config, meta = json.loads(CONFIG.read_bytes()), json.loads(METADATA.read_bytes())
    atoms = meta['atoms']
    require(len(atoms) == 4441 and [a['engine_id'] for a in atoms] == list(range(1, 4442)), 'Complete R1 ID mapping')
    require(meta['explicit_anchor_ids'] == [] and meta['periodicity'] == [False]*3, 'Frozen R1 empty anchors and FFF')
    return config, meta, receipts


def measure_initial():
    cpu, wall = time.process_time(), time.monotonic()
    config, meta, receipts = load_sources()
    geom, atoms = R1Geometry(config), meta['atoms']
    rows, core, unknown = [], {r: [] for r in ROLES}, {r: [] for r in ROLES}
    xyz = {a['engine_id']: np.asarray(a['xyz_A'], dtype=float) for a in atoms}
    membership = {}
    for a in atoms:
        i, role, x = a['engine_id'], a['region'], xyz[a['engine_id']]
        level = geom.level(role, x)
        membership[i] = level
        require(level > PAD, 'Initial site not numerically strict effective-material interior: '+str(i))
        if role == 'contacts':
            bounds = geom.contact_distance(x, True)
        elif role == 'channel':
            bounds = dict(lower_A=0.0, upper_A=4.725+PAD, method='ANALYTIC_STADIUM_HEIGHT_WORLD_STRETCH_UPPER_BOUND', converged=None)
        elif role == 'spacers':
            bounds = dict(lower_A=0.0, upper_A=3.675+PAD, method='ANALYTIC_DISJOINT_TORUS_TUBE_WORLD_STRETCH_UPPER_BOUND', converged=None)
        else:
            bounds = geom.gate_upper_bound()
        selected = threshold(bounds, CORE_LIMIT)
        if selected is True:
            core[role].append(i)
        elif selected is None:
            unknown[role].append(i)
        rows.append(dict(engine_id=i, region=role, material=a['material'], species=a['species'],
            source_key=a['source_key'], core_gt5_A=selected, distance_to_effective_boundary=bounds))
    shells = neighbor_shells(config)
    neighbors = coordination(atoms, xyz, shells, core)
    interfaces = initial_interfaces(config, geom, atoms, xyz)
    role_summary = {}
    for role in ROLES:
        role_rows = [r for r in rows if r['region'] == role]
        status = ('N/A_AMORPHOUS_SPACER' if role == 'spacers' else 'UNRESOLVED_CORE_SELECTION' if unknown[role]
                  else 'N/A_EMPTY_CRYSTAL_CORE' if not core[role] else 'INITIAL_CRYSTAL_CORE_BOUND')
        role_summary[role] = dict(atom_count=len(role_rows), core_count=len(core[role]), core_ids=core[role],
            unresolved_count=len(unknown[role]), unresolved_ids=unknown[role], status=status,
            maximum_distance_upper_bound_A=max((r['distance_to_effective_boundary']['upper_A'] or 0) for r in role_rows),
            core_initial_coordination=neighbors.get(role), core_retention_pass=None)
    require(not core['channel'] and not core['spacers'], 'Thin-role analytic empty-core consequences')
    return dict(status='R1_INITIAL_EFFECTIVE_CAD_CORE_MEASUREMENT', future_coordinates_consumed=False,
        atom_count=4441, optimization_start='Pinned same4441 measured descending endpoint, not earlier raw construction',
        input_receipts=receipts, source_receipt=pin(Path(__file__).resolve()),
        distance_definition='World Cartesian Euclidean distance to ORIGINAL effective material CAD boundary including declared ownership subtractions; no atomic vacancy surface invention',
        effective_regions=dict(channel='channel_raw minus contacts_raw', contacts='contacts_raw',
            gate='gate_raw minus contacts_raw minus spacers_raw', spacers='spacers_raw'),
        membership_level_is_distance=False, numerical_arithmetic_allowance_A=PAD,
        surface_distance_target_width_A=DISTANCE_TOL, core_selection='Initial distance strictly greater than 5 A; any interval crossing 5 A is None',
        global_interval_certificate=False, numerical_method_limit='Binary64 geometric bounds with explicit padding; no formal outward-rounded transcendental proof',
        thin_role_proofs=dict(channel='Every tapered-stadium cross section has height <=9 A; distance to its boundary <=4.5 A. Parent maximum stretch 1.05 gives <=4.725 A. Ownership subtraction cannot increase interior clearance.',
            spacers='Two disjoint tori at x=+/-24 A, tube 3.5 A. Maximum world stretch1.05 gives <=3.675 A. Not crystalline Si despite containing Si species.',
            gate='Complete inner-hole/outer-stadium/riser-side/rotated-via-cap complement witness cover bounds device-local clearance by4.75 A. Maximum world stretch1.05 gives <=4.9875 A; see shape-specific proof in gate_upper_bound().'),
        roles=role_summary, core_selection_complete=not any(unknown.values()), rows=rows, coordination_cutoffs=shells,
        C4=dict(criterion_passed=None, scope='Initial core and baseline coordination only; no relaxed endpoint exists',
                empty_core='N/A, never pass', amorphous_spacer='Excluded from crystalline Si4/W8/TiN6 criterion, disclosed'),
        C6=dict(interface_definitions=interfaces, initial_readout=interface_readout(interfaces, xyz),
            definition_frozen_from_initial_only=True, criterion_passed=None, report_only=True,
            gate_spacer_geometry='Gate maximum local|x|16 A and nearest torus local|x|20.5 A leave a4.5A gap; recipe6A proximity exists without a shared CAD interface. Its boundary mixing width is N/A.',
            energy_curve='Use actual minimization log thermo PotEng samples; this initial geometry reader creates no energy curve'),
        C5_initial=dict(denominator=4441, outside_original_effective_CAD_count=0, beyond1_5_A_count=0,
            beyond1_5_A_fraction=0.0, numerically_unresolved_count=0, criterion_passed=True,
            scope='Initial state only: all4441 strict effective-CAD interior, outside distance exactly0; no final-state credit',
            minimum_membership_level_local_A_not_distance=min(membership.values())),
        engine_calls=0, constructor_calls=0, remote_calls=0, optimizer_calls=0,
        CPU_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall,
        RSS_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def measure_final(xyz_by_id, initial_report):
    """Return C4/C5 measurements; never reselect the frozen initial cores."""
    config, meta, receipts = load_sources()
    atoms, geom = meta['atoms'], R1Geometry(config)
    require(set(xyz_by_id) == set(range(1, 4442)), 'Final coordinates must have every original R1 ID')
    xyz = {i: np.asarray(xyz_by_id[i], dtype=float) for i in xyz_by_id}
    require(all(x.shape == (3,) and np.isfinite(x).all() for x in xyz.values()), 'Finite complete final XYZ')
    require(initial_report['input_receipts'] == receipts, 'Same pinned initial core sources')
    require(initial_report['source_receipt'] == pin(Path(__file__).resolve()), 'Frozen geometry/source semantics unchanged')
    core = {r: initial_report['roles'][r]['core_ids'] for r in ROLES}
    shells = neighbor_shells(config)
    require(shells == initial_report['coordination_cutoffs'], 'Frozen source shell midpoint cutoffs')
    neighbors = coordination(atoms, xyz, shells, core)
    originals = {a['engine_id']: np.asarray(a['xyz_A']) for a in atoms}
    c4roles = {}
    for role in ROLES:
        ids = core[role]
        if role == 'spacers' or initial_report['roles'][role]['unresolved_count'] or not ids:
            c4roles[role] = dict(passed=None, status=initial_report['roles'][role]['status'], count=len(ids))
            continue
        rms = math.sqrt(math.fsum(float(np.sum((xyz[i]-originals[i])**2)) for i in ids)/len(ids))
        fraction = neighbors[role]['fraction']
        c4roles[role] = dict(count=len(ids), RMS_displacement_A=rms, retained_bulk_coordination_fraction=fraction,
            passed=(rms <= .2 and fraction >= .95), coordination=neighbors[role], status='MEASURED_FROZEN_INITIAL_CORE')
    initial_by_role = {r: [a['engine_id'] for a in atoms if a['region'] == r] for r in ROLES}
    trees = {r: cKDTree(np.asarray([originals[i] for i in ids])) for r, ids in initial_by_role.items()}
    crossings = []
    for a in atoms:
        i, role = a['engine_id'], a['region']
        _, nearest = trees[role].query(xyz[i], eps=0)
        witness = originals[initial_by_role[role][int(nearest)]]
        bounds = geom.outside_distance(role, xyz[i], witness)
        crossings.append(dict(engine_id=i, region=role, outside_distance_bounds=bounds,
                              beyond1_5_A=threshold(bounds, CROSSING_LIMIT)))
    ntrue = sum(r['beyond1_5_A'] is True for r in crossings)
    nuncertain = sum(r['beyond1_5_A'] is None for r in crossings)
    c5 = False if ntrue/4441 >= .01 else True if (ntrue+nuncertain)/4441 < .01 else None
    applicable = [v['passed'] for v in c4roles.values() if v['status'] == 'MEASURED_FROZEN_INITIAL_CORE']
    c4 = False if False in applicable else None if not initial_report['core_selection_complete'] or not applicable else True
    na_roles = [role for role, value in c4roles.items() if value['status'].startswith('N/A')]
    return dict(C4=dict(passed_applicable_initial_cores=c4, by_role=c4roles, empty_core='N/A, not pass',
            aggregation_scope='Only nonempty frozen initial crystal cores; no preservation conclusion for N/A roles',
            N_A_roles=na_roles, all_roles_core_preservation_passed=None,
            status='APPLICABLE_CORES_PASSED_WITH_NA_ROLES' if c4 is True and na_roles else 'APPLICABLE_CORE_RESULT'),
        C5=dict(passed=c5, denominator=4441, definite_beyond1_5_A_count=ntrue, unresolved_count=nuncertain,
            fraction_bounds=[ntrue/4441, (ntrue+nuncertain)/4441], original_role_denominators={r: len(ids) for r, ids in initial_by_role.items()},
            threshold='Original effective CAD OUT world Euclidean distance >1.5 A; fraction strictly <1%', rows=crossings),
        C6=dict(readout=interface_readout(initial_report['C6']['interface_definitions'], xyz),
                report_only=True, criterion_passed=None, frozen_initial_cohorts=True),
        engine_calls=0, constructor_calls=0, remote_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial-output', type=Path, default=HERE/'initial-core.json')
    args = parser.parse_args()
    require(args.initial_output.resolve() == HERE/'initial-core.json', 'Only authorized initial-core.json output')
    require(not args.initial_output.exists(), 'Preserve existing initial-core.json')
    report = measure_initial()
    data = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    require(len(data) <= 4000000, 'Initial geometry output budget4MB')
    with args.initial_output.open('xb') as stream:
        stream.write(data)
    print(json.dumps(dict(status=report['status'], core_selection_complete=report['core_selection_complete'],
        roles={r: {k: report['roles'][r][k] for k in ('atom_count', 'core_count', 'unresolved_count', 'status')} for r in ROLES},
        output=pin(args.initial_output), CPU_seconds=report['CPU_seconds'], wall_seconds=report['wall_seconds'])))


if __name__ == '__main__':
    main()
