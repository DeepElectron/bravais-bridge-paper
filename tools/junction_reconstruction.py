"""Bounded planar or signed-circular Si/SiGe source reconstruction.

Retained source identities and four-slot cohorts stay fixed. Graph selection
forbids triangles, permits four-rings, and applies necessary CAD pair bounds.
One cold geometric embedding and one returned-state contact-length minimax
follow. These are local numerical attempts, not chemical or physical proofs.
No benchmark artifacts, precomputed graphs, or final coordinates are loaded.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.sparse import csc_matrix

try:
    from .junction_candidate_quality import screen_candidate
    from .local_crystal_geometry import paired_neighborhood
except ImportError:
    from junction_candidate_quality import screen_candidate
    from local_crystal_geometry import paired_neighborhood


class SignedCircularCAD:
    def __init__(self, domain):
        self.g=domain['geometry']; self.shape=domain['shape']
        self.sigma=self.shape['sigma']; self.R=float(self.shape['radius_A'])
        assert self.sigma in (-1,1) and self.R>0
        self.frame=np.asarray(self.g.get('frame_columns',np.eye(3)),float)
        self.origin=np.asarray(self.g.get('origin_A',[0,0,0]),float)
        assert np.allclose(self.frame.T@self.frame,np.eye(3),atol=1e-12,rtol=0) and np.linalg.det(self.frame)>0
        self.half=self.g['reference_arc_length_A']/2
        assert 0<self.half/self.R<math.pi/2
        assert min(self.R+self.sigma*v for b in self.g['normal_bounds_A'].values() for v in b)>0

    def coordinates_and_jacobian(self, points):
        p=np.asarray(points,float).reshape(-1,3); local=(p-self.origin)@self.frame
        x,y,z=local.T; w=self.R+self.sigma*z; rho=np.hypot(y,w)
        assert np.all(rho>0), 'Polar axis is outside the scoped coupon/motion domain.'
        s=self.R*np.arctan2(y,w); u=self.sigma*(rho-self.R)
        jac=np.zeros((len(p),3,3)); jac[:,0,0]=1
        jac[:,1,1]=self.R*w/rho**2; jac[:,1,2]=-self.sigma*self.R*y/rho**2
        jac[:,2,1]=self.sigma*y/rho; jac[:,2,2]=w/rho
        return np.column_stack((x,s,u)),jac@self.frame.T

    def residuals_and_jacobian(self, points, materials, *, upper_margin_A=1e-8):
        q,jac=self.coordinates_and_jacobian(points); bounds=np.asarray([self.g['normal_bounds_A'][m] for m in materials])
        residual=np.column_stack((q[:,0],self.g['extrusion_X_A']-upper_margin_A-q[:,0],
            q[:,1]+self.half,self.half-upper_margin_A-q[:,1],q[:,2]-bounds[:,0],bounds[:,1]-upper_margin_A-q[:,2]))
        return residual,np.stack((jac[:,0],-jac[:,0],jac[:,1],-jac[:,1],jac[:,2],-jac[:,2]),axis=1)

    def membership(self, points):
        q,_=self.coordinates_and_jacobian(points); q=q.copy(); snap=self.g['boundary_snap_A']
        bounds=((0,self.g['extrusion_X_A']),(-self.half,self.half),
                sorted({v for b in self.g['normal_bounds_A'].values() for v in b}))
        for col,values in enumerate(bounds):
            for limit in values: q[np.abs(q[:,col]-limit)<=snap,col]=limit
        common=(q[:,0]>=0)&(q[:,0]<self.g['extrusion_X_A'])&(q[:,1]>=-self.half)&(q[:,1]<self.half)
        return {m:common&(q[:,2]>=lo)&(q[:,2]<hi) for m,(lo,hi) in self.g['normal_bounds_A'].items()}

    def interface_distance_A(self, points, interface_u_A=0.):
        q,_=self.coordinates_and_jacobian(points)
        return np.abs(q[:,2]-interface_u_A)

    def necessary_pair_bound(self, host, first, second, cutoff_A, cap_A):
        """Exact lower bound using a permissive full annular cylinder.

        The radial sqrt is enclosed by rational endpoints, not a rounded
        floating decision. Arc/extrusion/host-motion conditions are omitted.
        Every neighbor receives the whole cap, including fixed neighbors.
        """
        assert np.array_equal(self.frame,np.eye(3)) and np.array_equal(self.origin,[0,0,0])
        f=lambda x:Fraction(str(x)); encode=lambda x:[x.numerator,x.denominator]
        a,b=([f(v) for v in p['xyz_A']] for p in (first,second)); R=f(self.shape['radius_A'])
        midpoint=[(x+y)/2 for x,y in zip(a,b)]
        rho2=midpoint[1]**2+(R+self.sigma*midpoint[2])**2
        denominator=10**12
        root=math.isqrt((rho2.numerator*denominator**2)//rho2.denominator)
        rho_lo=Fraction(root,denominator)
        rho_hi=rho_lo if rho_lo**2==rho2 else Fraction(root+1,denominator)
        assert rho_lo**2<=rho2<=rho_hi**2
        guard=max(f(self.g['boundary_snap_A']),Fraction(1,10**10))
        radii=sorted(R+self.sigma*f(v) for v in self.g['normal_bounds_A'][host['material']])
        annulus_lo,annulus_hi=radii[0]-guard,radii[1]+guard
        distance_lower=max(Fraction(0),annulus_lo-rho_hi,rho_lo-annulus_hi)
        variance=sum((x-y)**2 for x,y in zip(a,b))/4
        lower=variance+distance_lower**2
        allowed=(f(cutoff_A)+f(cap_A)+Fraction(1,10**9)+3*guard)**2
        if lower<=allowed: return None
        return {'host_id':host['id'],'neighbor_ids':[first['id'],second['id']],
            'host_material':host['material'],'sigma':self.sigma,
            'relaxed_annular_radius_bounds_A':[encode(annulus_lo),encode(annulus_hi)],
            'midpoint_radius_squared_A2':encode(rho2),'radius_sqrt_interval_A':[encode(rho_lo),encode(rho_hi)],
            'guarded_lower_squared_A2':encode(lower),'guarded_allowed_squared_A2':encode(allowed),
            'guarded_gap_squared_A2':encode(lower-allowed),
            'scope':'Necessary rejection only; full annular cylinder is a superset of actual signed-circular CAD.'}


_OUTPUT_CHECK = None  # Optional aggregate-byte callback supplied by the process owner.


def _save(path, value):
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if _OUTPUT_CHECK is not None:
        _OUTPUT_CHECK(len(payload.encode("utf-8")))
    with Path(path).open("x") as stream:
        stream.write(payload)


def _adjacency(ids, edges):
    result = {i: set() for i in ids}
    for i, j in edges:
        result[i].add(j); result[j].add(i)
    return result


def _triangles(ids, edges):
    neighbors = _adjacency(ids, edges)
    return sorted((i, j, k) for i in ids for j in sorted(neighbors[i]) if j > i
                  for k in sorted(neighbors[i] & neighbors[j]) if k > j)


def _components(ids, edges):
    neighbors = _adjacency(ids, edges); remaining = set(ids); result = []
    while remaining:
        queue = [min(remaining)]; remaining.remove(queue[0]); component = []
        while queue:
            i = queue.pop(); component.append(i)
            for j in sorted(neighbors[i] & remaining):
                remaining.remove(j); queue.append(j)
        result.append(sorted(component))
    return sorted(result, key=lambda c: (-len(c), c[0]))


def _four_cycles(ids, edges):
    neighbors = _adjacency(ids, edges); cycles = set()
    for i, j in combinations(ids, 2):
        for a, b in combinations(sorted(neighbors[i] & neighbors[j]), 2):
            sequence = (i, a, j, b)
            cycles.add(min(tuple(s[k:]+s[:k]) for s in (sequence, sequence[::-1]) for k in range(4)))
    return sorted(cycles)


def _cad_pair_bound(host, first, second, normal_bounds, cutoff, cap, snap):
    """Exact decimal-representation midpoint identity, with outward guards.

    A permissive closed halfspace omits host lateral bounds and its motion
    ball. Every neighbor is given the full cap even when actually fixed.
    Rejection therefore remains necessary for any smaller support mask.
    """
    rational = lambda x: Fraction(str(x))
    a, b = ([rational(v) for v in atom["xyz_A"]] for atom in (first, second))
    side = "lower" if host["material"] == "SiGe" else "upper"
    boundary = rational(normal_bounds[host["material"]][0 if side == "lower" else 1])
    coordinate_guard = max(rational(snap), Fraction(1, 10**10))
    radius_guard = Fraction(1, 10**9)
    midpoint = (a[2]+b[2])/2
    variance = sum((x-y)**2 for x, y in zip(a, b))/4
    relaxed = boundary-coordinate_guard if side == "lower" else boundary+coordinate_guard
    gap = max(Fraction(0), relaxed-midpoint if side == "lower" else midpoint-relaxed)
    lower = variance+gap**2
    allowed = (rational(cutoff)+rational(cap)+radius_guard+3*coordinate_guard)**2
    if lower <= allowed:
        return None
    encode = lambda x: [x.numerator, x.denominator]
    return {"host_id": host["id"], "neighbor_ids": [first["id"], second["id"]],
            "halfspace_side": side, "boundary_A": encode(boundary),
            "guarded_lower_squared_A2": encode(lower), "guarded_allowed_squared_A2": encode(allowed),
            "guarded_gap_squared_A2": encode(lower-allowed),
            "coordinate_component_guard_A": encode(coordinate_guard),
            "extra_radius_guard_A": encode(radius_guard)}


def prepare_problem(model, domain, quality, motion):
    """Derive native/potential graphs, support and source priors from inputs."""
    truebend = model.get("construction", {}).get("construction_mode") == "coherent_convex_circular_bend"
    truebend_repair = truebend and motion.get("truebend_local_repair") == "native_preserving_single_embedding"
    if truebend and not truebend_repair:
        raise ValueError("Legacy reconstruction is not validated for coherent_convex_circular_bend source construction")
    if model.get("construction", {}).get("periodicity") != [False, False, False]:
        raise ValueError("Explicit finite FFF construction required")
    if domain["kind"] != "curved_layers" or domain["shape"]["sigma"] not in (-1, 0, 1):
        raise ValueError("Reconstruction requires planar or signed-circular curved_layers")
    curved = domain["shape"]["sigma"] != 0
    circular = SignedCircularCAD(domain) if curved else None
    geometry = deepcopy(domain["geometry"])
    if (not np.array_equal(geometry.get("frame_columns", np.eye(3)), np.eye(3))
            or not np.array_equal(geometry.get("origin_A", [0, 0, 0]), [0, 0, 0])):
        raise ValueError("Reconstruction currently supports the identity CAD frame only")
    atoms = sorted(deepcopy(model["atoms"]), key=lambda a: a["id"])
    ids = [a["id"] for a in atoms]; byid = {a["id"]: a for a in atoms}
    if len(byid) != len(atoms) or {a["material"] for a in atoms} != {"Si", "SiGe"}:
        raise ValueError("Distinct original IDs and Si/SiGe materials required")
    if any(a["species"] not in ("Si", "Ge") for a in atoms):
        raise ValueError("Only Si/Ge species have been scoped for reconstruction")
    if set(geometry["normal_bounds_A"]) != {"Si", "SiGe"}:
        raise ValueError("CAD must name both materials")
    interface = geometry["normal_bounds_A"]["Si"][1]
    if interface != geometry["normal_bounds_A"]["SiGe"][0]:
        raise ValueError("Si below SiGe with one shared planar interface required")
    rules = quality["neighbor_rules"]; cutoffs = {float(r["cutoff_A"]) for r in rules}
    if (len(cutoffs) != 1 or {tuple(sorted(r["materials"])) for r in rules}
            != {("Si", "Si"), ("Si", "SiGe"), ("SiGe", "SiGe")}
            or any(r.get("allowed_species_pairs") is not None for r in rules)
            or quality["templates"] != {"Si": "tetrahedral", "SiGe": "tetrahedral"}
            or not quality.get("require_single_component", True)):
        raise ValueError("Uniform complete Si/SiGe neighbor rules and tetrahedral templates required")
    cutoff = cutoffs.pop(); floor = float(quality["pair_floor_A"]); cap = float(motion["per_atom_cap_A"])
    if not (0 < floor < cutoff and cap > 0):
        raise ValueError("Positive cap and pair floor below contact cutoff required")
    required_support = "all_retained_atoms" if truebend_repair else "interface_band_plus_native_onehop"
    if motion.get("support_rule") != required_support:
        raise ValueError(f"Explicit {required_support} support required")
    if truebend_repair and not curved:
        raise ValueError("Truebend repair requires the saved signed-circular CAD")
    slots = {int(k): deepcopy(v) for k, v in model["source_slots"].items()}
    if set(slots) != set(ids) or any(len(s) != 4 for s in slots.values()):
        raise ValueError("Every original host must have exactly four source slots")
    native = set(); contexts = {}; shells = {}; source_keys = {tuple(a["source_key"]): a["id"] for a in atoms}
    if len(source_keys) != len(atoms):
        raise ValueError("Original source identities must be distinct")
    for i in ids:
        material = byid[i]["material"]; own = []; inside = []; across = []
        for slot in slots[i]:
            j = slot["present_id"]; regions = slot["inside_regions"]
            own.append(material in regions); inside.append(bool(regions)); across.append(any(m != material for m in regions))
            if j is not None:
                if (j not in byid or j == i or byid[j]["material"] != material
                        or source_keys.get(tuple(slot["neighbor_key"])) != j
                        or np.linalg.norm(np.asarray(slot["position_A"])-byid[j]["xyz_A"]) > 1e-9):
                    raise ValueError("Native slots must refer to unchanged retained source positions/identities")
                native.add(tuple(sorted((i, j))))
            elif material in regions:
                raise ValueError("An owned source slot is missing from the original crop")
        contexts[i] = ("INTERIOR_INTERFACE" if all(inside) and any(across) else
                       "INTERIOR_BULK" if all(own) else "CAD_BOUNDARY_SOURCE_CUT")
        ghost_position = "prebend_position_A" if truebend_repair else "position_A"
        host_position = "prebend_xyz_A" if truebend_repair else "xyz_A"
        shells[i] = float(np.mean([np.linalg.norm(np.asarray(s[ghost_position])-byid[i][host_position]) for s in slots[i]]))
        if not np.isfinite(shells[i]) or shells[i] <= 0:
            raise ValueError("Finite nonzero original source shell required")
    native = sorted(native); adjacency = _adjacency(ids, native)
    bounds = []
    for i in ids:
        upper = 4-len(adjacency[i])
        if upper < 0:
            raise ValueError("Retained native degree exceeds four")
        bounds.append({"id": i, "context": contexts[i], "native_degree": len(adjacency[i]),
                       "lower": upper if contexts[i] != "CAD_BOUNDARY_SOURCE_CUT" else 0, "upper": upper})
    capacity = {r["id"]: r["upper"] for r in bounds}
    p0 = {i: np.asarray(byid[i]["xyz_A"]) for i in ids}
    if not truebend_repair and any(np.linalg.norm(p0[i]-p0[j]) > cutoff for i, j in native):
        raise ValueError("A retained native edge exceeds the declared cutoff")
    potential = sorted((i, j) for i in ids for j in ids if i < j
        and byid[i]["material"] != byid[j]["material"] and capacity[i] and capacity[j]
        and np.linalg.norm(p0[i]-p0[j]) <= cutoff+2*cap)
    variable = {p: k for k, p in enumerate(potential)}; union = set(native)|set(potential)
    rows = [{"kind": "cross_degree", "host_id": b["id"],
             "variable_indices": [k for p, k in variable.items() if b["id"] in p],
             "lower": b["lower"], "upper": b["upper"]} for b in bounds]
    for cycle in _triangles(ids, union):
        optional = [variable[p] for p in sorted(tuple(sorted(e)) for e in combinations(cycle, 2)) if p in variable]
        if not optional:
            raise ValueError("Immutable retained native triangle")
        rows.append({"kind": "no_triangle", "vertices": list(cycle),
                     "variable_indices": optional, "lower": 0, "upper": len(optional)-1})
    cad_clauses = []; union_neighbors = _adjacency(ids, union)
    for i in ids:
        for j, k in combinations(sorted(union_neighbors[i]), 2):
            edges = [tuple(sorted((i, j))), tuple(sorted((i, k)))]
            optional = [variable[p] for p in edges if p in variable]
            if not optional:
                continue
            bound = (circular.necessary_pair_bound(byid[i], byid[j], byid[k], cutoff, cap) if curved else
                     _cad_pair_bound(byid[i], byid[j], byid[k], geometry["normal_bounds_A"], cutoff, cap, geometry["boundary_snap_A"]))
            if bound:
                cad_clauses.append(bound)
                rows.append({"kind": "guarded_CAD_pair", "host_id": i, "neighbor_ids": [j, k],
                             "variable_indices": optional, "lower": 0, "upper": len(optional)-1})
    costs_exact = [sum((Fraction(str(p0[i][d]))-Fraction(str(p0[j][d])))**2 for d in range(3)) for i, j in potential]
    if truebend_repair:
        # This source declares no physical pins. All retained atoms receive the
        # separately declared local working cap, including stretched outer rows.
        seed = set(ids)
    elif curved:
        distances = circular.interface_distance_A([p0[i] for i in ids], interface)
        seed = {i for i, distance in zip(ids, distances) if distance <= float(motion["interface_band_A"])}
    else:
        seed = {i for i in ids if abs(p0[i][2]-interface) <= float(motion["interface_band_A"])}
    mobile = sorted(seed | {j for i in seed for j in adjacency[i]}); fixed = sorted(set(ids)-set(mobile))
    if not mobile:
        raise ValueError("Declared support has no mobile atoms")
    problem = {"atoms": atoms, "source_slots": slots, "CAD": geometry, "quality": deepcopy(quality),
            "motion": deepcopy(motion), "ids": ids, "contexts": contexts, "source_shell_lengths_A": shells,
            "native_edges": [list(e) for e in native], "potential_cross_edges": [list(e) for e in potential],
            "node_cross_degree_bounds": bounds, "integer_rows": rows, "guarded_CAD_pair_witnesses": cad_clauses,
            "objective_source_squared_distance_A2": [float(c) for c in costs_exact],
            "objective_exact_rational_A2": [[c.numerator, c.denominator] for c in costs_exact],
            "mobile_atom_ids": mobile, "fixed_atom_ids": fixed, "support_seed_ids": sorted(seed),
            "cutoff_A": cutoff, "pair_floor_A": floor, "cap_A": cap,
            "policy": {"forbid_triangles": True, "four_rings_permitted": True,
                       "source_cut_boundary_degree_upper": 4, "source_cohorts_frozen": True,
                       "scope": "Finite identity-frame planar Si/SiGe tetrahedral source crops"}}
    if curved:
        problem["CAD_shape"] = deepcopy(domain["shape"])
        problem["policy"]["scope"] = "Finite identity-frame signed-circular Si/SiGe tetrahedral source crops; affine crystals clipped by CAD, not bent lattices"
    if truebend_repair:
        problem["native_length_priors_A"] = [
            {"atom_ids": [i, j], "length_A": float(np.linalg.norm(
                np.asarray(byid[i]["prebend_xyz_A"])-byid[j]["prebend_xyz_A"]))}
            for i, j in native]
        problem["policy"].update(
            scope="Local displacement of this coherent-convex-bend inventory in its unchanged CAD",
            native_prior_state="PLACED_STRAIGHT_PREIMAGE",
            physical_anchor_count=0,
            working_domain="All retained atoms mobile; explicit per-atom world-displacement cap")
    return problem


def select_contact_graph(problem, output, *, wall_seconds):
    """One MILP call; persist the raw primal before exact integer readback."""
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    _save(output/"problem.json", problem)
    edges = problem["potential_cross_edges"]; rows = problem["integer_rows"]; count = len(edges)
    if not count:
        raise ValueError("No active potential cross edges")
    matrix = np.zeros((len(rows), count), dtype=np.int8)
    for i, row in enumerate(rows):
        matrix[i, row["variable_indices"]] = 1
    lower = [r["lower"] for r in rows]; upper = [r["upper"] for r in rows]
    start = time.process_time()
    with warnings.catch_warnings(record=True) as noted:
        warnings.simplefilter("always")
        _save(output/"solver-started.json", {"MILP_invocation_attempts": 1})
        result = milp(np.asarray(problem["objective_source_squared_distance_A2"]),
            integrality=np.ones(count), bounds=Bounds(np.zeros(count), np.ones(count)),
            constraints=LinearConstraint(csc_matrix(matrix), lower, upper),
            options={"time_limit": wall_seconds, "threads": 1, "presolve": True, "mip_rel_gap": 0.})
    raw = {"status_code": int(result.status), "success": bool(result.success), "message": str(result.message),
           "x_unrounded": None if result.x is None else result.x.tolist(),
           "objective_value": None if result.fun is None else float(result.fun),
           "mip_gap": None if getattr(result, "mip_gap", None) is None else float(result.mip_gap),
           "mip_dual_bound": None if getattr(result, "mip_dual_bound", None) is None else float(result.mip_dual_bound),
           "warnings": [str(w.message) for w in noted], "CPU_seconds": time.process_time()-start,
           "solver_calls": 1, "objective_scope": "Original squared source-contact distance proxy, not energy"}
    _save(output/"solver-return.json", raw)
    witness = None
    if result.x is not None:
        binary = np.rint(result.x).astype(int)
        if np.max(abs(result.x-binary)) <= 1e-7 and np.all((binary == 0)|(binary == 1)):
            lhs = matrix.astype(np.int64)@binary
            if all(lo <= int(value) <= hi for value, lo, hi in zip(lhs, lower, upper)):
                selected = [e for e, bit in zip(edges, binary) if bit]
                graph = problem["native_edges"]+selected
                components = _components(problem["ids"], graph)
                if not _triangles(problem["ids"], graph) and len(components) == 1:
                    witness = {"selected_cross_edges": selected, "binary_vector": binary.tolist(),
                               "integer_row_values": lhs.tolist(), "components": components,
                               "four_cycles_permitted": [list(c) for c in _four_cycles(problem["ids"], graph)]}
    status = ("INTEGER_VERIFIED_CONNECTED_CAD_CONDITIONED_GRAPH" if witness else
              "NUMERIC_SOLVER_REPORTED_INFEASIBLE" if result.status == 2 else "UNRESOLVED_GRAPH_ATTEMPT")
    outcome = {"status": status, "witness": witness, "solver_return": raw,
               "geometry_or_physical_credit": False}
    _save(output/"result.json", outcome)
    return outcome


class ContactKernel:
    """The measured embedding/cage/epigraph equations with derived dimensions."""
    def __init__(self, problem, cross_edges, *, minimax=False):
        self.problem = problem; self.minimax = minimax
        self.curved = problem.get("CAD_shape", {}).get("sigma", 0) != 0
        self.circular = SignedCircularCAD({"geometry": problem["CAD"], "shape": problem["CAD_shape"]}) if self.curved else None
        atoms = problem["atoms"]; self.atoms = atoms
        self.p0 = np.asarray([a["xyz_A"] for a in atoms]); ididx = {a["id"]: i for i, a in enumerate(atoms)}
        self.mobile = np.asarray([ididx[i] for i in problem["mobile_atom_ids"]], dtype=int)
        self.col = np.full(len(atoms), -1, dtype=int); self.col[self.mobile] = np.arange(len(self.mobile))
        self.cap = problem["cap_A"]; self.cut = problem["cutoff_A"]; self.floor = problem["pair_floor_A"]
        self.cap_squared_inset = float(problem["motion"].get("source_cap_squared_proposal_inset_A2", 0.))
        self.margin = float(problem["motion"].get("distance_construction_margin_A", 1e-5))
        self.cad_upper_margin = float(problem["motion"].get("CAD_upper_construction_margin_A", 1e-8))
        self.lambda_floor = float(problem["motion"].get("cage_minimum_weight", 1e-4))
        self.cage_atol = 1e-8
        self.length_weight = float(problem["motion"].get("length_weight", 10.))
        self.angle_weight = float(problem["motion"].get("angle_weight", 10.))
        self.norm_regularizer = 1e-12
        self.selected_ids = sorted(tuple(sorted(e)) for e in problem["native_edges"]+cross_edges)
        self.length_edges = np.asarray([[ididx[i], ididx[j]] for i, j in self.selected_ids], dtype=int)
        self.native = {tuple(e) for e in problem["native_edges"]}
        shells = {int(i): v for i, v in problem["source_shell_lengths_A"].items()}
        xyz = {a["id"]: np.asarray(a["xyz_A"]) for a in atoms}
        self.length_priors = np.asarray([np.linalg.norm(xyz[i]-xyz[j]) if (i, j) in self.native
                                       else (shells[i]+shells[j])/2 for i, j in self.selected_ids])
        if "native_length_priors_A" in problem:
            priors = {tuple(r["atom_ids"]): float(r["length_A"]) for r in problem["native_length_priors_A"]}
            self.length_priors = np.asarray([priors[e] if e in self.native else (shells[e[0]]+shells[e[1]])/2
                                            for e in self.selected_ids])
        adjacency = _adjacency(problem["ids"], self.selected_ids)
        contexts = {int(i): v for i, v in problem["contexts"].items()}
        host_ids = [i for i in problem["ids"] if contexts[i] != "CAD_BOUNDARY_SOURCE_CUT"]
        if not host_ids:
            raise ValueError("This reconstruction scope requires interior source hosts")
        if any(len(adjacency[i]) != 4 for i in host_ids):
            raise ValueError("Each frozen interior source host requires four selected neighbors")
        self.host_ids = host_ids
        self.cage_hosts = np.asarray([ididx[i] for i in host_ids], dtype=int)
        self.cage_neighbors = np.asarray([[ididx[j] for j in sorted(adjacency[i])] for i in host_ids], dtype=int).reshape((-1, 4))
        self.shell_lengths = np.asarray([shells[i] for i in host_ids])
        self.angle_i, self.angle_j = np.triu_indices(4, 1)
        caps = np.zeros(len(atoms)); caps[self.mobile] = self.cap
        selected = {tuple(sorted(e)) for e in self.length_edges}
        pairs, signs, constants, labels = [], [], [], []
        def add(i, j, sign, constant, label):
            pairs.append((i, j)); signs.append(sign); constants.append(constant); labels.append(label)
        for i, j in combinations(range(len(atoms)), 2):
            length = float(np.linalg.norm(self.p0[i]-self.p0[j])); cap_sum = caps[i]+caps[j]
            if (i, j) in selected:
                if cap_sum:
                    add(i, j, -1., (self.cut-self.margin)**2, "SELECTED_EDGE_UPPER")
                    if length-cap_sum <= self.floor+self.margin:
                        add(i, j, 1., -(self.floor+self.margin)**2, "SELECTED_PAIR_FLOOR")
                elif not self.floor <= length <= self.cut:
                    raise ValueError("An immutable selected fixed edge violates the declared distances")
            elif length-cap_sum <= self.cut+self.margin:
                if not cap_sum:
                    raise ValueError("The selected graph has an immutable unselected fixed pair")
                add(i, j, 1., -(self.cut+self.margin)**2, "UNSELECTED_PAIR_LOWER")
        self.pairs = np.asarray(pairs, dtype=int).reshape((-1, 2))
        self.signs = np.asarray(signs); self.constants = np.asarray(constants); self.labels = labels
        self.nu = len(self.mobile)*3; self.nlambda = len(host_ids)*4
        self.nvariables = self.nu+self.nlambda+int(minimax)
        lo, hi = [], []
        cad = problem["CAD"]; half = cad["reference_arc_length_A"]/2
        if self.curved:
            self.mobile_materials = [atoms[idx]["material"] for idx in self.mobile]
            for idx in self.mobile:
                lo.extend([-self.cap]*3); hi.extend([self.cap]*3)
        else:
            for idx in self.mobile:
                normal_lo, normal_hi = cad["normal_bounds_A"][atoms[idx]["material"]]
                lower = np.array([0., -half, normal_lo]); upper = np.array([cad["extrusion_X_A"], half, normal_hi])-self.cad_upper_margin
                lo.extend(np.maximum(-self.cap, lower-self.p0[idx])); hi.extend(np.minimum(self.cap, upper-self.p0[idx]))
        lo.extend([self.lambda_floor]*self.nlambda); hi.extend([1-3*self.lambda_floor]*self.nlambda)
        if minimax:
            lo.append(0.); hi.append(1.)
        self.lower = np.asarray(lo); self.upper = np.asarray(hi)
        if np.any(self.lower > self.upper):
            raise ValueError("Empty mobile CAD/motion intersection")
        if self.curved:
            membership = self.circular.membership(self.p0)
            for idx in set(range(len(atoms)))-set(self.mobile):
                if not membership[atoms[idx]["material"]][idx]:
                    raise ValueError("Original fixed host is outside its signed-circular material CAD")
        else:
            for idx in set(range(len(atoms)))-set(self.mobile):
                x, y, z = self.p0[idx]; normal_lo, normal_hi = cad["normal_bounds_A"][atoms[idx]["material"]]
                if not (0 <= x < cad["extrusion_X_A"] and -half <= y < half and normal_lo <= z < normal_hi):
                    raise ValueError("Original fixed host is outside strict flat CAD")

    def unpack(self, x):
        p = self.p0.copy(); p[self.mobile] += np.asarray(x[:self.nu]).reshape((-1, 3)); return p

    def objective(self, x):
        if self.minimax:
            gradient = np.zeros(self.nvariables); gradient[-1] = 1.
            return float(x[-1]), gradient
        p = self.unpack(x); v = p[self.length_edges[:, 0]]-p[self.length_edges[:, 1]]
        lengths = np.sqrt(np.einsum("ij,ij->i", v, v)+self.norm_regularizer**2)
        change = lengths-self.length_priors; u = x[:self.nu]
        value = .5*float(u@u)+.5*self.length_weight*float(change@change)
        gradient = np.zeros_like(p); edge_gradient = self.length_weight*change[:, None]*v/lengths[:, None]
        np.add.at(gradient, self.length_edges[:, 0], edge_gradient); np.add.at(gradient, self.length_edges[:, 1], -edge_gradient)
        vectors = p[self.cage_neighbors]-p[self.cage_hosts, None, :]
        norms = np.sqrt(np.einsum("hij,hij->hi", vectors, vectors)+self.norm_regularizer**2)
        vi, vj = vectors[:, self.angle_i], vectors[:, self.angle_j]
        li, lj = norms[:, self.angle_i], norms[:, self.angle_j]
        cosine = np.einsum("hij,hij->hi", vi, vj)/(li*lj); diff = cosine+1/3
        value += .5*self.angle_weight*float(np.sum(self.shell_lengths[:, None]**2*diff**2))
        factor = self.angle_weight*self.shell_lengths[:, None]**2*diff
        gi = factor[:, :, None]*(vj/(li*lj)[:, :, None]-cosine[:, :, None]*vi/li[:, :, None]**2)
        gj = factor[:, :, None]*(vi/(li*lj)[:, :, None]-cosine[:, :, None]*vj/lj[:, :, None]**2)
        np.add.at(gradient, self.cage_neighbors[:, self.angle_i].ravel(), gi.reshape((-1, 3)))
        np.add.at(gradient, self.cage_neighbors[:, self.angle_j].ravel(), gj.reshape((-1, 3)))
        np.add.at(gradient, self.cage_hosts, -np.sum(gi+gj, axis=1))
        return value, np.concatenate([u+gradient[self.mobile].ravel(), np.zeros(self.nlambda)])

    def constraints(self, x):
        p = self.unpack(x); v = p[self.pairs[:, 0]]-p[self.pairs[:, 1]]
        u = x[:self.nu].reshape((-1, 3))
        return np.concatenate([self.signs*np.einsum("ij,ij->i", v, v)+self.constants,
                               self.cap**2-self.cap_squared_inset-np.einsum("ij,ij->i", u, u)])

    def jacobian(self, x):
        p = self.unpack(x); v = 2*self.signs[:, None]*(p[self.pairs[:, 0]]-p[self.pairs[:, 1]])
        count = len(self.pairs); result = np.zeros((count+len(self.mobile), self.nvariables)); rows = np.arange(count)
        for endpoint, sign in ((0, 1.), (1, -1.)):
            columns = self.col[self.pairs[:, endpoint]]; active = columns >= 0
            for component in range(3):
                result[rows[active], columns[active]*3+component] += sign*v[active, component]
        for component in range(3):
            result[count+np.arange(len(self.mobile)), 3*np.arange(len(self.mobile))+component] = -2*x[:self.nu].reshape((-1, 3))[:, component]
        return result

    def circular_constraints(self, x):
        residual, _ = self.circular.residuals_and_jacobian(self.unpack(x)[self.mobile], self.mobile_materials,
                                                         upper_margin_A=self.cad_upper_margin)
        return residual.ravel()

    def circular_jacobian(self, x):
        _, point_jac = self.circular.residuals_and_jacobian(self.unpack(x)[self.mobile], self.mobile_materials,
                                                         upper_margin_A=self.cad_upper_margin)
        result = np.zeros((len(self.mobile)*6, self.nvariables))
        rows = np.arange(len(self.mobile)*6); columns = np.repeat(np.arange(len(self.mobile)), 6)*3
        for component in range(3):
            result[rows, columns+component] = point_jac[:, :, component].ravel()
        return result

    def cage_equations(self, x):
        p = self.unpack(x); weights = x[self.nu:self.nu+self.nlambda].reshape((-1, 4))
        vectors = p[self.cage_neighbors]-p[self.cage_hosts, None, :]
        moment = np.einsum("hi,hij->hj", weights, vectors)/self.shell_lengths[:, None]
        return np.column_stack([weights.sum(axis=1)-1, moment]).ravel()

    def cage_jacobian(self, x):
        p = self.unpack(x); weights = x[self.nu:self.nu+self.nlambda].reshape((-1, 4))
        vectors = (p[self.cage_neighbors]-p[self.cage_hosts, None, :])/self.shell_lengths[:, None, None]
        result = np.zeros((len(self.cage_hosts)*4, self.nvariables))
        for h, host in enumerate(self.cage_hosts):
            rows = h*4+np.arange(1, 4)
            for j, neighbor in enumerate(self.cage_neighbors[h]):
                weight_column = self.nu+h*4+j; result[h*4, weight_column] = 1; result[rows, weight_column] = vectors[h, j]
                if self.col[neighbor] >= 0:
                    for component in range(3):
                        result[rows[component], 3*self.col[neighbor]+component] += weights[h, j]/self.shell_lengths[h]
            if self.col[host] >= 0:
                for component in range(3):
                    result[rows[component], 3*self.col[host]+component] -= weights[h].sum()/self.shell_lengths[h]
        return result

    def contact_epigraph(self, x):
        p = self.unpack(x); v = p[self.length_edges[:, 0]]-p[self.length_edges[:, 1]]
        squared = np.einsum("ij,ij->i", v, v); t = x[-1]; prior_squared = self.length_priors**2
        return np.concatenate([squared-(1-t)**2*prior_squared, (1+t)**2*prior_squared-squared])

    def contact_epigraph_jacobian(self, x):
        p = self.unpack(x); v = 2*(p[self.length_edges[:, 0]]-p[self.length_edges[:, 1]])
        count = len(self.length_edges); result = np.zeros((count*2, self.nvariables)); rows = np.arange(count)
        for endpoint, sign in ((0, 1.), (1, -1.)):
            columns = self.col[self.length_edges[:, endpoint]]; active = columns >= 0
            for component in range(3):
                result[rows[active], columns[active]*3+component] += sign*v[active, component]
                result[count+rows[active], columns[active]*3+component] -= sign*v[active, component]
        result[:count, -1] = 2*(1-x[-1])*self.length_priors**2
        result[count:, -1] = 2*(1+x[-1])*self.length_priors**2
        return result


def measure_state(kernel, state):
    """Actual full endpoint and original-source diagnostics, no physical gate."""
    p = kernel.unpack(state); problem = kernel.problem; atoms = deepcopy(kernel.atoms)
    for atom, xyz in zip(atoms, p):
        atom["xyz_A"] = xyz.tolist()
    slots = {int(i): s for i, s in problem["source_slots"].items()}
    quality = screen_candidate(atoms, slots, **problem["quality"])
    actual = {tuple(sorted(e["atom_ids"])) for e in quality["graph"]["edges"]}
    desired = set(kernel.selected_ids); cad = problem["CAD"]; half = cad["reference_arc_length_A"]/2
    outside = []; circular_clear = True
    if kernel.curved:
        membership = kernel.circular.membership(p)
        outside = [atom["id"] for idx, atom in enumerate(atoms) if not membership[atom["material"]][idx]]
        circular_residual = kernel.circular_constraints(state)
        circular_clear = bool(not outside and circular_residual.min() >= -1e-9)
    else:
        for atom, (x, y, z) in zip(atoms, p):
            lo, hi = cad["normal_bounds_A"][atom["material"]]
            if not (0 <= x < cad["extrusion_X_A"] and -half <= y < half and lo <= z < hi):
                outside.append(atom["id"])
    weights = state[kernel.nu:kernel.nu+kernel.nlambda].reshape((-1, 4)); cages = []
    for h, host in enumerate(kernel.cage_hosts):
        vectors = p[kernel.cage_neighbors[h]]-p[host]
        matrix = np.vstack([vectors.T/kernel.shell_lengths[h], np.ones(4)])
        residual = matrix@weights[h]-[0., 0., 0., 1.]
        singular = np.linalg.svd(matrix, compute_uv=False)
        identifiable = bool(singular[-1] > problem["quality"].get("rank_rtol", 1e-10)*singular[0])
        bary, correction = None, None
        if identifiable:
            q, r = np.linalg.qr(matrix); bary = np.linalg.solve(r, q.T@[0., 0., 0., 1.])
            correction = float(np.linalg.norm(np.linalg.inv(matrix), ord=np.inf)*max(abs(residual)))
        positive = bool(identifiable and weights[h].min() > correction and bary.min() > 0)
        cages.append({"host_atom_id": atoms[host]["id"],
                      "neighbor_ids": [atoms[j]["id"] for j in kernel.cage_neighbors[h]],
                      "auxiliary_weights": weights[h].tolist(), "normalized_equation_residual": residual.tolist(),
                      "actual_barycentric_weights": None if bary is None else bary.tolist(),
                      "augmented_matrix_singular_values": singular.tolist(),
                      "weight_correction_error_bound": correction, "positive_interior_certified": positive})
    cage_clear = (all(r["positive_interior_certified"] for r in cages)
                  and weights.min() >= kernel.lambda_floor-1e-9
                  and np.max(abs(kernel.cage_equations(state))) <= kernel.cage_atol)
    i, j = np.triu_indices(len(atoms), 1); rel0 = kernel.p0[i]-kernel.p0[j]
    du = (p-kernel.p0)[i]-(p-kernel.p0)[j]; speed2 = np.einsum("ij,ij->i", du, du)
    station = np.zeros(len(i)); moving = speed2 > 0
    station[moving] = np.clip(-np.einsum("ij,ij->i", rel0, du)[moving]/speed2[moving], 0., 1.)
    path_distances = np.linalg.norm(rel0+station[:, None]*du, axis=1)
    path_bad = np.flatnonzero(path_distances < kernel.floor)
    contact_rows = []
    for edge, indices, prior in zip(kernel.selected_ids, kernel.length_edges, kernel.length_priors):
        length = float(np.linalg.norm(p[indices[0]]-p[indices[1]])); ratio = length/prior
        contact_rows.append({"atom_ids": list(edge), "kind": "ORIGINAL_NATIVE" if edge in kernel.native else "MEAN_ORIGINAL_SOURCE_SHELL",
                             "prior_length_A": float(prior), "length_A": length, "ratio": ratio,
                             "absolute_relative_error": abs(ratio-1)})
    native_neighbors = _adjacency(problem["ids"], problem["native_edges"])
    idx = {a["id"]: k for k, a in enumerate(atoms)}; fits = []
    for host in problem["ids"]:
        neighbors = sorted(native_neighbors[host]); h = idx[host]
        if not neighbors:
            continue
        reference = np.asarray([kernel.p0[idx[n]]-kernel.p0[h] for n in neighbors])
        current = np.asarray([p[idx[n]]-p[h] for n in neighbors])
        fit = paired_neighborhood(reference, current, rank_rtol=problem["quality"].get("rank_rtol", 1e-10))
        fits.append({"host_atom_id": host, "context": problem["contexts"][host],
                     "fixed_original_native_neighbor_ids": neighbors, "measurement": fit})
    displacement = np.linalg.norm(p-kernel.p0, axis=1)
    fixed = [idx[i] for i in problem["fixed_atom_ids"]]
    degrees = [len(h["neighbor_ids"]) for h in quality["hosts"]]
    clear = bool(quality["decision"].startswith("ELIGIBLE") and actual == desired and not outside and circular_clear
                 and displacement.max() <= kernel.cap+1e-9 and max(degrees) <= 4
                 and not path_bad.size and cage_clear and np.all(p[fixed] == kernel.p0[fixed]))
    epigraph = None
    if kernel.minimax:
        residual = kernel.contact_epigraph(state)
        epigraph = {"returned_t": float(state[-1]), "minimum_squared_row_residual_A2": float(residual.min()),
                    "actual_max_abs_relative_error": max(r["absolute_relative_error"] for r in contact_rows),
                    "clear": bool(0 <= state[-1] <= 1 and residual.min() >= -1e-8
                                  and max(r["absolute_relative_error"] for r in contact_rows) <= state[-1]+1e-9)}
        clear = bool(clear and epigraph["clear"])
    measurement = {"geometric_conditions_clear": clear, "quality": quality, "outside_CAD_ids": outside,
            "target_graph_equal": actual == desired, "maximum_original_displacement_A": float(displacement.max()),
            "fixed_atoms_unchanged": bool(np.all(p[fixed] == kernel.p0[fixed])),
            "cage_clear": bool(cage_clear), "cages": cages, "selected_contact_lengths": contact_rows,
            "contact_epigraph": epigraph, "original_native_neighborhoods": fits,
            "straight_original_to_endpoint_pair_path": {"minimum_pair_distance_A": float(path_distances.min()),
                "pair_count": len(i), "floor_violation_count": len(path_bad),
                "scope": "Pair floor only; original source cages may be nonpositive. Not an ionic path."},
            "atoms": atoms, "physical_acceptance": "NOT_ASSESSED"}
    if kernel.curved:
        measurement["signed_circular_CAD"] = {"shape": problem["CAD_shape"], "ownership_clear": not outside,
            "minimum_mobile_nonlinear_residual_A": float(circular_residual.min()), "nonlinear_rows_clear": circular_clear,
            "arithmetic_residual_atol_A": 1e-9, "acceptance_uses_actual_membership": True,
            "straight_segment_CAD_claim": False}
    return measurement


class _BudgetStop(Exception):
    pass


def _callback_trace_record(iteration, CPU_seconds, variables, objective,
                           minimum_inequality_residual_A2,
                           maximum_cage_equation_residual,
                           minimum_signed_circular_CAD_residual_A=None,
                           *, policy="full_variables"):
    """Pure logging only; compact mode is an explicit caller opt-in."""
    if policy not in ("full_variables", "compact_scalar"):
        raise ValueError("Unknown callback trace policy")
    row = {"iteration": iteration, "CPU_seconds": CPU_seconds,
           "objective": objective,
           "minimum_inequality_residual_A2": minimum_inequality_residual_A2,
           "maximum_cage_equation_residual": maximum_cage_equation_residual}
    if policy == "full_variables":
        row["variables"] = variables
    if minimum_signed_circular_CAD_residual_A is not None:
        row["minimum_signed_circular_CAD_residual_A"] = minimum_signed_circular_CAD_residual_A
    return row


def spatial_attempt(problem, cross_edges, output, budget, *, initial_return=None):
    """Exactly one SLSQP invocation, with true return saved before descriptors."""
    trace_policy = budget.get("trace_policy", "full_variables")
    if trace_policy not in ("full_variables", "compact_scalar"):
        raise ValueError("Unknown callback trace policy")
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    minimax = initial_return is not None; kernel = ContactKernel(problem, cross_edges, minimax=minimax)
    if minimax:
        last = np.asarray(initial_return["returned_variables"], dtype=float)
        if len(last) != kernel.nu+kernel.nlambda:
            raise ValueError("Minimax warm return dimension differs from derived support/cages")
        p = kernel.unpack(last); ratios = np.linalg.norm(p[kernel.length_edges[:, 0]]-p[kernel.length_edges[:, 1]], axis=1)/kernel.length_priors
        last = np.concatenate([last, [float(np.max(abs(ratios-1)))+1e-10]])
        if last[-1] > 1:
            raise ValueError("Warm minimax state lies outside declared t in [0,1]")
    else:
        last = np.concatenate([np.zeros(kernel.nu), np.full(kernel.nlambda, .25)])
    _save(output/"initial-state.json", {"variables": last.tolist(), "mode": "ACTUAL_RETURN_WARM_MINIMAX" if minimax else "SOURCE_CROP_COLD_EMBEDDING",
        "counts": {"atoms": len(kernel.atoms), "mobile": len(kernel.mobile), "fixed": len(problem["fixed_atom_ids"]),
                   "tested_hosts": len(kernel.host_ids), "native_edges": len(problem["native_edges"]),
                   "cross_edges": len(cross_edges), "variables": kernel.nvariables, "pair_rows": len(kernel.pairs),
                   "cap_rows": len(kernel.mobile), "cage_equalities": kernel.nlambda,
                   "length_epigraph_rows": 2*len(kernel.length_edges) if minimax else 0},
        "objective": "t; maximum absolute prior-relative selected-contact length deviation" if minimax else
                     f"0.5sum||u||² + 0.5*{kernel.length_weight}sum(d−Lprior)² + 0.5*{kernel.angle_weight}sum Lshell²(cosθ+1/3)²; engineering penalty, not energy",
        "initial_cage_max_equation_residual": float(np.max(abs(kernel.cage_equations(last))))})
    start = time.process_time(); iteration = 0; solver = None; stop = None; raw = None
    trace = (output/"optimizer-trace.jsonl").open("x")
    def guard():
        if time.process_time()-start > budget["graceful_CPU_seconds"]:
            raise _BudgetStop("CPU_BUDGET")
        if "shared_CPU_start" in budget and time.process_time()-budget["shared_CPU_start"] > budget["shared_graceful_CPU_seconds"]:
            raise _BudgetStop("SHARED_CASE_CPU_BUDGET")
        if trace.tell() > budget["trace_limit_bytes"]:
            raise _BudgetStop("OUTPUT_BUDGET")
    def fun(x):
        guard(); return kernel.objective(x)
    def inequalities(x):
        guard(); return kernel.constraints(x)
    def epigraph(x):
        guard(); return kernel.contact_epigraph(x)
    def callback(x):
        nonlocal last, iteration
        last = np.array(x, copy=True); iteration += 1
        guard(); residual = kernel.constraints(x)
        if minimax:
            residual = np.concatenate([residual, kernel.contact_epigraph(x)])
        row = _callback_trace_record(iteration, time.process_time()-start, last.tolist(),
               kernel.objective(last)[0], float(residual.min()),
               float(np.max(abs(kernel.cage_equations(last)))),
               float(kernel.circular_constraints(last).min()) if kernel.curved else None,
               policy=trace_policy)
        line = json.dumps(row, allow_nan=False)+"\n"
        encoded_line_bytes = len(line.encode("utf-8"))
        if trace.tell()+encoded_line_bytes > budget["trace_limit_bytes"]:
            raise _BudgetStop("TRACE_OUTPUT_BUDGET")
        if _OUTPUT_CHECK is not None:
            _OUTPUT_CHECK(encoded_line_bytes)
        trace.write(line); trace.flush()
    constraints = [{"type": "ineq", "fun": inequalities, "jac": kernel.jacobian},
                   {"type": "eq", "fun": kernel.cage_equations, "jac": kernel.cage_jacobian}]
    if kernel.curved:
        constraints.append({"type": "ineq", "fun": kernel.circular_constraints, "jac": kernel.circular_jacobian})
    if minimax:
        constraints.append({"type": "ineq", "fun": epigraph, "jac": kernel.contact_epigraph_jacobian})
    try:
        _save(output/"optimizer-started.json", {"optimizer_calls": 1})
        solver = minimize(fun, last, method="SLSQP", jac=True, bounds=Bounds(kernel.lower, kernel.upper),
                          constraints=constraints, callback=callback,
                          options={"maxiter": budget["max_iterations"], "ftol": budget["ftol"], "disp": False})
        last = np.array(solver.x, copy=True); stop = "SLSQP_RETURNED"
        raw = {"coordinate_state": "ACTUAL_OPTIMIZER_RETURN", "returned_variables": last.tolist(),
               "solver": {"success": bool(solver.success), "status": int(solver.status), "message": str(solver.message),
                          "iterations": int(solver.nit), "function_evaluations": int(solver.nfev),
                          "gradient_evaluations": int(solver.njev), "objective": float(solver.fun)},
               "CPU_seconds_at_return": time.process_time()-start, "optimizer_calls": 1,
               "mobile_atom_ids": problem["mobile_atom_ids"], "cage_host_ids": kernel.host_ids}
        _save(output/"optimizer-return.json", raw)
    except _BudgetStop as exc:
        stop = str(exc)
    except Exception as exc:
        stop = "SOLVER_EXCEPTION"
        _save(output/"solver-exception.json", {"type": type(exc).__name__, "message": str(exc)})
    finally:
        trace.close()
    if raw is None:
        _save(output/"last-callback.json", {"coordinate_state": "LAST_CALLBACK_NOT_SOLVER_RETURN", "variables": last.tolist(), "iteration": iteration})
    measured = measure_state(kernel, last)
    qualified = raw is not None and measured["geometric_conditions_clear"]
    outcome = {"status": "GEOMETRIC_ENDPOINT_MEASURED" if qualified else "LOCAL_SPATIAL_ATTEMPT_NOT_QUALIFIED",
               "mode": "contact_length_minimax" if minimax else "weighted_source_geometry_embedding",
               "stop": stop, "optimizer_return": raw, "measured": measured,
               "CPU_seconds": time.process_time()-start, "optimizer_calls": 1, "engine_calls": 0,
               "coordinate_state": "ACTUAL_OPTIMIZER_RETURN" if raw is not None else "LAST_CALLBACK_NOT_SOLVER_RETURN",
               "qualified_for_next_numerical_stage": qualified,
               "scope": "Local feasible endpoint evidence only; no global closest/optimal or physical acceptance."}
    _save(output/"result.json", outcome)
    return outcome


def reconstruct_candidate(model, domain, quality, motion, output, budget):
    """Derive and run the three bounded local stages for one public candidate.

    The caller owns construction, full-run CPU limit and extxyz serialization.
    This function never starts interaction engines or remote jobs. Failure or
    unsupported scope leaves the original source constructor model untouched.
    """
    if motion.get("truebend_local_repair") == "native_preserving_single_embedding":
        return reconstruct_truebend_once(model, domain, quality, motion, output, budget)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    problem = prepare_problem(model, domain, quality, motion)
    _save(output/"inputs.json", {"domain": domain, "quality": quality, "motion": motion, "budget": budget,
                               "original_source_case_id": model["case_id"]})
    graph = select_contact_graph(problem, output/"graph", wall_seconds=budget["graph_wall_seconds"])
    if graph["witness"] is None:
        result = {"status": "RECONSTRUCTION_GRAPH_UNRESOLVED_OR_REJECTED", "graph_status": graph["status"],
                  "coordinate_changes": 0, "optimizer_calls": 0, "engine_calls": 0}
        _save(output/"result.json", result); return result
    cross = graph["witness"]["selected_cross_edges"]
    stage_budgets = budget
    if "shared_CPU_start" in budget:
        stage_budgets = deepcopy(budget)
        for name in ("embedding", "minimax"):
            stage_budgets[name]["shared_CPU_start"] = budget["shared_CPU_start"]
            stage_budgets[name]["shared_graceful_CPU_seconds"] = budget["shared_graceful_CPU_seconds"]
    embedding = spatial_attempt(problem, cross, output/"embedding", stage_budgets["embedding"])
    if not embedding["qualified_for_next_numerical_stage"]:
        result = {"status": "RECONSTRUCTION_EMBEDDING_NOT_QUALIFIED", "optimizer_calls": 1, "engine_calls": 0}
        _save(output/"result.json", result); return result
    minimax = spatial_attempt(problem, cross, output/"minimax", stage_budgets["minimax"], initial_return=embedding["optimizer_return"])
    final_model = deepcopy(model)
    final_model["atoms"] = minimax["measured"]["atoms"]
    final_model["source_slots"] = problem["source_slots"]
    final_model["quality"] = minimax["measured"]["quality"]
    final_model["reconstruction"] = {"method": ("signed_circular_CAD_conditioned_no3_allow4_embedding_then_contact_length_minimax" if "CAD_shape" in problem else
                   "CAD_conditioned_no3_allow4_embedding_then_contact_length_minimax"),
        "original_source_cohorts": problem["contexts"], "native_edges": problem["native_edges"], "target_cross_edges": cross,
        "mobile_atom_ids": problem["mobile_atom_ids"], "fixed_atom_ids": problem["fixed_atom_ids"],
        "source_reference": "Original source_slots coordinates/identity/cohorts retained; current xyz is explicit reconstruction",
        "coordinate_state": minimax["coordinate_state"], "physical_acceptance": "NOT_ASSESSED"}
    _save(output/"final-model.json", final_model)
    result = {"status": "GEOMETRIC_RECONSTRUCTION_MEASURED" if minimax["qualified_for_next_numerical_stage"] else "RECONSTRUCTION_MINIMAX_NOT_QUALIFIED",
              "final_model_path": str((output/"final-model.json").resolve()),
              "graph_status": graph["status"], "geometry_clear": minimax["measured"]["geometric_conditions_clear"],
              "actual_max_relative_contact_length_error": minimax["measured"]["contact_epigraph"]["actual_max_abs_relative_error"],
              "counts": {"atoms": len(problem["atoms"]), "native_edges": len(problem["native_edges"]), "cross_edges": len(cross),
                         "mobile": len(problem["mobile_atom_ids"]), "fixed": len(problem["fixed_atom_ids"]),
                         "source_contexts": dict(Counter(problem["contexts"].values()))},
              "MILP_calls": 1, "optimizer_calls": 2, "engine_calls": 0, "remote_calls": 0,
              "limits": ["One exact source crop, one selected graph, two bounded local numerical attempts.",
                         "Four-rings permitted as an explicit construction branch, not a chemistry assertion.",
                         "Lengths, cages, q/angles and original-neighbor fits measured; no chemical threshold invented.",
                         "No physical acceptance, force/ionic convergence or engine-start guarantee."]}
    if "CAD_shape" in problem:
        result["limits"].extend(["Globally affine source crystals clipped by signed-circular material CAD; no bent-lattice or tangent-matching claim.",
            "Endpoint circular CAD only; no whole-line ownership or physical ionic path claim."])
    _save(output/"result.json", result)
    return result


def reconstruct_truebend_once(model, domain, quality, motion, output, budget):
    """One new cross graph and one embedding of an unchanged bent inventory.

    This explicit research branch does not qualify the old source, certify an
    ionic trajectory, preserve exact facet coplanarity after displacement, or
    admit truebend to the legacy two-optimizer route.
    """
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    problem = prepare_problem(model, domain, quality, motion)
    if "native_length_priors_A" not in problem:
        raise ValueError("Saved coherent-convex source and explicit repair scope required")
    graph = select_contact_graph(problem, output/"graph", wall_seconds=budget["graph_wall_seconds"])
    if graph["witness"] is None:
        result = {"status": "TRUEBEND_GRAPH_NOT_QUALIFIED", "geometry_clear": False,
                  "MILP_calls": 1, "optimizer_calls": 0, "engine_calls": 0,
                  "graph_status": graph["status"], "physical_acceptance": "NOT_ASSESSED"}
        _save(output/"result.json", result); return result
    cross = graph["witness"]["selected_cross_edges"]
    embedding_budget = deepcopy(budget["embedding"])
    if "shared_CPU_start" in budget:
        embedding_budget["shared_CPU_start"] = budget["shared_CPU_start"]
        embedding_budget["shared_graceful_CPU_seconds"] = budget["shared_graceful_CPU_seconds"]
    endpoint = spatial_attempt(problem, cross, output/"embedding", embedding_budget)
    raw = endpoint["optimizer_return"]
    formal_success = raw is not None and bool(raw["solver"]["success"])
    producer_clear = formal_success and bool(endpoint["measured"]["geometric_conditions_clear"])
    final = deepcopy(model); final["atoms"] = endpoint["measured"]["atoms"]
    final["quality"] = endpoint["measured"]["quality"]
    final["coordinate_state"] = endpoint["coordinate_state"]
    final["reconstruction"] = {
        "method": "native_preserving_truebend_single_embedding",
        "coordinate_state": endpoint["coordinate_state"], "formal_solver_success": formal_success,
        "native_edges": problem["native_edges"], "target_cross_edges": cross,
        "mobile_atom_ids": problem["mobile_atom_ids"], "fixed_atom_ids": problem["fixed_atom_ids"],
        "original_source_cohorts": problem["contexts"], "per_atom_working_cap_A": problem["cap_A"],
        "native_prior_state": "PLACED_STRAIGHT_PREIMAGE", "physical_anchor_count": 0,
        "source_reference": "Atom bend_geometry, preimage, transforms, phases and source_slots remain immutable source diagnostics; endpoint xyz_A is the actual displaced world coordinate, not a new Phi/J/inverse measurement.",
        "physical_acceptance": "NOT_ASSESSED"}
    _save(output/"final-model.json", final)
    result = {"status": "TRUEBEND_PRODUCER_ENDPOINT_CLEAR_PENDING_INDEPENDENT_READBACK" if producer_clear
              else "TRUEBEND_LOCAL_ATTEMPT_NOT_QUALIFIED", "geometry_clear": False,
              "producer_geometry_clear": producer_clear, "formal_solver_success": formal_success,
              "independent_readback_required": True,
              "final_model_path": str((output/"final-model.json").resolve()),
              "counts": {"atoms": len(problem["atoms"]), "native_edges": len(problem["native_edges"]),
                         "cross_edges": len(cross), "mobile": len(problem["mobile_atom_ids"]),
                         "fixed": len(problem["fixed_atom_ids"]), "cage_hosts": len(endpoint["measured"]["cages"])},
              "MILP_calls": 1, "optimizer_calls": 1, "minimax_calls": 0,
              "constructor_calls": 0, "engine_calls": 0, "remote_calls": 0,
              "scope": "One local geometric endpoint attempt; producer result alone does not establish independent qualification, a whole native/CAD/cage path, exact facet planes, equilibrium or material truth."}
    _save(output/"result.json", result); return result
