"""Screen declared construction geometry without changing a candidate.

The caller supplies source-site ownership using the constructor's geometry
evaluator. This module does not infer boundary intent, chemical bonds, source
templates, or physical strain limits. Outside the occupied CAD may be an outer
surface, a cavity, or a crop boundary. No site is deleted to improve a screen.
"""

from collections import Counter
from itertools import combinations
import json

import numpy as np
from scipy.spatial import cKDTree

try:
    from .local_crystal_geometry import tetrahedral_geometry
except ImportError:
    from local_crystal_geometry import tetrahedral_geometry


def _positive(value, name):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def screen_candidate(atoms, source_slots, *, pair_floor_A, neighbor_rules,
                     templates, require_single_component=True, rank_rtol=1e-10):
    """Return construction eligibility under explicitly supplied conditions.

    ``atoms`` contains id, material, species, and xyz_A. ``source_slots`` maps
    every atom ID to source neighbors, each with neighbor_key, position_A,
    inside_regions, and present_id. These source references are never emitted
    as atoms. A missing site inside its own material is an error; a source site
    replaced at a material interface is reported separately.

    ``neighbor_rules`` defines an undirected distance graph, with unordered
    material pairs and optional unordered species pairs. A pair becomes an
    edge if any matching rule includes its distance. Unlisted pairs have no
    graph edge, even if close; all pairs still undergo the separation check.

    Only materials explicitly assigned ``'tetrahedral'`` in ``templates`` get
    the four-neighbor/nondegeneracy test. It applies to bulk and interface
    hosts whose entire four-slot source stencil lies inside occupied CAD.
    Externally clipped hosts retain their source accounting but are excluded
    from this interior template test. Angular q and center coordinates remain
    descriptors, with no physical acceptance threshold. Empty stencils do
    not establish an interior environment or an external-cut singleton.

    An eligible result means only that these declared geometric necessities
    were satisfied. It does not certify physical stability or convergence.
    """
    floor = _positive(pair_floor_A, "pair_floor_A")
    rank_rtol = float(rank_rtol)
    if not np.isfinite(rank_rtol) or not 0 < rank_rtol < 1:
        raise ValueError("rank_rtol must be finite and between zero and one")
    if not isinstance(require_single_component, bool):
        raise ValueError("require_single_component must be boolean")
    if not isinstance(atoms, list) or not atoms:
        raise ValueError("atoms must be a nonempty list")

    by_id = {}
    for atom in atoms:
        atom_id = atom["id"]
        if not isinstance(atom_id, int) or isinstance(atom_id, bool) or atom_id <= 0 or atom_id in by_id:
            raise ValueError("atom IDs must be distinct positive integers")
        if any(not isinstance(atom[k], str) or not atom[k] for k in ("material", "species")):
            raise ValueError("material and species must be nonempty strings")
        position = np.asarray(atom["xyz_A"], dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError(f"atom {atom_id} must have three finite coordinates")
        by_id[atom_id] = atom
    ids = sorted(by_id)
    positions = np.asarray([by_id[i]["xyz_A"] for i in ids], dtype=float)
    if not isinstance(source_slots, dict) or set(source_slots) != set(ids):
        raise ValueError("source_slots must cover every atom ID exactly")
    materials = {a["material"] for a in atoms}
    if any(m not in materials or name != "tetrahedral" for m, name in templates.items()):
        raise ValueError("templates must name present materials and supported 'tetrahedral' templates")

    parsed_rules = []
    for rule in neighbor_rules:
        pair = rule["materials"]
        if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(m, str) or not m for m in pair):
            raise ValueError("each neighbor rule needs two material names")
        cutoff = _positive(rule["cutoff_A"], "neighbor cutoff_A")
        allowed = rule["allowed_species_pairs"]
        if allowed is not None:
            if not isinstance(allowed, list) or any(not isinstance(p, list) or len(p) != 2
                    or any(not isinstance(s, str) or not s for s in p) for p in allowed):
                raise ValueError("allowed_species_pairs must be null or a list of species pairs")
            allowed = {tuple(sorted(p)) for p in allowed}
        parsed_rules.append((tuple(sorted(pair)), cutoff, allowed))

    issues = []

    def issue(reason, atom_ids, severity="ERROR", **details):
        issues.append({"reason": reason, "severity": severity,
                       "atom_ids": sorted(set(atom_ids)), **details})

    tree = cKDTree(positions)
    if len(ids) > 1:
        nearest, _ = tree.query(positions, k=2)
        minimum_distance = float(nearest[:, 1].min())
    else:
        minimum_distance = None
    floor_pairs = []
    for i, j in sorted(tree.query_pairs(floor)):
        distance = float(np.linalg.norm(positions[j] - positions[i]))
        if distance < floor:
            pair = {"atom_ids": [ids[i], ids[j]], "distance_A": distance}
            floor_pairs.append(pair)
            issue("FAIL_PAIR_SEPARATION", pair["atom_ids"], distance_A=distance,
                  required_minimum_A=floor)

    neighbors = {i: [] for i in ids}
    edges = []
    max_cutoff = max((r[1] for r in parsed_rules), default=0.0)
    for i, j in sorted(tree.query_pairs(max_cutoff)):
        left, right = by_id[ids[i]], by_id[ids[j]]
        material_pair = tuple(sorted((left["material"], right["material"])))
        species_pair = tuple(sorted((left["species"], right["species"])))
        distance = float(np.linalg.norm(positions[j] - positions[i]))
        matching = [k for k, (pair, cutoff, allowed) in enumerate(parsed_rules)
                    if pair == material_pair and distance <= cutoff
                    and (allowed is None or species_pair in allowed)]
        if not matching:
            continue
        neighbors[ids[i]].append(ids[j])
        neighbors[ids[j]].append(ids[i])
        edges.append({"atom_ids": [ids[i], ids[j]], "distance_A": distance,
                      "matching_rule_indices": matching})

    components = []
    unvisited = set(ids)
    while unvisited:
        seed = min(unvisited)
        pending, component = [seed], []
        unvisited.remove(seed)
        while pending:
            atom_id = pending.pop()
            component.append(atom_id)
            for other_id in neighbors[atom_id]:
                if other_id in unvisited:
                    unvisited.remove(other_id)
                    pending.append(other_id)
        components.append(sorted(component))
    components.sort(key=lambda c: (-len(c), c[0]))

    source_counts = Counter()
    host_rows = []
    singleton_rows = []
    for atom_id in ids:
        atom = by_id[atom_id]
        slots = source_slots[atom_id]
        if not isinstance(slots, list):
            raise ValueError(f"source slots for atom {atom_id} must be a list")
        slot_rows, seen_keys = [], set()
        for slot in slots:
            if not isinstance(slot["neighbor_key"], list) or not slot["neighbor_key"]:
                raise ValueError("neighbor_key must be a nonempty list")
            encoded_key = json.dumps(slot["neighbor_key"], sort_keys=True, allow_nan=False)
            if encoded_key in seen_keys:
                raise ValueError(f"duplicate source slot for atom {atom_id}")
            seen_keys.add(encoded_key)
            point = np.asarray(slot["position_A"], dtype=float)
            if point.shape != (3,) or not np.isfinite(point).all():
                raise ValueError("source slot position must contain three finite coordinates")
            inside = slot["inside_regions"]
            if not isinstance(inside, list) or any(m not in materials for m in inside) or len(set(inside)) != len(inside):
                raise ValueError("inside_regions must list distinct declared material names")
            present = slot["present_id"]
            if present is not None and (not isinstance(present, int) or isinstance(present, bool)
                                        or present not in by_id or present == atom_id):
                raise ValueError("source present_id must identify a distinct retained atom or be null")
            own = atom["material"] in inside
            if present is not None:
                category = "RETAINED_SOURCE_NEIGHBOR"
                if not own or by_id[present]["material"] != atom["material"]:
                    issue("FAIL_SOURCE_SLOT_PRESENT_OWNERSHIP", [atom_id, present],
                          neighbor_key=slot["neighbor_key"], inside_regions=inside)
            elif own:
                category = "MISSING_OWNED_SOURCE"
                issue("FAIL_MISSING_OWNED_SOURCE", [atom_id],
                      neighbor_key=slot["neighbor_key"], position_A=slot["position_A"],
                      inside_regions=inside)
            elif inside:
                category = "MATERIAL_INTERFACE_CUT"
            else:
                category = "OUTSIDE_OCCUPIED_CAD"
            source_counts[category] += 1
            slot_rows.append({"neighbor_key": list(slot["neighbor_key"]),
                              "position_A": point.tolist(), "inside_regions": list(inside),
                              "present_id": present, "classification": category})

        all_inside = bool(slots) and all(s["inside_regions"] for s in slots)
        all_own = bool(slots) and all(atom["material"] in s["inside_regions"] for s in slots)
        across = any(any(m != atom["material"] for m in s["inside_regions"]) for s in slots)
        context = ("INTERIOR_INTERFACE" if all_inside and across else
                   "INTERIOR_BULK" if all_own else
                   "CAD_BOUNDARY_SOURCE_CUT" if slots and not all_inside else
                   "NO_SOURCE_STENCIL")
        template = {"declared": templates.get(atom["material"]),
                    "status": "NOT_DECLARED" if atom["material"] not in templates
                    else "NOT_TESTED_AT_CAD_BOUNDARY", "measurement": None}
        if atom["material"] in templates and all_inside:
            if len(slots) != 4:
                template["status"] = "INVALID_SOURCE_STENCIL"
                issue("FAIL_DECLARED_TETRAHEDRAL_SOURCE_STENCIL", [atom_id],
                      source_slot_count=len(slots))
            elif len(neighbors[atom_id]) != 4:
                template["status"] = "FLAG_NEIGHBOR_COUNT"
                issue("FAIL_TETRAHEDRAL_NEIGHBOR_COUNT", [atom_id],
                      neighbor_ids=sorted(neighbors[atom_id]), observed_count=len(neighbors[atom_id]))
            else:
                vectors = np.asarray([by_id[j]["xyz_A"] for j in neighbors[atom_id]]) - np.asarray(atom["xyz_A"])
                if np.any(np.linalg.norm(vectors, axis=1) == 0):
                    template["status"] = "FLAG_ZERO_LENGTH_NEIGHBOR"
                    issue("FAIL_ZERO_LENGTH_TEMPLATE_NEIGHBOR", [atom_id],
                          neighbor_ids=sorted(neighbors[atom_id]))
                else:
                    measured = tetrahedral_geometry(vectors, rank_rtol=rank_rtol)
                    template["measurement"] = measured
                    template["status"] = ("NO_TESTED_OBSTRUCTION" if measured["affine_rank"] == 3
                                          else "FLAG_DEGENERATE_TETRAHEDRON")
                    if measured["affine_rank"] != 3:
                        issue("FAIL_DEGENERATE_TETRAHEDRON", [atom_id],
                              neighbor_ids=sorted(neighbors[atom_id]), affine_rank=measured["affine_rank"])
        elif atom["material"] in templates and not slots:
            template["status"] = "NOT_ASSESSED_NO_SOURCE_STENCIL"
            issue("FAIL_MISSING_DECLARED_TEMPLATE_SOURCE_STENCIL", [atom_id])

        if not neighbors[atom_id]:
            singleton = ("EXTERNAL_CUT_SINGLETON" if slots and all(not s["inside_regions"] for s in slots)
                         else "UNRESOLVED_SINGLETON")
            singleton_rows.append({"atom_id": atom_id, "classification": singleton,
                                   "source_slot_count": len(slots)})
            issue(singleton, [atom_id], severity="DIAGNOSTIC")
        host_rows.append({"atom_id": atom_id, "material": atom["material"], "species": atom["species"],
                          "context": context, "neighbor_ids": sorted(neighbors[atom_id]),
                          "source_slots": slot_rows, "template": template})

    if require_single_component and len(components) != 1:
        issue("FAIL_REQUIRED_SINGLE_COMPONENT", [i for c in components[1:] for i in c],
              component_sizes=[len(c) for c in components], singleton_contexts=singleton_rows)
    rejected = any(row["severity"] == "ERROR" for row in issues)
    return {
        "decision": "REJECT_CONSTRUCTION" if rejected else "ELIGIBLE_FOR_DECLARED_GEOMETRIC_OPTIMIZATION",
        "issues": issues,
        "summary": {"atoms": len(ids), "minimum_pair_distance_A": minimum_distance,
                    "pair_floor_A": floor, "pair_floor_violations": len(floor_pairs),
                    "source_slot_count": sum(source_counts.values()),
                    "source_slot_classification_counts": dict(sorted(source_counts.items())),
                    "template_status_counts": dict(sorted(Counter(r["template"]["status"] for r in host_rows).items())),
                    "component_sizes": [len(c) for c in components],
                    "singleton_count": len(singleton_rows),
                    "error_count": sum(i["severity"] == "ERROR" for i in issues)},
        "pair_floor_violations": floor_pairs,
        "graph": {"kind": "DECLARED_DISTANCE_GRAPH_NOT_CHEMICAL_BONDS", "edges": edges,
                  "components": components, "require_single_component": require_single_component},
        "hosts": host_rows, "singletons": singleton_rows,
        "rank_rtol": rank_rtol, "coordinate_changes": 0, "physical_acceptance": "NOT_ASSESSED",
    }
