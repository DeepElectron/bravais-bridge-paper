#!/usr/bin/env python3
"""R2 actual REGION initial cores and memory-only final C4/C5 readout.

This is a measurement of the two existing full inventories, not a constructor.
Standard signed distance s is POSITIVE OUTSIDE; the frozen mapper margin is -s.
For loser A minus B, min(-s_A,s_B) is exact INTERIOR boundary clearance. Outside,
max(s_A,-s_B,0) is a LOWER bound, never advertised as exact distance.
"""
from pathlib import Path
from collections import Counter
import hashlib
import itertools
import json
import math
import resource
import signal
import struct
import sys
import time

import numpy as np
import scipy
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REGION = HERE.parent / 'raw-gaa-complete-body-contact-regional-direction-001'
FULL = HERE.parent.parent / 'construction-control/raw-gaa-full-body-contact-001'
CONFIG_PIN = dict(bytes=52518, sha256='482cb024e33b9bd6b8e608dfdaaf89dbd84d872b79dcc739a2e6316afae2dcd2')
ANALYSIS_PIN = dict(bytes=26627, sha256='178c087725f4c784f0130cd87c983c38ed21b52aaebb8dd25199d39de80fa333')
ROLES = {'body': (1, 'Si', 4), 'contact': (2, 'W', 8)}
CORE_LIMIT_A = 5.0
RMS_LIMIT_A = 0.2
BULK_FRACTION = 0.95
CROSSING_LIMIT_A = 1.5
CROSSING_FRACTION = 0.01
PAD_A = 1e-8
BATCH = 32768
MAX_OUTPUT_BYTES = 100_000_000


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def receipt(path, expected=None):
    path = Path(path).resolve()
    payload = path.read_bytes()  # Only small sources/results call this function.
    result = dict(path=str(path), bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    if expected:
        require(all(result[k] == expected[k] for k in ('bytes', 'sha256')), 'Source pin: '+str(path))
    return result


def array_pins(arrays):
    return {k: dict(dtype=v.dtype.str, shape=list(v.shape),
                    sha256=hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest())
            for k, v in arrays.items()}


def geometries(config):
    nodes = {n['id']: n for n in config['base_config']['scene']['nodes']}
    centers = {}

    def center(key):
        if key not in centers:
            n = nodes[key]
            t = n['transform']
            require(t['rotation_rad'] == [0., 0., 0.] and t['scale'] == [1., 1., 1.],
                    'R2 only translation, no distorted primitive distance')
            parent = np.zeros(3) if n['parent'] is None else center(n['parent'])
            centers[key] = parent + np.asarray(t['translation_A'], dtype=float)
        return centers[key]

    result = {}
    for role in ROLES:
        g = nodes[role]['geometry']
        require(g['kind'] == 'rounded_box', 'Actual R2 rounded-box CAD')
        half = np.asarray(g['size_A'], dtype=float)/2
        radius = float(g['radius_A'])
        require(0 < radius <= np.min(half), 'Valid inset-box plus ball')
        result[role] = dict(center_A=center(role).tolist(), half_A=half.tolist(), radius_A=radius)
    expected_xz = {'body': [[359.7993333333333, 450.3148888888889], [314.54155555555553, 635.8717777777778]],
                   'contact': [[448.6177222222222, 461.06361111111113], [307.75288888888883, 642.6604444444445]]}
    for role, g in result.items():
        c, h = np.asarray(g['center_A']), np.asarray(g['half_A'])
        aabb = np.column_stack((c-h, c+h))
        require(np.max(np.abs(aabb[[0, 2]]-expected_xz[role])) < 1e-10,
                'Complete parent-chain world AABB matches source-authority coordinates')
        g['world_AABB_A'] = aabb.tolist()
    return result


def signed_distance(xyz, geometry):
    """True Euclidean rounded-box SDF; positive outside, negative inside."""
    q = np.abs(xyz-np.asarray(geometry['center_A']))-(np.asarray(geometry['half_A'])-geometry['radius_A'])
    return np.linalg.norm(np.maximum(q, 0.), axis=1)+np.minimum(np.max(q, axis=1), 0.)-geometry['radius_A']


def numerical_pad(xyz, geometry):
    """Conservative arithmetic allowance; not a formal directed-rounding proof."""
    scale = 1+np.max(np.abs(xyz), axis=1)
    scale += max(max(np.abs(g['center_A']))+max(g['half_A']) for g in geometry.values())
    return np.maximum(PAD_A, 128*np.finfo(float).eps*scale)


def effective_levels(xyz, types, geometry, winner):
    """Positive inside effective region. Outside its negative is a lower bound."""
    s = {r: signed_distance(xyz, g) for r, g in geometry.items()}
    level = np.empty(len(xyz))
    for role, (typ, _, _) in ROLES.items():
        mask = types == typ
        level[mask] = -s[role][mask]
        if role != winner:
            level[mask] = np.minimum(level[mask], s[winner][mask])
    return level


def source_shells(config):
    result = {}
    for role, (_, species, target) in ROLES.items():
        source = config['base_config']['sources_by_region'][role]['source']
        cell = np.asarray(source['cell_columns_A'], dtype=float)
        basis = np.asarray(source['basis_cartesian_A'], dtype=float)
        require(np.max(np.abs(cell-np.eye(3)*cell[0, 0])) < 1e-12, 'Declared cubic source')
        require(set(source['basis_species']) == {species}, 'Same-species source only')
        shells = []
        for i, p in enumerate(basis):
            distances = []
            for tile in itertools.product(range(-2, 3), repeat=3):
                for j, q in enumerate(basis):
                    if tile == (0, 0, 0) and i == j:
                        continue
                    distances.append(float(np.linalg.norm(q+cell@np.asarray(tile)-p)))
            distances.sort()
            first = distances[0]
            second = next(d for d in distances if d > first+1e-8)
            require(sum(abs(d-first) < 1e-8 for d in distances) == target, 'Source first-shell multiplicity')
            shells.append([first, second])
        require(np.max(np.ptp(np.asarray(shells), axis=0)) < 1e-10, 'Source basis shell agreement')
        first, second = shells[0]
        result[role] = dict(material=species, source_id=source['source_id'],
            cubic_lattice_parameter_A=float(cell[0, 0]), first_shell_A=first,
            second_shell_A=second, cutoff_A=(first+second)/2, expected_coordination=target,
            definition='Midpoint of first two distinct complete source-shell distances; same species only',
            provenance='Pinned config.base_config.sources_by_region.'+role+'.source',
            enumeration='Every basis host in complete [-2,2]^3 conventional source cells; rigid W pose preserves distances')
    return result


def read_atomic_once(path, expected, wanted_count, trace_expected, composition):
    """Read/hash each byte once, retain the actual world coordinates by original ID."""
    ids = np.empty(wanted_count, dtype=np.int32)
    types = np.empty(wanted_count, dtype=np.uint8)
    xyz = np.empty((wanted_count, 3), dtype=np.float64)
    digest, trace = hashlib.sha256(), hashlib.sha256()
    nbytes, count, declared = 0, 0, None
    bounds, masses, in_atoms = {}, {}, False
    with Path(path).open('rb') as stream:
        for raw in stream:
            digest.update(raw)
            nbytes += len(raw)
            text = raw.decode('ascii').strip()
            if not text:
                continue
            fields = text.split()
            if not in_atoms:
                if len(fields) == 2 and fields[1] == 'atoms':
                    declared = int(fields[0])
                elif len(fields) == 4 and fields[2:] in (['xlo', 'xhi'], ['ylo', 'yhi'], ['zlo', 'zhi']):
                    bounds[fields[2][0]] = [float(fields[0]), float(fields[1])]
                elif len(fields) == 4 and fields[2] == '#' and fields[3] in ('Si', 'W'):
                    masses[int(fields[0])] = (float(fields[1]), fields[3])
                elif text == 'Atoms # atomic':
                    in_atoms = True
                continue
            require(len(fields) == 5 and count < wanted_count, 'Exactly one complete atomic frame')
            gid, typ = int(fields[0]), int(fields[1])
            require(gid == count+1 and typ in (1, 2), 'Every sequential original ID and valid material type')
            point = [float(v) for v in fields[2:]]
            require(all(math.isfinite(v) for v in point), 'Every actual initial coordinate finite')
            ids[count], types[count], xyz[count] = gid, typ, point
            trace.update(struct.pack('>IBddd', gid, typ, *point))
            count += 1
    pin = dict(path=str(Path(path).resolve()), bytes=nbytes, sha256=digest.hexdigest())
    require(all(pin[k] == expected[k] for k in ('bytes', 'sha256')), 'Actual input byte/SHA pin')
    require(count == declared == wanted_count and len(bounds) == 3, 'Full ID inventory/header/bounds')
    require(masses == {1: (28.085, 'Si'), 2: (183.84, 'W')}, 'Actual type/material masses')
    require(trace.hexdigest() == trace_expected, 'Complete existing native-bound ID/type/XYZ trace')
    require({s: int(np.count_nonzero(types == t)) for _, (t, s, _) in ROLES.items()} == composition,
            'Every material occurrence retained')
    box = np.asarray([bounds[a] for a in 'xyz'])
    require(np.isfinite(box).all() and np.all(box[:, 0] < box[:, 1]), 'Finite valid engine bounds')
    require(np.all((xyz > box[:, 0]) & (xyz < box[:, 1])), 'All original coordinates strictly inside engine box')
    return dict(ids=ids, types=types, xyz_A=xyz), pin, box.tolist(), trace.hexdigest()


def coordination_counts(xyz, types, core_state, shells):
    """Core counts against ALL same-species atoms, no full adjacency/pair list."""
    low = np.full(len(xyz), -1, dtype=np.int16)
    high = np.full(len(xyz), -1, dtype=np.int16)
    stats = {}
    for role, (typ, _, target) in ROLES.items():
        hosts = np.flatnonzero((types == typ) & (core_state == 1))
        tree = cKDTree(xyz[types == typ])
        for start in range(0, len(hosts), BATCH):
            which = hosts[start:start+BATCH]
            points = xyz[which]
            pad = max(PAD_A, 256*np.finfo(float).eps*(1+float(np.max(np.abs(xyz[types == typ])))))
            lo = tree.query_ball_point(points, shells[role]['cutoff_A']-pad, eps=0, return_length=True, workers=1)-1
            hi = tree.query_ball_point(points, shells[role]['cutoff_A']+pad, eps=0, return_length=True, workers=1)-1
            require(np.all(lo >= 0) and np.all(hi < 32767), 'Neighbor counts fit saved exact integer arrays')
            low[which], high[which] = lo, hi
        l, h = low[hosts], high[hosts]
        certain = int(np.count_nonzero((l == target) & (h == target)))
        possible = int(np.count_nonzero((l <= target) & (h >= target)))
        stats[role] = dict(core_count=len(hosts), expected_coordination=target,
            count_histogram_lower=dict(sorted(Counter(map(int, l)).items())),
            count_histogram_upper=dict(sorted(Counter(map(int, h)).items())),
            neighbor_threshold_unknown_hosts=int(np.count_nonzero(l != h)),
            correct_bulk_coordination_definite=certain, correct_bulk_coordination_possible=possible,
            correct_fraction_lower=certain/len(hosts) if len(hosts) else None,
            correct_fraction_upper=possible/len(hosts) if len(hosts) else None,
            status='MEASURED' if len(hosts) else 'N/A_EMPTY_CRYSTAL_CORE')
        del tree
    return low, high, stats


def c5_bounds(xyz, frozen, geometry, winner):
    """Distance intervals to original effective CAD, using only validated IN witnesses."""
    types = frozen['types']
    level = effective_levels(xyz, types, geometry, winner)
    pad = numerical_pad(xyz, geometry)
    lower = np.maximum(0., -level-pad)
    upper = np.full(len(xyz), np.inf)
    inside_now = level-pad > 0
    upper[inside_now] = 0.
    # A same-ID initial point is a valid witness only if independently strict IN.
    valid_initial = frozen['initial_membership'] == 1
    witness = valid_initial & ~inside_now
    upper[witness] = np.linalg.norm(xyz[witness]-frozen['xyz_A'][witness], axis=1)+pad[witness]
    # Tighten only unresolved external points; nearest inside ATOM is an upper witness.
    for role, (typ, _, _) in ROLES.items():
        unresolved = np.flatnonzero((types == typ) & (lower <= CROSSING_LIMIT_A) & (upper > CROSSING_LIMIT_A))
        pool = frozen['xyz_A'][(types == typ) & valid_initial]
        if len(unresolved) and len(pool):
            tree = cKDTree(pool)
            for start in range(0, len(unresolved), BATCH):
                which = unresolved[start:start+BATCH]
                d, _ = tree.query(xyz[which], k=1, eps=0, workers=1)
                upper[which] = np.minimum(upper[which], d+pad[which])
            del tree
    true = lower > CROSSING_LIMIT_A
    false = upper <= CROSSING_LIMIT_A
    require(not np.any(true & false), 'Consistent lower and witnessed upper distance bounds')
    unknown = ~(true | false)
    counts = dict(definite_exceedance_count=int(np.count_nonzero(true)),
                  definite_nonexceedance_count=int(np.count_nonzero(false)),
                  unknown_count=int(np.count_nonzero(unknown)))
    n = len(xyz)
    f_low = counts['definite_exceedance_count']/n
    f_high = (counts['definite_exceedance_count']+counts['unknown_count'])/n
    passed = True if f_high < CROSSING_FRACTION else False if f_low >= CROSSING_FRACTION else None
    byrole = {}
    for role, (typ, _, _) in ROLES.items():
        mask = types == typ
        byrole[role] = dict(atom_count=int(np.count_nonzero(mask)),
            definite_exceedance_count=int(np.count_nonzero(true & mask)),
            definite_nonexceedance_count=int(np.count_nonzero(false & mask)),
            unknown_count=int(np.count_nonzero(unknown & mask)),
            strict_effective_IN_now=int(np.count_nonzero(inside_now & mask)))
    return dict(**counts, denominator=n, fraction_lower=f_low, fraction_upper=f_high,
        passed=passed, by_role=byrole, limit_A=CROSSING_LIMIT_A, required_fraction_strictly_less_than=CROSSING_FRACTION,
        lower_method='max(s_own,-s_winner,0) for loser; max(s_own,0) for winner; standard SDF positive outside; arithmetic padding subtracted',
        upper_method='0 for validated current IN; same-ID displacement only from validated strict initial IN; nearest validated same-role initial IN atom if unresolved',
        unresolved_rule='Retain unknown; refine only if total inventory fraction interval crosses 1%; no max-SDF-as-exact-distance claim')


def measure_final(final_ids, final_types, final_xyz_A, initial_report, frozen_arrays):
    """PURE MEMORY API. Returns C4/C5 only; no IO, engine, construction or new IDs.

    Caller supplies complete original-ID ordered finite arrays plus npz arrays.
    Empty initial cores remain N/A; unknown initial core identities block C4 pass.
    This API does not award overall C1-C6 acceptance or claim physical validity.
    """
    frozen = {k: np.asarray(v) for k, v in frozen_arrays.items()}
    require(array_pins(frozen) == initial_report['frozen_array_pins'], 'Frozen initial arrays unchanged')
    xyz = np.asarray(final_xyz_A, dtype=np.float64)
    require(np.array_equal(final_ids, frozen['ids']) and np.array_equal(final_types, frozen['types']),
            'Complete original final ID/type inventory; no reclassification')
    require(xyz.shape == frozen['xyz_A'].shape and np.isfinite(xyz).all(), 'Complete finite final XYZ')
    shells = initial_report['coordination_cutoffs']
    _, _, coord = coordination_counts(xyz, frozen['types'], frozen['core_state'], shells)
    roles, applicable, has_na, selection_unknown = {}, [], False, False
    for role, (typ, _, _) in ROLES.items():
        mask = (frozen['types'] == typ) & (frozen['core_state'] == 1)
        unknown = int(np.count_nonzero((frozen['types'] == typ) & (frozen['core_state'] == 0)))
        selection_unknown |= bool(unknown)
        c = coord[role]
        if np.any(mask):
            delta = xyz[mask]-frozen['xyz_A'][mask]
            rms = math.sqrt(float(np.mean(np.sum(delta*delta, axis=1))))
            rms_pass = True if rms+PAD_A <= RMS_LIMIT_A else False if rms-PAD_A > RMS_LIMIT_A else None
            bulk_pass = True if c['correct_fraction_lower'] >= BULK_FRACTION else False if c['correct_fraction_upper'] < BULK_FRACTION else None
            passed = False if rms_pass is False or bulk_pass is False else True if rms_pass is True and bulk_pass is True and not unknown else None
            applicable.append(passed)
            roles[role] = dict(**c, core_selection_unknown_count=unknown, RMS_displacement_A=rms,
                RMS_passed=rms_pass, bulk_coordination_passed=bulk_pass, passed=passed)
        else:
            has_na = True
            roles[role] = dict(**c, core_selection_unknown_count=unknown, RMS_displacement_A=None, passed=None)
    passed_applicable = False if False in applicable else True if applicable and all(x is True for x in applicable) and not selection_unknown else None
    return dict(C4=dict(roles=roles, passed_applicable_initial_cores=passed_applicable,
        all_roles_core_preservation_passed=passed_applicable if not has_na else None,
        explicit_N_A_roles=[r for r, v in roles.items() if v['core_count'] == 0],
        RMS_limit_A=RMS_LIMIT_A, required_bulk_fraction=BULK_FRACTION),
        C5=c5_bounds(xyz, frozen, initial_report['geometry'], initial_report['winner_region']),
        engine_calls=0, constructor_calls=0, remote_calls=0)


def main():
    started_cpu, started_wall = time.process_time(), time.monotonic()
    small_pins = [receipt(FULL/'config.json', CONFIG_PIN),
                  receipt(REGION/'analysis-001/result.json', ANALYSIS_PIN),
                  receipt(REGION/'export-001/result.json'),
                  receipt(FULL/'source-authority.json'), receipt(FULL/'family_child.py'),
                  receipt(FULL/'runtime/csg_atom_mapping.py'), receipt(Path(__file__))]
    config = json.loads((FULL/'config.json').read_text())
    analysis = json.loads((REGION/'analysis-001/result.json').read_text())
    exported = json.loads((REGION/'export-001/result.json').read_text())
    require(analysis['passed'] and analysis['all1457403_returned_rows_checked'] and exported['passed'],
            'Existing complete actual endpoint qualification')
    geometry, shells = geometries(config), source_shells(config)
    require(config['winner_regions'] == ['body', 'contact'], 'Actual two-case ownership family')
    require(len(config['facets']) == 1 and config['facets'][0]['id'] == 'h111-positive', 'Actual W facet')
    rotation = np.asarray(config['facets'][0]['rotation_matrix'])
    require(np.max(np.abs(rotation.T@rotation-np.eye(3))) < 1e-12 and abs(np.linalg.det(rotation)-1) < 1e-12,
            'Actual W source pose is rigid; no source shell strain')
    results = {}
    for owner in ('body', 'contact'):
        case_cpu, case_wall = time.process_time(), time.monotonic()
        case = analysis['cases'][owner]
        path = REGION/'input'/(owner+'-endpoint.atomic.data')
        saved, input_pin, box, trace = read_atomic_once(path, exported['cases'][owner]['endpoint_receipt'],
            case['atom_count'], case['full_ID_type_XYZ_trace_SHA256'], case['composition'])
        xyz, types = saved['xyz_A'], saved['types']
        clearance = effective_levels(xyz, types, geometry, owner)
        pad = numerical_pad(xyz, geometry)
        membership = np.where(clearance-pad > 0, 1, np.where(clearance+pad < 0, -1, 0)).astype(np.int8)
        core = np.where(clearance-pad > CORE_LIMIT_A, 1,
                        np.where(clearance+pad <= CORE_LIMIT_A, -1, 0)).astype(np.int8)
        saved.update(effective_level_A=clearance, initial_membership=membership, core_state=core)
        low, high, coord = coordination_counts(xyz, types, core, shells)
        saved.update(initial_core_coordination_lower=low, initial_core_coordination_upper=high)
        roles = {}
        for role, (typ, species, _) in ROLES.items():
            m = types == typ
            roles[role] = dict(material=species, atom_count=int(np.count_nonzero(m)),
                strict_effective_IN_count=int(np.count_nonzero((membership == 1) & m)),
                strict_effective_OUT_count=int(np.count_nonzero((membership == -1) & m)),
                membership_unknown_count=int(np.count_nonzero((membership == 0) & m)),
                core_selection_unknown_count=int(np.count_nonzero((core == 0) & m)),
                core_count=int(np.count_nonzero((core == 1) & m)),
                min_effective_level_A=float(np.min(clearance[m])), max_effective_level_A=float(np.max(clearance[m])),
                nearest_to_5A_threshold_absolute_margin_A=float(np.min(np.abs(clearance[m]-CORE_LIMIT_A))),
                initial_core_coordination=coord[role])
        npz = HERE/('initial-coordinates-'+owner+'.npz')
        require(not npz.exists(), 'Fresh measured arrays, preserve previous products')
        np.savez(npz, **saved)
        report = dict(status='ACTUAL_COMPLETE_REGION_INITIAL_GEOMETRY_MEASURED_NOT_FINAL_ACCEPTANCE',
            atom_count=len(xyz), winner_region=owner, geometry=geometry, engine_box_A=box,
            roles=roles, coordination_cutoffs=shells, initial_C5=c5_bounds(xyz, saved, geometry, owner),
            distance_definition='World Euclidean to original effective material CAD including continuous ownership cut; native vacancies do not create extra CAD surfaces',
            SDF_sign='s>0 outside; s<0 inside; frozen mapper primitive_signed_margin=-s',
            effective_level_definition='winner=-s_own; loser=min(-s_own,s_winner); positive inside; exact interior clearance, negative outside is only a distance lower bound',
            core_selection='Fixed original IDs with effective interior world clearance lower bound >5A at optimization starting REGION state',
            core_limit_A=CORE_LIMIT_A, arithmetic_allowance_A_minimum=PAD_A,
            numerical_method='Binary64 rounded-box norm with per-row max(1e-8,128eps*coordinate/geometry scale) allowance; unknown retained; not formal directed-rounding certification',
            global_exact_distance_solver_required=False, final_coordinates_consumed=False,
            all_input_ID_type_XYZ_bound_to_existing_actual_trace=True, full_ID_type_XYZ_trace_SHA256=trace,
            inherited_complete_native_identity_SHA256=case['inherited_complete_native_identity_SHA256'],
            native_identity_provenance='Existing pinned REGION analysis binds every original EXTXYZ native identity to the complete original-ID/type/XYZ trace; this measurement does not rescan model/ledger/EXTXYZ',
            input_receipts=small_pins+[input_pin], frozen_arrays_receipt=receipt_small_array_file(npz),
            frozen_array_pins=array_pins(saved),
            frozen_arrays_schema=dict(ids='original engine ID, row=id-1', types='1=Si/body,2=W/contact',
                xyz_A='actual world optimization initial coordinates, no translation', effective_level_A='signed effective level, see definition',
                initial_membership='1=strict effective IN,-1=strict OUT,0=unknown', core_state='1=definite >5A core,-1=definite noncore,0=threshold unknown',
                initial_core_coordination_lower='same-species neighbors cutoff-pad; -1 outside definite core',
                initial_core_coordination_upper='same-species neighbors cutoff+pad; -1 outside definite core'),
            final_api='measure_final(final_ids,final_types,final_xyz_A,initial_report,frozen_arrays): pure memory; complete original IDs/types required; C4/C5 only',
            local_case_CPU_seconds=time.process_time()-case_cpu, local_case_wall_seconds=time.monotonic()-case_wall,
            RSS_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024),
            runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, executable=sys.executable),
            engine_calls=0, constructor_calls=0, optimizer_calls=0, remote_calls=0,
            scientific_scope='Initial geometry and source-shell counts only; no convergence, chemical bond, material truth or full physical qualification')
        output = HERE/('initial-geometry-'+owner+'.json')
        require(not output.exists(), 'Fresh initial report')
        with output.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        results[owner] = dict(result_receipt=receipt(output), arrays_receipt=report['frozen_arrays_receipt'], roles=roles)
        require(sum(p.stat().st_size for p in HERE.iterdir() if p.is_file()) <= MAX_OUTPUT_BYTES, '100MB output budget')
        del saved, xyz, types, clearance, pad, membership, core, low, high
    print(json.dumps(dict(cases=results, CPU_seconds=time.process_time()-started_cpu,
        wall_seconds=time.monotonic()-started_wall,
        RSS_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024),
        output_bytes=sum(p.stat().st_size for p in HERE.iterdir() if p.is_file()), engine_calls=0, remote_calls=0), indent=2))


def receipt_small_array_file(path):
    """Hash saved arrays in chunks without another source-coordinate read."""
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=h.hexdigest())


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CPU, (150, 151))
    signal.alarm(180)
    main()
