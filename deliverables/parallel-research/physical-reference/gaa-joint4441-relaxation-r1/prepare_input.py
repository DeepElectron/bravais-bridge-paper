#!/usr/bin/env python3
"""Bind the measured complete R1 endpoint and measure its initial pair distances.

Local preparation only. Does not upload, launch, change coordinates, or confer
convergence/physical credit. Existing source data and scientific failures stay.
"""
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SOURCE = REPO / 'deliverables/parallel-research/physical-reference/gaa-joint4441-force-step-grace-001'
SOURCES = {
    'atomic': (SOURCE / 'input/candidate.atomic.data',
               '54eee38729e6db0112a5053df6d5cd2a69cab3e0d786b803d4ac1ad75ed8d2ac'),
    'metadata': (SOURCE / 'input/candidate-metadata.json',
                 '56a78188713d63d886a51ab82f16bc47ea5151d822cc2f74dd31f1fc41ea5ac5'),
    'model': (REPO / 'deliverables/parallel-research/physical-reference/gaa-joint4441-force-step-001/attempt-001/model.json',
              'e1e8c2eb5f18188214ed210f7bb3b127227dd8b397d9ea1e3341efe7bf7fd884'),
}
RADII = {'Si': 1.11, 'Ti': 1.60, 'N': 0.71, 'W': 1.62}
RADII_SOURCE = 'https://uspex-team.org/online_utilities/uspex_manual/appendix_radii.html'


def receipt(path):
    raw = path.read_bytes()
    return {'path': str(path.relative_to(REPO)), 'bytes': len(raw),
            'sha256': hashlib.sha256(raw).hexdigest()}


def main():
    if (HERE / 'preparation.json').exists() or (HERE / 'input').exists():
        raise FileExistsError('Local preparation already exists; preserve it.')
    receipts = {}
    for key, (path, digest) in SOURCES.items():
        receipts[key] = receipt(path)
        if receipts[key]['sha256'] != digest:
            raise ValueError('Measured endpoint source changed: ' + key)
    deck = HERE / 'in_relax.lmp'
    receipts['deck'] = receipt(deck)
    receipts['preparer'] = receipt(Path(__file__).resolve())
    metadata = json.loads(SOURCES['metadata'][0].read_text())
    model = json.loads(SOURCES['model'][0].read_text())
    atoms = metadata['atoms']
    if len(atoms) != 4441 or metadata['explicit_anchor_ids'] != []:
        raise ValueError('Unexpected R1 inventory or explicit anchors')
    if metadata['cell']['pbc'] != [False, False, False]:
        raise ValueError('R1 requires the declared finite FFF model')
    xyz = np.asarray([a['xyz_A'] for a in atoms], dtype=float)
    ids = np.asarray([a['engine_id'] for a in atoms], dtype=int)
    species = np.asarray([a['species'] for a in atoms])
    if not np.isfinite(xyz).all() or not np.array_equal(ids, np.arange(1, 4442)):
        raise ValueError('Invalid complete source identities/coordinates')
    # Check the literal engine rows against the complete original mapping.
    text = SOURCES['atomic'][0].read_text()
    rows = [line.split() for line in text.split('Atoms # atomic', 1)[1].splitlines()
            if line.strip()]
    if len(rows) != 4441:
        raise ValueError('Literal atomic input count')
    for row, atom, source_atom in zip(rows, atoms, model['atoms']):
        if (int(row[0]) != atom['engine_id'] or int(row[1]) != atom['type']
                or [float(x) for x in row[2:5]] != atom['xyz_A']
                or source_atom['xyz_A'] != atom['xyz_A']
                or source_atom['source_key'] != atom['source_key']):
            raise ValueError('Literal atomic/metadata/model mismatch')
    pair_minima = []
    for i, s in enumerate(RADII):
        ai = np.flatnonzero(species == s)
        for t in list(RADII)[i:]:
            bi = np.flatnonzero(species == t)
            dist, nearest = cKDTree(xyz[bi]).query(xyz[ai], k=2 if s == t else 1)
            if s == t:
                dist, nearest = dist[:, 1], nearest[:, 1]
            j = int(np.argmin(dist))
            floor = 0.8 * (RADII[s] + RADII[t])
            pair_minima.append({'species': [s, t], 'distance_A': float(dist[j]),
                'engine_ids': [int(ids[ai[j]]), int(ids[bi[nearest[j]]])],
                'proposed_C3_floor_A': floor, 'proposed_C3_pass': bool(dist[j] >= floor)})
    # Count every unordered violating pair, rather than only the closest pair.
    near = cKDTree(xyz).query_pairs(max(RADII.values()) * 1.6, output_type='ndarray')
    dd = np.linalg.norm(xyz[near[:, 0]] - xyz[near[:, 1]], axis=1)
    rr = np.asarray([RADII[s] for s in species])
    bad = dd < 0.8 * (rr[near[:, 0]] + rr[near[:, 1]])
    bad_pairs = []
    for (a, b), distance in zip(near[bad], dd[bad]):
        bad_pairs.append({'engine_ids': [int(ids[a]), int(ids[b])],
                          'species': [str(species[a]), str(species[b])],
                          'distance_A': float(distance)})
    result = {
        'status': 'LOCAL_R1_INPUT_BOUND_NOT_EXECUTED',
        'source_receipts': receipts,
        'atom_count': 4441, 'periodicity': [False, False, False],
        'bounds_A': metadata['bounds_A'],
        'type_species_map': metadata['type_species_map'],
        'role_counts': dict(Counter(a['region'] for a in atoms)),
        'material_counts': dict(Counter(a['material'] for a in atoms)),
        'fixed_atom_ids': [],
        'fixed_atom_basis': 'No artificial cut faces or explicit anchors are declared in the source CAD. '
            'Five fixed-reference identities are diagnostics, not fixed boundary conditions; '
            'finite engine box faces are not artificial material cut faces.',
        'criteria_confirmed': False,
        'C1_proposed_free_max_force_eV_A': 0.05,
        'maximum_steps_proposed': 20000, 'maximum_evaluations_proposed': 40000,
        'covalent_radii_A': RADII, 'covalent_radii_source': RADII_SOURCE,
        'covalent_radii_attribution': 'Cordero et al., Dalton Trans. 2008, 2832-2838, DOI 10.1039/B801115J',
        'baseline_pair_minima': pair_minima,
        'baseline_proposed_C3_all_pairs_pass': not bad_pairs,
        'baseline_proposed_C3_violating_pairs': bad_pairs,
        'C3_scope': 'Proposed final-state structural criterion; baseline measurement is not an engine failure '
                    'and does not silently replace the original 1.5/1.8 A construction floors.',
        'remote_uploads': 0, 'engine_calls': 0, 'ionic_optimizer_calls': 0,
        'convergence_credit': False, 'physical_label': False,
        'remaining_before_execution': ['confirm operational C1-C6 definitions in PROJECT-CLOSEOUT-20261008.md',
            'bind actual runtime/output/resource budget and destination in the same closeout file'],
    }
    (HERE / 'input').mkdir()
    shutil.copyfile(SOURCES['atomic'][0], HERE / 'input/candidate.atomic.data')
    result['prepared_atomic_receipt'] = receipt(HERE / 'input/candidate.atomic.data')
    with (HERE / 'preparation.json').open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'atom_count': 4441,
        'fixed_atoms': 0, 'C3_baseline_violating_pairs': len(bad_pairs),
        'engine_calls': 0, 'prepared_atomic_receipt': result['prepared_atomic_receipt']}))


if __name__ == '__main__':
    main()
