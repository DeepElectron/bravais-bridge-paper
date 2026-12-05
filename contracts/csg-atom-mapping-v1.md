# CSG atom mapping v1

`bravais-bridge/csg-atomization-recipe@1` binds one canonical
`bravais-bridge/threejs-semiconductor-scene@2` scene to explicit construction
site sources. The scene remains the authority for continuous geometry and
ordered CSG. The recipe is the authority for site lattices, pair-specific
ownership, interface declarations, numerical guards, and resource limits.
Neither document receives physical-phase or numerical credit.

`tools/csg_atom_mapping.py` evaluates the six v2 primitives analytically in
primitive-local coordinates. Node matrices use Three.js intrinsic `XYZ` and
`parent_world * local_TRS`; operand matrices are applied in region-local space.
The evaluator performs the original ordered left fold and never consumes the
Three.js triangle mesh. The tapered capsule uses continuous slice interpolation
of width, height, and twist; the ledger marks that atom-membership convention as
distinct from the sampled display ruled mesh.

Candidate sites are enumerated on recipe-declared world lattices. Scene scale
changes boundaries, not lattice vectors. Continuous overlaps and atom clashes
may only be resolved by explicit unordered-region-pair rules with CSG source
selectors. Boundary guard hits, unlisted overlap/contact, duplicate sites,
empty regions/interfaces, and resource-limit excesses fail closed.

Two identities are emitted:

- `atom_uid` is a full SHA-256 over mapping namespace, canonical site-source
  digest, source tile, and stable source-site ID. Coordinates, array order,
  region, recipe hash, and time do not participate.
- `atom_id` is the contiguous transport ID assigned after deterministic source
  ordering for one exact mapping artifact.

The JSONL atom map stores atom→region/interface/source/CSG lineage. The canonical
ledger stores region/interface/CSG→atom reverse sets and digests and must agree
exactly with the JSONL rows. Interface labels mean only declared construction
neighbor adjacency. Construction labels survive relaxation as lineage; any
terminal phase or coordination classification belongs in a separate artifact.

A valid ledger has at most `CONSTRUCTION_MEMBERSHIP_ONLY` credit. Synthetic
mapping fixtures are not phases, relaxed structures, MLIP inputs, VASP inputs,
or evidence of interface chemistry, process fidelity, or decision readiness.
