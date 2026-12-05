# Experiment guide

The saved case paths follow the original analysis scripts. Run builders and analysis that write alongside their inputs in a disposable checkout. Use a fresh scratch directory for engine runs.

## Construction

- The `tools/csg_atom_mapping.py` and `tools/junction_native_pose_csg.py` entry points implement CAD ownership and native crystal placement. The nanosheet recipes and site lineage records are under [benchmarks/nanosheet](benchmarks/nanosheet/).
- [Surface matching replay](benchmarks/nanosheet/surface_match_replay_v1/replay.py) checks the original finite mismatch searches for NiSi/Si and TiN/HfO₂ against saved records. It runs without a simulation engine.
- [Post-clip comparison](deliverables/parallel-research/construction-control/round3-postclip-baselines-20261116/compare.py) measures short pairs, spacer connectivity, and cohort preservation for three selection methods and the raw construction.
- Six workstation path fields in the unconditioned candidate metadata were made repository-relative for this checkout. Its SHA-256 is `56a78188713d63d886a51ab82f16bc47ea5151d822cc2f74dd31f1fc41ea5ac5`. The original digest was `23aa1e58da05dc393c37e4a0b22f2a8c1b9d073bde6887f9115e9f12b392e3eb`. Coordinates, atom identities, and material assignments are identical. Four path fields in the unconditioned initial core reference were also made repository-relative.

## GAA relaxation, passivation, and dynamics

The paths in this section are under [physical-reference](deliverables/parallel-research/physical-reference/).

- `gaa-joint4441-relaxation-r1/` contains the 4,441-site baseline preparation and evaluation. `cg-backend-004/` contains the actual CG deck, input, and worker.
- `gaa-joint-conditioned-relaxation-r1-v2/` through `-v5/` contain the four conditioning and continuation steps, their LAMMPS decks, anchor lists, and separate evaluators. `gaa-joint-chem-passivated-relaxation-r1-v6-h/` contains the hydrogen-passivated branch and its site-level passivation ledger.
- The R1 workers take absolute `--root`, `--binary`, and `--model` paths. Stage the case's `input/`, deck, and any anchor include in the run root. Use a compatible Linux LAMMPS/GRACE build with Kokkos CUDA. The workers validate the recorded engine, weights, and deck hashes before starting. The conditioned endpoint evaluators accept the saved output via `--collection` and write a report to `--output`.
- `gaa-thermal-md-300k-v1/` contains both 300 K NVT and quench arms. Each arm includes its initial state, anchors, and deck. The local worker takes positional arguments `RUN_ROOT LAMMPS_BINARY GRACE_MODEL`. Stage `manifest.json` and `inputs/` under `RUN_ROOT`. For readback, place saved logs and dumps under the experiment's `collection/response/raw/` and run `run_thermal_md_300k.py --evaluate`. The saved host-retention scripts are in `round3-saved-thermal-host-retention-20261116/`.

## DFT, electronic structure, and controls

The following experiment directories are also under [physical-reference](deliverables/parallel-research/physical-reference/).

- `matched-surface-termination-dft-v1/` includes five calibration cases. `build_benchmarks.py` builds the inputs. `run_remote_benchmarks.py --root RUN_ROOT` runs on the compute host using a staged `manifest.json` and `cases/`. `analyze_benchmarks.py --collection COLLECTION --output REPORT` reads the saved response. The retrospective matched-force analysis is in `round3-saved-initial-force-comparison-20261116/`.
- `electronic-pdos-dipole-dft-v1/` includes bulk, slab, and interface inputs for spin-polarized PBE, projected density of states, and planar electrostatic potential. `build_suite.py`, `run_remote_suite.py --root RUN_ROOT`, and `analyze_suite.py` are the original entry points. The direct-minimization continuation is staged by `prepare_damped_static.py --collection SAVED_RESPONSE --output FRESH_DIRECTORY` and run with `worker_damped_static.py --root FRESH_DIRECTORY`.
- `round3-controls-and-slab-convergence-20261116/` contains the two device controls and all three slab continuations with the original scientific thresholds. Run `queue_worker.py` from a staged copy of this case directory on a compatible compute host. The GRACE and slab workers can also be invoked per case. `read_results.py`, `read_slab_case.py`, and `read_static_spectrum.py` evaluate archived returns with the corresponding collection receipts and logs.
- `current-siw-body25-matched-static-reference-001/matched-constrained-dft-step-010/` contains the 25-atom fixed-point input, geometry preparation, engine source, and the finite-step and independent raw readers. Replaying the historical worker requires the original hash-bound plan and prior response chain. Replay of the readbacks requires the original collection.

Supply licensed VASP 6.5.1 and PAW inputs with `BRAVAIS_VASP_BIN_DIR`, `BRAVAIS_MPIRUN` (executable path), and `BRAVAIS_POTCAR_ROOT` (element/POTCAR layout). GRACE-backed workers that use environment configuration read `BRAVAIS_GRACE_BIN` and `BRAVAIS_GRACE_MODEL`. The matched-surface worker additionally reads `BRAVAIS_PRIOR_SURFACE_RUN` for the verified calibration run it can reuse. Use the original engine versions and PAW/weight hashes for numerical comparisons. Preserve the deck's species order when constructing each POTCAR.

## Full-inventory GPU memory comparison

[The R2 case](deliverables/parallel-research/physical-reference/raw-gaa-complete-body-contact-relaxation-r2/) includes the unpatched reference worker and decks. The `uvm-advised-v2/` and `uvm-halo-staged-v4/` subdirectories include separate source patches, numerical equivalence workers, exact deck generation, resource monitoring, and endpoint analysis. For the reference worker use a new root named `attempt-002-body` or `attempt-003-contact` with the corresponding `input/OWNER-endpoint.atomic.data` and `in_relax-OWNER.lmp`, and pass `--root`, `--owner`, `--binary`, and `--model`. The patches apply separately to the compatible LAMMPS/GRACE source tree. Apply each from its `src/KOKKOS` directory with `patch -p1` and compile the CUDA Kokkos pair style with `BRAVAIS_3L_UVM_ADVISED_GLOBALS` or `BRAVAIS_3L_UVM_HALO_STAGED`, respectively. The base C++ and header SHA-256 values are `c71c3d00f5281d2760605736ba477b506f691d47622102a47a08dabb9b5efe41` and `8a8ccc8d13decdb1dbc36d798effe1333f6efe01c67779558c6df0741902cfd1`.

- `experiment.py body --deck NEW_FILE` emits the original minimization protocol. Substitute `contact` for the second inventory.
- `experiment.py OWNER --stage FRESH_DIRECTORY --source ATOMIC_DATA --binary LAMMPS --model WEIGHTS` checks the archived hashes and writes a per-run deck and configuration. Keep scratch and the source data on the same filesystem so `worker.py FRESH_DIRECTORY` can link the input.
- `experiment.py OWNER --collection COLLECTION` reads the indexed response with the original R2 initial-coordinate, geometry, and interface-cohort files in the parent experiment directory. `verify_numeric.py` compares the archived small-case protocol using `BRAVAIS_UVM_WORK_ROOT`, `BRAVAIS_BASELINE_BIN`, `BRAVAIS_GRACE_BIN`, `BRAVAIS_UVM_FIXTURE`, and `BRAVAIS_GRACE_MODEL`.

## Archive boundary

The checkout includes experiment source, compact coordinate fixtures, input decks, and the small reference records they use. Large full-inventory R2 inputs, complete engine output collections, simulator binaries, potential weights, and licensed PAW datasets are supplied separately. The transferred workers retain the original computational and scientific thresholds. Site-specific dispatch has been replaced with local entry points or omitted where the historical plan is needed. The manuscript, supplementary materials, and figure export bundle are separate from this repository.
