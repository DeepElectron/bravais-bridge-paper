# Bravais-Bridge

Bravais-Bridge maps semiconductor CAD geometry to atomistic models with traceable site identities and material assignments.

- [Core code](tools/) covers CSG atom mapping, crystal matching, curved geometry, junction reconstruction, termination conditioning, and hydrogen passivation.
- [Benchmarks](benchmarks/nanosheet/) contain construction inputs and compact readback fixtures.
- [Experiment code](deliverables/parallel-research/) contains input builders, engine decks, execution workers, analysis readers, and CUDA memory patches.
- [Experiment guide](EXPERIMENTS.md) lists the entry point and dependencies for each workflow.

## Local checks

Python 3.12 with NumPy and SciPy was used for the local checks. Run these commands from the repository root.

```sh
python -m pip install numpy scipy
for test in tools/*selftest.py; do
  python -B "$test" || exit 1
done
python benchmarks/nanosheet/surface_match_replay_v1/replay.py --output "$(mktemp -d)"
```

The in-tree checks cover construction and selected numerical readbacks. GPU relaxation, molecular dynamics, and DFT require the engines and inputs listed in the experiment guide.
