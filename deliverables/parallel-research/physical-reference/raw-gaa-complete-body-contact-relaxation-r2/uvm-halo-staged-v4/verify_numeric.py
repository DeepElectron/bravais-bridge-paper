
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(os.environ["BRAVAIS_UVM_WORK_ROOT"]).resolve()
BASELINE = Path(os.environ["BRAVAIS_BASELINE_BIN"]).resolve()
CANDIDATE = Path(os.environ["BRAVAIS_GRACE_BIN"]).resolve()
FIXTURE = Path(os.environ["BRAVAIS_UVM_FIXTURE"]).resolve()
MODEL = Path(os.environ["BRAVAIS_GRACE_MODEL"]).resolve()

DECK = """clear
log ${out}/repeat.log
units metal
atom_style atomic/kk
boundary f f f
read_data ${fixture}
pair_style grace/3l/kk chunksize 128
pair_coeff * * ${model} Si W
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes
run_style verlet/kk
thermo 1
thermo_style custom step atoms pe fnorm
thermo_modify norm no lost error flush yes format float %.17g
fix init_mass all nve/kk
run 0
write_dump all custom ${out}/pass1.dump id type x y z fx fy fz modify sort id format float %.17g
run 0
write_dump all custom ${out}/pass2.dump id type x y z fx fy fz modify sort id format float %.17g
unfix init_mass
"""

def pin(path: Path):
    b = path.read_bytes()
    return {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}

if (ROOT / "response" / "terminal.json").exists():
    term = json.loads((ROOT / "response" / "terminal.json").read_text())
    payload = {"terminal": term, "files": {}}
    for arm in ("baseline", "candidate"):
        for fn in ("repeat.log", "pass1.dump", "pass2.dump"):
            rel = f"raw/{arm}/{fn}"
            payload["files"][rel] = (ROOT / rel).read_text()
    print(json.dumps(payload))
    raise SystemExit(0)

assert pin(FIXTURE) == {"bytes": 38173, "sha256": "55db605be2eda7b7551ff7eb6a062e367d89cb33772ecc922e2daf7504a1f31a"}
assert pin(BASELINE) == {"bytes": 122054928, "sha256": "7dbb1393d73572411399481e18b0728d21f9f0e6168f0931166e85511ca9bc25"}
assert CANDIDATE.exists()

for sub in ("control", "raw/baseline", "raw/candidate", "response"):
    (ROOT / sub).mkdir(parents=True, exist_ok=False)

deck_p = ROOT / "control" / "in_numeric_repeat.lmp"
deck_p.write_text(DECK)

allowed = sorted(os.sched_getaffinity(0))
if len(allowed) >= 8:
    os.sched_setaffinity(0, allowed[:8])

env = dict(
    os.environ,
    OMP_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="0",
)

engines = []
t0 = time.monotonic()
for arm, exe in (("baseline", BASELINE), ("candidate", CANDIDATE)):
    out_dir = ROOT / "raw" / arm
    argv = [
        str(exe),
        "-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half",
        "-in", str(deck_p),
        "-var", "out", str(out_dir),
        "-var", "fixture", str(FIXTURE),
        "-var", "model", str(MODEL),
        "-screen", "none",
    ]
    ts = time.monotonic()
    res = subprocess.run(argv, cwd=out_dir, capture_output=True, text=True, env=env, timeout=120, check=False)
    elapsed = time.monotonic() - ts
    (out_dir / "stdout.txt").write_text(res.stdout)
    (out_dir / "stderr.txt").write_text(res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"{arm} failed rc={res.returncode}: {res.stderr[-2000:]}")
    engines.append({
        "name": arm,
        "binary": str(exe),
        "binary_pin": pin(exe),
        "exit_code": res.returncode,
        "elapsed_seconds": elapsed,
    })

files_idx = {}
payload_files = {}
for arm in ("baseline", "candidate"):
    for fn in ("repeat.log", "pass1.dump", "pass2.dump"):
        rel = f"raw/{arm}/{fn}"
        files_idx[rel] = pin(ROOT / rel)
        payload_files[rel] = (ROOT / rel).read_text()

terminal = {
    "status": "PAIRED_STATIC_RESPONSES_COMPLETE",
    "chunksize": 128,
    "chunks_for_586_atoms": 5,
    "elapsed_seconds": time.monotonic() - t0,
    "engines": engines,
    "files": files_idx,
}
(ROOT / "response" / "terminal.json").write_text(json.dumps(terminal, indent=2, sort_keys=True) + "\n")
print(json.dumps({"terminal": terminal, "files": payload_files}))
