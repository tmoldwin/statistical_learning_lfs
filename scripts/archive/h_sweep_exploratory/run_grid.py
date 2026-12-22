"""Run the H-sweep grid in parallel (one subprocess per run; skips finished runs)."""
from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "experiments" / "h_sweep_snap_ns"
RIDS = (15, 24, 31, 44)
HS = (6, 8, 12, 16, 24, 32, 50, 100)
SEEDS = (1, 2, 3)


def run(job):
    rid, h, s = job
    out = OUT_ROOT / f"r{rid:02d}_h{h}"
    if (out / f"model_seed{s}.npz").is_file():
        return job, "skip"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with open(out / f"train_seed{s}.log", "w", encoding="utf-8", errors="replace") as log:
        rc = subprocess.call([sys.executable, str(REPO / "scripts/h_sweep/train_one.py"),
                              "--rid", str(rid), "--hidden", str(h), "--seed", str(s)],
                             stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
    return job, rc


if __name__ == "__main__":
    # Largest/slowest first
    jobs = sorted([(r, h, s) for r in RIDS for h in HS for s in SEEDS], key=lambda j: (-j[0], j[1]))
    with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 12) as ex:
        for job, rc in ex.map(run, jobs):
            print(job, rc, flush=True)
    print("DONE", flush=True)
