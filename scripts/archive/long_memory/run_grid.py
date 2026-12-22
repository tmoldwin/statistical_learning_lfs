"""Run the long-memory H-sweep grid in parallel (one subprocess per run; skips finished runs)."""
from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "experiments" / "long_memory_snap_ns"
VOCABS = ("lm_6w_distinct", "lm_6w_repeat", "lm_8w_repeat6", "lm_12w_repeat")
HS = (6, 8, 12, 16, 24, 32, 50, 100)
SEEDS = (1, 2, 3)


def run(job):
    vocab, h, s = job
    out = OUT_ROOT / f"{vocab}_h{h}"
    if (out / f"model_seed{s}.npz").is_file():
        return job, "skip"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with open(out / f"train_seed{s}.log", "w", encoding="utf-8", errors="replace") as log:
        rc = subprocess.call(
            [sys.executable, str(REPO / "scripts/long_memory/train_one.py"),
             "--vocab", vocab, "--hidden", str(h), "--seed", str(s)],
            stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(REPO),
        )
    return job, rc


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    jobs = [(v, h, s) for v in VOCABS for h in HS for s in SEEDS]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for job, rc in ex.map(run, jobs):
            print(job, rc, flush=True)
    print("DONE", flush=True)
