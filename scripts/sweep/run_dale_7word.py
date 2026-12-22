"""Dale's-law RNN vs unconstrained controls on the paper's 7-word lexicon.

Conditions (same corpus per seed, H=50, vanilla SGD, lr=0.01, no dropout or L2):
  dale  ReLU, excitatory input, signed recurrent columns, E-only excitatory readout
  relu  ReLU, unconstrained (isolates the effect of the nonlinearity)
  tanh  the paper's network

Writes experiments/dale_7word_ns/<condition>/model_seed<k>.npz and summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from experiment import TASKS  # noqa: E402
from rnn.rnn_dyn import dale_violation_fraction  # noqa: E402
from task import REGIMES, generate_sequence  # noqa: E402

WORDS = ["ate", "cat", "hat", "plate", "plum", "slate", "slum"]
OUT_ROOT = REPO / "experiments" / "dale_7word_ns"
SEEDS = (1, 2, 3, 5, 7, 8)
CONDITIONS = {
    "dale": ["--dale", "--e-fraction", "0.8"],
    "relu": ["--activation", "relu"],
    "tanh": ["--activation", "tanh"],
}
TASK = "dale_7word_ns"
HIDDEN, SEQ_LEN, LR = 50, 20, 0.01
TARGET, PATIENCE = 0.03, 3


def train_one(condition: str, seed: int, steps: int) -> None:
    """Train one network in this process."""
    REGIMES[TASK] = WORDS
    TASKS[TASK] = {
        "regime": TASK, "word_space": False, "target_word_error_frac": TARGET,
        "early_stop_patience": PATIENCE, "min_checkpoint_iter": 100, "viz_length": 80,
        "eval_interval": 25, "metric_rollout_len": 1000, "train_ratio": 0.9,
    }
    sys.argv = [
        "min_char_rnn.py", "--exp", TASK, "--seed", str(seed), "--steps", str(steps),
        "--input", str(OUT_ROOT / f"input_seed{seed}.txt"),
        "--model", str(OUT_ROOT / condition / f"model_seed{seed}.npz"),
        "--hidden-size", str(HIDDEN), "--sequence-length", str(SEQ_LEN),
        "--optimizer", "sgd", "--learning-rate", str(LR), "--save-snapshots",
        *CONDITIONS[condition],
    ]
    runpy.run_path(str(REPO / "rnn" / "min_char_rnn.py"), run_name="__main__")


def launch(job: tuple[str, int], steps: int) -> dict:
    condition, seed = job
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8",
           "PYTHONHASHSEED": "0"}  # trainer orders its vocabulary with set(); fix it per seed
    log = OUT_ROOT / condition / f"train_seed{seed}.log"
    with log.open("w", encoding="utf-8") as f:
        subprocess.run(
            [sys.executable, __file__, "--worker", condition, str(seed), "--steps", str(steps)],
            stdout=f, stderr=subprocess.STDOUT, env=env, check=True,
        )
    return summarize(condition, seed)


def summarize(condition: str, seed: int) -> dict:
    z = np.load(OUT_ROOT / condition / f"model_seed{seed}.npz", allow_pickle=True)
    its, err = z["metric_iterations"], z["metric_word_error_frac"]
    solved = len(err) >= PATIENCE and bool(np.all(err[-PATIENCE:] <= TARGET))
    row = {
        "condition": condition, "seed": seed, "solved": solved,
        "stop_iter": int(its[-1]), "final_word_err": float(err[-1]),
        "best_word_err": float(np.min(err)), "final_val_ce": float(z["metric_val_ce"][-1]),
    }
    if condition == "dale":
        row["violation_frac"] = dale_violation_fraction(
            z["weights_input_to_hidden"], z["weights_hidden_to_hidden"],
            z["weights_hidden_to_output"], z["dale_sign"],
        )
        row["max_violation_frac_in_training"] = float(np.max(z["weight_snap_violation_frac"]))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    ap.add_argument("--jobs", type=int, default=9)
    ap.add_argument("--worker", nargs=2, metavar=("CONDITION", "SEED"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        train_one(a.worker[0], int(a.worker[1]), a.steps)
        return

    for c in a.conditions:
        (OUT_ROOT / c).mkdir(parents=True, exist_ok=True)
    for s in a.seeds:
        (OUT_ROOT / f"input_seed{s}.txt").write_text(
            generate_sequence(WORDS, 60_000, seed=100 + s), encoding="utf-8")
    rows = []
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for row in ex.map(lambda j: launch(j, a.steps), [(c, s) for c in a.conditions for s in a.seeds]):
            rows.append(row)
            print(row, flush=True)
    (OUT_ROOT / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
