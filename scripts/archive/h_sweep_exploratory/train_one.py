"""Train one H-sweep run with the exact mixed-vocabulary setup (rnn/min_char_rnn.py + vocab_mixed_dfa config).

Usage: python scripts/h_sweep/train_one.py --rid 44 --hidden 12 --seed 1
Writes experiments/h_sweep_ns/r{rid}_h{H}/model_seed{seed}.npz (+ input.txt, train.log).
"""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
OUT_ROOT = REPO / "experiments" / "h_sweep_snap_ns"  # with weight snapshots for learning curves
sys.path[:0] = [str(REPO), str(SCRATCH)]

import vocab_mixed_dfa as vmd  # noqa: E402
from experiment import TASKS  # noqa: E402
from task import REGIMES, generate_sequence  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rid", type=int, required=True)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    words = vmd.words_for_run(a.rid)
    cfg = vmd.mixed_dfa_task_config(a.rid, hidden_size=a.hidden)
    task = f"hsweep_r{a.rid:02d}_h{a.hidden}_ns"
    cfg = {**cfg, "comparison": "h_sweep_ns"}
    REGIMES[cfg["regime"]] = list(words)
    TASKS[task] = cfg  # EXPERIMENT_CONFIG is the same dict

    out_dir = OUT_ROOT / f"r{a.rid:02d}_h{a.hidden}"
    out_dir.mkdir(parents=True, exist_ok=True)
    inp = out_dir / "input.txt"
    if not inp.is_file():
        inp.write_text(generate_sequence(words, int(cfg["chars"]), seed=1), encoding="utf-8")

    sys.argv = [
        "min_char_rnn.py",
        "--input", str(inp),
        "--model", str(out_dir / f"model_seed{a.seed}.npz"),
        "--hidden-size", str(a.hidden),
        "--sequence-length", str(cfg["sequence_length"]),
        "--learning-rate", str(cfg["learning_rate"]),
        "--steps", str(cfg["steps"]),
        "--exp", task,
        "--seed", str(a.seed),
        "--save-snapshots",
    ]
    runpy.run_path(str(REPO / "rnn" / "min_char_rnn.py"), run_name="__main__")


if __name__ == "__main__":
    main()
