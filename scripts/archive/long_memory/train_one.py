"""Train one long-memory H-sweep run with rnn/min_char_rnn.py and weight snapshots.

Usage: python scripts/long_memory/train_one.py --vocab lm_6w_distinct --hidden 32 --seed 1
"""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "experiments" / "long_memory_snap_ns"
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent)]

from experiment import TASKS  # noqa: E402
from task import REGIMES, generate_sequence  # noqa: E402
from vocabs import VOCABS, task_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True, choices=sorted(VOCABS))
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    words = VOCABS[a.vocab]
    cfg = task_config(a.vocab, hidden_size=a.hidden)
    task = f"{a.vocab}_h{a.hidden}_ns"
    REGIMES[cfg["regime"]] = list(words)
    TASKS[task] = cfg

    out_dir = OUT_ROOT / f"{a.vocab}_h{a.hidden}"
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
