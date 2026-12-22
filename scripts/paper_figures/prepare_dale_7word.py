"""Put the Dale 7-word networks (run_dale_7word.py) where Figs 1-2 look for them, adding the
training cross-entropy and total-variation curves that Fig 1C plots.

Usage: RNN_VARIANT=dale python scripts/paper_figures/prepare_dale_7word.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO)]
from rnn.variant import DALE, EXP, RELU  # noqa: E402
from vocab_diagrams import segment_corpus_by_words  # noqa: E402


def tv_from_uniform(text: str, words: list[str]) -> float:
    segs = [s[2] for s in segment_corpus_by_words(text, set(words))][1:-1]
    valid = [w for w in segs if w in words]
    if not valid:
        return 1.0
    cnt = Counter(valid)
    return 0.5 * sum(abs(cnt[w] / len(valid) - 1 / len(words)) for w in words)


def main() -> None:
    if not RELU:
        sys.exit("set RNN_VARIANT=dale or RNN_VARIANT=relu")
    sub = "dale" if DALE else "relu"
    out = EXP / "seven_word_c3_demo_ns"
    out.mkdir(parents=True, exist_ok=True)
    for src in sorted((REPO / "experiments" / "dale_7word_ns" / sub).glob("model_seed*.npz")):
        z = {k: v for k, v in np.load(src, allow_pickle=True).items() if not k.startswith("weight_snap")}
        loss = z["loss_window"] / float(z["sequence_length"])
        words = [str(w) for w in z["vocab_words"]]
        z["metric_train_ce"] = np.array([loss[max(0, i - 10):i + 10].mean() if i < len(loss) else loss[-10:].mean()
                                         for i in z["metric_iterations"]])
        z["metric_word_err"] = z["metric_word_error_frac"]
        z["metric_tv"] = np.array([tv_from_uniform(str(t), words) for t in z["metric_rollout_samples"]])
        np.savez(out / src.name, **z)
        print("wrote", out / src.name)


if __name__ == "__main__":
    main()
