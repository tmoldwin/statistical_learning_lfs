"""Rise-then-fall word-identity experiment on 12 everyday 7-letter English words with BOTH
shared starts (c-, p-, t-, e-) AND shared 4-letter endings (-able, -ment, -tion):
  c-: curable, comment, caption
  p-: payable, pigment, portion
  t-: tenable, torment, tuition
  e-: equable, element, emotion

At letter 1: 3-way ambiguity (Trie = DFA = 0.33).
At letter 2: unique disambiguation (Trie = DFA = 1.00).
At letters 3..7: shared 4-letter suffix (-able / -ment / -tion):
  - Trie / lexical oracle stays at 1.00 through letter 7, then drops to 0 at next word.
  - Minimal DFA oracle drops from 1.00 -> 0.25 at letter 3..6 -> 0.00 at letter 7.

Trains vanilla SGD (lr=0.01, no dropout, 16,000 steps) across H in {8, 12, 16, 32, 128}
x 6 independent-corpus seeds (30 runs total), decodes word identity at pos 1..7 + next word,
and plots a clean single-panel (and 1x2) figure.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "h_sweep"))

from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
from task import generate_sequence

WORDS = [
    "curable", "comment", "caption",
    "payable", "pigment", "portion",
    "tenable", "torment", "tuition",
    "equable", "element", "emotion",
]
OUT_ROOT = REPO / "experiments" / "sgd_rise_fall_7let"
OUT_JSON = OUT_ROOT / "rise_fall_word_id.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_word_id_rise_fall.jpg"

HS = (8, 12, 16, 32, 128)
SEEDS = (1, 2, 3, 4, 5, 6)
LR = 0.01
STEPS = 16000
N_STEPS, BURN = 5600, 140  # 5600 chars = 800 7-letter words -> ~67 per word per pos
POS_KEYS = ("1", "2", "3", "4", "5", "6", "7", "+1")
XLABELS = ["1\n(c/p/t/e)", "2\n(unique)", "3", "4", "5", "6", "7\n(end)", "next\nword"]


def cv_cc(X: np.ndarray, y) -> float:
    y = np.asarray(y, dtype=str)
    classes = sorted(set(y))
    if len(classes) < 2:
        return float("nan")
    yi = np.searchsorted(classes, y)
    n_sp = min(5, min(Counter(yi).values()))
    if n_sp < 2:
        return float("nan")
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=200, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def decode_by_pos(X: np.ndarray, pos_T: np.ndarray, cur_w_T: np.ndarray, prev_w_T: np.ndarray) -> dict[str, float]:
    out = {}
    for p in range(7):
        m = (pos_T == p)
        out[str(p + 1)] = cv_cc(X[m], cur_w_T[m])
    m0 = (pos_T == 0)
    out["+1"] = cv_cc(X[m0], prev_w_T[m0])
    return out


def train_one(job: tuple[int, int]) -> str:
    H, seed = job
    out_dir = OUT_ROOT / f"h{H}"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / f"model_seed{seed}.npz"
    if mp.exists():
        return f"cached H={H} s={seed}"
    inp = OUT_ROOT / "corpora" / f"input_seed{seed}.txt"

    code = f"""
import runpy, sys
sys.path.insert(0, {str(REPO)!r})
from experiment import TASKS
from task import REGIMES
REGIMES["rise_fall_7let"] = {WORDS!r}
TASKS["t"] = {{
    "regime": "rise_fall_7let", "word_space": False, "chars": 45000,
    "steps": {STEPS}, "target_word_error_frac": -1.0, "early_stop_patience": 999,
    "min_checkpoint_iter": 99999, "viz_length": 56, "hidden_size": {H},
    "sequence_length": 16, "eval_interval": 200, "eval_iterations": 20,
    "metric_rollout_len": 500, "train_ratio": 0.9, "dropout": 0.0,
    "l2_lambda": 0.0, "learning_rate": {LR},
    "stall_patience_evals": 0, "stall_min_delta": 0.0, "stall_min_iter": 99999,
}}
sys.argv = [
    "min_char_rnn.py",
    "--input", {str(inp)!r},
    "--model", {str(mp)!r},
    "--hidden-size", "{H}",
    "--sequence-length", "16",
    "--optimizer", "sgd",
    "--learning-rate", "{LR}",
    "--steps", "{STEPS}",
    "--exp", "t",
    "--seed", "{seed}",
]
runpy.run_path({str(REPO / 'rnn' / 'min_char_rnn.py')!r}, run_name="__main__")
"""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"Failed H={H} s={seed}:\n{r.stderr[-800:]}")
    return f"trained H={H} s={seed}"


def analyze_one(job: tuple[int, int]) -> dict:
    H, seed = job
    mp = OUT_ROOT / f"h{H}" / f"model_seed{seed}.npz"
    z = np.load(mp, allow_pickle=True)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}

    lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(WORDS, N_STEPS, BURN, seed=42)
    xi = np.array([c2i[c] for c in lab["char"]], dtype=np.int32)
    T = np.arange(BURN, len(xi))
    pos_T, cur_w_T, prev_w_T = pos_in_w[T], cur_w[T], prev_w[T]

    Wxh = z["weights_input_to_hidden"].astype(np.float64)
    Whh = z["weights_hidden_to_hidden"].astype(np.float64)
    bh = z["bias_hidden"].reshape(-1).astype(np.float64)

    h = np.zeros(H)
    hs = np.empty((len(xi), H))
    for t, c in enumerate(xi):
        h = np.tanh(Wxh[:, c] + Whh @ h + bh)
        hs[t] = h
    by_pos = decode_by_pos(hs[T], pos_T, cur_w_T, prev_w_T)
    wacc = float(1.0 - z["metric_word_error_frac"][-1])
    return {"H": H, "seed": seed, "word_acc": wacc, "by_pos": by_pos}


def compute_oracles() -> dict:
    lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(WORDS, N_STEPS, BURN, seed=42)
    T = np.arange(BURN, len(lab["char"]))
    pos_T, cur_w_T, prev_w_T = pos_in_w[T], cur_w[T], prev_w[T]
    q = np.array([str(v) for v in lab["dfa"][BURN:]]); qs = sorted(set(q))
    p = np.array([str(v) for v in lab["prefix"][BURN:]]); ps = sorted(set(p))
    Xd = np.eye(len(qs))[np.searchsorted(qs, q)]
    Xt = np.eye(len(ps))[np.searchsorted(ps, p)]
    return {
        "n_dfa": len(qs), "n_trie": len(ps),
        "dfa": decode_by_pos(Xd, pos_T, cur_w_T, prev_w_T),
        "trie": decode_by_pos(Xt, pos_T, cur_w_T, prev_w_T),
    }


def plot_figure(data: dict) -> None:
    oracles = data["oracles"]
    runs = data["runs"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 1, figsize=(8.2, 4.7), facecolor="white")
    xpos = np.arange(len(POS_KEYS))

    y_trie = [oracles["trie"][k] for k in POS_KEYS]
    y_dfa = [oracles["dfa"][k] for k in POS_KEYS]
    ax.plot(xpos, y_trie, color="#CC79A7", ls="--", lw=2.5, marker="x", ms=6.8,
            label="Trie / lexical oracle", zorder=5)
    ax.plot(xpos, y_dfa, color="#D62728", ls=":", lw=2.7, marker="+", ms=7.8,
            label="Minimal DFA oracle", zorder=5)

    for H, col_h, mk, name in [
        (128, "#08306b", "D", "Ample RNN (H = 128)"),
        (32, "#2171b5", "^", "Medium RNN (H = 32)"),
        (16, "#4292c6", "s", "Tight RNN (H = 16)"),
        (12, "#9ecae1", "o", "Very tight RNN (H = 12)"),
    ]:
        rr = [r for r in runs if r["H"] == H]
        arr = np.array([[r["by_pos"][k] for k in POS_KEYS] for r in rr], dtype=float)
        m, se = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(len(arr))
        ax.errorbar(xpos, m, yerr=se, color=col_h, marker=mk, ms=6.0, lw=2.3, capsize=3.0,
                    label=name, zorder=3)

    ax.axvline(6.5, color="#888", ls="-.", lw=1.0, alpha=0.55)
    # Subtle shaded region marking the shared 4-letter ending (-able / -ment / -tion)
    ax.axvspan(2.5, 6.5, color="#f0f4f8", alpha=0.75, zorder=0)
    ax.text(4.0, 0.50, "shared 4-letter ending\n(-able / -ment / -tion)", ha="center", va="center",
            fontsize=8.8, color="#445", style="italic")

    ax.set_xticks(xpos); ax.set_xticklabels(XLABELS, fontsize=9.0)
    ax.set_ylim(-0.04, 1.07); ax.grid(True, alpha=0.22)
    ax.set_xlabel("position in 7-letter English word")
    ax.set_ylabel("word-identity decoding\n(chance-corrected)")
    ax.set_title("Word identity rises as prefixes disambiguate, then falls across shared endings\n"
                 f"(12 words: curable/comment/caption, payable/pigment/portion, ...; DFA = {oracles['n_dfa']}, Trie = {oracles['n_trie']})",
                 fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.4, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower left")

    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG)


if __name__ == "__main__":
    if "--plot-only" in sys.argv and OUT_JSON.exists():
        plot_figure(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    else:
        cdir = OUT_ROOT / "corpora"
        cdir.mkdir(parents=True, exist_ok=True)
        for s in SEEDS:
            inp = cdir / f"input_seed{s}.txt"
            if not inp.exists():
                inp.write_text(generate_sequence(WORDS, 45000, seed=500 + s), encoding="utf-8")

        oracles = compute_oracles()
        print("Oracles:", oracles["n_dfa"], "DFA,", oracles["n_trie"], "Trie", flush=True)
        print("  DFA :", {k: round(oracles["dfa"][k], 3) for k in POS_KEYS}, flush=True)
        print("  Trie:", {k: round(oracles["trie"][k], 3) for k in POS_KEYS}, flush=True)

        jobs = [(H, s) for H in HS for s in SEEDS]
        print(f"Training {len(jobs)} runs...", flush=True)
        with ThreadPoolExecutor(max_workers=12) as ex:
            list(ex.map(train_one, jobs))

        print(f"Analyzing {len(jobs)} runs...", flush=True)
        with ProcessPoolExecutor(max_workers=12) as ex:
            runs = list(ex.map(analyze_one, jobs))

        for H in HS:
            rr = [r for r in runs if r["H"] == H]
            wacc = np.mean([r["word_acc"] for r in rr])
            bp = {k: round(float(np.mean([r["by_pos"][k] for r in rr])), 2) for k in POS_KEYS}
            print(f"  H={H:3d} (wacc={wacc:.3f}): {bp}", flush=True)

        payload = {"words": WORDS, "oracles": oracles, "runs": runs}
        OUT_JSON.write_text(json.dumps(payload), encoding="utf-8")
        plot_figure(payload)
