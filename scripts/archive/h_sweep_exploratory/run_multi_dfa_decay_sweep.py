"""Comprehensive multi-DFA x capacity vanilla SGD sweep on Figure 5's controlled
real-English vocabularies:
  - dfa13_trie60 (12 5-letter words, DFA = 13, Trie = 60)
  - dfa25_trie60 (12 5-letter words, DFA = 25, Trie = 60)
  - dfa49_trie60 (12 5-letter words, DFA = 49, Trie = 60)

Capacities: H in {8, 12, 16, 24, 32, 48, 64, 96, 128}
Seeds:      6 independent-corpus seeds per (vocab, H) -> 162 runs total
Training:   Vanilla SGD (lr=0.01, dropout=0, l2=0, fixed 16,000 steps)
Snapshots:  25 exact log-spaced iterations shared across all runs.

Outputs:
  experiments/sgd_multi_dfa_decay/{vname}/h{H}/model_seed{s}.npz
  experiments/sgd_multi_dfa_decay/multi_dfa_decay.json
  paper/figures/compare/fig_multi_dfa_decay.jpg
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
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "h_sweep"))

from scripts.dfa_vs_trie_cross.vocabs import META, VOCABS
from scripts.h_sweep.analyze_memory_bumps import (
    accept_hub_cosine,
    build_stream_with_word_meta,
    unpack_all,
)
from task import generate_sequence

OUT_ROOT = REPO / "experiments" / "sgd_multi_dfa_decay"
OUT_JSON = OUT_ROOT / "multi_dfa_decay.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_multi_dfa_decay.jpg"

VNAMES = ("dfa13_trie60", "dfa25_trie60", "dfa49_trie60")
HS = (8, 12, 16, 24, 32, 48, 64, 96, 128)
SEEDS = (1, 2, 3, 4, 5, 6)
LR = 0.01
STEPS = 16000
N_STEPS, BURN = 1600, 100
SNAP_GRID = [
    0, 10, 20, 40, 60, 80, 100, 140, 200, 280, 360, 480,
    600, 810, 1050, 1200, 1600, 2200, 3000, 4200, 6000, 8500, 12000, 16000,
]


def cv_cc_fast(X: np.ndarray, y) -> float:
    y = np.asarray(y, dtype=str)
    cnt = Counter(y)
    keep = np.array([cnt[v] >= 4 for v in y])
    if keep.sum() < 20:
        return float("nan")
    X, y = X[keep], y[keep]
    classes = sorted(set(y))
    if len(classes) < 2:
        return float("nan")
    yi = np.searchsorted(classes, y)
    n_sp = min(3, min(Counter(yi).values()))
    if n_sp < 2:
        return float("nan")
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=120, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def train_one(job: tuple[str, int, int]) -> str:
    vname, H, seed = job
    words = list(VOCABS[vname])
    out_dir = OUT_ROOT / vname / f"h{H}"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / f"model_seed{seed}.npz"
    if mp.exists():
        return f"cached {vname} H={H} s={seed}"

    corpus_dir = OUT_ROOT / "corpora" / vname
    corpus_dir.mkdir(parents=True, exist_ok=True)
    inp = corpus_dir / f"input_seed{seed}.txt"
    if not inp.exists():
        v_idx = VNAMES.index(vname)
        inp.write_text(generate_sequence(words, 40000, seed=1000 * (v_idx + 1) + seed), encoding="utf-8")

    code = f"""
import runpy, sys
sys.path.insert(0, {str(REPO)!r})
from experiment import TASKS
from task import REGIMES
REGIMES[{vname!r}] = {words!r}
TASKS["t"] = {{
    "regime": {vname!r}, "word_space": False, "chars": 40000,
    "steps": {STEPS}, "target_word_error_frac": -1.0, "early_stop_patience": 999,
    "min_checkpoint_iter": 99999, "viz_length": 56, "hidden_size": {H},
    "sequence_length": 16, "eval_interval": 100, "eval_iterations": 20,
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
    "--save-snapshots",
]
runpy.run_path({str(REPO / 'rnn' / 'min_char_rnn.py')!r}, run_name="__main__")
"""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"Train failed {vname} H={H} s={seed}:\n{r.stderr[-800:]}")
    return f"trained {vname} H={H} s={seed}"


def analyze_one(job: tuple[str, int, int]) -> dict:
    vname, H, seed = job
    words = list(VOCABS[vname])
    mp = OUT_ROOT / vname / f"h{H}" / f"model_seed{seed}.npz"
    z = np.load(mp, allow_pickle=True)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)

    lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(words, N_STEPS, BURN, seed=42)
    seq = lab["char"]
    xi = np.array([c2i[c] for c in seq], dtype=np.int32)
    T = np.arange(BURN, len(seq))
    dfa_y = np.array([str(v) for v in lab["dfa"][BURN:]])
    pre_y = np.array([str(v) for v in lab["prefix"][BURN:]])
    cur_w_T = cur_w[T]
    is_end_T = is_end[T]

    k_targets = {k: np.array([seq[t - k] for t in T]) for k in (0, 1, 2, 3, 4, 5)}
    same_word_mask = {k: (w_id[T] == w_id[T - k]) for k in (1, 2, 3, 4)}

    it_all = np.asarray(z["weight_snap_iterations"], dtype=int)
    w_all = z["weight_snap_outgoing"]
    bh_all = z["weight_snap_bias_hidden"]
    pick = [int(np.argmin(np.abs(it_all - t))) for t in SNAP_GRID]

    rows = []
    for j in pick:
        Wxh, Whh, _ = unpack_all(w_all[j], H, V)
        bh = np.asarray(bh_all[j], dtype=np.float64).ravel()

        h = np.zeros(H)
        hs = np.empty((len(xi), H))
        for t, c in enumerate(xi):
            h = np.tanh(Wxh[:, c] + Whh @ h + bh)
            hs[t] = h
        X = hs[T]

        acc_dfa = cv_cc_fast(X, dfa_y)
        acc_trie = cv_cc_fast(X, pre_y)
        acc_k = {str(k): cv_cc_fast(X, k_targets[k]) for k in (0, 1, 2, 3, 4, 5)}
        acc_in = {str(k): cv_cc_fast(X[same_word_mask[k]], k_targets[k][same_word_mask[k]]) for k in (1, 2, 3, 4)}
        acc_out = {str(k): cv_cc_fast(X[~same_word_mask[k]], k_targets[k][~same_word_mask[k]]) for k in (1, 2, 3, 4)}
        hub_cos = accept_hub_cosine(X, cur_w_T, is_end_T)

        rows.append({
            "iter": int(it_all[j]),
            "dfa": acc_dfa, "trie": acc_trie,
            "k": acc_k, "k_in": acc_in, "k_out": acc_out,
            "hub_cos": hub_cos,
        })

    return {
        "vname": vname, "dfa_states": META[vname]["dfa"],
        "H": H, "seed": seed,
        "metric_iters": [int(v) for v in z["metric_iterations"]],
        "word_acc": [float(1.0 - v) for v in z["metric_word_error_frac"]],
        "val_ce": [float(v) for v in z["metric_val_ce"]],
        "rows": rows,
    }


def summarize_results(res: list[dict]) -> None:
    print("\n=== SUMMARY (final word_acc, DFA acc, and peak-to-final decay for k=2,3,4) ===", flush=True)
    for vname in VNAMES:
        d_st = META[vname]["dfa"]
        print(f"\n--- {vname} (DFA = {d_st}) ---", flush=True)
        for H in HS:
            rr = [r for r in res if r["vname"] == vname and r["H"] == H]
            wacc = np.mean([r["word_acc"][-1] for r in rr])
            dfa_f = np.mean([r["rows"][-1]["dfa"] for r in rr])
            d2 = np.mean([max(0.0, max(q["k"]["2"] for q in r["rows"]) - r["rows"][-1]["k"]["2"]) for r in rr])
            d3 = np.mean([max(0.0, max(q["k"]["3"] for q in r["rows"]) - r["rows"][-1]["k"]["3"]) for r in rr])
            d4 = np.mean([max(0.0, max(q["k"]["4"] for q in r["rows"]) - r["rows"][-1]["k"]["4"]) for r in rr])
            o2 = np.mean([max(0.0, max(q["k_out"]["2"] for q in r["rows"]) - r["rows"][-1]["k_out"]["2"]) for r in rr])
            f_in2 = np.mean([r["rows"][-1]["k_in"]["2"] for r in rr])
            f_out2 = np.mean([r["rows"][-1]["k_out"]["2"] for r in rr])
            print(f"  H={H:3d} (H/DFA={H/d_st:4.2f}): wacc={wacc:.3f} dfa={dfa_f:.3f} | "
                  f"decay k2={d2:.3f} k3={d3:.3f} k4={d4:.3f} | prev2_decay={o2:.3f} | fin in2={f_in2:.3f} out2={f_out2:.3f}", flush=True)


if __name__ == "__main__":
    # Pre-create corpora sequentially to avoid race conditions
    for v_idx, vname in enumerate(VNAMES):
        cdir = OUT_ROOT / "corpora" / vname
        cdir.mkdir(parents=True, exist_ok=True)
        words = list(VOCABS[vname])
        for seed in SEEDS:
            inp = cdir / f"input_seed{seed}.txt"
            if not inp.exists():
                inp.write_text(generate_sequence(words, 40000, seed=1000 * (v_idx + 1) + seed), encoding="utf-8")

    train_jobs = [(v, H, s) for v in VNAMES for H in HS for s in SEEDS]
    print(f"Training {len(train_jobs)} vanilla SGD runs across {len(VNAMES)} DFA sizes x {len(HS)} capacities...", flush=True)
    with ThreadPoolExecutor(max_workers=12) as ex:
        done = 0
        for msg in ex.map(train_one, train_jobs):
            done += 1
            if done % 18 == 0 or done == len(train_jobs):
                print(f"  [{done}/{len(train_jobs)}] {msg}", flush=True)

    ana_jobs = [(v, H, s) for v in VNAMES for H in HS for s in SEEDS]
    print(f"Analyzing {len(ana_jobs)} runs across {len(SNAP_GRID)} snapshots...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(analyze_one, ana_jobs))

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res), encoding="utf-8")
    print("Saved", OUT_JSON, flush=True)
    summarize_results(res)
