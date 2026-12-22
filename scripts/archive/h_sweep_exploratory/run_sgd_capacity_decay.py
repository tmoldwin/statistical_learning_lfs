"""10-seed vanilla SGD capacity sweep on the 8-word mixed English vocab (r15, DFA 22)
across H in {6, 8, 12, 16, 24, 32, 64, 100} (no dropout, fixed 10,000 steps).

Produces:
  experiments/h_sweep_sgd_cap/h{H}/model_seed{1..10}.npz
  experiments/h_sweep_sgd_cap/sgd_cap_analysis.json
  paper/figures/compare/fig_sgd_memory_tight_vs_wide.jpg  (1x2 smooth 10-seed Fig 6 style: H=8 vs H=100)
  paper/figures/compare/fig_sgd_memory_h6_vs_h100.jpg     (1x2 smooth 10-seed Fig 6 style: H=6 vs H=100)
  paper/figures/compare/fig_sgd_decay_summary.jpg         (2x2 decay insight & decay vs capacity H)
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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "h_sweep"))

from scripts.h_sweep.analyze_memory_bumps import (
    accept_hub_cosine,
    build_stream_with_word_meta,
    unpack_all,
)

WORDS = ["wine", "faster", "hound", "taught", "mine", "rate", "cat", "line"]
CORPUS_SRC = REPO / "experiments" / "h_sweep_snap_ns" / "r15_h16" / "input.txt"
OUT_ROOT = REPO / "experiments" / "h_sweep_sgd_cap"
OUT_JSON = OUT_ROOT / "sgd_cap_analysis.json"
OUT_FIG_H8 = REPO / "paper" / "figures" / "compare" / "fig_sgd_memory_tight_vs_wide.jpg"
OUT_FIG_H6 = REPO / "paper" / "figures" / "compare" / "fig_sgd_memory_h6_vs_h100.jpg"
OUT_FIG_SUM = REPO / "paper" / "figures" / "compare" / "fig_sgd_decay_summary.jpg"

HS = (6, 8, 12, 16, 24, 32, 64, 100)
SEEDS = tuple(range(1, 11))
LR = 0.01
STEPS = 10000
KMAX = 8
SNAP_GRID = [0, 10, 20, 40, 60, 80, 100, 130, 170, 220, 280, 360, 450,
             600, 750, 990, 1200, 1500, 2000, 2700, 3600, 5000, 7000, 10000]
N_STEPS, BURN = 1800, 100

K_CMAP = plt.get_cmap("viridis_r", KMAX + 1)
COL_DFA, COL_TRIE, COL_CE = "#D62728", "#CC79A7", "#E66100"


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
        clf = LogisticRegression(max_iter=150, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def train_one(job: tuple[int, int]) -> str:
    H, seed = job
    out_dir = OUT_ROOT / f"h{H}"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / f"model_seed{seed}.npz"
    if mp.exists():
        return f"cached H={H} s={seed}"

    code = f"""
import runpy, sys
sys.path.insert(0, {str(REPO)!r})
from experiment import TASKS
from task import REGIMES
REGIMES["mixeddfa_r15"] = {WORDS!r}
TASKS["sgd_r15_h{H}"] = {{
    "regime": "mixeddfa_r15", "word_space": False, "chars": 30000,
    "steps": {STEPS}, "target_word_error_frac": -1.0, "early_stop_patience": 999,
    "min_checkpoint_iter": 99999, "viz_length": 56, "hidden_size": {H},
    "sequence_length": 16, "eval_interval": 100, "eval_iterations": 20,
    "metric_rollout_len": 500, "train_ratio": 0.9, "dropout": 0.0,
    "l2_lambda": 0.0, "learning_rate": {LR},
    "stall_patience_evals": 0, "stall_min_delta": 0.0, "stall_min_iter": 99999,
}}
sys.argv = [
    "min_char_rnn.py",
    "--input", {str(CORPUS_SRC)!r},
    "--model", {str(mp)!r},
    "--hidden-size", "{H}",
    "--sequence-length", "16",
    "--optimizer", "sgd",
    "--learning-rate", "{LR}",
    "--steps", "{STEPS}",
    "--exp", "sgd_r15_h{H}",
    "--seed", "{seed}",
    "--save-snapshots",
]
runpy.run_path({str(REPO / 'rnn' / 'min_char_rnn.py')!r}, run_name="__main__")
"""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"Train failed H={H} s={seed}:\n{r.stderr[-800:]}")
    return f"trained H={H} s={seed}"


def analyze_one(job: tuple[int, int]) -> dict:
    H, seed = job
    mp = OUT_ROOT / f"h{H}" / f"model_seed{seed}.npz"
    z = np.load(mp, allow_pickle=True)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)

    lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(WORDS, N_STEPS, BURN, seed=42)
    seq = lab["char"]
    xi = np.array([c2i[c] for c in seq], dtype=np.int32)
    T = np.arange(BURN, len(seq))
    dfa_y = np.array([str(v) for v in lab["dfa"][BURN:]])
    pre_y = np.array([str(v) for v in lab["prefix"][BURN:]])
    prev_w_T = prev_w[T]
    cur_w_T = cur_w[T]
    is_end_T = is_end[T]

    k_targets = {k: np.array([seq[t - k] for t in T]) for k in range(0, KMAX + 1)}
    same_word_mask = {k: (w_id[T] == w_id[T - k]) for k in (2, 3, 4)}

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
        acc_k = {str(k): cv_cc_fast(X, k_targets[k]) for k in range(0, KMAX + 1)}
        acc_k2_in = cv_cc_fast(X[same_word_mask[2]], k_targets[2][same_word_mask[2]])
        acc_k2_out = cv_cc_fast(X[~same_word_mask[2]], k_targets[2][~same_word_mask[2]])
        acc_k3_in = cv_cc_fast(X[same_word_mask[3]], k_targets[3][same_word_mask[3]])
        acc_k3_out = cv_cc_fast(X[~same_word_mask[3]], k_targets[3][~same_word_mask[3]])
        acc_k4_out = cv_cc_fast(X[~same_word_mask[4]], k_targets[4][~same_word_mask[4]])
        acc_prev_word = cv_cc_fast(X, prev_w_T)
        hub_cos = accept_hub_cosine(X, cur_w_T, is_end_T)

        rows.append({
            "iter": int(it_all[j]),
            "dfa": acc_dfa, "trie": acc_trie, "k": acc_k,
            "k2_in": acc_k2_in, "k2_out": acc_k2_out,
            "k3_in": acc_k3_in, "k3_out": acc_k3_out,
            "k4_out": acc_k4_out,
            "prev_word": acc_prev_word, "hub_cos": hub_cos,
        })

    return {
        "H": H, "seed": seed,
        "metric_iters": [int(v) for v in z["metric_iterations"]],
        "word_acc": [float(1.0 - v) for v in z["metric_word_error_frac"]],
        "val_ce": [float(v) for v in z["metric_val_ce"]],
        "rows": rows,
    }


def stack_mean_se(runs, key_fn):
    arr = np.array([[key_fn(q) for q in r["rows"]] for r in runs], dtype=float)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(arr.shape[0])


def plot_tight_vs_wide(res: list[dict], h_tight: int, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.4,
                         "axes.spines.top": False})
    fig = plt.figure(figsize=(12.2, 4.5), facecolor="white")
    gs = gridspec.GridSpec(1, 2, left=0.068, right=0.825, top=0.88, bottom=0.18, wspace=0.28)

    xs = np.array([q["iter"] for q in res[0]["rows"]], dtype=float)
    ce_all = [v for r in res if r["H"] in (h_tight, 100) for v in r["val_ce"] if np.isfinite(v)]
    ce_ylim = (max(ce_all) + 0.12, max(0.0, min(ce_all) - 0.08))

    for col, (lbl, H) in enumerate([("A", h_tight), ("B", 100)]):
        ax = fig.add_subplot(gs[0, col])
        rr = [r for r in res if r["H"] == H]

        for k in range(0, KMAX + 1):
            m, _ = stack_mean_se(rr, lambda q, k=str(k): q["k"][k])
            ax.plot(xs, m, color=K_CMAP((k + 0.5) / (KMAX + 1)), lw=1.55, zorder=2)

        m_dfa, _ = stack_mean_se(rr, lambda q: q["dfa"])
        m_tri, _ = stack_mean_se(rr, lambda q: q["trie"])
        ax.plot(xs, m_dfa, color=COL_DFA, lw=2.45, alpha=0.96, zorder=4)
        ax.plot(xs, m_tri, color=COL_TRIE, lw=2.45, alpha=0.96, zorder=4)

        m_it = np.array(rr[0]["metric_iters"], dtype=float)
        mw = np.nanmean([r["word_acc"] for r in rr], axis=0)
        mce = np.nanmean([r["val_ce"] for r in rr], axis=0)
        ax.plot(m_it, mw, color="black", ls="--", lw=1.55, zorder=5)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(m_it, mce, color=COL_CE, ls=":", lw=2.15, alpha=0.94, zorder=5)
        ax2.set_ylim(ce_ylim)
        if col == 1:
            ax2.set_ylabel("val CE / char (inverted)", color=COL_CE, fontsize=9.2)
            ax2.tick_params(axis="y", colors=COL_CE, labelsize=8.6)
        else:
            ax2.set_yticklabels([])
            ax2.tick_params(axis="y", length=0)
            ax2.spines["right"].set_visible(False)

        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks([0, 10, 100, 1000, 10000])
        ax.set_xticklabels(["0", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
        ax.set_xlim(0, STEPS); ax.set_ylim(-0.02, 1.04); ax.grid(True, alpha=0.22)
        ax.set_xlabel("training iteration")
        if col == 0:
            ax.set_ylabel("decoding / word accuracy")
        ax.set_title(f"8-word English vocab (DFA 22), H = {H} (10 seeds)", fontsize=10.0, fontweight="bold")
        ax.text(-0.13, 1.07, lbl, transform=ax.transAxes, fontsize=14.5, fontweight="bold")

    cax = fig.add_axes([0.900, 0.44, 0.013, 0.44])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(-0.5, KMAX + 0.5), cmap=K_CMAP), cax=cax, ticks=range(0, KMAX + 1))
    cb.set_label("letters back\n(0 = current)", fontsize=8.6)
    cb.ax.tick_params(labelsize=8.0)

    fig.legend(handles=[
        Line2D([0], [0], color=COL_DFA, lw=2.45, label="DFA state"),
        Line2D([0], [0], color=COL_TRIE, lw=2.45, label="trie state"),
        Line2D([0], [0], color="black", ls="--", lw=1.55, label="word acc."),
        Line2D([0], [0], color=COL_CE, ls=":", lw=2.15, label="val CE (inv.)"),
    ], loc="upper left", bbox_to_anchor=(0.888, 0.39), frameon=False, fontsize=8.3)

    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", out_path)


def plot_decay_summary(res: list[dict]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(12.0, 8.4), facecolor="white")
    xs = np.array([q["iter"] for q in res[0]["rows"]], dtype=float)

    # Panels A & B: Within-word vs Cross-boundary over training at H=8 (tight) and H=100 (wide)
    for col, (lbl, H) in enumerate([("A", 8), ("B", 100)]):
        ax = axs[0, col]
        rr = [r for r in res if r["H"] == H]
        specs = [
            ("k2_in", "#2ca02c", "-", 2.2, "2 back (same word)"),
            ("k2_out", "#2ca02c", "--", 2.0, "2 back (prev word)"),
            ("k3_in", "#1f77b4", "-", 2.2, "3 back (same word)"),
            ("k3_out", "#1f77b4", "--", 2.0, "3 back (prev word)"),
            ("prev_word", "#9467bd", "-.", 2.0, "previous word ID"),
            ("hub_cos", "#E66100", ":", 2.2, "accept-hub cosine"),
        ]
        for key, c, ls, lw, name in specs:
            m, se = stack_mean_se(rr, lambda q, key=key: q[key])
            ax.plot(xs, m, color=c, ls=ls, lw=lw, label=name)
            ax.fill_between(xs, m - se, m + se, color=c, alpha=0.12, lw=0)
        m_it = np.array(rr[0]["metric_iters"], dtype=float)
        mw = np.nanmean([r["word_acc"] for r in rr], axis=0)
        ax.plot(m_it, mw, color="black", ls="--", lw=1.35, alpha=0.7, label="word accuracy")

        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks([0, 10, 100, 1000, 10000])
        ax.set_xticklabels(["0", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
        ax.set_xlim(0, STEPS); ax.set_ylim(-0.04, 1.05); ax.grid(True, alpha=0.22)
        ax.set_xlabel("training iteration")
        if col == 0:
            ax.set_ylabel("decoding / cosine")
        ax.set_title(f"Within-word vs. previous-word memory (H = {H}, 10 seeds)", fontsize=10.0, fontweight="bold")
        ax.text(-0.12, 1.06, lbl, transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # Shared legend for top row right below row 0
    handles_top, labels_top = axs[0, 0].get_legend_handles_labels()

    # Panel C: Post-peak decay (peak - final) vs capacity H for k = 2, 3, 4, 6 back & prev-word 2-back
    ax = axs[1, 0]
    hs_arr = np.array(HS, dtype=float)
    decay_specs = [
        ("2 back (prev word)", lambda q: q["k2_out"], "#2ca02c", "--", "o"),
        ("3 back (prev word)", lambda q: q["k3_out"], "#1f77b4", "--", "s"),
        ("2 back (all)", lambda q: q["k"]["2"], "#2ca02c", "-", "^"),
        ("3 back (all)", lambda q: q["k"]["3"], "#1f77b4", "-", "D"),
        ("4 back (all)", lambda q: q["k"]["4"], "#3b528b", "-", "v"),
        ("2 back (same word)", lambda q: q["k2_in"], "#888888", ":", "x"),
    ]
    for name, fn, c, ls, mk in decay_specs:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["H"] == H]
            drops = []
            for r in rr:
                vals = np.array([fn(q) for q in r["rows"]], dtype=float)
                peak = float(np.nanmax(vals))
                final = float(vals[-1])
                drops.append(max(0.0, peak - final))
            means.append(np.mean(drops))
            ses.append(np.std(drops) / np.sqrt(len(drops)))
        ax.errorbar(hs_arr, means, yerr=ses, color=c, ls=ls, marker=mk, ms=5.5, lw=2.0, capsize=2.5, label=name)

    ax.axvline(22, color="#D62728", ls=":", lw=1.3, alpha=0.75)
    ax.text(23.5, 0.355, "DFA = 22", color="#D62728", fontsize=8.4, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(-0.015, 0.40); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("post-peak memory decay\n(peak − final accuracy)")
    ax.set_title("Forgetting of past letters vs. network capacity", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#DDD", loc="upper right")
    ax.text(-0.12, 1.06, "C", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # Panel D: Final state at iter 10,000 vs capacity H (DFA & within-word stay high; prev-word drops as hub tightens)
    ax = axs[1, 1]
    final_specs = [
        ("DFA state", lambda q: q["dfa"], COL_DFA, "-", "o", 2.3),
        ("2 back (same word)", lambda q: q["k2_in"], "#2ca02c", "-", "s", 2.1),
        ("2 back (prev word)", lambda q: q["k2_out"], "#2ca02c", "--", "s", 2.0),
        ("3 back (prev word)", lambda q: q["k3_out"], "#1f77b4", "--", "^", 2.0),
        ("previous word ID", lambda q: q["prev_word"], "#9467bd", "-.", "D", 2.0),
        ("accept-hub cosine", lambda q: q["hub_cos"], "#E66100", ":", "v", 2.2),
    ]
    for name, fn, c, ls, mk, lw in final_specs:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["H"] == H]
            vals = [float(fn(r["rows"][-1])) for r in rr]
            means.append(np.mean(vals))
            ses.append(np.std(vals) / np.sqrt(len(vals)))
        ax.errorbar(hs_arr, means, yerr=ses, color=c, ls=ls, marker=mk, ms=5.5, lw=lw, capsize=2.5, label=name)

    ax.axvline(22, color="#D62728", ls=":", lw=1.3, alpha=0.75)
    ax.text(23.5, 0.36, "DFA = 22", color="#D62728", fontsize=8.4, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(-0.02, 1.06); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("final decoding / cosine (iter 10k)")
    ax.set_title("Tight capacity resets across boundaries; keeps within-word", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right", ncol=2)
    ax.text(-0.12, 1.06, "D", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    fig.legend(handles_top, labels_top, loc="upper center", ncol=4, fontsize=8.3,
               frameon=True, facecolor="white", edgecolor="#DDD", bbox_to_anchor=(0.52, 0.515))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.935, bottom=0.075, wspace=0.22, hspace=0.44)
    fig.savefig(OUT_FIG_SUM, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG_SUM)


def plot_all(res: list[dict]) -> None:
    plot_tight_vs_wide(res, 8, OUT_FIG_H8)
    plot_tight_vs_wide(res, 6, OUT_FIG_H6)
    plot_decay_summary(res)


if __name__ == "__main__":
    if "--plot-only" in sys.argv and OUT_JSON.exists():
        plot_all(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    else:
        train_jobs = [(H, s) for H in HS for s in SEEDS]
        print(f"Training {len(train_jobs)} vanilla SGD runs...", flush=True)
        with ThreadPoolExecutor(max_workers=12) as ex:
            done = 0
            for msg in ex.map(train_one, train_jobs):
                done += 1
                if done % 10 == 0 or done == len(train_jobs):
                    print(f"  [{done}/{len(train_jobs)}] {msg}", flush=True)

        ana_jobs = [(H, s) for H in HS for s in SEEDS]
        print(f"Analyzing {len(ana_jobs)} runs across {len(SNAP_GRID)} snapshots...", flush=True)
        with ProcessPoolExecutor(max_workers=12) as ex:
            res = list(ex.map(analyze_one, ana_jobs))
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(res), encoding="utf-8")
        plot_all(res)
