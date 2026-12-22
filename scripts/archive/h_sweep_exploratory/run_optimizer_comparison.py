"""Train & analyze 8-word mixed English vocab (rid=15, DFA 22) with vanilla SGD and Adam
to separate optimizer-specific early transients (Adagrad Bump 1) from true word-boundary
forgetting (Bump 2).

Outputs:
  experiments/h_sweep_opt/{sgd,adam}/r15_h{16,100}/model_seed{1,2,3}.npz
  experiments/h_sweep_opt/opt_analysis.json
  paper/figures/compare/fig_memory_opt_comparison.jpg
  paper/figures/compare/fig_memory_opt_reset.jpg
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "h_sweep"))

from scripts.h_sweep.analyze_memory_bumps import (
    BURN,
    N_STEPS,
    accept_hub_cosine,
    build_stream_with_word_meta,
    cv_cc,
    empirical_perturbation_survival,
    pick_snapshot_indices,
    unpack_all,
)

WORDS = ["wine", "faster", "hound", "taught", "mine", "rate", "cat", "line"]
CORPUS_SRC = REPO / "experiments" / "h_sweep_snap_ns" / "r15_h16" / "input.txt"
OUT_ROOT = REPO / "experiments" / "h_sweep_opt"
OUT_JSON = OUT_ROOT / "opt_analysis.json"
OUT_FIG_MAIN = REPO / "paper" / "figures" / "compare" / "fig_memory_opt_comparison.jpg"
OUT_FIG_RESET = REPO / "paper" / "figures" / "compare" / "fig_memory_opt_reset.jpg"

OPT_SPECS = [
    ("sgd", 0.01, 16050, "Vanilla SGD (lr = 0.01)"),
    ("adam", 0.003, 16050, "Adam (lr = 0.003)"),
]
HS = (16, 100)
SEEDS = (1, 2, 3)
KMAX = 8
K_CMAP = plt.get_cmap("viridis_r", KMAX + 1)
COL_DFA, COL_TRIE, COL_CE = "#D62728", "#CC79A7", "#E66100"


def train_one(job: tuple[str, float, int, int, int]) -> str:
    opt, lr, steps, H, seed = job
    out_dir = OUT_ROOT / opt / f"r15_h{H}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"model_seed{seed}.npz"
    if model_path.exists():
        return f"cached {model_path.name}"

    # Small helper script executed via -c to register REGIMES/TASKS identically to train_one.py
    runner = f"""
import runpy, sys
sys.path.insert(0, {str(REPO)!r})
from experiment import TASKS
from task import REGIMES
words = {WORDS!r}
task = "hsweep_r15_h{H}_{opt}"
REGIMES["mixeddfa_r15"] = list(words)
TASKS[task] = {{
    "regime": "mixeddfa_r15", "word_space": False, "chars": 30000,
    "steps": {steps}, "target_word_error_frac": 0.03, "early_stop_patience": 3,
    "min_checkpoint_iter": 1284, "viz_length": 56, "hidden_size": {H},
    "sequence_length": 16, "eval_interval": 50, "eval_iterations": 20,
    "metric_rollout_len": 300, "train_ratio": 0.9, "dropout": 0.25,
    "l2_lambda": 0.0001, "learning_rate": {lr},
    "stall_patience_evals": 36, "stall_min_delta": 0.0015, "stall_min_iter": 4815,
}}
sys.argv = [
    "min_char_rnn.py",
    "--input", {str(CORPUS_SRC)!r},
    "--model", {str(model_path)!r},
    "--hidden-size", "{H}",
    "--sequence-length", "16",
    "--optimizer", "{opt}",
    "--learning-rate", "{lr}",
    "--steps", "{steps}",
    "--exp", task,
    "--seed", "{seed}",
    "--save-snapshots",
]
runpy.run_path({str(REPO / 'rnn' / 'min_char_rnn.py')!r}, run_name="__main__")
"""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, "-c", runner], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"Failed {opt} H={H} s={seed}:\n{r.stderr[-1000:]}")
    return f"trained {opt} H={H} s={seed}"


def analyze_one(job: tuple[str, int, int]) -> dict:
    opt, H, seed = job
    p = OUT_ROOT / opt / f"r15_h{H}" / f"model_seed{seed}.npz"
    z = np.load(p, allow_pickle=True)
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
    same_word_mask = {k: (w_id[T] == w_id[T - k]) for k in (2, 3)}

    it_all = np.asarray(z["weight_snap_iterations"], dtype=int)
    w_all = z["weight_snap_outgoing"]
    bh_all = z["weight_snap_bias_hidden"]
    pick = pick_snapshot_indices(it_all)

    rows = []
    for j in pick:
        Wxh, Whh, Why = unpack_all(w_all[j], H, V)
        bh = np.asarray(bh_all[j], dtype=np.float64).ravel()

        h = np.zeros(H)
        hs = np.empty((len(xi), H))
        for t, c in enumerate(xi):
            h = np.tanh(Wxh[:, c] + Whh @ h + bh)
            hs[t] = h
        X = hs[T]

        n_xh = float(np.linalg.norm(Wxh, "fro"))
        n_hh = float(np.linalg.norm(Whh, "fro"))
        rho_hh = float(np.max(np.abs(np.linalg.eigvals(Whh))))

        deriv = 1.0 - X * X
        mean_deriv = float(np.mean(deriv))
        j_norms = [float(np.linalg.svd(deriv[idx][:, None] * Whh, compute_uv=False)[0]) for idx in range(0, len(X), 20)]
        eff_jac = float(np.mean(j_norms))
        pert = empirical_perturbation_survival(Wxh, Whh, bh, xi, hs, lags=(1, 3, 5), n_probes=50)

        Xc = X - X.mean(axis=0, keepdims=True)
        ev = np.linalg.svd(Xc, compute_uv=False) ** 2
        pr = float((ev.sum() ** 2) / np.maximum((ev ** 2).sum(), 1e-12))

        acc_dfa = cv_cc(X, dfa_y)
        acc_trie = cv_cc(X, pre_y)
        acc_k = {str(k): cv_cc(X, k_targets[k]) for k in range(0, KMAX + 1)}
        acc_k2_in = cv_cc(X[same_word_mask[2]], k_targets[2][same_word_mask[2]])
        acc_k2_out = cv_cc(X[~same_word_mask[2]], k_targets[2][~same_word_mask[2]])
        acc_k3_in = cv_cc(X[same_word_mask[3]], k_targets[3][same_word_mask[3]])
        acc_k3_out = cv_cc(X[~same_word_mask[3]], k_targets[3][~same_word_mask[3]])
        acc_prev_word = cv_cc(X, prev_w_T)
        hub_cos = accept_hub_cosine(X, cur_w_T, is_end_T)

        rows.append({
            "iter": int(it_all[j]),
            "n_xh": n_xh, "n_hh": n_hh, "rho_hh": rho_hh,
            "mean_deriv": mean_deriv, "eff_jac": eff_jac,
            "pert_1": pert[1], "pert_3": pert[3], "pert_5": pert[5],
            "pr": pr, "dfa": acc_dfa, "trie": acc_trie, "k": acc_k,
            "k2_in": acc_k2_in, "k2_out": acc_k2_out,
            "k3_in": acc_k3_in, "k3_out": acc_k3_out,
            "prev_word": acc_prev_word, "hub_cos": hub_cos,
        })

    return {
        "opt": opt, "H": H, "seed": seed,
        "metric_iters": [int(v) for v in z["metric_iterations"]],
        "word_acc": [float(1.0 - v) for v in z["metric_word_error_frac"]],
        "val_ce": [float(v) for v in z["metric_val_ce"]],
        "rows": rows,
    }


def interp_mean(runs, key_fn, grid):
    cs = []
    for r in runs:
        xs = np.array([q["iter"] for q in r["rows"]], float)
        ys = np.array([key_fn(q) for q in r["rows"]], float)
        cs.append(np.interp(grid, xs, ys, left=ys[0], right=ys[-1]))
    arr = np.array(cs, float)
    return np.nanmean(arr, axis=0)


def plot_figures(res: list[dict]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2,
                         "axes.spines.top": False})

    # ==================== FIGURE 1: 2x2 Figure-6 style (SGD vs Adam, H=16 vs H=100) ====================
    fig = plt.figure(figsize=(12.2, 7.6), facecolor="white")
    gs = gridspec.GridSpec(2, 2, left=0.07, right=0.825, top=0.90, bottom=0.10, wspace=0.28, hspace=0.30)

    ce_all = [v for r in res for v in r["val_ce"] if np.isfinite(v)]
    ce_ylim = (max(ce_all) + 0.12, max(0.0, min(ce_all) - 0.08))

    for r_i, (opt, lr, _, opt_title) in enumerate(OPT_SPECS):
        sub_o = [d for d in res if d["opt"] == opt]
        tmax = max(max(d["metric_iters"]) for d in sub_o)
        grid = np.unique(np.concatenate([[0.0, 1.0, 2.0, 5.0, 10.0], np.geomspace(11, tmax, 150)]))

        for col, H in enumerate(HS):
            ax = fig.add_subplot(gs[r_i, col])
            rr = [d for d in sub_o if d["H"] == H]
            for k in range(0, KMAX + 1):
                m = interp_mean(rr, lambda q, k=str(k): q["k"][k], grid)
                ax.plot(grid, m, color=K_CMAP((k + 0.5) / (KMAX + 1)), lw=1.35, zorder=2)
            ax.plot(grid, interp_mean(rr, lambda q: q["dfa"], grid), color=COL_DFA, lw=2.35, zorder=4)
            ax.plot(grid, interp_mean(rr, lambda q: q["trie"], grid), color=COL_TRIE, lw=2.35, zorder=4)
            mw = np.nanmean([np.interp(grid, r["metric_iters"], r["word_acc"], left=r["word_acc"][0], right=r["word_acc"][-1]) for r in rr], axis=0)
            ax.plot(grid, mw, color="black", ls="--", lw=1.4, zorder=5)

            mce = np.nanmean([np.interp(grid, r["metric_iters"], r["val_ce"], left=r["val_ce"][0], right=r["val_ce"][-1]) for r in rr], axis=0)
            ax2 = ax.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.plot(grid, mce, color=COL_CE, ls=":", lw=2.0, alpha=0.92, zorder=5)
            ax2.set_ylim(ce_ylim)
            if col == 1:
                ax2.set_ylabel("val CE / char (inverted)", color=COL_CE, fontsize=9.0)
                ax2.tick_params(axis="y", colors=COL_CE, labelsize=8.4)
            else:
                ax2.set_yticklabels([])
                ax2.tick_params(axis="y", length=0)
                ax2.spines["right"].set_visible(False)

            ax.set_xscale("symlog", linthresh=10)
            ax.set_xticks([0, 10, 100, 1000, 10000])
            ax.set_xticklabels(["0", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
            ax.set_xlim(0, tmax); ax.set_ylim(-0.02, 1.04); ax.grid(True, alpha=0.22)
            if r_i == 0:
                ax.set_title(f"8-word English vocab (DFA 22), H = {H}", fontsize=10.2, fontweight="bold")
            if r_i == 1:
                ax.set_xlabel("training iteration")
            if col == 0:
                ax.set_ylabel(f"{opt_title}\ndecoding / word acc.")

    cax = fig.add_axes([0.900, 0.48, 0.013, 0.36])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(-0.5, KMAX + 0.5), cmap=K_CMAP), cax=cax, ticks=range(0, KMAX + 1))
    cb.set_label("letters back\n(0 = current)", fontsize=8.6)
    cb.ax.tick_params(labelsize=8.0)

    fig.legend(handles=[
        Line2D([0], [0], color=COL_DFA, lw=2.35, label="DFA state"),
        Line2D([0], [0], color=COL_TRIE, lw=2.35, label="trie state"),
        Line2D([0], [0], color="black", ls="--", lw=1.4, label="word acc."),
        Line2D([0], [0], color=COL_CE, ls=":", lw=2.0, label="val CE (inv.)"),
    ], loc="upper left", bbox_to_anchor=(0.888, 0.43), frameon=False, fontsize=8.3)

    fig.suptitle("Letter Memory & State Learning Without Adagrad Overshoot: Vanilla SGD vs. Adam", fontsize=11.4, fontweight="bold", y=0.968)
    fig.savefig(OUT_FIG_MAIN, dpi=180, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG_MAIN)

    # ==================== FIGURE 2: 2x2 Boundary reset (SGD vs Adam, H=16 vs H=100) ====================
    plt.rcParams.update({"axes.spines.right": False})
    fig, axs = plt.subplots(2, 2, figsize=(11.8, 7.6), facecolor="white")
    for r_i, (opt, lr, _, opt_title) in enumerate(OPT_SPECS):
        sub_o = [d for d in res if d["opt"] == opt]
        tmax = max(max(d["metric_iters"]) for d in sub_o)
        grid = np.unique(np.concatenate([[0.0, 1.0, 2.0, 5.0, 10.0], np.geomspace(11, tmax, 150)]))
        for col, H in enumerate(HS):
            ax = axs[r_i, col]
            rr = [d for d in sub_o if d["H"] == H]
            ax.plot(grid, interp_mean(rr, lambda q: q["k2_in"], grid), color="#2ca02c", lw=2.2, ls="-", label="2 back (same word)")
            ax.plot(grid, interp_mean(rr, lambda q: q["k2_out"], grid), color="#2ca02c", lw=2.0, ls="--", label="2 back (prev word)")
            ax.plot(grid, interp_mean(rr, lambda q: q["k3_in"], grid), color="#1f77b4", lw=2.2, ls="-", label="3 back (same word)")
            ax.plot(grid, interp_mean(rr, lambda q: q["k3_out"], grid), color="#1f77b4", lw=2.0, ls="--", label="3 back (prev word)")
            ax.plot(grid, interp_mean(rr, lambda q: q["prev_word"], grid), color="#9467bd", lw=2.0, ls="-.", label="previous word ID")
            ax.plot(grid, interp_mean(rr, lambda q: q["hub_cos"], grid), color="#E66100", lw=2.1, ls=":", label="accept-hub cosine (diff words)")
            mw = np.nanmean([np.interp(grid, r["metric_iters"], r["word_acc"], left=r["word_acc"][0], right=r["word_acc"][-1]) for r in rr], axis=0)
            ax.plot(grid, mw, color="black", lw=1.3, ls="--", alpha=0.65, label="word accuracy")

            ax.set_xscale("symlog", linthresh=10)
            ax.set_xticks([0, 10, 100, 1000, 10000])
            ax.set_xticklabels(["0", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
            ax.set_xlim(0, tmax); ax.set_ylim(-0.05, 1.06); ax.grid(True, alpha=0.22)
            if r_i == 0:
                ax.set_title(f"H = {H}", fontsize=10.5, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{opt_title}\ndecoding / cosine")
            if r_i == 1:
                ax.set_xlabel("training iteration")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.4,
               frameon=True, facecolor="white", edgecolor="#DDD", bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Within-Word vs. Cross-Boundary Memory & Word-Boundary Resetting (SGD vs. Adam)", fontsize=11.0, fontweight="bold", y=0.982)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.145, wspace=0.18, hspace=0.24)
    fig.savefig(OUT_FIG_RESET, dpi=180, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG_RESET)


if __name__ == "__main__":
    if "--plot-only" in sys.argv and OUT_JSON.exists():
        plot_figures(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    else:
        train_jobs = [(opt, lr, steps, H, s) for (opt, lr, steps, _) in OPT_SPECS for H in HS for s in SEEDS]
        print(f"Training {len(train_jobs)} runs...")
        with ProcessPoolExecutor(max_workers=12) as ex:
            for msg in ex.map(train_one, train_jobs):
                print(" ", msg)

        ana_jobs = [(opt, H, s) for (opt, _, _, _) in OPT_SPECS for H in HS for s in SEEDS]
        print(f"Analyzing {len(ana_jobs)} runs...")
        with ProcessPoolExecutor(max_workers=12) as ex:
            res = list(ex.map(analyze_one, ana_jobs))
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(res), encoding="utf-8")
        plot_figures(res)
