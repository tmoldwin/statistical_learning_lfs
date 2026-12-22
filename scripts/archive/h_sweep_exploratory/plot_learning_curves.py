"""Learning-curve figure for the H sweep: word accuracy and k-back letter decoding over training.

Rows = vocabularies. Col 0 = word accuracy over training (one line per H).
Cols 1.. = selected H: decoding of the letter k steps back (k = 1..8) over training, with word accuracy dashed.
Mean over seeds. x = training iteration (symlog).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "experiments" / "h_sweep_snap_ns"
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
sys.path[:0] = [str(REPO), str(SCRATCH)]
import vocab_mixed_dfa as vmd  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402

D = json.loads((ROOT / "learning_curves.json").read_text(encoding="utf-8"))
OUT = REPO / "paper" / "figures" / "compare" / "fig_h_sweep_learning_curves.jpg"

RIDS = sorted({d["rid"] for d in D})
H_ALL = (6, 8, 12, 16, 24, 32, 50, 100)
H_SHOW = (8, 16, 32, 100)
KMAX = 8
H_CMAP = plt.get_cmap("Greys")
K_CMAP = plt.get_cmap("viridis_r", KMAX + 1)  # k = 0 (current letter) .. KMAX
COL_DFA, COL_TRIE = "#D62728", "#CC79A7"


def mean_curve(runs, x_fn, y_fn, grid):
    curves = []
    for r in runs:
        x, y = x_fn(r), y_fn(r)
        if len(x) >= 2:
            curves.append(np.interp(grid, x, y, right=y[-1]))
    return np.nanmean(curves, axis=0) if curves else None


def acc_x(r):
    return np.array(r["metric_iters"], float)


def acc_y(r):
    return np.array(r["word_acc"], float)


def ck_x(r):
    return np.array([q["iter"] for q in r["ckpts"]], float)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False})
ncol = 1 + len(H_SHOW)
fig, axs = plt.subplots(len(RIDS), ncol, figsize=(3.2 * ncol + 1.2, 2.5 * len(RIDS) + 0.4),
                        facecolor="white", squeeze=False)

for i, rid in enumerate(RIDS):
    words = vmd.words_for_run(rid)
    ndfa = len(build_minimized_vocabulary_automaton(words).dfa.states)
    runs = [d for d in D if d["rid"] == rid]
    tmax = max(max(r["metric_iters"]) for r in runs)
    grid = np.unique(np.concatenate([[0.0], np.geomspace(1, tmax, 150)]))

    ax = axs[i, 0]
    for j, h in enumerate(H_ALL):
        m = mean_curve([r for r in runs if r["H"] == h], acc_x, acc_y, grid)
        if m is not None:
            ax.plot(grid, m, color=H_CMAP(0.3 + 0.7 * j / (len(H_ALL) - 1)), lw=1.6, label=f"H={h}")
    ax.set_ylabel("word accuracy")
    ax.text(-0.38, 0.5, f"{len(words)} words\nDFA {ndfa}", transform=ax.transAxes, rotation=90,
            ha="center", va="center", fontsize=10, fontweight="bold")
    if i == 0:
        ax.set_title("word accuracy (free gen.)")
        ax.legend(fontsize=6.8, frameon=False, ncol=2, loc="upper left", handlelength=1.4)

    for c, h in enumerate(H_SHOW, start=1):
        ax = axs[i, c]
        if i == 0:
            ax.set_title(f"H = {h}")
        if c == 1:
            ax.set_ylabel("decoding (chance-corr.)")
        rr = [r for r in runs if r["H"] == h]
        if not rr:
            ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", color="#999999")
            continue
        for k in range(0, KMAX + 1):
            key = (lambda q: q["cur"]) if k == 0 else (lambda q, k=k: q["back"][k - 1])
            m = mean_curve(rr, ck_x, lambda r, key=key: np.array([key(q) for q in r["ckpts"]], float), grid)
            if m is not None:
                ax.plot(grid, m, color=K_CMAP((k + 0.5) / (KMAX + 1)), lw=1.3)
        for f, col in (("dfa", COL_DFA), ("prefix", COL_TRIE)):
            m = mean_curve(rr, ck_x, lambda r, f=f: np.array([q[f] for q in r["ckpts"]], float), grid)
            ax.plot(grid, m, color=col, lw=2.4, alpha=0.9)
        ax.plot(grid, mean_curve(rr, acc_x, acc_y, grid), color="black", ls="--", lw=1.2)

    for ax in axs[i]:
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(0, tmax)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.22, lw=0.5)
        if i == len(RIDS) - 1:
            ax.set_xlabel("training iteration")

fig.subplots_adjust(left=0.085, right=0.88, top=0.95, bottom=0.07, wspace=0.3, hspace=0.35)
cax = fig.add_axes([0.905, 0.40, 0.012, 0.42])
cb = fig.colorbar(ScalarMappable(norm=Normalize(-0.5, KMAX + 0.5), cmap=K_CMAP), cax=cax, ticks=range(0, KMAX + 1))
cb.set_label("letters back (k; 0 = current)")
fig.legend(handles=[Line2D([0], [0], color=COL_DFA, lw=2.4, label="DFA state"),
                    Line2D([0], [0], color=COL_TRIE, lw=2.4, label="trie state\n(prefix)"),
                    Line2D([0], [0], color="black", ls="--", lw=1.2, label="word\naccuracy")],
           loc="upper left", bbox_to_anchor=(0.895, 0.36), frameon=False, fontsize=8.5)
fig.savefig(OUT, dpi=180, bbox_inches="tight", pad_inches=0.15, pil_kwargs={"quality": 95})
print("Saved", OUT)
