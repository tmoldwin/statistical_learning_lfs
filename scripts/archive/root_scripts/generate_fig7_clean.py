"""Generate clean 1x2 Figure 7: Letter lookbacks (0..8 back), DFA, trie, word accuracy, and inverted val CE
over training at tight (H = 16, Panel A) and ample (H = 100, Panel B) capacity on the 8-word mixed English vocab (DFA 22).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "experiments" / "h_sweep_snap_ns"
OUT = REPO / "paper" / "figures" / "compare" / "fig07_memory_and_decay.jpg"

KMAX = 8
K_CMAP = plt.get_cmap("viridis_r", KMAX + 1)
COL_DFA, COL_TRIE, COL_CE = "#D62728", "#CC79A7", "#E66100"


def mean_curve(runs, x_fn, y_fn, grid):
    curves = [np.interp(grid, x_fn(r), y_fn(r), right=y_fn(r)[-1]) for r in runs if len(x_fn(r)) >= 2]
    return np.nanmean(curves, axis=0) if curves else None


def load_val_ce_curves(rid: int, H: int, grid: np.ndarray) -> np.ndarray:
    curves = []
    for s in (1, 2, 3):
        p = ROOT / f"r{rid:02d}_h{H}" / f"model_seed{s}.npz"
        z = np.load(p, allow_pickle=True)
        it = np.asarray(z["metric_iterations"], dtype=float)
        ce = np.asarray(z["metric_val_ce"], dtype=float)
        curves.append(np.interp(grid, it, ce, left=ce[0], right=ce[-1]))
    return np.nanmean(curves, axis=0)


def main() -> None:
    lc = json.loads((ROOT / "learning_curves.json").read_text(encoding="utf-8"))
    runs_r15 = [d for d in lc if d["rid"] == 15]
    tmax = max(max(r["metric_iters"]) for r in runs_r15 if r["H"] in (16, 100))
    grid = np.unique(np.concatenate([[0.0], np.geomspace(1, tmax, 150)]))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.4,
                         "axes.spines.top": False})
    fig = plt.figure(figsize=(12.2, 4.5), facecolor="white")
    gs = gridspec.GridSpec(1, 2, left=0.068, right=0.825, top=0.88, bottom=0.18, wspace=0.28)

    ce_curves = {H: load_val_ce_curves(15, H, grid) for H in (16, 100)}
    ce_max = max(float(np.nanmax(c)) for c in ce_curves.values())
    ce_min = min(float(np.nanmin(c)) for c in ce_curves.values())
    ce_ylim = (ce_max + 0.12, max(0.0, ce_min - 0.08))  # inverted: lower CE is higher up

    for col, (lbl, H) in enumerate([("A", 16), ("B", 100)]):
        ax = fig.add_subplot(gs[0, col])
        rr = [r for r in runs_r15 if r["H"] == H]
        ck_x = lambda r: np.array([q["iter"] for q in r["ckpts"]], float)

        for k in range(0, KMAX + 1):
            key = (lambda q: q["cur"]) if k == 0 else (lambda q, k=k: q["back"][k - 1])
            m = mean_curve(rr, ck_x, lambda r, key=key: np.array([key(q) for q in r["ckpts"]], float), grid)
            if m is not None:
                ax.plot(grid, m, color=K_CMAP((k + 0.5) / (KMAX + 1)), lw=1.35, zorder=2)
        for f, c in (("dfa", COL_DFA), ("prefix", COL_TRIE)):
            m = mean_curve(rr, ck_x, lambda r, f=f: np.array([q[f] for q in r["ckpts"]], float), grid)
            ax.plot(grid, m, color=c, lw=2.4, alpha=0.95, zorder=4)
        mw = mean_curve(rr, lambda r: np.array(r["metric_iters"], float), lambda r: np.array(r["word_acc"], float), grid)
        ax.plot(grid, mw, color="black", ls="--", lw=1.45, zorder=5)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(grid, ce_curves[H], color=COL_CE, ls=":", lw=2.1, alpha=0.92, zorder=5)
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
        ax.set_xlim(0, tmax); ax.set_ylim(-0.02, 1.04); ax.grid(True, alpha=0.22)
        ax.set_xlabel("training iteration")
        if col == 0:
            ax.set_ylabel("decoding / word accuracy")
        ax.set_title(f"8-word English vocab (DFA 22), H = {H}", fontsize=10.0, fontweight="bold")
        ax.text(-0.13, 1.07, lbl, transform=ax.transAxes, fontsize=14.5, fontweight="bold")

    # Colorbar + legend in right gutter
    cax = fig.add_axes([0.900, 0.44, 0.013, 0.44])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(-0.5, KMAX + 0.5), cmap=K_CMAP), cax=cax, ticks=range(0, KMAX + 1))
    cb.set_label("letters back\n(0 = current)", fontsize=8.6)
    cb.ax.tick_params(labelsize=8.0)

    fig.legend(handles=[
        Line2D([0], [0], color=COL_DFA, lw=2.4, label="DFA state"),
        Line2D([0], [0], color=COL_TRIE, lw=2.4, label="trie state"),
        Line2D([0], [0], color="black", ls="--", lw=1.45, label="word acc."),
        Line2D([0], [0], color=COL_CE, ls=":", lw=2.1, label="val CE (inv.)"),
    ], loc="upper left", bbox_to_anchor=(0.888, 0.39), frameon=False, fontsize=8.2)

    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
