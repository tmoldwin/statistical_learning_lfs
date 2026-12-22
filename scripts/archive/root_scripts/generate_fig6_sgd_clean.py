"""Clean, minimal 2x2 Figure 6 (10-seed vanilla SGD on 8-word English vocab, DFA = 22):
  A: Tight capacity (H = 8)   -- past letters rise, then decay as DFA hits 1.0 and words are learned
  B: Ample capacity (H = 100) -- past letters rise and plateau
  C: Post-peak memory decay (peak - final) vs. capacity H (just 3 curves matching A-B colors)
  D: What gets forgotten? Final decoding vs. capacity H (just 3 curves: DFA, same word, previous word)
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
DATA = REPO / "experiments" / "h_sweep_sgd_cap" / "sgd_cap_analysis.json"
OUT = REPO / "paper" / "figures" / "compare" / "fig_sgd_clean_2x2.jpg"

HS = (6, 8, 12, 16, 24, 32, 64, 100)
KMAX = 8
STEPS = 10000
K_CMAP = plt.get_cmap("viridis_r", KMAX + 1)
COL_DFA, COL_TRIE, COL_CE = "#D62728", "#CC79A7", "#E66100"


def stack_mean_se(runs, key_fn):
    arr = np.array([[key_fn(q) for q in r["rows"]] for r in runs], dtype=float)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(arr.shape[0])


def main() -> None:
    res = json.loads(DATA.read_text(encoding="utf-8"))
    xs = np.array([q["iter"] for q in res[0]["rows"]], dtype=float)
    hs_arr = np.array(HS, dtype=float)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3,
                         "axes.spines.top": False})
    fig = plt.figure(figsize=(12.2, 8.2), facecolor="white")
    gs = gridspec.GridSpec(2, 2, left=0.07, right=0.835, top=0.935, bottom=0.085,
                           wspace=0.28, hspace=0.34)

    ce_all = [v for r in res if r["H"] in (8, 100) for v in r["val_ce"] if np.isfinite(v)]
    ce_ylim = (max(ce_all) + 0.12, max(0.0, min(ce_all) - 0.08))

    # ---------- Panels A & B: Tight (H=8) vs Ample (H=100) ----------
    for col, (lbl, H, sub) in enumerate([
        ("A", 8, "Tight capacity (H = 8)"),
        ("B", 100, "Ample capacity (H = 100)"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        rr = [r for r in res if r["H"] == H]

        for k in range(0, KMAX + 1):
            m, _ = stack_mean_se(rr, lambda q, k=str(k): q["k"][k])
            ax.plot(xs, m, color=K_CMAP((k + 0.5) / (KMAX + 1)), lw=1.5, zorder=2)

        ax.plot(xs, stack_mean_se(rr, lambda q: q["dfa"])[0], color=COL_DFA, lw=2.4, zorder=4)
        ax.plot(xs, stack_mean_se(rr, lambda q: q["trie"])[0], color=COL_TRIE, lw=2.4, zorder=4)

        m_it = np.array(rr[0]["metric_iters"], dtype=float)
        ax.plot(m_it, np.nanmean([r["word_acc"] for r in rr], axis=0), color="black", ls="--", lw=1.5, zorder=5)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(m_it, np.nanmean([r["val_ce"] for r in rr], axis=0), color=COL_CE, ls=":", lw=2.1, alpha=0.92, zorder=5)
        ax2.set_ylim(ce_ylim)
        if col == 1:
            ax2.set_ylabel("val CE / char (inverted)", color=COL_CE, fontsize=9.1)
            ax2.tick_params(axis="y", colors=COL_CE, labelsize=8.4)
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
        ax.set_title(sub, fontsize=10.3, fontweight="bold")
        ax.text(-0.13, 1.06, lbl, transform=ax.transAxes, fontsize=14.5, fontweight="bold")

    # Right-gutter colorbar + legend for top row
    cax = fig.add_axes([0.905, 0.70, 0.013, 0.22])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(-0.5, KMAX + 0.5), cmap=K_CMAP),
                      cax=cax, ticks=[0, 2, 4, 6, 8])
    cb.set_label("letters back\n(0 = current)", fontsize=8.4)
    cb.ax.tick_params(labelsize=8.0)

    fig.legend(handles=[
        Line2D([0], [0], color=COL_DFA, lw=2.4, label="DFA state"),
        Line2D([0], [0], color=COL_TRIE, lw=2.4, label="trie state"),
        Line2D([0], [0], color="black", ls="--", lw=1.5, label="word acc."),
        Line2D([0], [0], color=COL_CE, ls=":", lw=2.1, label="val CE (inv.)"),
    ], loc="upper left", bbox_to_anchor=(0.893, 0.66), frameon=False, fontsize=8.3)

    # ---------- Panel C: How much past memory decays vs capacity H (3 clean curves) ----------
    ax = fig.add_subplot(gs[1, 0])
    ax.spines["right"].set_visible(False)

    for k, mk in ((2, "o"), (3, "s"), (4, "^")):
        c = K_CMAP((k + 0.5) / (KMAX + 1))
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["H"] == H]
            drops = []
            for r in rr:
                vals = np.array([q["k"][str(k)] for q in r["rows"]], dtype=float)
                drops.append(max(0.0, float(np.nanmax(vals) - vals[-1])))
            means.append(np.mean(drops))
            ses.append(np.std(drops) / np.sqrt(len(drops)))
        ax.errorbar(hs_arr, means, yerr=ses, color=c, marker=mk, ms=6.0, lw=2.2, capsize=3,
                    label=f"{k} letters back")

    ax.axvline(22, color=COL_DFA, ls=":", lw=1.4, alpha=0.8)
    ax.text(20.5, 0.205, "DFA = 22", color=COL_DFA, fontsize=8.6, fontweight="bold", ha="right")
    ax.set_xscale("log")
    ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(-0.01, 0.23); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (network capacity)")
    ax.set_ylabel("memory decay\n(peak − final accuracy)")
    ax.set_title("Past-letter decay disappears above DFA size", fontsize=10.3, fontweight="bold")
    ax.legend(fontsize=8.4, frameon=True, facecolor="white", edgecolor="#DDD", loc="upper right")
    ax.text(-0.13, 1.06, "C", transform=ax.transAxes, fontsize=14.5, fontweight="bold")

    # ---------- Panel D: What gets forgotten? (3 clean curves: DFA, same word, previous word) ----------
    ax = fig.add_subplot(gs[1, 1])
    ax.spines["right"].set_visible(False)

    d_specs = [
        ("DFA state", lambda q: q["dfa"], COL_DFA, "-", "o", 2.4),
        ("2 back (same word)", lambda q: q["k2_in"], "#2ca02c", "-", "s", 2.3),
        ("2 back (previous word)", lambda q: q["k2_out"], "#3b528b", "--", "D", 2.3),
    ]
    for name, fn, c, ls, mk, lw in d_specs:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["H"] == H]
            vals = [float(fn(r["rows"][-1])) for r in rr]
            means.append(np.mean(vals))
            ses.append(np.std(vals) / np.sqrt(len(vals)))
        ax.errorbar(hs_arr, means, yerr=ses, color=c, ls=ls, marker=mk, ms=6.0, lw=lw, capsize=3, label=name)

    ax.axvline(22, color=COL_DFA, ls=":", lw=1.4, alpha=0.8)
    ax.text(20.5, 0.12, "DFA = 22", color=COL_DFA, fontsize=8.6, fontweight="bold", ha="right")
    ax.set_xscale("log")
    ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(0.0, 1.06); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (network capacity)")
    ax.set_ylabel("final decoding accuracy")
    ax.set_title("Tight capacity erases previous-word letters", fontsize=10.3, fontweight="bold")
    ax.legend(fontsize=8.4, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")
    ax.text(-0.13, 1.06, "D", transform=ax.transAxes, fontsize=14.5, fontweight="bold")

    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
