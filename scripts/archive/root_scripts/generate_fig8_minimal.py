"""Generate compact 2x2 Figure 8 replacing old Figures 8-11 (40 panels -> 4 panels).

  A (top-left):     -pressi- within-word decay at tight capacity (H = 16)
  B (top-right):    -pressi- within-word decay at ample capacity (H = 100)
  C (bottom-left):  -pressi- bottleneck learning curve over training (H = 32, 3 seeds)
  D (bottom-right): Short-word corollary across all 50 mixed English vocabularies (H = 100):
                    Acc - trie oracle converging to 0.0 at full H = 100
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
OUT = REPO / "paper" / "figures" / "compare" / "fig08_active_dfa_vs_fading_echoes.jpg"
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(SCRATCH)]

import vocab_mixed_dfa as vmd  # noqa: E402
from trie_oracle import trie_oracles  # noqa: E402

FAM = "-pressi- family (10 letters)"
MIDDLE = "pressi"
COL_DFA, COL_TRIE, COL_HIST = "#D62728", "#CC79A7", "#1F77B4"

COR_FEATURES = ("dfa", "prefix", "char", "position", "position_from_end", "word")
COR_LABELS = {
    "dfa": "minimal DFA", "prefix": "trie (prefix)", "char": "char",
    "position": "pos begin", "position_from_end": "pos end", "word": "word identity",
}
COR_COLORS = {
    "dfa": "#0072B2", "prefix": "#332288", "char": "#E69F00",
    "position": "#009E73", "position_from_end": "#CC79A7", "word": "#D55E00",
}


def chance_corr(acc, ch):
    if not np.isfinite(acc) or not np.isfinite(ch) or ch >= 0.9999:
        return np.nan
    return (acc - ch) / (1.0 - ch)


def mean_sem(arr):
    n = np.maximum(np.sum(np.isfinite(arr), axis=0), 1)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(n)


def main() -> None:
    eng = json.loads((REPO / "experiments/eng_long_memory_snap_ns/analysis.json").read_text(encoding="utf-8"))
    mp = json.loads((SCRATCH / "mixed_dfa_panels.json").read_text(encoding="utf-8"))
    pref_final = {d["rid"]: d for d in json.loads((SCRATCH / "prefix_decoding_50.json").read_text(encoding="utf-8"))["final"]}
    rid_words = {f"r{int(r['run_id']):02d}": list(r["words"]) for r in vmd.iter_runs()}
    rid_trie = {rid: trie_oracles(w) for rid, w in rid_words.items()}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(11.6, 8.6), facecolor="white")
    gs = gridspec.GridSpec(2, 2, left=0.08, right=0.98, top=0.935, bottom=0.11, wspace=0.28, hspace=0.40)

    # ---- Panels A & B: -pressi- within-word profile at H=16 and H=100 ----
    xlabels = ["pre"] + list(MIDDLE) + ["suf"]
    x = np.arange(len(xlabels))
    for col, (lbl, H) in enumerate([("A", 16), ("B", 100)]):
        ax = fig.add_subplot(gs[0, col])
        sub = [d for d in eng if d["H"] == H and d["word_acc"] >= 0.90]
        for key, c, mk, lw in (("dfa_track", COL_DFA, "o", 2.4), ("merged_prefix", COL_TRIE, "s", 2.2), ("prev_history", COL_HIST, "^", 1.8)):
            arr = np.array([d["final_prof"][FAM][key] for d in sub], float)
            m = np.nanmean(arr, axis=0)
            ax.plot(x, m, color=c, lw=lw, marker=mk, ms=4.8)
            ax.fill_between(x, np.nanmin(arr, axis=0), np.nanmax(arr, axis=0), color=c, alpha=0.14, lw=0)
        ax.axhline(0, color="#888888", lw=0.7, ls=":")
        ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=9.0)
        ax.set_ylim(-0.05, 1.06); ax.grid(True, alpha=0.22)
        ax.set_xlabel("letter position in -pressi- words")
        ax.set_ylabel("decoding (0 = chance, 1 = perfect)")
        ax.set_title(f"Within-word decay across -pressi- (H = {H}, 3/3 solved)", fontsize=9.8, fontweight="bold")
        ax.text(-0.14, 1.07, lbl, transform=ax.transAxes, fontsize=14.5, fontweight="bold")
        if col == 0:
            ax.legend(handles=[
                Line2D([0], [0], color=COL_DFA, lw=2.4, marker="o", ms=5, label="DFA track (needed for suffix)"),
                Line2D([0], [0], color=COL_TRIE, lw=2.2, marker="s", ms=5, label="merged prefix within track (trie-only)"),
                Line2D([0], [0], color=COL_HIST, lw=1.8, marker="^", ms=5, label="previous word (past history)"),
            ], loc="center left", bbox_to_anchor=(0.01, 0.42), frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.9)

    # ---- Panel C: -pressi- bottleneck ('i') learning curves over training (H = 100, 3 seeds) ----
    axC = fig.add_subplot(gs[1, 0])
    rr = [d for d in eng if d["H"] == 100 and d["ckpts"]]
    tmax = max(max(d["metric_iters"]) for d in rr)
    grid = np.unique(np.concatenate([[0.0], np.geomspace(1, tmax, 150)]))
    for key, c, lw in (("dfa_track", COL_DFA, 2.3), ("merged_prefix", COL_TRIE, 2.1), ("prev_history", COL_HIST, 1.8)):
        cs = [np.interp(grid, [q["iter"] for q in d["ckpts"]], [q[FAM][key] for q in d["ckpts"]], right=d["ckpts"][-1][FAM][key]) for d in rr]
        m = np.nanmean(cs, axis=0)
        axC.plot(grid, m, color=c, lw=lw)
    mw = np.nanmean([np.interp(grid, d["metric_iters"], d["metric_word_acc"], right=d["metric_word_acc"][-1]) for d in rr], axis=0)
    axC.plot(grid, mw, color="black", ls="--", lw=1.4)
    axC.axhline(0, color="#888888", lw=0.7, ls=":")
    axC.set_xscale("symlog", linthresh=10)
    axC.set_xticks([0, 10, 100, 1000, 10000])
    axC.set_xticklabels(["0", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    axC.set_xlim(0, tmax); axC.set_ylim(-0.05, 1.06); axC.grid(True, alpha=0.22)
    axC.set_xlabel("training iteration")
    axC.set_ylabel("decoding / word accuracy")
    axC.set_title("Learning dynamics at -pressi- bottleneck ('i', H = 100)", fontsize=9.8, fontweight="bold")
    axC.legend(handles=[
        Line2D([0], [0], color=COL_DFA, lw=2.3, label="DFA track"),
        Line2D([0], [0], color=COL_TRIE, lw=2.1, label="merged prefix (trie-only)"),
        Line2D([0], [0], color=COL_HIST, lw=1.8, label="previous word"),
        Line2D([0], [0], color="black", ls="--", lw=1.4, label="word accuracy"),
    ], loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)
    axC.text(-0.14, 1.07, "C", transform=axC.transAxes, fontsize=14.5, fontweight="bold")

    # ---- Panel D: Corollary on all 50 short-word English vocabularies (H = 100) ----
    axD = fig.add_subplot(gs[1, 1])
    ks = np.arange(1, 21)
    x_full = 23.6
    axD.axhline(0.0, color="#333333", ls="--", lw=1.2, alpha=0.85, zorder=2)
    panels = mp["panels"]
    for f in COR_FEATURES:
        col = COR_COLORS[f]
        curves, fulls = [], []
        for p in panels:
            rid = "r" + p["task"].split("_r")[1][:2]
            if f == "prefix":
                pf = pref_final.get(rid)
                if not pf:
                    continue
                vals = np.asarray(pf["by_k_cc"], float)[:20] - 1.0
                if len(vals) == 20:
                    curves.append(vals)
                fulls.append(float(pf["full_cc"]) - 1.0)
            else:
                oc = rid_trie[rid][f]
                fd = p["features"].get(f)
                if not fd or "by_k" not in fd or not np.isfinite(oc):
                    continue
                ch = float(fd["chance"])
                vals = np.array([chance_corr(v, ch) - oc for v in np.asarray(fd["by_k"], float)[:20]])
                if len(vals) == 20:
                    curves.append(vals)
                fv = fd.get("full_hidden_cc", np.nan)
                if fv is not None and np.isfinite(fv):
                    fulls.append(float(fv) - oc)
        if curves:
            ym, yse = mean_sem(np.asarray(curves, float))
            axD.fill_between(ks, ym - yse, ym + yse, color=col, alpha=0.15, zorder=3)
            axD.plot(ks, ym, color=col, lw=2.1, label=COR_LABELS[f], zorder=4)
            if fulls:
                fm, fse = float(np.mean(fulls)), float(np.std(fulls) / np.sqrt(len(fulls)))
                axD.plot([20, x_full], [ym[-1], fm], color=col, ls=":", lw=1.0, alpha=0.6, zorder=3)
                axD.errorbar([x_full], [fm], yerr=[fse], fmt="*", markersize=9.2, color=col,
                             ecolor=col, elinewidth=1.0, capsize=2, markeredgecolor="white",
                             markeredgewidth=0.35, zorder=6)

    axD.axvline(21.8, color="#DDDDDD", lw=3.8, zorder=1)
    axD.text(21.8, -0.94, "//", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#555555", clip_on=False)
    axD.set_xticks([1, 5, 10, 15, 20, x_full])
    axD.set_xticklabels(["1", "5", "10", "15", "20", "100"])
    axD.set_xlim(1, 25.0); axD.set_ylim(-0.92, 0.08); axD.grid(True, alpha=0.22)
    axD.set_xlabel("# top PCs  |  ★ = full hidden state (H = 100)")
    axD.set_ylabel("decoding − trie oracle (0.0 = ceiling)")
    axD.set_title("Short-word corollary (all 50 mixed English vocabs)", fontsize=9.8, fontweight="bold")
    axD.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.8)
    axD.text(-0.14, 1.07, "D", transform=axD.transAxes, fontsize=14.5, fontweight="bold")

    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
