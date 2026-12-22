"""Figure: controlled artificial DFA-vs-Trie cross at H = 50 (4 vocabularies x 3 seeds per cell).

Rows: vary minimal DFA at fixed trie = 60 (top) / vary trie at fixed DFA = 25 (bottom).
Columns: A word accuracy over training, B PR over training, C final cumulative PCA spectrum,
D top-k PC decoding (DFA solid, trie dashed), E single-step cosine within / between DFA states.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts")]
from fig_overlap_check import report_overlaps  # noqa: E402

IN_JSON = REPO / "experiments" / "artificial_cross_h50" / "summary.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_artificial_cross_h50.jpg"

ROWS = [
    ("Vary minimal DFA\n(fixed trie = 60, 12 words)",
     [("dfa13_trie60", "#2CA02C", "DFA 13, trie 60"), ("dfa25_trie60", "#1F77B4", "DFA 25, trie 60"),
      ("dfa49_trie60", "#D62728", "DFA 49, trie 60")]),
    ("Vary trie size\n(fixed minimal DFA = 25)",
     [("dfa25_trie30", "#FF7F0E", "DFA 25, trie 30"), ("dfa25_trie60", "#1F77B4", "DFA 25, trie 60"),
      ("dfa25_trie120", "#9467BD", "DFA 25, trie 120")]),
]


def ms(a):
    a = np.asarray(a, float)
    n = np.sum(~np.isnan(a), axis=0)
    return np.nanmean(a, axis=0), np.nanstd(a, axis=0) / np.sqrt(np.maximum(n, 1))


def main():
    d = json.loads(IN_JSON.read_text(encoding="utf-8"))
    runs, ev, sn, topk = d["runs"], np.array(d["eval_steps"]), np.array(d["snap_steps"]), d["topk"]
    by = {}
    for r in runs:
        by.setdefault(r["cell"], []).append(r)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axs = plt.subplots(2, 6, figsize=(23, 7.6), facecolor="white",
                            gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.82, 0.82]})
    titles = ["A  Learning curves", "B  Dimensionality over training", "C  Final PCA spectrum",
              "D  Surface vs. deeper PCs", "E  Single-step DFA alignment", "F  Learning time vs. dimension"]
    for ri, (row_lbl, cells) in enumerate(ROWS):
        a_acc, a_pr, a_pc, a_dec, a_cos, a_sum = axs[ri]
        for cell, col, lbl in cells:
            rr = by[cell]
            nw = rr[0]["n_words"]
            m, se = ms([r["acc_curve"] for r in rr])
            x = np.maximum(ev, 200)
            a_acc.plot(x, m, color=col, lw=2.2, label=f"{lbl} ({nw}w)")
            a_acc.fill_between(x, m - se, m + se, color=col, alpha=0.18, lw=0)
            m, se = ms([[s["pr"] for s in r["snaps"]] for r in rr])
            xs = np.maximum(sn, 20)
            a_pr.plot(xs, m, color=col, lw=2.2)
            a_pr.fill_between(xs, m - se, m + se, color=col, alpha=0.18, lw=0)
            cv, _ = ms([r["final"]["cum_var"] for r in rr])
            pr = np.mean([r["final"]["pr"] for r in rr]); uc = np.mean([r["final"]["unit_corr"] for r in rr])
            a_pc.plot(np.arange(1, len(cv) + 1), cv, color=col, lw=2.2, label=f"PR={pr:.1f}, ⟨|r|⟩={uc:.2f}")
            kx = np.arange(len(topk))
            md, _ = ms([r["final"]["topk_dfa"] for r in rr]); mt, _ = ms([r["final"]["topk_trie"] for r in rr])
            a_dec.plot(kx, md, "-o", color=col, lw=2.0, ms=4)
            a_dec.plot(kx, mt, "--s", color=col, lw=1.8, ms=3.6)
        # E: grouped bars within / between
        xs_c = np.arange(len(cells))
        for j, (cell, col, lbl) in enumerate(cells):
            rr = by[cell]
            w = [r["final"]["cos_within"] for r in rr]; b = [r["final"]["cos_between"] for r in rr]
            a_cos.bar(j - 0.19, np.mean(w), 0.36, yerr=np.std(w) / np.sqrt(len(w)), color=col, capsize=2)
            a_cos.bar(j + 0.19, np.mean(b), 0.36, yerr=np.std(b) / np.sqrt(len(b)), color=col, alpha=0.4, capsize=2)
        # F: iterations to solve (bars, left) vs d90 (diamonds, right)
        a_d = a_sum.twinx(); a_d.spines["right"].set_visible(True)
        for j, (cell, col, lbl) in enumerate(cells):
            rr = by[cell]
            it = np.array([r["iters_to_solve"] for r in rr], float)
            a_sum.bar(j, it.mean() / 1000, 0.6, yerr=it.std() / np.sqrt(len(it)) / 1000, color=col, alpha=0.85, capsize=2)
            d9 = np.array([r["final"]["d90"] for r in rr], float)
            a_d.errorbar(j, d9.mean(), d9.std() / np.sqrt(len(d9)), fmt="D", color="k", mfc="white", ms=7, mew=1.6,
                         capsize=2, zorder=5)
        a_sum.set_xticks(xs_c); a_sum.set_xticklabels([c[2].replace(", ", chr(10)) for c in cells], fontsize=8.6)
        a_sum.set_ylabel("steps to ≤3% error (×1000, bars)"); a_sum.set_ylim(0, 8.5)
        a_d.set_ylabel("d90 (PCs for 90% var, ◇)"); a_d.set_ylim(0, 17)
        a_cos.axhline(0, color="#666", lw=0.8)
        a_cos.set_xticks(xs_c)
        a_cos.set_xticklabels([c[2].replace(", ", "\n") for c in cells], fontsize=8.6)
        a_cos.set_ylim(-0.25, 1.42); a_cos.set_yticks([0, 0.5, 1.0])
        a_cos.set_ylabel("cosine similarity")
        a_cos.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#555"),
                              plt.Rectangle((0, 0), 1, 1, color="#555", alpha=0.4)],
                     labels=["within DFA state", "between states"], loc="upper right", fontsize=8.2, frameon=False,
                     ncol=2, bbox_to_anchor=(1.0, 1.02))

        a_acc.set_xscale("log"); a_acc.set_xlim(200, 2.2e4); a_acc.set_ylim(-0.02, 1.05); a_acc.axhline(0.97, color="#777", ls="--", lw=1)
        a_acc.set_ylabel("word accuracy (free gen.)")
        a_acc.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95, edgecolor="#DDD")
        a_pr.set_xscale("log"); a_pr.set_xlim(20, 2.2e4); a_pr.set_ylabel("effective dimension (PR)")
        a_pc.axhline(0.9, color="#777", ls="--", lw=1); a_pc.set_ylim(0, 1.02); a_pc.set_xlim(1, 25)
        a_pc.set_ylabel("cumulative PC variance")
        a_pc.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95, edgecolor="#DDD")
        a_dec.set_xticks(np.arange(len(topk)))
        a_dec.set_xticklabels([str(k) if k != topk[-1] else f"all\n({k})" for k in topk], fontsize=8.4)
        a_dec.set_ylim(0, 1.05); a_dec.set_ylabel("linear decoding (chance-corr.)")
        if ri == 0:
            a_dec.legend(handles=[Line2D([0], [0], color="#444", marker="o", lw=2, label="minimal DFA"),
                                  Line2D([0], [0], color="#444", marker="s", ls="--", lw=1.8, label="trie (prefix)")],
                         loc="lower right", fontsize=8.4, frameon=True, framealpha=0.95, edgecolor="#DDD")
        for ax in axs[ri][:5]:
            ax.grid(True, alpha=0.22)
        a_acc.text(-0.42, 0.5, row_lbl, transform=a_acc.transAxes, rotation=90, ha="center", va="center",
                   fontsize=10.5, fontweight="bold")
        if ri == 1:
            a_acc.set_xlabel("training iteration"); a_pr.set_xlabel("training iteration")
            a_pc.set_xlabel("number of top PCs"); a_dec.set_xlabel("top-k PCs")
    for ax, t in zip(axs[0], titles):
        ax.set_title(t, fontsize=11.5, fontweight="bold", loc="left", pad=16)
    fig.suptitle(f"Controlled artificial cross: minimal DFA vs. trie (H = {d['H']}, 4 vocabularies × 3 seeds per cell)",
                 fontsize=12.5, fontweight="bold", y=1.0)
    fig.tight_layout(h_pad=2.2, w_pad=1.6)
    report_overlaps(fig)
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    print("Saved", OUT_FIG)
    # numbers for the text
    for cell, rr in by.items():
        it = [r["iters_to_solve"] for r in rr]
        print(f"{cell:14s} solved {sum(i is not None for i in it)}/{len(it)} "
              f"iters={np.nanmean([i if i is not None else np.nan for i in it]):7.0f} "
              f"PR={np.mean([r['final']['pr'] for r in rr]):.2f} d90={np.mean([r['final']['d90'] for r in rr]):.1f} "
              f"|r|={np.mean([r['final']['unit_corr'] for r in rr]):.3f} "
              f"cos w/b={np.mean([r['final']['cos_within'] for r in rr]):.2f}/"
              f"{np.mean([r['final']['cos_between'] for r in rr]):.2f} "
              f"trie_all={np.mean([r['final']['topk_trie'][-1] for r in rr]):.2f}")


if __name__ == "__main__":
    main()
