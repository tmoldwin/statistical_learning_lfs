"""H-sweep figure: does capacity pressure merge trie prefixes into DFA states?"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
D = json.loads((REPO / "experiments/h_sweep_ns/analysis.json").read_text(encoding="utf-8"))
OUT = REPO / "paper/figures/compare/fig_h_sweep_trie_vs_dfa.jpg"

RIDS = sorted({d["rid"] for d in D}, key=lambda r: next(d["n_dfa"] for d in D if d["rid"] == r))
HS = sorted({d["H"] for d in D})
# sequential (one hue, light -> dark) by DFA size
COLS = ["#9ECAE1", "#4A98C9", "#1661A8", "#08254F"]
COL = dict(zip(RIDS, COLS))
LBL = {r: (lambda d: f"{d['n_words']} words, DFA {d['n_dfa']}, {d['n_prefixes']} prefixes")(next(x for x in D if x["rid"] == r)) for r in RIDS}


def stat(rid, key):
    m, se = [], []
    for h in HS:
        v = np.array([d[key] for d in D if d["rid"] == rid and d["H"] == h], float)
        m.append(np.nanmean(v)); se.append(np.nanstd(v) / np.sqrt(max(np.isfinite(v).sum(), 1)))
    return np.array(m), np.array(se)


plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.8, "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 4, figsize=(15.5, 3.9), facecolor="white")
panels = [
    ("word_acc", "word accuracy (free generation)", (0.0, 1.02)),
    ("retention_strict", "trie retention\n(0 = DFA, 1 = trie)", (0.0, 1.02)),
    ("prev_word_cc", "previous-word decoding\n(chance-corr.)", (0.0, 1.02)),
]
for ax, (key, ylab, ylim), tag in zip(axs[:3], panels, "ABC"):
    for r in RIDS:
        m, se = stat(r, key)
        ax.fill_between(HS, m - se, m + se, color=COL[r], alpha=0.18, lw=0)
        ax.plot(HS, m, color=COL[r], lw=2, marker="o", ms=4.5, mec="white", mew=0.6)
    ax.set_xscale("log")
    ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS]); ax.minorticks_off()
    ax.set_xlabel("hidden units (H)"); ax.set_ylabel(ylab); ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.text(-0.2, 1.06, tag, transform=ax.transAxes, fontsize=13, fontweight="bold")

ax = axs[3]
for r in RIDS:
    pts = [d for d in D if d["rid"] == r]
    ax.scatter([d["word_acc"] for d in pts], [d["retention_strict"] for d in pts],
               s=[10 + 9 * np.log2(d["H"] / 3) ** 1.6 for d in pts], color=COL[r], alpha=0.85,
               edgecolors="white", linewidths=0.5, zorder=3)
ax.axvspan(0.9, 1.0, color="#999999", alpha=0.10, lw=0, zorder=1)
ax.text(0.89, 0.04, "task solved (≥ 0.9) →", fontsize=8, color="#555555", ha="right")
ax.set_xlim(0.15, 1.0); ax.set_ylim(0.0, 1.02)
ax.set_xlabel("word accuracy"); ax.set_ylabel("trie retention (strict)")
ax.grid(True, alpha=0.25, lw=0.6)
ax.text(-0.2, 1.06, "D", transform=ax.transAxes, fontsize=13, fontweight="bold")
ax.text(0.17, 0.97, "marker size ∝ H", fontsize=8, color="#555555", va="top")

fig.legend(handles=[Line2D([0], [0], color=COL[r], lw=2.2, marker="o", ms=5, mec="white", label=LBL[r]) for r in RIDS],
           loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.subplots_adjust(left=0.055, right=0.99, top=0.9, bottom=0.27, wspace=0.42)
fig.savefig(OUT, dpi=200, pil_kwargs={"quality": 95})
print("Saved", OUT)
for r in RIDS:
    print(r, "strict", np.round(stat(r, "retention_strict")[0], 2), "acc", np.round(stat(r, "word_acc")[0], 2))
