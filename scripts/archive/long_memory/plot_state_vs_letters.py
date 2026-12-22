"""Plot: direct DFA / trie readout vs soft & hard letter memory and word accuracy, for long-memory vocabs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "experiments" / "long_memory_snap_ns"
sys.path[:0] = [str(Path(__file__).resolve().parent)]
from vocabs import VOCAB_LABELS  # noqa: E402

D = json.loads((ROOT / "state_vs_letters.json").read_text(encoding="utf-8"))
OUT = REPO / "paper/figures/compare/fig_long_memory_state_vs_letters.jpg"
VOCABS = ("lm_6w_distinct", "lm_6w_repeat", "lm_8w_repeat6", "lm_12w_repeat")
HS = sorted({d["H"] for d in D})
COL = {"dfa": "#D62728", "prefix": "#CC79A7"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(2, len(VOCABS), figsize=(3.5 * len(VOCABS), 6.0), facecolor="white", squeeze=False)
for c, vocab in enumerate(VOCABS):
    wacc = [np.mean([d["word_acc"] for d in D if d["vocab"] == vocab and d["H"] == h]) for h in HS]
    for r, f in enumerate(("prefix", "dfa")):
        ax = axs[r, c]
        for key, ls, lw, alpha in (("direct", "-", 2.2, 1.0), ("via_soft_best", "--", 2.0, 0.95), ("via_best", ":", 1.6, 0.65)):
            m = [np.mean([d[f][key] for d in D if d["vocab"] == vocab and d["H"] == h]) for h in HS]
            ax.plot(HS, m, color=COL[f], ls=ls, lw=lw, alpha=alpha, marker="o" if key == "direct" else None, ms=4)
        ax.plot(HS, wacc, color="#222222", ls="-.", lw=1.3, alpha=0.7)
        ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS]); ax.minorticks_off()
        ax.set_ylim(0.15, 1.03); ax.grid(True, alpha=0.25)
        if r == 0:
            ax.set_title(VOCAB_LABELS[vocab], fontsize=9.2)
        if c == 0:
            ax.set_ylabel(("trie state" if f == "prefix" else "DFA state") + " readout\n(chance-corr.)")
        if r == 1:
            ax.set_xlabel("hidden units (H)")

fig.legend(handles=[Line2D([0], [0], color="#444444", lw=2.2, marker="o", label="decoded directly from hidden state"),
                    Line2D([0], [0], color="#444444", lw=2.0, ls="--", label="from network's letter memory (soft)"),
                    Line2D([0], [0], color="#444444", lw=1.6, ls=":", alpha=0.7, label="from network's letter memory (hard)"),
                    Line2D([0], [0], color="#222222", lw=1.3, ls="-.", alpha=0.7, label="word accuracy")],
           loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.14, wspace=0.28, hspace=0.3)
fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
print("Saved", OUT)
