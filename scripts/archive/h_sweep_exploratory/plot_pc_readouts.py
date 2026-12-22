"""Figure: final-network readouts vs # top PCs, rows = vocabularies, cols = H.

Lines: letter k back (k = 0 current .. 8; viridis, light = recent), DFA state (red), trie state (pink). Mean over seeds.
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

D = json.loads((ROOT / "pc_readouts.json").read_text(encoding="utf-8"))
OUT = REPO / "paper" / "figures" / "compare" / "fig_h_sweep_pc_readouts.jpg"
RIDS = sorted({d["rid"] for d in D})
H_SHOW = (8, 16, 32, 100)
KMAX = 8
K_CMAP = plt.get_cmap("viridis_r", KMAX + 1)
COL_DFA, COL_TRIE = "#D62728", "#CC79A7"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(len(RIDS), len(H_SHOW), figsize=(3.2 * len(H_SHOW) + 1.2, 2.5 * len(RIDS) + 0.4),
                        facecolor="white", squeeze=False)
for i, rid in enumerate(RIDS):
    words = vmd.words_for_run(rid)
    ndfa = len(build_minimized_vocabulary_automaton(words).dfa.states)
    for c, h in enumerate(H_SHOW):
        ax = axs[i, c]
        rr = [d for d in D if d["rid"] == rid and d["H"] == h]
        if i == 0:
            ax.set_title(f"H = {h}")
        if rr:
            ks = rr[0]["ks"]
            for k in range(KMAX + 1):
                m = np.nanmean([d["dec"][f"k{k}"] for d in rr], axis=0)
                ax.plot(ks, m, color=K_CMAP((k + 0.5) / (KMAX + 1)), lw=1.3, marker="o", ms=2.5)
            for f, col in (("dfa", COL_DFA), ("prefix", COL_TRIE)):
                ax.plot(ks, np.nanmean([d["dec"][f] for d in rr], axis=0), color=col, lw=2.4, alpha=0.9)
        else:
            ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center", color="#999999")
        ax.set_xscale("log")
        ax.set_xticks([k for k in (1, 2, 4, 8, 16, 32, 100) if k <= h])
        ax.set_xticklabels([str(k) for k in (1, 2, 4, 8, 16, 32, 100) if k <= h])
        ax.minorticks_off()
        ax.set_xlim(0.9, h * 1.1)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.22, lw=0.5)
        if c == 0:
            ax.set_ylabel("decoding (chance-corr.)")
            ax.text(-0.38, 0.5, f"{len(words)} words\nDFA {ndfa}", transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=10, fontweight="bold")
        if i == len(RIDS) - 1:
            ax.set_xlabel("# top PCs")

fig.subplots_adjust(left=0.1, right=0.86, top=0.95, bottom=0.07, wspace=0.28, hspace=0.35)
cax = fig.add_axes([0.885, 0.40, 0.014, 0.42])
cb = fig.colorbar(ScalarMappable(norm=Normalize(-0.5, KMAX + 0.5), cmap=K_CMAP), cax=cax, ticks=range(KMAX + 1))
cb.set_label("letters back (k; 0 = current)")
fig.legend(handles=[Line2D([0], [0], color=COL_DFA, lw=2.4, label="DFA state"),
                    Line2D([0], [0], color=COL_TRIE, lw=2.4, label="trie state\n(prefix)")],
           loc="upper left", bbox_to_anchor=(0.87, 0.36), frameon=False, fontsize=8.5)
fig.savefig(OUT, dpi=180, bbox_inches="tight", pad_inches=0.15, pil_kwargs={"quality": 95})
print("Saved", OUT)
