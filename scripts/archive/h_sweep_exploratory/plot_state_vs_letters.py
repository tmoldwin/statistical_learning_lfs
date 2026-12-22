"""Plot: direct DFA / trie readout vs best readout obtainable from the network's own letter memory, vs H."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
D = json.loads((REPO / "experiments/h_sweep_snap_ns/state_vs_letters.json").read_text(encoding="utf-8"))
W = json.loads((REPO / "experiments/h_sweep_snap_ns/window_oracle.json").read_text(encoding="utf-8"))
OUT = REPO / "paper/figures/compare/fig_h_sweep_state_vs_letters.jpg"
RIDS = sorted({d["rid"] for d in D}, key=lambda r: W[str(r)]["n_dfa"])
HS = sorted({d["H"] for d in D})
COL = {"dfa": "#D62728", "prefix": "#CC79A7"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(2, len(RIDS), figsize=(3.4 * len(RIDS), 5.8), facecolor="white", squeeze=False)
for c, rid in enumerate(RIDS):
    for r, f in enumerate(("prefix", "dfa")):
        ax = axs[r, c]
        for key, ls, lw, alpha in (("direct", "-", 2.2, 1.0), ("via_soft_best", "--", 2.0, 0.95)):
            m = [np.mean([d[f][key] for d in D if d["rid"] == rid and d["H"] == h]) for h in HS]
            ax.plot(HS, m, color=COL[f], ls=ls, lw=lw, alpha=alpha, marker="o" if key == "direct" else None, ms=4)
        ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS]); ax.minorticks_off()
        ax.set_ylim(0.5, 1.02); ax.grid(True, alpha=0.25)
        if r == 0:
            ax.set_title(f"{W[str(rid)]['n_words']} words, DFA {W[str(rid)]['n_dfa']}")
        if c == 0:
            ax.set_ylabel(("trie state" if f == "prefix" else "DFA state") + " readout\n(chance-corr.)")
        if r == 1:
            ax.set_xlabel("hidden units (H)")
fig.legend(handles=[Line2D([0], [0], color="#444444", lw=2.2, marker="o", label="decoded directly from hidden state"),
                    Line2D([0], [0], color="#444444", lw=2.0, ls="--", label="from network's letter memory (soft)")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.14, wspace=0.28, hspace=0.3)
fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
print("Saved", OUT)
