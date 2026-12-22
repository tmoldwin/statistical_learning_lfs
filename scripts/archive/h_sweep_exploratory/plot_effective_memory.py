"""Effective memory (letters) implied by each network's trie / DFA readout, vs H.

effective letters = how many letters (current + n back) a perfect lookup would need to match the network's readout
(linear interpolation on the window-oracle curve from window_oracle.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
R = json.loads((REPO / "experiments/h_sweep_snap_ns/window_oracle.json").read_text(encoding="utf-8"))
OUT = REPO / "paper/figures/compare/fig_h_sweep_effective_memory.jpg"
COLS = ["#9ECAE1", "#4A98C9", "#1661A8", "#08254F"]


def eff_letters(curve, v):
    """letters = n + 1 (current letter counts as 1); interpolate where the oracle curve reaches v."""
    c = np.maximum.accumulate(np.asarray(curve))
    if v <= c[0]:
        return 1.0
    if v >= c[-1]:
        return float(len(c))
    i = int(np.searchsorted(c, v))
    return i + (v - c[i - 1]) / max(c[i] - c[i - 1], 1e-9)  # n = i-1 + frac -> letters = n + 1


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor="white")
for col, (rid, r) in zip(COLS, sorted(R.items(), key=lambda kv: kv[1]["n_dfa"])):
    Hs = sorted(int(h) for h in r["actual"]["prefix"])
    curve = r["oracle"]["prefix"]
    full = eff_letters(curve, 0.999)
    eff = [np.mean([min(eff_letters(curve, v), full) for v in r["actual"]["prefix"][str(h)]]) for h in Hs]
    ax.plot(Hs, eff, color=col, lw=2.2, marker="o", label=f"{r['n_words']} words (full trie needs {full:.0f} letters)")
    ax.axhline(full, color=col, ls=":", lw=1.2)
ax.set_xscale("log"); ax.set_xticks(Hs); ax.set_xticklabels([str(h) for h in Hs]); ax.minorticks_off()
ax.set_xlabel("hidden units (H)")
ax.set_ylabel("effective memory (letters)\nimplied by trie readout")
ax.set_ylim(0.8, 6.5)
ax.grid(True, alpha=0.25)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax.set_title("dotted = letters needed for the full trie", fontsize=9, color="#555555")
fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
print("Saved", OUT)
