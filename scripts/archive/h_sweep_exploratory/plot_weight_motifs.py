"""Supplementary recurrent-motif figure from the rich 100x100 (DFA x H) sweep.

  fig_weight_motifs_dfa_h.jpg   A-F: final values vs DFA (one line per H, DFA = H in red, DFA x H insets)
                                G-L: the same metrics over training (one line per DFA size)

Needs experiments/sgd_2d_100x100_rich/weight_motifs.json (compute_weight_motifs.py).
Usage: python scripts/h_sweep/plot_weight_motifs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from plot_100x100_rich import (DIAG, FIG_DIR, RC, RICH, arrays, dfa_cbar, dfa_lines, h_curves,  # noqa: E402
                               heat_inset, label, load, make_grid, report_overlaps)

OUT = FIG_DIR / "fig_weight_motifs_dfa_h.jpg"

# (key, title, y label, reference line, final-panel y limits with headroom for the inset)
METRICS = [
    ("recip", "Reciprocity", r"corr$(W_{ij}, W_{ji})$", 0.0, (-0.32, 0.22)),
    ("hub_out", "Output hubs", "CV of out-strength  $\\sum_i |W_{ij}|$", None, (0, 0.95)),
    ("hub_in", "Input hubs", "CV of in-strength  $\\sum_j |W_{ij}|$", None, (0, 0.95)),
    ("mutual", "Mutual pairs  (i ↔ j)", "enrichment over degree-matched null", 1.0, (0.6, 2.3)),
    ("ff", "Feedforward triads", "enrichment over degree-matched null", 1.0, (0.6, 2.3)),
    ("cycle", "3-cycles", "enrichment over degree-matched null", 1.0, (0.6, 2.3)),
]


def attach(d):
    wj = json.loads((RICH / "weight_motifs.json").read_text(encoding="utf-8"))
    for r in d["runs"]:
        r["M"] = wj.get(r["_key"])
    d["runs"] = [r for r in d["runs"] if r["M"] is not None]
    return d


def series(r, k):
    return [np.nan if v is None else float(v) for v in r["M"][k]]


def main():
    d = attach(load())
    A = arrays(d)
    sn = np.maximum(np.array(d["snap_steps"], float), 30)
    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(17, 22), facecolor="white", layout="constrained")
    sf = fig.subfigures(4, 1, hspace=0.03)
    fin = list(sf[0].subplots(1, 3)) + list(sf[1].subplots(1, 3))
    trn = list(sf[2].subplots(1, 3)) + list(sf[3].subplots(1, 3))
    for n, (k, title, ylab, ref, ylim) in enumerate(METRICS):
        ax = fin[n]
        y = np.array([series(r, k)[-1] for r in A["runs"]])
        h_curves(ax, A, y, fig=sf[n // 3], cbar=(n % 3 == 2))
        if ref is not None:
            ax.axhline(ref, color="#666", ls=":", lw=1.2)
        ax.set_ylim(*ylim); ax.set_ylabel(ylab)
        ax.set_title(title + " (final)", fontsize=10.6, fontweight="bold")
        G = make_grid(d, lambda r, k=k: series(r, k)[-1])
        lo, hi = np.nanpercentile(G, [5, 95])            # small-H cells are noisy; don't let them set the scale
        heat_inset(fig, ax, d, G, "cividis", [0.06, 0.56, 0.36, 0.36], lo=lo, hi=hi, fmt="{:.2f}")
        label(ax, "ABCDEF"[n], x=-0.2)

        ax = trn[n]
        dfa_lines(ax, A, lambda r, k=k: series(r, k), lambda m: sn[:m])
        if ref is not None:
            ax.axhline(ref, color="#666", ls=":", lw=1.2)
        ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"])
        ax.set_xlabel("training iteration"); ax.set_ylabel(ylab); ax.grid(True, alpha=0.22)
        ax.set_title(title + " over training", fontsize=10.6, fontweight="bold"); label(ax, "GHIJKL"[n], x=-0.2)
        if n % 3 == 2:
            dfa_cbar(sf[2 + n // 3], ax)
    fin[0].text(0.98, 0.04, "red dashed: DFA = H", transform=fin[0].transAxes, ha="right",
                color=DIAG, fontweight="bold", fontsize=10)
    report_overlaps(fig)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig); print("Saved", OUT)


if __name__ == "__main__":
    main()
