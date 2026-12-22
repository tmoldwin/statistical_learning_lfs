"""Generate Figure 5: Universal scaling as a function of capacity load (DFA / H),
collapsing the 2,500-run 100x100 artificial sweep and within/between-DFA cosine
measurements onto the single dimensionless ratio DFA / H (critical line at DFA / H = 1).

Panels (2x2, large clear labels, zero overlap):
  A: Post-peak memory decay (1-back & 2-back) vs. DFA / H (2,500 runs, solved)
  B: Raw 1-back decoding (same-word vs. prev-word) & trie decoding vs. DFA / H (2,500 runs)
  C: Normalized dimensionality (PR / DFA) vs. DFA / H across DFA-size bands (2,500 runs)
  D: Single-timestep DFA cosine alignment (within-DFA, between-DFA, Delta cos) vs. DFA / H
     (100-vocab artificial H=100 sweep + 162-run H-sweep across DFA/H = 0.04..4.0)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
PHASE_JSON = REPO / "experiments" / "sgd_2d_100x100_4rep" / "dfa_h_100x100_4rep.json"
ART100_JSON = REPO / "experiments" / "sgd_artificial_100_h100" / "summary.json"
WB_JSON = REPO / "experiments" / "within_between_all_sweeps.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_dfa_over_h_scaling.jpg"


def binned_stats(x: np.ndarray, y: np.ndarray, edges: np.ndarray):
    m = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[m], y[m]
    xs, ms, ses = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (x >= a) & (x < b)
        if sel.sum() >= 3:
            xs.append(float(np.exp(np.mean(np.log(x[sel])))))
            ms.append(float(np.mean(y[sel])))
            ses.append(float(np.std(y[sel], ddof=1) / np.sqrt(sel.sum())))
    return np.array(xs), np.array(ms), np.array(ses)


def main() -> None:
    phase = json.loads(PHASE_JSON.read_text(encoding="utf-8"))
    art100 = json.loads(ART100_JSON.read_text(encoding="utf-8"))
    wb = json.loads(WB_JSON.read_text(encoding="utf-8"))

    # Filter to solved runs (iters_to_solve is not None) for clean capacity-load curves
    p_runs = [r for r in phase["runs"] if r.get("iters_to_solve") is not None and r["dfa_n"] >= 8]
    ratio = np.array([r["dfa_n"] / float(r["H"]) for r in p_runs], float)
    k1_dec = np.array([r["k1_decay"] for r in p_runs], float)
    k2_dec = np.array([r["k2_decay"] for r in p_runs], float)
    k1_in = np.array([r["k1_in"] for r in p_runs], float)
    k1_out = np.array([r["k1_out"] for r in p_runs], float)
    trie_a = np.array([r["trie_acc"] for r in p_runs], float)
    pr_norm = np.array([r["pr"] / float(r["dfa_n"]) for r in p_runs], float)
    dfa_arr = np.array([r["dfa_n"] for r in p_runs], float)

    edges = np.geomspace(0.08, 6.5, 18)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axs = plt.subplots(2, 2, figsize=(11.6, 8.4), facecolor="white")

    # ---- A: 1-back & 2-back post-peak decay vs DFA / H ----
    ax = axs[0, 0]
    for arr, col, mk, lbl in [
        (k1_dec, "#E65100", "o", "1-back decay"),
        (k2_dec, "#6A1B9A", "s", "2-back decay"),
    ]:
        xs, ms, ses = binned_stats(ratio, arr, edges)
        ax.errorbar(xs, ms, yerr=ses, fmt=f"-{mk}", color=col, lw=2.2, ms=5.0, capsize=2.5, label=lbl, zorder=4)
    ax.axvline(1.0, color="#FF3B30", ls="--", lw=1.7, alpha=0.9)
    ax.text(1.06, 0.255, "DFA / H = 1", color="#FF3B30", fontsize=9.0, fontweight="bold", ha="left")
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4"])
    ax.set_xlim(0.08, 5.5); ax.set_ylim(-0.01, 0.29)
    ax.set_xlabel("capacity load (DFA / H)", fontsize=10.4)
    ax.set_ylabel("post-peak decay (peak − final)", fontsize=10.4)
    ax.set_title("Active forgetting turns on above DFA / H = 1", fontsize=10.8, fontweight="bold", pad=7)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDD", fontsize=9.0)
    ax.grid(True, alpha=0.22)
    ax.text(-0.14, 1.06, "A", transform=ax.transAxes, fontsize=15, fontweight="bold")

    # ---- B: Same-word vs prev-word 1-back & trie decoding vs DFA / H ----
    ax = axs[0, 1]
    for arr, col, mk, ls, lbl in [
        (k1_in, "#0072B2", "o", "-", "same-word 1-back"),
        (k1_out, "#D55E00", "^", "-", "prev-word 1-back"),
        (trie_a, "#CC79A7", "s", "--", "trie state"),
    ]:
        xs, ms, ses = binned_stats(ratio, arr, edges)
        ax.errorbar(xs, ms, yerr=ses, fmt=f"{ls}{mk}", color=col, lw=2.2, ms=5.0, capsize=2.5, label=lbl, zorder=4)
    ax.axvline(1.0, color="#FF3B30", ls="--", lw=1.7, alpha=0.9)
    ax.text(0.92, 0.14, "DFA / H = 1", color="#FF3B30", fontsize=9.0, fontweight="bold", ha="right")
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4"])
    ax.set_xlim(0.08, 5.5); ax.set_ylim(0.0, 1.06)
    ax.set_xlabel("capacity load (DFA / H)", fontsize=10.4)
    ax.set_ylabel("raw decoding (chance-corr.)", fontsize=10.4)
    ax.set_title("Cross-boundary erasure splits same vs. prev word", fontsize=10.8, fontweight="bold", pad=7)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDD", fontsize=8.8)
    ax.grid(True, alpha=0.22)
    ax.text(-0.14, 1.06, "B", transform=ax.transAxes, fontsize=15, fontweight="bold")

    # ---- C: Effective dimensionality (PR) vs DFA / H across 3 DFA size bands ----
    ax = axs[1, 0]
    bands = [
        ("DFA 16–32", (dfa_arr >= 16) & (dfa_arr <= 32), "#2B8CBE", "o"),
        ("DFA 40–64", (dfa_arr >= 40) & (dfa_arr <= 64), "#0868AC", "s"),
        ("DFA 72–100", (dfa_arr >= 72) & (dfa_arr <= 100), "#084081", "^"),
    ]
    pr_raw = np.array([r["pr"] for r in p_runs], float)
    for lbl, mask, col, mk in bands:
        xs, ms, ses = binned_stats(ratio[mask], pr_raw[mask], edges)
        ax.errorbar(xs, ms, yerr=ses, fmt=f"-{mk}", color=col, lw=2.2, ms=5.0, capsize=2.5, label=lbl, zorder=4)
    ax.axvline(1.0, color="#FF3B30", ls="--", lw=1.7, alpha=0.9)
    ax.text(1.06, 20.5, "DFA / H = 1", color="#FF3B30", fontsize=9.0, fontweight="bold", ha="left")
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4"])
    ax.set_xlim(0.08, 5.5); ax.set_ylim(1.0, 23.0)
    ax.set_xlabel("capacity load (DFA / H)", fontsize=10.4)
    ax.set_ylabel("effective dimensionality (PR)", fontsize=10.4)
    ax.set_title("Dimensionality plateaus below DFA / H = 1", fontsize=10.8, fontweight="bold", pad=7)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDD", fontsize=8.8)
    ax.grid(True, alpha=0.22)
    ax.text(-0.14, 1.06, "C", transform=ax.transAxes, fontsize=15, fontweight="bold")

    # ---- D: Within-DFA, between-DFA, and Delta cosine vs DFA / H (100 art vocabs + H-sweep) ----
    ax = axs[1, 1]
    # Combine 100-vocab artificial H=100 sweep (DFA/H in 0.04..1.0) and H-sweep (DFA/H in 0.1..4.0)
    dfa_map = {"dfa13_trie60": 13, "dfa25_trie60": 25, "dfa49_trie60": 49}
    r_cos, w_cos, b_cos, d_cos = [], [], [], []
    for r in art100["runs"]:
        if r["dfa_n"] >= 8:
            r_cos.append(r["dfa_n"] / 100.0)
            w_cos.append(r["within_dfa_cos"]); b_cos.append(r["between_dfa_cos"]); d_cos.append(r["delta_cos"])
    for r in wb["hsweep"]:
        if r["vocab"] in dfa_map:
            r_cos.append(dfa_map[r["vocab"]] / float(r["H"]))
            w_cos.append(r["within"]); b_cos.append(r["between"]); d_cos.append(r["delta"])
    r_cos = np.array(r_cos, float); w_cos = np.array(w_cos, float)
    b_cos = np.array(b_cos, float); d_cos = np.array(d_cos, float)
    edges_c = np.geomspace(0.08, 4.5, 14)

    for arr, col, mk, ls, lbl in [
        (w_cos, "#0072B2", "o", "-", "within-DFA"),
        (b_cos, "#7F7F7F", "^", "-", "between-DFA"),
        (d_cos, "#111111", "s", "--", "Δ cos (within − between)"),
    ]:
        xs, ms, ses = binned_stats(r_cos, arr, edges_c)
        ax.errorbar(xs, ms, yerr=ses, fmt=f"{ls}{mk}", color=col, lw=2.1, ms=4.8, capsize=2.4, label=lbl, zorder=4)
    ax.axhline(0.0, color="#666666", lw=0.8)
    ax.axvline(1.0, color="#FF3B30", ls="--", lw=1.7, alpha=0.9)
    ax.text(1.06, 0.20, "DFA / H = 1", color="#FF3B30", fontsize=9.0, fontweight="bold", ha="left")
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4"])
    ax.set_xlim(0.08, 5.0); ax.set_ylim(-0.22, 1.15)
    ax.set_xlabel("capacity load (DFA / H)", fontsize=10.4)
    ax.set_ylabel("cosine similarity", fontsize=10.4)
    ax.set_title("Minimal-DFA alignment across capacity load", fontsize=10.8, fontweight="bold", pad=7)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDD", fontsize=8.4)
    ax.grid(True, alpha=0.22)
    ax.text(-0.14, 1.06, "D", transform=ax.transAxes, fontsize=15, fontweight="bold")

    fig.tight_layout(h_pad=1.7, w_pad=1.8)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG)


if __name__ == "__main__":
    main()
