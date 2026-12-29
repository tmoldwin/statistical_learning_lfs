"""Single-unit exemplar demo from a tightly-solved ReLU RNN (words: 'hralgg', 'shvhbs';
12 prefixes, 11 minimal DFA states, H = 76), plotting every individual appearance of each
prefix as a jittered point (no bars) before training (top row, step 0) and after training
(bottom row, final weights) for three single-stimulus selective neurons:

  A. Shared (DFA & k0)     -- Unit 32: fires exclusively on 1 state ('hra'), entered uniquely by 'a'
  B. k0 only (char)        -- Unit 46: fires exclusively on 1 character ('h') across 3 distinct DFA states
  C. DFA only (beyond k0)  -- Unit  5: fires exclusively on 1 DFA state (word end: 'hralgg' & 'shvhbs'),
                              silent on other prefixes ending in 'g' ('hralg') or 's' ('s')

Outputs:
  paper/figures/relu/fig_relu_unit_types_demo.jpg
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["RNN_VARIANT"] = "relu"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO),
    str(REPO / "scripts" / "sweep"),
    str(REPO / "scripts" / "paper_figures"),
    str(REPO / "scripts" / "paper_figures" / "lib"),
]

from probe_utils import BURN, build_stream_with_word_meta  # noqa: E402
from make_fig_relu_selectivity import unit_si_vec, cond_si_active  # noqa: E402
import rnn.variant  # noqa: E402, F401

RICH = REPO / "experiments" / "relu_paper" / "sgd_2d_100x100_rich"
OUT_FIG = REPO / "paper" / "figures" / "relu" / "fig_relu_unit_types_demo.jpg"


def forward_snap(w, snap_idx: int, run_idx: int, H: int, V: int, seq: np.ndarray, L: int) -> np.ndarray:
    Wxh = w["Wxh"][snap_idx, run_idx, :H, :V].astype(np.float64)
    Whh = w["Whh"][snap_idx, run_idx, :H, :H].astype(np.float64)
    bh = w["bh"][snap_idx, run_idx, :H].astype(np.float64)
    h = np.zeros(H, dtype=np.float64)
    X = np.empty((L - BURN, H), dtype=np.float64)
    for t in range(L):
        h = np.maximum(0.0, np.clip(Wxh[:, seq[t]] + Whh @ h + bh, -50.0, 50.0))
        if t >= BURN:
            X[t - BURN] = h
    return X


def main() -> None:
    ph = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in ph["vocabs"]}
    rr = json.loads((RICH / "bucket_3.json").read_text(encoding="utf-8"))
    w = np.load(RICH / "weights_bucket_3.npz")

    idx = 53
    r = rr[idx]
    v = vocabs[r["vid"]]
    H, V = r["H"], len(v["chars"])

    # 1200 probe steps -> ~100 appearances per prefix
    lab, *_ = build_stream_with_word_meta(v["words"], 1200, BURN, seed=100 + r["vid"])
    c2i = {c: j for j, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1

    X_init = forward_snap(w, 0, idx, H, V, seq, L)
    X_final = forward_snap(w, -1, idx, H, V, seq, L)

    prefs = np.array([str(x) for x in lab["prefix"][BURN:L]])
    dfas = np.array([int(x) for x in lab["dfa"][BURN:L]])
    y_k0 = seq[np.arange(BURN, L)]
    y_dfa = np.unique(dfas, return_inverse=True)[1]

    p_order = [
        "hralgg", "shvhbs",      # word-boundary DFA state; ends in 'g' and 's'
        "h", "sh", "shvh",       # 3 distinct DFA states all ending in 'h'
        "hr", "hra", "hral", "hralg",
        "s", "shv", "shvhb",
    ]
    p_to_dfa = {p: int(dfas[prefs == p][0]) for p in p_order}
    uniq_dfas = list(dict.fromkeys(p_to_dfa[p] for p in p_order))
    cmap = plt.get_cmap("tab20")
    dfa_colors = {d: ("#666666" if d == p_to_dfa["hralgg"] else cmap((i * 2) % 20))
                  for i, d in enumerate(uniq_dfas)}

    panels = [
        (32, "A. Shared (DFA & k0) — Unit 32",
         "fires only on 'hra' (unique letter 'a')", "#7D5696"),
        (46, "B. k0 only (char 'h') — Unit 46",
         "fires on all 3 DFA states ending in 'h'", "#C92A35"),
        (5,  "C. DFA only (word end) — Unit 5",
         "fires only on merged DFA {hralgg, shvhbs}", "#155BB5"),
    ]

    rows = [
        ("Before training (step 0)\nReLU firing rate", X_init),
        ("After training (final)\nReLU firing rate", X_final),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.4,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 3, figsize=(15.0, 7.2), facecolor="white", layout="constrained")
    rng = np.random.default_rng(7)
    xs = np.arange(len(p_order))

    for ri, (row_ylabel, X) in enumerate(rows):
        si_dfa = unit_si_vec(X, y_dfa)
        si_k0 = unit_si_vec(X, y_k0)
        si_dfa_k0 = cond_si_active(X, y_dfa, y_k0)
        si_k0_dfa = cond_si_active(X, y_k0, y_dfa)

        for ci, (u, title, subtitle, tcol) in enumerate(panels):
            ax = axs[ri, ci]
            ax.axvline(1.5, color="#D8D8D8", ls=":", lw=1.0, zorder=0)
            ax.axvline(4.5, color="#D8D8D8", ls=":", lw=1.0, zorder=0)

            for xi, p in enumerate(p_order):
                vals = X[prefs == p, u]
                col = dfa_colors[p_to_dfa[p]]
                jit = rng.uniform(-0.24, 0.24, size=len(vals))
                ax.scatter(xi + jit, vals, s=11, color=col, alpha=0.45, edgecolors="none", zorder=3, rasterized=True)
                mu = float(np.mean(vals))
                ax.plot([xi - 0.28, xi + 0.28], [mu, mu], color="#111111", lw=1.8, zorder=4)

            ymax = max(float(X[:, u].max()) * (1.45 if ri == 0 else 1.24), 1e-4)
            ax.set_ylim(-0.04 * ymax, ymax)
            ax.set_xticks(xs)
            if ri == 1:
                ax.set_xticklabels(p_order, rotation=50, ha="right", fontsize=8.4, fontweight="bold")
                for tk, p in zip(ax.get_xticklabels(), p_order):
                    tk.set_color(dfa_colors[p_to_dfa[p]])
            else:
                ax.set_xticklabels([])
                ax.set_title(f"{title}\n{subtitle}", fontweight="bold", loc="left", fontsize=9.4, color=tcol)

            ax.grid(True, axis="y", alpha=0.22, zorder=0)
            ax.text(0.98, 0.96,
                    f"SI(DFA) = {si_dfa[u]:.2f}\nSI(DFA | k0) = {si_dfa_k0[u]:.2f}\nSI(k0) = {si_k0[u]:.2f}\nSI(k0 | DFA) = {si_k0_dfa[u]:.2f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.6, color="#333",
                    bbox=dict(facecolor="white", alpha=0.88, edgecolor="#DDD", lw=0.6, pad=2.4))

        axs[ri, 0].set_ylabel(row_ylabel)

    fig.suptitle(
        "Single-unit selectivity exemplars before vs. after training (ReLU RNN, H = 76; vocab: 'hralgg', 'shvhbs'; colored by minimal DFA state)",
        fontsize=10.6, fontweight="bold",
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


if __name__ == "__main__":
    main()
