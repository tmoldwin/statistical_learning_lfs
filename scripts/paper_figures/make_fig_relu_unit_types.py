"""Single-unit exemplar demo from a tightly-solved ReLU RNN (words: 'hralgg', 'shvhbs';
12 prefixes, 11 minimal DFA states, H = 76), plotting every individual appearance of each
prefix as a jittered point (no bars) for three single-stimulus selective neurons:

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
    str(REPO / "scripts" / "paper_figures" / "lib"),
]

from probe_utils import BURN, build_stream_with_word_meta  # noqa: E402
import rnn.variant  # noqa: E402, F401

RICH = REPO / "experiments" / "relu_paper" / "sgd_2d_100x100_rich"
OUT_FIG = REPO / "paper" / "figures" / "relu" / "fig_relu_unit_types_demo.jpg"


def main() -> None:
    ph = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in ph["vocabs"]}
    rr = json.loads((RICH / "bucket_3.json").read_text(encoding="utf-8"))
    w = np.load(RICH / "weights_bucket_3.npz")

    idx = 53
    r = rr[idx]
    v = vocabs[r["vid"]]
    H, V = r["H"], len(v["chars"])

    # 1200 probe steps -> ~100 appearances per prefix (crisp, legible point clouds)
    lab, *_ = build_stream_with_word_meta(v["words"], 1200, BURN, seed=100 + r["vid"])
    c2i = {c: j for j, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1

    Wxh = w["Wxh"][-1, idx, :H, :V].astype(np.float64)
    Whh = w["Whh"][-1, idx, :H, :H].astype(np.float64)
    bh = w["bh"][-1, idx, :H].astype(np.float64)

    h = np.zeros(H, dtype=np.float64)
    X = np.empty((L - BURN, H), dtype=np.float64)
    for t in range(L):
        h = np.maximum(0.0, np.clip(Wxh[:, seq[t]] + Whh @ h + bh, -50.0, 50.0))
        if t >= BURN:
            X[t - BURN] = h

    prefs = np.array([str(x) for x in lab["prefix"][BURN:L]])
    dfas = np.array([int(x) for x in lab["dfa"][BURN:L]])

    # Clean pedagogical ordering:
    #   word-end hub (same DFA d11, different letters 'g'/'s'),
    #   then the 3 'h'-ending DFA states ('h', 'sh', 'shvh'),
    #   then the remaining prefixes in word order
    p_order = [
        "hralgg", "shvhbs",      # d11 (word-boundary DFA state; ends in 'g' and 's')
        "h", "sh", "shvh",       # d1, d4, d8 (3 distinct DFA states all ending in 'h')
        "hr", "hra", "hral", "hralg",
        "s", "shv", "shvhb",
    ]
    p_to_dfa = {p: int(dfas[prefs == p][0]) for p in p_order}
    uniq_dfas = list(dict.fromkeys(p_to_dfa[p] for p in p_order))
    cmap = plt.get_cmap("tab20")
    dfa_colors = {d: ("#666666" if d == p_to_dfa["hralgg"] else cmap((i * 2) % 20))
                  for i, d in enumerate(uniq_dfas)}

    # Exact variance breakdown per unit
    y_k0 = seq[np.arange(BURN, L)]
    y_dfa = np.unique(dfas, return_inverse=True)[1]
    y_dk = np.unique(y_dfa * (V + 1) + y_k0, return_inverse=True)[1]
    Xc = X - X.mean(axis=0, keepdims=True)
    sst = np.sum(Xc ** 2, axis=0)

    def r2c(y):
        ss = np.zeros(H)
        for s in np.unique(y):
            m = y == s
            ss += m.sum() * (Xc[m].mean(axis=0) ** 2)
        return np.where(sst > 1e-12, ss / np.maximum(sst, 1e-12), 0.0)

    rk0, rdfa, rdk = r2c(y_k0), r2c(y_dfa), r2c(y_dk)
    v_sh = rk0 + rdfa - rdk
    v_dfa = rdk - rk0
    v_k0 = rdk - rdfa

    panels = [
        (32, "A. Shared (DFA & k0) — Unit 32",
         "fires only on 'hra' (unique letter 'a')", "#7D5696"),
        (46, "B. k0 only (char 'h') — Unit 46",
         "fires on all 3 DFA states ending in 'h'", "#C92A35"),
        (5,  "C. DFA only (word end) — Unit 5",
         "fires only on merged DFA {hralgg, shvhbs}", "#155BB5"),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.4,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(1, 3, figsize=(15.0, 4.4), facecolor="white", layout="constrained")
    rng = np.random.default_rng(7)
    xs = np.arange(len(p_order))

    for ax, (u, title, subtitle, tcol) in zip(axs, panels):
        # Subtle visual grouping dividers: after word-end hub (1.5) and after 'h'-ending group (4.5)
        ax.axvline(1.5, color="#D8D8D8", ls=":", lw=1.0, zorder=0)
        ax.axvline(4.5, color="#D8D8D8", ls=":", lw=1.0, zorder=0)

        for xi, p in enumerate(p_order):
            vals = X[prefs == p, u]
            col = dfa_colors[p_to_dfa[p]]
            jit = rng.uniform(-0.24, 0.24, size=len(vals))
            ax.scatter(xi + jit, vals, s=11, color=col, alpha=0.45, edgecolors="none", zorder=3, rasterized=True)
            mu = float(np.mean(vals))
            ax.plot([xi - 0.28, xi + 0.28], [mu, mu], color="#111111", lw=1.8, zorder=4)

        ymax = float(X[:, u].max()) * 1.18
        ax.set_ylim(-0.04 * ymax, ymax)
        ax.set_xticks(xs)
        ax.set_xticklabels(p_order, rotation=50, ha="right", fontsize=8.4, fontweight="bold")
        for tk, p in zip(ax.get_xticklabels(), p_order):
            tk.set_color(dfa_colors[p_to_dfa[p]])
        ax.grid(True, axis="y", alpha=0.22, zorder=0)
        ax.set_title(f"{title}\n{subtitle}", fontweight="bold", loc="left", fontsize=9.4, color=tcol)
        ax.text(0.98, 0.96,
                f"shared {100*max(0.0, v_sh[u]):.0f}%\nDFA {100*max(0.0, v_dfa[u]):.0f}%\nk0 {100*max(0.0, v_k0[u]):.0f}%",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.8, color="#333",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="#DDD", lw=0.6, pad=2.5))

    axs[0].set_ylabel("ReLU firing rate (per appearance)")
    fig.suptitle(
        "Single-unit selectivity exemplars (ReLU RNN, H = 76; vocab: 'hralgg', 'shvhbs'; points colored by minimal DFA state)",
        fontsize=10.8, fontweight="bold",
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


if __name__ == "__main__":
    main()
