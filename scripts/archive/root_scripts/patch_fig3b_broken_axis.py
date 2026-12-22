"""Patch ALL THREE panels of Figure 3B to show SEED 1 ONLY (matching Figure 3A's seed 1 PCA):
  - Left: Pairwise within / between / shuffle L2 distances on seed 1 (no multi-seed bars).
  - Center: top-k PCA on seed 1 (deterministic curves, k=1..20 // 50 star, NO error bands/bars).
  - Right: random neurons on seed 1 (mean +/- s.d. across 30 random neuron draws for k=1..20;
           deterministic star at full H=50 with NO error bar).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

REPO = Path(r"c:\Code\statistical_learning")
SRC_IMG = REPO / "paper" / "figures" / "demo" / "fig03_pca_and_decoding_v3.jpg"
OUT_IMG = REPO / "paper" / "figures" / "demo" / "fig03_pca_and_decoding_v7.jpg"
DEC_JSON = REPO / "experiments" / "eight_word_ate_at_demo_ns" / "rnn" / "plots" / "decoding" / "decoding_with_word_seed_mean.json"
SEP_JSON = REPO / "experiments" / "eight_word_ate_at_demo_ns" / "rnn" / "plots" / "separation" / "20_feature_separation_summary_condensed.json"

FEATURES = ("char", "dfa", "position", "position_from_end", "word")
BAR_ORDER = ("dfa", "char", "position", "position_from_end", "word")
BAR_LABELS = {
    "dfa": "DFA",
    "char": "char",
    "position": "pos begin",
    "position_from_end": "pos end",
    "word": "word",
}
FEATURE_COLORS = {
    "char": "#E69F00",
    "dfa": "#0072B2",
    "position": "#009E73",
    "position_from_end": "#CC79A7",
    "word": "#D55E00",
}


def chance_corr(acc: float, chance: float) -> float:
    if not np.isfinite(acc) or not np.isfinite(chance) or chance >= 0.9999:
        return np.nan
    return (acc - chance) / (1.0 - chance)


def main():
    dec = json.loads(DEC_JSON.read_text(encoding="utf-8"))
    p1 = dec["panels"]["1"]  # SEED 1 ONLY (matches Figure 3A!)
    sep = json.loads(SEP_JSON.read_text(encoding="utf-8"))

    base = Image.open(SRC_IMG).convert("RGB")
    W, H = base.size

    # Replace the entire Row B chart area below the legend (keep B letter and legend untouched)
    x0, x1 = 42, 1852
    y0, y1 = 1185, 1698
    pw, ph = x1 - x0, y1 - y0
    dpi = 200

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.labelsize": 8.6,
        "axes.titlesize": 9.5,
    })

    fig = plt.figure(figsize=(pw / dpi, ph / dpi), dpi=dpi, facecolor="white")
    gs = gridspec.GridSpec(1, 3, left=0.055, right=0.980, top=0.955, bottom=0.205, wspace=0.27)

    # ================= PANEL B1: Pairwise within / between / shuffle cosine similarity (seed 1) =================
    ax0 = fig.add_subplot(gs[0, 0])
    xs = np.arange(len(BAR_ORDER))
    bw = 0.26
    for i, f in enumerate(BAR_ORDER):
        col = FEATURE_COLORS[f]
        w_val = float(sep["within_cosine"][f])
        b_val = float(sep["between_cosine"][f])
        s_val = float(sep["shuffle_within_cosine"][f])
        ax0.bar(i - bw, w_val, width=bw, color=col, alpha=0.95, edgecolor=col, lw=0.6, zorder=3)
        ax0.bar(i, b_val, width=bw, color=col, alpha=0.45, edgecolor=col, lw=0.6, zorder=3)
        ax0.bar(i + bw, s_val, width=bw, color=col, alpha=0.20, edgecolor=col, lw=0.7, hatch="//", zorder=3)

    ax0.axhline(0.0, color="#666666", lw=0.8, ls="-", zorder=2)

    # Compact legend matching original style
    from matplotlib.patches import Patch
    bar_leg = [
        Patch(facecolor="#444444", alpha=0.95, edgecolor="#444444", label="within"),
        Patch(facecolor="#444444", alpha=0.45, edgecolor="#444444", label="between"),
        Patch(facecolor="#444444", alpha=0.20, edgecolor="#444444", hatch="//", label="shuffle within"),
    ]
    ax0.legend(handles=bar_leg, loc="upper right", frameon=True, facecolor="white",
               edgecolor="#DDDDDD", fontsize=6.8, handlelength=1.4, borderpad=0.35)
    ax0.set_ylabel("Cosine similarity")
    ax0.set_xticks(xs)
    ax0.set_xticklabels([BAR_LABELS[f] for f in BAR_ORDER], rotation=35, ha="right")
    ax0.set_ylim(-0.18, 1.02)
    ax0.grid(True, axis="y", alpha=0.22, zorder=0)

    # ================= PANELS B2 & B3: top-k PCA & random neurons (seed 1, broken axis 1..20 // 50) =================
    ks = np.arange(1, 21)
    x_full = 23.8

    for col, (field, full_field, std_field, title, xlabel) in enumerate([
        ("by_k", "full_hidden", None, "top-k PCA (seed 1)", "# PCs  |  ★ = full (50)"),
        ("by_k_neurons", "full_hidden_neurons", "by_k_neurons_std", "random neurons (seed 1)", "# neurons  |  ★ = full (50)  |  30 draws"),
    ]):
        ax = fig.add_subplot(gs[0, col + 1])

        # Seed-1 DFA-state oracles
        for f in FEATURES:
            if f == "dfa":
                continue
            oc = float(p1["features"][f]["dfa_oracle_cc"])
            ax.axhline(oc, color=FEATURE_COLORS[f], ls="--", lw=1.1, alpha=0.75, zorder=2)

        for f in FEATURES:
            col_c = FEATURE_COLORS[f]
            fd = p1["features"][f]
            ch = float(fd["null_chance"])
            raw = np.asarray(fd[field], dtype=float)[:20]
            ym = np.array([chance_corr(v, ch) for v in raw], dtype=float)

            # Only shade random-neuron draw s.d. on Panel B3; Panel B2 (PCA) is deterministic on seed 1!
            if std_field is not None and std_field in fd:
                raw_sd = np.asarray(fd[std_field], dtype=float)[:20]
                ys = raw_sd / (1.0 - ch)
                ax.fill_between(ks, np.clip(ym - ys, -0.02, 1.02), np.clip(ym + ys, -0.02, 1.02),
                                color=col_c, alpha=0.18, zorder=3)

            ax.plot(ks, ym, color=col_c, lw=2.2, zorder=4)

            fm = chance_corr(float(fd[full_field]), ch)
            ax.plot([20, x_full], [ym[-1], fm], color=col_c, ls=":", lw=1.05, alpha=0.60, zorder=3)
            ax.scatter(
                [x_full], [fm],
                marker="*", s=92, color=col_c, edgecolors="white", linewidths=0.4,
                zorder=6,
            )

        ax.axvline(21.9, color="#DDDDDD", ls="-", lw=3.8, zorder=1)
        ax.text(21.9, -0.04, "//", ha="center", va="center", fontsize=8.0,
                fontweight="bold", color="#555555", clip_on=False, zorder=8)

        ax.set_xlabel(xlabel)
        ax.set_ylabel("(accuracy − chance) / (1 − chance)")
        ax.set_xlim(1, 25.3)
        ax.set_xticks([1, 5, 10, 15, 20, x_full])
        ax.set_xticklabels(["1", "5", "10", "15", "20", "50"])
        ax.set_ylim(-0.04, 1.06)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.22)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    patch_img = Image.open(buf).convert("RGB").resize((pw, ph), Image.LANCZOS)

    out = base.copy()
    # Remove redundant suptitle at top of Panel A (keep bold 'A' letter on left)
    from PIL import ImageDraw
    ImageDraw.Draw(out).rectangle([90, 0, W, 72], fill="white")
    out.paste(patch_img, (x0, y0))
    out.save(OUT_IMG, quality=95)
    print(f"Saved {OUT_IMG} ({OUT_IMG.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
