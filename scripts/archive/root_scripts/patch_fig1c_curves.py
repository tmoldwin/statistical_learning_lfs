"""Patch Figure 1C with high-visibility learning curves + uniformity similarity (1 - TV) over training.

Loads the exact eight_word_ate_at_demo_ns seed 1 checkpoint from git commit 26dbc514,
renders Panel C with:
  - faded blue train cross-entropy / char (left axis)
  - bold emerald green val cross-entropy / char (left axis)
  - bold dashed orange % chars outside vocab (right axis, 0-100%)
  - bold dotted indigo uniformity similarity 1 - TV(P, U) (right axis, 0-100%)
and keeps the original 'Generation before vs after learning' snippet untouched below.
"""

from __future__ import annotations

import io
import subprocess
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(r"c:\Code\statistical_learning")
SRC_IMG = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning.jpg"
OUT_IMG = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning_v5.jpg"


def load_demo_npz():
    raw = subprocess.check_output(
        ["git", "show", "26dbc514:experiments/eight_word_ate_at_demo_ns/rnn/model_seed1.npz"],
        cwd=REPO,
    )
    return np.load(io.BytesIO(raw), allow_pickle=True)


def tv_similarity_to_uniform(stream: str, words: list[str]) -> float:
    K = len(words)
    if K < 2:
        return np.nan
    sorted_words = sorted(words, key=len, reverse=True)
    counts = Counter()
    i = 0
    while i < len(stream):
        matched = None
        for w in sorted_words:
            if stream.startswith(w, i):
                matched = w
                break
        if matched is not None:
            counts[matched] += 1
            i += len(matched)
        else:
            i += 1
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = np.array([counts[w] / total for w in words], dtype=float)
    u = 1.0 / K
    return 1.0 - 0.5 * float(np.sum(np.abs(probs - u)))


def main():
    npz = load_demo_npz()
    loss_it = np.asarray(npz["loss_iterations"], dtype=float)
    seq_len = float(npz["sequence_length"]) if "sequence_length" in npz else 25.0
    loss_win = np.asarray(npz["loss_window"], dtype=float)
    if np.nanmedian(loss_win[-50:]) > 3.0:
        loss_win = loss_win / seq_len
    m_it = np.asarray(npz["metric_iterations"], dtype=float)
    m_val = np.asarray(npz["metric_val_ce"], dtype=float)
    m_oov = 100.0 * np.asarray(npz["metric_word_error_frac"], dtype=float)
    words = [str(w) for w in npz["vocab_words"]]
    samples = [str(s) for s in npz["metric_rollout_samples"]]
    m_tv = 100.0 * (1.0 - np.array([tv_similarity_to_uniform(s, words) for s in samples], dtype=float))
    print(f"8-word TV distance from uniform over learning: start={m_tv[0]:.1f}%, iter200={m_tv[4]:.1f}%, final={m_tv[-1]:.1f}%, tail_mean={m_tv[-5:].mean():.1f}%")

    base = Image.open(SRC_IMG).convert("RGB")
    arr = np.asarray(base)
    white_rows = [y for y in range(1400, 1520) if arr[y, 1200:1900].min() > 248]
    cut_y = int(np.median(white_rows)) if white_rows else 1458

    x0, x1 = 1160, 1975
    y0, y1 = 858, cut_y
    pw, ph = x1 - x0, y1 - y0
    dpi = 200

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.1,
    })

    fig = plt.figure(figsize=(pw / dpi, ph / dpi), dpi=dpi, facecolor="white")
    ax1 = fig.add_axes([0.145, 0.145, 0.700, 0.765])

    # 1. Faded background noisy train cross-entropy
    l_tr, = ax1.plot(
        loss_it, loss_win,
        color="#4B84B4", lw=0.95, alpha=0.35, zorder=2,
        label="train cross-entropy / char",
    )
    # 2. Bold, crisp validation cross-entropy
    ax1.plot(m_it, m_val, color="white", lw=4.5, alpha=0.88, zorder=4)
    l_val, = ax1.plot(
        m_it, m_val,
        color="#008C5A", lw=2.6, zorder=5,
        label="val cross-entropy / char",
    )

    ax1.set_title("Training: loss, word error & distribution error", pad=6)
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("cross-entropy / char")
    ax1.set_xlim(0, float(loss_it[-1]) + 10)
    ax1.set_ylim(0.15, 3.75)
    ax1.grid(True, alpha=0.25, zorder=0)

    # 3. Right axis: % chars outside vocab (dashed orange) + uniformity similarity 1-TV (dotted indigo)
    ax2 = ax1.twinx()
    ax2.plot(m_it, m_oov, color="white", lw=4.0, alpha=0.82, zorder=5)
    l_oov, = ax2.plot(
        m_it, m_oov,
        color="#E66100", lw=2.3, ls="--", marker="o", markersize=3.2,
        markerfacecolor="#E66100", markeredgecolor="white", markeredgewidth=0.45,
        zorder=6,
        label="% chars outside vocab",
    )
    ax2.plot(m_it, m_tv, color="white", lw=4.0, alpha=0.82, zorder=6)
    l_unif, = ax2.plot(
        m_it, m_tv,
        color="#4B3B99", lw=2.4, ls=":", marker="s", markersize=3.0,
        markerfacecolor="#4B3B99", markeredgecolor="white", markeredgewidth=0.45,
        zorder=7,
        label="TV dist. from uniform (%)",
    )
    ax2.set_ylabel("% outside vocab / TV dist. (%)")
    ax2.set_ylim(-2.0, 104.0)
    ax2.tick_params(axis="y", labelsize=8.8)

    handles = [l_tr, l_val, l_oov, l_unif]
    leg = ax2.legend(
        handles, [h.get_label() for h in handles],
        loc="upper right",
        frameon=True, facecolor="white", edgecolor="#CCCCCC",
        framealpha=0.95, fontsize=8.3, handlelength=2.2,
    )
    leg.legend_handles[0].set_alpha(0.75)
    leg.legend_handles[0].set_linewidth(1.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    panel_img = Image.open(buf).convert("RGB").resize((pw, ph), Image.LANCZOS)

    out = base.copy()
    out.paste(panel_img, (x0, y0))
    out.save(OUT_IMG, quality=95)
    print(f"Saved {OUT_IMG} ({OUT_IMG.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
