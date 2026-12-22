"""Upgrade Figure 1A to show side-by-side color-matched Prefix Tree (Trie) -> Minimal DFA
for Vocabulary A (bat, bake, bank) and Vocabulary B (hat, hate, late), keeping Panels B and C intact.
Outputs paper/figures/demo/fig01_dfa_rnn_learning_c3_v2.jpg.
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from PIL import Image

REPO = Path(r"c:\Code\statistical_learning")
SRC = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning_c3.jpg"
OUT = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning_c3_v2.jpg"


def draw_node(ax, x, y, text, ec, r=0.056, double=False, fs=8.2, bold=False):
    ax.add_patch(Circle((x, y), r, fc="white", ec=ec, lw=2.2, zorder=3))
    if double:
        ax.add_patch(Circle((x, y), r - 0.011, fc="none", ec=ec, lw=1.2, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if (bold or double) else "medium", color="#111111", zorder=5)


def draw_edge(ax, p0, p1, label, rad=0.0, shrink=16, dx=0.0, dy=0.0, fs=8.0):
    ax.add_patch(FancyArrowPatch(
        p0, p1, connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>", mutation_scale=11, lw=1.25, color="#444444",
        shrinkA=shrink, shrinkB=shrink, zorder=2,
    ))
    mx = 0.5 * (p0[0] + p1[0]) + dx
    my = 0.5 * (p0[1] + p1[1]) + dy
    ax.text(mx, my, label, ha="center", va="center", fontsize=fs, fontweight="bold", color="#222222",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.90), zorder=4)


def draw_stream(ax, y_top, words, colors, stream_words):
    # Word legend line
    x = 0.02
    for i, (w, c) in enumerate(zip(words, colors)):
        ax.text(x, y_top, w, fontsize=11.0, fontweight="bold", color=c, va="center", ha="left")
        x += 0.023 * len(w) + 0.025
        if i < len(words) - 1:
            ax.text(x - 0.015, y_top, "·", fontsize=11.0, fontweight="bold", color="#666666", va="center", ha="center")
    # Unspaced stream
    x = 0.02
    y_st = y_top - 0.085
    c_map = dict(zip(words, colors))
    for w in stream_words:
        ax.text(x, y_st, w, fontsize=10.2, family="DejaVu Sans Mono", fontweight="bold",
                color=c_map[w], va="center", ha="left")
        x += 0.0198 * len(w)


def main():
    base = Image.open(SRC).convert("RGB")
    W, H_img = base.size  # 2000 x 1841
    pw, ph = W, 845
    dpi = 200

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(pw / dpi, ph / dpi), dpi=dpi, facecolor="white")
    fig.text(0.012, 0.965, "A", fontsize=15.5, fontweight="bold", va="top", color="#111111")

    # Color maps by minimal DFA state
    C_START = "#1f77b4"
    C_ACC   = "#2c5e63"  # accept hub (dark teal)
    C_B     = "#d62728"
    C_BA    = "#ff7f0e"
    C_BAK   = "#9467bd"
    C_BAN   = "#2ca02c"

    C_H     = "#d62728"
    C_HA    = "#ff7f0e"
    C_HAT   = "#e377c2"  # accept-and-continue
    C_L     = "#2ca02c"
    C_LA    = "#8c564b"
    C_LAT   = "#9467bd"

    # ================= LEFT HALF: Vocabulary A (bat, bake, bank) =================
    axL = fig.add_axes([0.04, 0.02, 0.45, 0.94])
    axL.axis("off")
    axL.set_xlim(0.0, 1.0)
    axL.set_ylim(0.0, 1.0)

    axL.text(0.02, 0.96, "Vocabulary A  ·  Trie (8) → Minimal DFA (6)",
             fontsize=9.6, fontweight="bold", color="#111111", va="center")
    draw_stream(axL, 0.885, ["bat", "bake", "bank"], ["#d46a7e", "#c9b458", "#4f81a8"],
                ["bat", "bake", "bank", "bat", "bank", "bake", "bat", "bake", "bank"])

    # --- Top diagram: Unfolded Prefix Tree (Trie) ---
    axL.text(0.02, 0.725, "Prefix tree (trie)", fontsize=8.8, fontweight="bold", color="#332288", va="center")
    tA = {
        "ε":    (0.08, 0.57),
        "b":    (0.24, 0.57),
        "ba":   (0.41, 0.57),
        "bak":  (0.62, 0.70),
        "bake": (0.84, 0.70),
        "ban":  (0.62, 0.57),
        "bank": (0.84, 0.57),
        "bat":  (0.62, 0.44),
    }
    draw_edge(axL, tA["ε"], tA["b"], "b", dy=0.022)
    draw_edge(axL, tA["b"], tA["ba"], "a", dy=0.022)
    draw_edge(axL, tA["ba"], tA["bak"], "k", dx=-0.01, dy=0.020)
    draw_edge(axL, tA["bak"], tA["bake"], "e", dy=0.022)
    draw_edge(axL, tA["ba"], tA["ban"], "n", dy=0.020)
    draw_edge(axL, tA["ban"], tA["bank"], "k", dy=0.022)
    draw_edge(axL, tA["ba"], tA["bat"], "t", dx=-0.01, dy=-0.024)

    for k, ec, dbl in [
        ("ε", C_START, False), ("b", C_B, False), ("ba", C_BA, False),
        ("bak", C_BAK, False), ("bake", C_ACC, True),
        ("ban", C_BAN, False), ("bank", C_ACC, True), ("bat", C_ACC, True),
    ]:
        draw_node(axL, tA[k][0], tA[k][1], k, ec, r=0.047, double=dbl, fs=7.8)

    # --- Bottom diagram: Minimal DFA ---
    axL.text(0.02, 0.345, "Minimal DFA (equivalent nodes merged)", fontsize=8.8, fontweight="bold", color="#0072B2", va="center")
    dA = {
        "ε":   (0.08, 0.17),
        "b":   (0.24, 0.17),
        "ba":  (0.41, 0.17),
        "bak": (0.61, 0.275),
        "ban": (0.61, 0.17),
        "acc": (0.84, 0.155),
    }
    draw_edge(axL, dA["ε"], dA["b"], "b", dy=0.022)
    draw_edge(axL, dA["b"], dA["ba"], "a", dy=0.022)
    draw_edge(axL, dA["ba"], dA["bak"], "k", dx=-0.01, dy=0.020)
    draw_edge(axL, dA["ba"], dA["ban"], "n", dy=0.020)
    draw_edge(axL, dA["bak"], dA["acc"], "e", rad=-0.12, dx=0.01, dy=0.024, shrink=20)
    draw_edge(axL, dA["ban"], dA["acc"], "k", dy=0.020, shrink=20)
    draw_edge(axL, dA["ba"], dA["acc"], "t", rad=0.22, dy=-0.055, shrink=20)

    for k, lbl, ec, dbl, rad_n, fs_n in [
        ("ε", "ε", C_START, False, 0.047, 8.0),
        ("b", "b", C_B, False, 0.047, 8.0),
        ("ba", "ba", C_BA, False, 0.047, 8.0),
        ("bak", "bak", C_BAK, False, 0.047, 7.8),
        ("ban", "ban", C_BAN, False, 0.047, 7.8),
        ("acc", "bat\nbake\nbank", C_ACC, True, 0.080, 7.2),
    ]:
        draw_node(axL, dA[k][0], dA[k][1], lbl, ec, r=rad_n, double=dbl, fs=fs_n)

    # ================= RIGHT HALF: Vocabulary B (hat, hate, late) =================
    axR = fig.add_axes([0.52, 0.02, 0.46, 0.94])
    axR.axis("off")
    axR.set_xlim(0.0, 1.0)
    axR.set_ylim(0.0, 1.0)

    axR.text(0.02, 0.96, "Vocabulary B  ·  Trie (9) → Minimal DFA (8)",
             fontsize=9.6, fontweight="bold", color="#111111", va="center")
    draw_stream(axR, 0.885, ["hat", "hate", "late"], ["#d46a7e", "#c9b458", "#4f81a8"],
                ["hat", "late", "hate", "hat", "late", "hate", "hat", "hat", "late"])

    # --- Top diagram: Unfolded Prefix Tree (Trie) ---
    axR.text(0.02, 0.725, "Prefix tree (trie)", fontsize=8.8, fontweight="bold", color="#332288", va="center")
    tB = {
        "ε":    (0.07, 0.57),
        "h":    (0.25, 0.66),
        "ha":   (0.44, 0.66),
        "hat":  (0.64, 0.66),
        "hate": (0.85, 0.66),
        "l":    (0.25, 0.48),
        "la":   (0.44, 0.48),
        "lat":  (0.64, 0.48),
        "late": (0.85, 0.48),
    }
    draw_edge(axR, tB["ε"], tB["h"], "h", dx=-0.01, dy=0.022)
    draw_edge(axR, tB["h"], tB["ha"], "a", dy=0.022)
    draw_edge(axR, tB["ha"], tB["hat"], "t", dy=0.022)
    draw_edge(axR, tB["hat"], tB["hate"], "e", dy=0.022)
    draw_edge(axR, tB["ε"], tB["l"], "l", dx=-0.01, dy=-0.024)
    draw_edge(axR, tB["l"], tB["la"], "a", dy=0.022)
    draw_edge(axR, tB["la"], tB["lat"], "t", dy=0.022)
    draw_edge(axR, tB["lat"], tB["late"], "e", dy=0.022)

    for k, ec, dbl in [
        ("ε", C_START, False), ("h", C_H, False), ("ha", C_HA, False), ("hat", C_HAT, True), ("hate", C_ACC, True),
        ("l", C_L, False), ("la", C_LA, False), ("lat", C_LAT, False), ("late", C_ACC, True),
    ]:
        draw_node(axR, tB[k][0], tB[k][1], k, ec, r=0.047, double=dbl, fs=7.8)

    # --- Bottom diagram: Minimal DFA ---
    axR.text(0.02, 0.345, "Minimal DFA (equivalent nodes merged)", fontsize=8.8, fontweight="bold", color="#0072B2", va="center")
    dB = {
        "ε":   (0.07, 0.17),
        "h":   (0.25, 0.255),
        "ha":  (0.44, 0.255),
        "hat": (0.64, 0.255),
        "l":   (0.25, 0.085),
        "la":  (0.44, 0.085),
        "lat": (0.64, 0.085),
        "acc": (0.86, 0.17),
    }
    draw_edge(axR, dB["ε"], dB["h"], "h", dx=-0.01, dy=0.022)
    draw_edge(axR, dB["h"], dB["ha"], "a", dy=0.022)
    draw_edge(axR, dB["ha"], dB["hat"], "t", dy=0.022)
    draw_edge(axR, dB["hat"], dB["acc"], "e", rad=-0.10, dx=0.01, dy=0.024, shrink=20)
    draw_edge(axR, dB["ε"], dB["l"], "l", dx=-0.01, dy=-0.024)
    draw_edge(axR, dB["l"], dB["la"], "a", dy=0.022)
    draw_edge(axR, dB["la"], dB["lat"], "t", dy=0.022)
    draw_edge(axR, dB["lat"], dB["acc"], "e", rad=0.10, dx=0.01, dy=-0.026, shrink=20)

    for k, lbl, ec, dbl, rad_n, fs_n in [
        ("ε", "ε", C_START, False, 0.047, 8.0),
        ("h", "h", C_H, False, 0.047, 8.0),
        ("ha", "ha", C_HA, False, 0.047, 8.0),
        ("hat", "hat", C_HAT, True, 0.050, 7.8),
        ("l", "l", C_L, False, 0.047, 8.0),
        ("la", "la", C_LA, False, 0.047, 8.0),
        ("lat", "lat", C_LAT, False, 0.047, 7.8),
        ("acc", "hate\nlate", C_ACC, True, 0.072, 7.6),
    ]:
        draw_node(axR, dB[k][0], dB[k][1], lbl, ec, r=rad_n, double=dbl, fs=fs_n)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    top_img = Image.open(buf).convert("RGB").resize((pw, ph), Image.LANCZOS)

    out = base.copy()
    out.paste(top_img, (0, 0))
    out.save(OUT, quality=95)
    print(f"Saved {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
