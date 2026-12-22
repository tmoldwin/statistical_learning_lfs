"""Render Figure 3A Slot 1 (PCA · prefixes) with Figure 4-style individual rounded
callout fliers and thin leader lines, matching the exact PCA coordinates & colors
of Slots A2-A6, and composite into fig03_pca_and_decoding_v3.jpg.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from generate_fig4_4x4 import place_flier_labels

REPO = Path(__file__).resolve().parents[1]
SRC_FIG3 = REPO / "paper" / "figures" / "demo" / "fig03_pca_and_decoding_v2.jpg"
OUT_FIG3 = REPO / "paper" / "figures" / "demo" / "fig03_pca_and_decoding_v3.jpg"

# Exact prefix (PC1, PC2) positions and DFA-state colors matching Panel A2 ("PCA · DFA state")
# Verified against 11_embedding_panels_context_condensed.png and fig03_pca_and_decoding.jpg
DFA_COLORS = {
    "ps":     "#b08b82",  # brown
    "chm":    "#98df8a",  # light green
    "glplsl": "#9467bd",  # purple
    "aga":    "#ff7f0e",  # orange
    "cahama": "#dbdb8d",  # olive
    "atgat":  "#7f7f7f",  # grey
    "accept": "#9edae5",  # light cyan-blue
}
DFA_BORDER = {
    "ps":     "#7a554c",
    "chm":    "#3b943b",
    "glplsl": "#6b3f96",
    "aga":    "#d96400",
    "cahama": "#8f8f24",
    "atgat":  "#525252",
    "accept": "#2c8999",
}

PREFIX_POINTS = [
    # (label, pc1, pc2, dfa_key, is_word)
    ("p",     -2.72,  3.00, "ps",     False),
    ("s",     -2.55,  2.98, "ps",     False),
    ("c",     -1.78,  4.28, "chm",    False),
    ("h",     -1.56,  4.38, "chm",    False),
    ("m",     -1.72,  4.06, "chm",    False),
    ("g",     -2.02,  4.20, "glplsl", False),
    ("l",     -2.06,  3.96, "glplsl", False),
    ("pl",    -1.95,  3.82, "glplsl", False),
    ("sl",     0.85,  3.10, "glplsl", False),
    ("a",      2.05,  1.42, "aga",    False),
    ("sla",    2.58,  1.12, "aga",    False),
    ("la",     3.18,  1.52, "aga",    False),
    ("ga",     3.30,  1.55, "aga",    False),
    ("pla",    3.38,  1.45, "aga",    False),
    ("ca",     4.30, -0.52, "cahama", False),
    ("ha",     4.42, -0.58, "cahama", False),
    ("ma",     4.48, -0.64, "cahama", False),
    ("at",     2.62, -2.90, "atgat",  False),
    ("gat",    3.42, -3.12, "atgat",  False),
    ("lat",    3.52, -3.18, "atgat",  False),
    ("plat",   3.60, -3.04, "atgat",  False),
    ("slat",   3.36, -3.22, "atgat",  False),
    ("ate",   -4.35, -2.52, "accept", True),
    ("slate", -4.28, -2.65, "accept", True),
    ("plate", -4.18, -2.74, "accept", True),
    ("gate",  -4.08, -2.85, "accept", True),
    ("late",  -4.12, -2.92, "accept", True),
    ("cat",   -3.36, -2.96, "accept", True),
    ("hat",   -3.28, -3.00, "accept", True),
    ("mat",   -3.22, -3.04, "accept", True),
]


def main() -> None:
    # Render Slot A1 at exact size 585 x 470 px (dpi=150 -> 3.90 x 3.133 in)
    fig, ax = plt.subplots(figsize=(585 / 150.0, 470 / 150.0), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(True, linestyle=":", alpha=0.35, linewidth=0.7)

    xlim = (-5.7, 5.7)
    ylim = (-4.7, 5.4)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    x_w = xlim[1] - xlim[0]
    y_h = ylim[1] - ylim[0]

    labels = [p[0] for p in PREFIX_POINTS]
    anchors = np.array([[p[1], p[2]] for p in PREFIX_POINTS], dtype=float)
    anchors_norm = np.column_stack([
        (anchors[:, 0] - xlim[0]) / x_w,
        (anchors[:, 1] - ylim[0]) / y_h,
    ])

    lbl_norm = place_flier_labels(anchors_norm, labels, char_w=0.033, box_h=0.092, n_iters=600)
    lbl_data = np.column_stack([
        xlim[0] + lbl_norm[:, 0] * x_w,
        ylim[0] + lbl_norm[:, 1] * y_h,
    ])

    for i, (lbl, x, y, key, is_word) in enumerate(PREFIX_POINTS):
        lx, ly = lbl_data[i]
        ax.scatter(
            x, y,
            s=36 if is_word else 28,
            color=DFA_COLORS[key],
            edgecolors="#222222",
            linewidths=0.65,
            zorder=4,
        )
        ax.annotate(
            lbl,
            xy=(x, y),
            xytext=(lx, ly),
            fontsize=8.2,
            fontweight="bold" if is_word else "normal",
            color="#111111",
            ha="center", va="center",
            bbox=dict(
                boxstyle="round,pad=0.14",
                fc="white",
                ec=DFA_BORDER[key],
                lw=0.85,
                alpha=0.92,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color="#8c929a",
                lw=0.65,
                shrinkA=2,
                shrinkB=3,
            ),
            zorder=5,
        )

    ax.set_title("PCA · prefixes (annotated)", fontsize=10.5, fontweight="bold", color="#1f2328", pad=6)
    ax.set_xlabel("PC1 (36.1%)", fontsize=9.5)
    ax.set_ylabel("PC2 (28.4%)", fontsize=9.5)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.tick_params(labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.subplots_adjust(left=0.16, right=0.985, top=0.905, bottom=0.135)

    tmp_panel = REPO / "paper" / ".tmp_fig3_a1.png"
    fig.savefig(tmp_panel, dpi=150)
    plt.close(fig)

    base = Image.open(SRC_FIG3).convert("RGB")
    panel = Image.open(tmp_panel).convert("RGB").resize((585, 470), Image.Resampling.LANCZOS)
    base.paste(panel, (30, 92))
    base.save(OUT_FIG3, quality=95)
    tmp_panel.unlink(missing_ok=True)
    print(f"Wrote {OUT_FIG3} ({base.size[0]}x{base.size[1]})")


if __name__ == "__main__":
    main()
