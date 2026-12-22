"""Generate NeurIPS Figure 1 (A: Trie + Minimal DFA, B: RNN + BPTT, C: Learning curve,
D: Sequential stream activations + P(next)) with large, readable labels.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent / "lib")]
from rnn.variant import DALE, FIGS, RATE_LABEL, RELU, rate_kw  # noqa: E402

import generate_fig2_fig3_clean as g23  # noqa: E402
from generate_fig1_fig2_unified import SRC_FIG1, render_top_row_fig1  # noqa: E402

OUT_FIG1_NEURIPS = FIGS / "fig1_setup.jpg"


def render_panel_d(D: dict, width_px: int, height_px: int, dpi: int = 200) -> Image.Image:
    state_to_color = D["state_to_color"]
    chars = D["chars"]
    hs_seq, probs_seq, lbl_seq = D["hs_seq"], D["probs_seq"], D["lbl_seq"]
    u_order_seq = D["u_order_seq"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 1.0})
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="white")

    fig.text(0.014, 0.965, "D", fontsize=19.0, fontweight="bold", va="top")

    ax1 = fig.add_axes([0.072, 0.505, 0.840, 0.385])
    ax2 = fig.add_axes([0.072, 0.125, 0.840, 0.345])

    ax1.set_title("Sequential stream activations and next-character predictions (trained RNN)",
                  fontsize=14.0, fontweight="bold", pad=8)
    im1 = ax1.imshow(hs_seq[:, u_order_seq].T, aspect="auto", interpolation="nearest", **rate_kw(hs_seq))
    ax1.set_ylabel("hidden units", fontsize=13.0)
    ax1.set_xticks([])
    ax1.set_yticks([0, 24, 49])
    ax1.tick_params(axis="y", labelsize=11.5)
    cb1 = fig.colorbar(im1, cax=fig.add_axes([0.922, 0.508, 0.014, 0.378]))
    cb1.set_label(RATE_LABEL, fontsize=11.5)
    if not RELU:
        cb1.set_ticks([-1, 0, 1])
    cb1.ax.tick_params(labelsize=10.5)

    im2 = ax2.imshow(probs_seq.T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    c2i = {c: i for i, c in enumerate(chars)}
    for t in range(len(lbl_seq["char"]) - 1):
        ax2.scatter([t], [c2i[lbl_seq["char"][t + 1]]], s=24, color="#FF3B30", edgecolors="white", linewidths=0.5, zorder=5)
    ax2.set_ylabel("P(next)", fontsize=13.0)
    ax2.set_yticks(np.arange(len(chars)))
    ax2.set_yticklabels(chars, fontsize=11.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(lbl_seq["char"])))
    ax2.set_xticklabels(lbl_seq["char"], fontsize=13.0, fontweight="bold")
    for tick, st in zip(ax2.get_xticklabels(), lbl_seq["dfa"]):
        tick.set_color(state_to_color[st])
    cb2 = fig.colorbar(im2, cax=fig.add_axes([0.922, 0.128, 0.014, 0.338]))
    cb2.set_label("prob", fontsize=11.5)
    cb2.set_ticks([0, 0.5, 1])
    cb2.ax.tick_params(labelsize=10.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def dale_panels_bc(src: Image.Image, npz) -> Image.Image:
    """Panels B-C for the Dale network: new learning curve (C) and update equation (B)."""
    out = src.copy()
    c3 = Image.open(g23.g3.build_fig1c(npz)).convert("RGB").resize(src.size, Image.Resampling.LANCZOS)
    x0, y0 = round(1150 * src.width / 1980), 850
    out.paste(c3.crop((x0, y0, src.width, src.height)), (x0, y0))
    w, h, dpi = 1040, 74, 200
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="white")
    fig.text(0.5, 0.74, r"$h_t = \mathrm{ReLU}(W_{xh}x_t + W_{hh}h_{t-1} + b_h)$ · predict next char · cross-entropy loss",
             fontsize=7.6, ha="center", va="center", color="#222")
    if DALE:
        fig.text(0.5, 0.22, r"Dale's law: $W_{xh} \geq 0$ · $W_{hh}$ columns 80% E (+), 20% I (−) · $W_{yh} \geq 0$ from E only",
                 fontsize=7.0, ha="center", va="center", color="#8A4B00")
    else:
        fig.text(0.5, 0.22, r"Unconstrained ReLU: $W_{xh}, W_{hh}, W_{yh}$ unconstrained · vanilla SGD",
                 fontsize=7.0, ha="center", va="center", color="#2B5B84")
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi, facecolor="white"); plt.close(fig); buf.seek(0)
    out.paste(Image.open(buf).convert("RGB"), (70, 1397))
    return out


def _extract_panel_d_from_existing(path: Path, width_px: int) -> Image.Image:
    """Fallback when model weights are not on disk: crop Panel D from existing fig1_setup.jpg."""
    im = Image.open(path).convert("RGB")
    arr = np.array(im.convert("L"))
    row_nw = (arr < 245).mean(axis=1) > 0.002
    # Find gaps >= 40 px of white rows; Panel D sits below the last wide white gap
    h = len(row_nw)
    y_start = max(0, h - 720)
    white_run = 0
    for y in range(h - 1, -1, -1):
        if not row_nw[y]:
            white_run += 1
        else:
            if white_run >= 40 and (h - y) >= 500:
                y_start = y + white_run - 10
                break
            white_run = 0
    # Find bottommost non-white row
    nz = np.where(row_nw)[0]
    y_end = min(h, int(nz[-1]) + 14) if len(nz) else h
    crop = im.crop((0, max(0, y_start), im.width, y_end)).copy()
    if crop.width != width_px:
        new_h = int(round(crop.height * (width_px / crop.width)))
        crop = crop.resize((width_px, new_h), Image.Resampling.LANCZOS)
    return crop


def main() -> None:
    has_model = (g23.g3.DATA_DIR / "model_seed1.npz").exists()
    D = g23.compute_shared_data() if has_model else None

    src_bc = Image.open(SRC_FIG1).convert("RGB")
    if RELU:
        src_bc = dale_panels_bc(src_bc, D["npz"])
    W = src_bc.width
    panel_bc = src_bc.crop((0, 856, W, min(1815, src_bc.height)))

    panel_a = render_top_row_fig1(D, width_px=W, height_px=960, dpi=200)
    if D is not None:
        panel_d = render_panel_d(D, W, 660, dpi=200)
    else:
        panel_d = _extract_panel_d_from_existing(OUT_FIG1_NEURIPS, W)

    gap = 20
    total_h = panel_a.height + gap + panel_bc.height + gap + panel_d.height
    out = Image.new("RGB", (W, total_h), "white")
    out.paste(panel_a, (0, 0))
    out.paste(panel_bc, (0, panel_a.height + gap))
    out.paste(panel_d, (0, panel_a.height + gap + panel_bc.height + gap))
    out.save(OUT_FIG1_NEURIPS, quality=95)
    print(f"Saved {OUT_FIG1_NEURIPS} ({out.size}, model_live={has_model})")


if __name__ == "__main__":
    main()
