"""Generate a 40-second 1280x720 30fps explanatory MP4 video on Local Jacobian Contraction
(boundary reset via tanh saturation) using real data from the 2,223-run sweep.

Output: paper/figures/compare/jacobian_contraction_explainer.mp4
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]
from plot_100x100_rich import EDGES, binned, load  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT_MP4 = REPO / "paper" / "figures" / "compare" / "jacobian_contraction_explainer_v2.mp4"

FPS = 30
W_PX, H_PX = 1280, 720
DPI = 160
FIG_W, FIG_H = W_PX / DPI, H_PX / DPI

# Dark slate 3Blue1Brown-inspired palette
BG = "#0F172A"
PANEL_BG = "#1E293B"
FG = "#F8FAFC"
MUTED = "#94A3B8"
GRID = "#334155"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
CORAL = "#FB7185"
GREEN = "#34D399"
PURPLE = "#C084FC"


def ease(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def load_real_curves():
    d = load()
    jc = json.loads((RICH / "jacobian_contraction.json").read_text(encoding="utf-8"))
    runs = [r for r in d["runs"] if r["iters_to_solve"] is not None]
    ratios = np.array([r["dfa_n"] / r["H"] for r in runs], float)
    curves = {}
    for key in ("j_spec_mid", "j_spec_start", "j_spec_end"):
        y = np.array([(jc.get(r.get("_key", ""), {}) or {}).get(key, np.nan) for r in runs], float)
        curves[key] = binned(ratios, y, EDGES)
    return curves


def setup_ax(ax):
    ax.set_facecolor(PANEL_BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(True, color=GRID, alpha=0.35, lw=0.7)


def draw_header(fig, step_num: str, title: str, subtitle: str):
    fig.text(0.04, 0.935, step_num, color=AMBER, fontsize=10, fontweight="bold", va="top")
    fig.text(0.155, 0.94, title, color=FG, fontsize=14.2, fontweight="bold", va="top")
    fig.text(0.04, 0.875, subtitle, color=MUTED, fontsize=9.8, va="top")


def scene1(fig, p: float):
    """Scene 1: What is the Local Jacobian J_t?"""
    draw_header(
        fig, "PART 1 / 4",
        "What is the Local Jacobian  J_t ?",
        "How a small difference in past history stretches or shrinks across one RNN step"
    )
    # Formula box at top
    fig.text(
        0.50, 0.77,
        r"$\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h)$"
        r"$\qquad \Longrightarrow \qquad$"
        r"$\boldsymbol{\delta}_t \approx J_t\,\boldsymbol{\delta}_{t-1}, \quad J_t = \mathrm{diag}(1 - \mathbf{h}_t^2)\,W_{hh}$",
        color=FG, fontsize=11.5, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.55", facecolor=PANEL_BG, edgecolor=CYAN, lw=1.2),
    )

    ax1 = fig.add_axes([0.07, 0.14, 0.38, 0.52])
    ax2 = fig.add_axes([0.55, 0.14, 0.38, 0.52])
    for ax in (ax1, ax2):
        setup_ax(ax)
        ax.set_xlim(-2.6, 2.6); ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal")
        ax.axhline(0, color=GRID, lw=0.8); ax.axvline(0, color=GRID, lw=0.8)

    theta = np.linspace(0, 2 * np.pi, 160)
    circ = np.vstack([np.cos(theta), np.sin(theta)])

    # Left: Perturbation at t-1 (unit circle + two history points)
    ax1.set_title(r"Before step $t$: past difference $\boldsymbol{\delta}_{t-1}$", fontsize=10.5, pad=8)
    ax1.plot(circ[0], circ[1], color=CYAN, lw=2.0, alpha=0.85)
    ax1.fill(circ[0], circ[1], color=CYAN, alpha=0.10)
    d0 = np.array([0.85, 0.52])
    ax1.annotate("", xy=d0, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.4))
    ax1.scatter([0, d0[0]], [0, d0[1]], color=[FG, AMBER], s=48, zorder=5)
    ax1.text(0.12, -0.32, "history A\n(e.g. 'cat')", color=FG, fontsize=8.5)
    ax1.text(d0[0] + 0.12, d0[1] + 0.10, "history B\n(e.g. 'plum')", color=AMBER, fontsize=8.5)
    ax1.text(0.32, 0.52, r"$\boldsymbol{\delta}_{t-1}$", color=AMBER, fontsize=11, fontweight="bold")
    ax1.set_xlabel("hidden dim 1"); ax1.set_ylabel("hidden dim 2")

    # Right: Morph from stretch (||J||_2 = 2.2) to contraction (||J||_2 = 0.45)
    # First half: stretch; second half: contract
    if p < 0.45:
        s = ease(p / 0.35)
        sx = 1.0 + 1.2 * s
        sy = 1.0 - 0.25 * s
        ang = 0.35 * s
        col = CYAN
        tag = r"$\|J_t\|_2 > 1$: past survives / grows"
    else:
        s = ease((p - 0.45) / 0.40)
        sx = 2.2 - 1.75 * s
        sy = 0.75 - 0.45 * s
        ang = 0.35 * (1.0 - 0.5 * s)
        col = AMBER if sx < 1.0 else CYAN
        tag = r"$\|J_t\|_2 < 1$: CONTRACTION (past erased!)" if sx < 1.0 else r"$\|J_t\|_2$ shrinking..."

    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    J = R @ np.diag([sx, sy])
    ell = J @ circ
    d1 = J @ d0
    ax2.set_title(r"After step $t$: $\boldsymbol{\delta}_t \approx J_t\,\boldsymbol{\delta}_{t-1}$", fontsize=10.5, pad=8)
    ax2.plot(circ[0], circ[1], color=MUTED, ls=":", lw=1.2, alpha=0.55)
    ax2.plot(ell[0], ell[1], color=col, lw=2.3)
    ax2.fill(ell[0], ell[1], color=col, alpha=0.18)
    ax2.annotate("", xy=d1, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.4))
    ax2.scatter([0, d1[0]], [0, d1[1]], color=[FG, AMBER], s=48, zorder=5)
    ax2.text(0.0, -2.28, f"max stretch  ||J_t||_2 = {sx:.2f}", color=col, fontsize=10.5,
             fontweight="bold", ha="center")
    ax2.text(0.0, 2.12, tag, color=col, fontsize=9.2, fontweight="bold", ha="center")
    ax2.set_xlabel("hidden dim 1")

    # Middle arrow
    fig.text(0.495, 0.455, r"$J_t$", color=CYAN, fontsize=14, fontweight="bold", ha="center", va="bottom")
    fig.text(0.495, 0.415, r"$\longrightarrow$", color=FG, fontsize=22, ha="center", va="center")


def scene2(fig, p: float):
    """Scene 2: How tanh saturation creates a homemade reset gate."""
    draw_header(
        fig, "PART 2 / 4",
        "How tanh Saturation Builds a Homemade Reset Gate",
        "In J_t = diag(1 - h_t^2) W_hh, saturating a hidden unit kills its slope and blocks recurrent input"
    )
    ax1 = fig.add_axes([0.08, 0.21, 0.39, 0.51])
    ax2 = fig.add_axes([0.55, 0.21, 0.39, 0.51])
    setup_ax(ax1); setup_ax(ax2)

    z = np.linspace(-4.0, 4.0, 300)
    h = np.tanh(z)
    slope = 1.0 - h ** 2

    # Animate z0 sweeping from 0.2 (unsaturated) to 2.6 (saturated) and holding
    s = ease(min(1.0, p / 0.72))
    z0 = 0.25 + 2.35 * s
    h0 = float(np.tanh(z0))
    sl0 = 1.0 - h0 ** 2

    col = CYAN if sl0 > 0.35 else AMBER

    # Left: tanh(z) with tangent line
    ax1.plot(z, h, color=CYAN, lw=2.4, label=r"$h = \tanh(z)$")
    ax1.axhline(1.0, color=GRID, ls="--", lw=1.0); ax1.axhline(-1.0, color=GRID, ls="--", lw=1.0)
    dz = np.linspace(-1.1, 1.1, 20)
    ax1.plot(z0 + dz, h0 + sl0 * dz, color=AMBER, lw=2.2, ls="-", label=f"slope = {sl0:.2f}")
    ax1.scatter([z0], [h0], color=AMBER, s=75, zorder=6)
    ax1.set_xlim(-4, 4); ax1.set_ylim(-1.25, 1.25)
    ax1.set_xlabel("pre-activation  z"); ax1.set_ylabel("hidden unit  h = tanh(z)")
    ax1.set_title("Activation curve (tanh)", fontsize=10.5, pad=8)
    ax1.legend(frameon=False, labelcolor=FG, loc="upper left", fontsize=9)

    # Right: derivative 1 - h^2
    ax2.plot(z, slope, color=GREEN, lw=2.4, label=r"recurrent gate  $1 - h^2$")
    ax2.fill_between(z, 0, slope, color=GREEN, alpha=0.12)
    ax2.scatter([z0], [sl0], color=col, s=80, zorder=6)
    ax2.axvline(z0, color=col, ls=":", lw=1.5)
    ax2.axhline(sl0, color=col, ls=":", lw=1.5)
    ax2.set_xlim(-4, 4); ax2.set_ylim(-0.06, 1.15)
    ax2.set_xlabel("pre-activation  z"); ax2.set_ylabel(r"local gain factor  $1 - h^2$")
    ax2.set_title("Effective recurrent gate", fontsize=10.5, pad=8)

    status = "UNSATURATED: gate OPEN\n(passes past history through)" if sl0 > 0.35 else "SATURATED: gate CLOSED!\n(crushes incoming W_hh h_{t-1})"
    ax2.text(
        0.0, 0.98, status, color=col, fontsize=9.8, fontweight="bold", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=col, lw=1.1),
    )
    fig.text(
        0.50, 0.045,
        f"Current unit:  z = {z0:.2f}   |   h = {h0:.3f}   |   multiplier on W_hh:  (1 - h^2) = {sl0:.3f}",
        color=col, fontsize=10.5, fontweight="bold", ha="center",
    )


def scene3(fig, p: float):
    """Scene 3: Cloud of previous-word histories through within-word vs word-end step."""
    draw_header(
        fig, "PART 3 / 4",
        "Within-Word Propagation  vs.  Word-End Boundary Reset",
        "24 distinct previous-word histories passing through one recurrent step in a tight-capacity RNN"
    )
    ax1 = fig.add_axes([0.07, 0.14, 0.39, 0.62])
    ax2 = fig.add_axes([0.54, 0.14, 0.39, 0.62])

    rng = np.random.default_rng(7)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rad = 0.65 + 0.35 * rng.uniform(-1, 1, size=24)
    pts0 = np.vstack([rad * np.cos(ang), rad * np.sin(ang)])
    colors = plt.cm.hsv(np.linspace(0, 0.92, 24))

    # Animate 2 consecutive steps smoothly: step 1 (0..0.45), pause, step 2 (0.5..0.92)
    if p < 0.45:
        s1 = ease(p / 0.40)
        s2 = 0.0
    else:
        s1 = 1.0
        s2 = ease((p - 0.50) / 0.38)

    # Within-word: keeps spread / gently stretches (||J||_2 ~ 2.5, bounded by tanh)
    R1 = np.array([[np.cos(0.45 * s1), -np.sin(0.45 * s1)], [np.sin(0.45 * s1), np.cos(0.45 * s1)]])
    scale_mid = 1.0 + 0.45 * s1 + 0.30 * s2
    pts_mid = R1 @ (pts0 * scale_mid)

    # Word-end boundary: strong contraction ||J||_2 = 0.45 per step!
    scale_end = (1.0 - 0.55 * s1) * (1.0 - 0.55 * s2)
    pts_end = pts0 * scale_end

    for ax, pts, title, col, note in [
        (ax1, pts_mid, r"Within-word step  ($\|J_t\|_2 \approx 2.9$)", CYAN,
         "Histories stay separated:\ncurrent-word letters preserved"),
        (ax2, pts_end, r"Word-end boundary  ($\|J_t\|_2 \approx 0.45$)", AMBER,
         "Cloud collapses to boundary hub:\nprevious word actively erased!"),
    ]:
        setup_ax(ax)
        ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2); ax.set_aspect("equal")
        ax.axhline(0, color=GRID, lw=0.8); ax.axvline(0, color=GRID, lw=0.8)
        # Initial ghost ring
        ax.scatter(pts0[0], pts0[1], c=colors, s=18, alpha=0.20)
        # Trails
        for i in range(24):
            ax.plot([pts0[0, i], pts[0, i]], [pts0[1, i], pts[1, i]], color=colors[i], lw=0.9, alpha=0.45)
        ax.scatter(pts[0], pts[1], c=colors, s=55, edgecolors=BG, linewidths=0.6, zorder=5)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=col, pad=8)
        spread = float(np.sqrt(np.mean(np.sum(pts ** 2, axis=0))))
        ax.text(0.0, -1.98, f"cloud radius = {spread:.2f}", color=col, fontsize=10, fontweight="bold", ha="center")
        ax.text(0.0, 1.88, note, color=FG, fontsize=8.8, ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=col, lw=1.0, alpha=0.9))
        ax.set_xlabel("hidden dim 1")
    ax1.set_ylabel("hidden dim 2")


def scene4(fig, p: float, curves: dict):
    """Scene 4: Real data across all 2,223 solved RNNs (Figure 5I)."""
    draw_header(
        fig, "PART 4 / 4",
        "Real Data Across All 2,223 Trained RNNs  (Figure 5I)",
        "As capacity tightens (DFA / H > 1), only the word-end boundary plunges into contraction (||J_t||_2 < 1)"
    )
    ax = fig.add_axes([0.11, 0.15, 0.82, 0.63])
    setup_ax(ax)

    ax.set_xscale("log")
    ticks = [0.1, 0.25, 0.5, 1, 2, 5]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(0.07, 6.5); ax.set_ylim(0.25, 3.45)
    ax.axvline(1.0, color=CORAL, ls="--", lw=1.8, alpha=0.9)
    ax.axhline(1.0, color=MUTED, ls=":", lw=1.5, alpha=0.9)
    ax.axhspan(0.25, 1.0, color=AMBER, alpha=0.08)
    ax.text(0.08, 0.88, "CONTRACTION REGIME  (||J_t||_2 < 1)", color=AMBER, fontsize=8.8, fontweight="bold")
    ax.text(1.06, 3.38, "capacity boundary  DFA / H = 1", color=CORAL, fontsize=8.8, fontweight="bold", va="top")

    # Progressive reveal: first within-word & word-start (0..0.45), then word-end diving (0.35..0.85)
    p1 = ease(p / 0.45)
    p2 = ease((p - 0.30) / 0.50)

    def plot_prog(key, col, lbl, prog):
        x, m, se = curves[key]
        n = len(x)
        k = max(1, int(round(prog * n)))
        if prog <= 0.01:
            return
        ax.errorbar(x[:k], m[:k], se[:k], fmt="-o", color=col, ms=5.5, lw=2.6, capsize=2.5, label=lbl)

    plot_prog("j_spec_mid",   CYAN,  "within-word steps  (rises 1.3 -> 2.9)", p1)
    plot_prog("j_spec_start", CORAL, "word-start steps   (rises 1.5 -> 3.1)", p1)
    plot_prog("j_spec_end",   AMBER, "word-end boundary  (plunges 2.1 -> 0.45!)", p2)

    if p > 0.78:
        a = ease((p - 0.78) / 0.15)
        ax.annotate(
            "Emergent reset gate:\n||J_t||_2 = 0.45",
            xy=(4.85, 0.46), xytext=(1.15, 0.46),
            color=AMBER, fontsize=9.8, fontweight="bold", alpha=a,
            arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.0, alpha=a),
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=AMBER, lw=1.2, alpha=a),
        )

    ax.set_xlabel("capacity load   DFA / H", fontsize=10.5)
    ax.set_ylabel(r"local Jacobian spectral norm   $\|J_t\|_2$", fontsize=10.5)
    ax.legend(frameon=False, labelcolor=FG, loc="upper left", fontsize=9.5)


def main():
    print("Loading real Jacobian contraction curves...", flush=True)
    curves = load_real_curves()

    # Scene durations in seconds: 9, 9, 10, 12 -> 40s total
    durations = [9.0, 9.0, 10.0, 12.0]
    total_frames = int(sum(durations) * FPS)
    bounds = np.cumsum([0.0] + [d * FPS for d in durations])

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W_PX}x{H_PX}", "-pix_fmt", "rgba",
        "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        str(OUT_MP4),
    ]
    print(f"Rendering {total_frames} frames ({sum(durations):.0f}s @ {FPS}fps) -> {OUT_MP4}...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)
    try:
        for f in range(total_frames):
            fig.clf()
            fig.patch.set_facecolor(BG)
            if f < bounds[1]:
                scene1(fig, (f - bounds[0]) / (bounds[1] - bounds[0]))
            elif f < bounds[2]:
                scene2(fig, (f - bounds[1]) / (bounds[2] - bounds[1]))
            elif f < bounds[3]:
                scene3(fig, (f - bounds[2]) / (bounds[3] - bounds[2]))
            else:
                scene4(fig, (f - bounds[3]) / (bounds[4] - bounds[3]), curves)

            # Subtle progress bar along the very bottom
            prog_ax = fig.add_axes([0.0, 0.0, 1.0, 0.008])
            prog_ax.set_facecolor(PANEL_BG); prog_ax.axis("off")
            prog_ax.barh([0], [f / max(1, total_frames - 1)], color=AMBER, height=1.0)
            prog_ax.set_xlim(0, 1); prog_ax.set_ylim(-0.5, 0.5)

            fig.canvas.draw()
            buf = fig.canvas.buffer_rgba()
            proc.stdin.write(buf)
            if (f + 1) % 300 == 0 or f + 1 == total_frames:
                print(f"  frame {f + 1}/{total_frames}", flush=True)
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace")
        ret = proc.wait()
        plt.close(fig)
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret}):\n{err}")

    print(f"Saved {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
