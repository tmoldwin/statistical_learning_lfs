"""Unified 7-scene narrated 720p explainer video on Local Jacobian Contraction
with an integrated, visual, easy-to-follow worked example on the tanh curve.

Scenes:
  1. The Puzzle: Selective forgetting at word boundaries without a reset gate
  2. Two Histories, Same Input: Why only W_hh carries past differences forward
  3. Chain Rule Derivation: How J_t = diag(1 - h_t^2) W_hh emerges step-by-step
  4. Worked Example on tanh(z): Simple round numbers (w = 2, delta = 0.2 -> dz = 0.4)
     showing the EXACT same gap doubling on the steep middle vs collapsing on the flat tail
  5. From 1D Slope to H-D ||J_t||_2: Unit circle -> ellipse & why |h| alone isn't enough
  6. Why Tight Capacity Forces It: Spare dimensions vs state collision + 2D schematic cloud
  7. Real 2,223-Run Evidence: Figures 5H & 5I side-by-side

Usage:
  python scripts/h_sweep/make_jacobian_deep_video.py --preview   # render 7 PNG keyframes (2s)
  python scripts/h_sweep/make_jacobian_deep_video.py             # render full narrated MP4
"""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
import json
import subprocess
import sys
from pathlib import Path

import edge_tts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]
from plot_100x100_rich import EDGES, binned, load, peak_minus_final  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT_MP4 = REPO / "paper" / "figures" / "compare" / "jacobian_contraction_deep_explainer.mp4"
TMP_DIR = Path(r"C:\Users\tmold\.gemini\antigravity\brain\19a837ea-82db-4d0f-9c34-aec614fa02cf\scratch\deep_v2")

FPS = 15
W_PX, H_PX = 1280, 720
DPI = 160
FIG_W, FIG_H = W_PX / DPI, H_PX / DPI
VOICE = "en-US-AndrewNeural"
PAD_SEC = 0.75

# Clean dark slate palette
BG = "#0F172A"
PANEL_BG = "#1E293B"
FG = "#F8FAFC"
MUTED = "#94A3B8"
GRID = "#334155"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
CORAL = "#FB7185"
GREEN = "#34D399"

SCRIPTS = [
    # Scene 1: The Puzzle
    (
        "Here is the puzzle at the heart of Figure five. We train a plain, single-layer Elman RNN "
        "to predict the next character in a continuous stream of words with no spaces. "
        "When the network has ample capacity, more hidden units than minimal DFA states, traces of "
        "the previous word linger as passive fading echoes. "
        "When capacity gets tight, fewer units than DFA states, the network actively erases the "
        "previous word across the boundary, while still keeping letters from the current word intact. "
        "A plain Elman RNN has no reset gate like a GRU or an LSTM. So how does gradient descent "
        "build selective forgetting out of a single tanh layer?"
    ),
    # Scene 2: Two Histories, Same Input
    (
        "To see the mechanism, track what happens to the difference between two different past histories. "
        "Suppose Stream A just finished cat, and Stream B just finished plum. Their hidden states differ "
        "by a vector delta at step t minus one. "
        "Now suppose the exact same next letter, x t, arrives in both streams. "
        "In the RNN update equation, the input term W x h times x t and the bias b h are identical for "
        "both streams, so they cancel out when we take the difference. "
        "The only way the network can still tell cat and plum apart after step t is through the recurrent "
        "term, W h h times h t minus one."
    ),
    # Scene 3: Chain Rule Derivation
    (
        "Now let's do the math cleanly using the chain rule. It takes just two steps. "
        "First, before the nonlinearity, multiplying the difference delta t minus one by the recurrent "
        "weights W h h gives the change in pre-activation: delta z equals W h h times delta t minus one. "
        "Second, each unit passes z through tanh. By calculus, for a small shift delta z, the output of "
        "tanh changes by the slope of tanh at that point—which is one minus h squared—times delta z. "
        "Put those two steps together, and the new hidden difference is approximately J t times delta t minus one, "
        "where J t is the local Jacobian: the diagonal matrix of current slopes, one minus h squared, "
        "multiplying the fixed recurrent weights W h h. "
        "That means at every timestep, each row i of W h h gets scaled by unit i's current slope."
    ),
    # Scene 4: Worked Pedagogical Example on the tanh Curve
    (
        "Let's see this math in action with numbers simple enough to do in your head. "
        "Take a single recurrent weight w equals two, and two past histories separated by a small gap "
        "of zero point two. Multiplying by w equals two doubles that gap before tanh, giving a horizontal "
        "pre-activation gap of zero point four. "
        "Now compare two places on the tanh curve. "
        "On the left—a within-word step—the input keeps z near zero, right on the steep middle of tanh, "
        "where the slope one minus h squared is roughly one. So the local Jacobian is one times two, equals two. "
        "That horizontal gap of zero point four maps to a vertical output gap of zero point four—the difference doubled! "
        "On the right—a word-end boundary—a strong input pushes z out onto the flat tail of tanh, near two point two. "
        "The horizontal gap before tanh is still zero point four, using the exact same weight w equals two. "
        "But out on the flat tail, the slope one minus h squared drops to just zero point zero five. "
        "So the local Jacobian becomes zero point zero five times two, equals zero point one—far below one. "
        "The exact same gap gets crushed down to zero point zero two—ten times smaller in a single step!"
    ),
    # Scene 5: From 1D Slope to H-D ||J_t||_2 (and why |h| alone isn't enough)
    (
        "Now generalize that exact picture from one neuron to H neurons. "
        "In H dimensions, a past difference delta t minus one can point in any direction on a unit sphere. "
        "Multiplying by the matrix J t deforms that sphere into an ellipse. "
        "The spectral norm, norm of J t, is simply the longest semi-axis of that ellipse—the worst-case stretch "
        "factor across all directions. "
        "When norm of J t is greater than one, some directions stretch and past history can survive. "
        "When norm of J t drops below one, the entire ellipse fits strictly inside the unit sphere: "
        "every direction is guaranteed to shrink. That is contraction. "
        "And notice why we need the Jacobian rather than just measuring saturation magnitude h alone: "
        "inside a word, average saturation also climbs to zero point eight four, yet because W h h grows with "
        "DFA size, the net Jacobian norm still rises near three. Only when word-end saturation hits zero point "
        "nine seven does one minus h squared overpower W h h and cross the hard threshold of one."
    ),
    # Scene 6: Why Tight Capacity Forces Boundary Reset
    (
        "Why does gradient descent turn this saturation reset on specifically at word endings, and only when "
        "capacity is tight? "
        "When hidden size H exceeds the number of minimal DFA states, spare orthogonal dimensions can hold "
        "fading echoes of the previous word without touching the output readout. "
        "When H is smaller than the DFA, there are no spare dimensions left: any leftover trace of the previous "
        "word collides with predictive directions and increases next-character loss. "
        "In this schematic two-dimensional view of twenty-four past histories, within-word steps stay unsaturated "
        "so histories remain cleanly separated. At the word-end boundary, saturation contracts the Jacobian below "
        "one, collapsing all twenty-four histories onto one shared boundary hub and wiping out which word just finished."
    ),
    # Scene 7: Real 2,223-Run Evidence (Fig 5H & 5I)
    (
        "Putting it all together, here is the real evidence across all two thousand two hundred solved networks "
        "from Figure five. "
        "On the left, Figure five H shows the behavioral result: below DFA over H equals one, neither current-word "
        "nor previous-word letters decay after peaking. Above one, previous-word decay shoots up to zero point six seven "
        "while current-word letters stay intact. "
        "On the right, Figure five I shows the dynamical mechanism: within-word and word-start Jacobians keep rising "
        "toward three, while only the word-end boundary plunges below the contraction threshold of one all the way "
        "down to zero point four five. "
        "Under tight capacity, a plain Elman RNN keeps memory open inside words, and uses tanh saturation as an "
        "emergent reset gate at every word boundary."
    ),
]


def ease(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def probe_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", str(path),
    ])
    return float(json.loads(out)["format"]["duration"])


async def synth_all():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    paths, durs = [], []
    for i, text in enumerate(SCRIPTS, 1):
        p = TMP_DIR / f"scene_{i}.mp3"
        if not p.exists() or p.stat().st_size == 0:
            comm = edge_tts.Communicate(text, VOICE, rate="+0%")
            await comm.save(str(p))
        dur = probe_duration(p)
        paths.append(p); durs.append(dur)
        print(f"Scene {i} audio: {dur:.2f}s", flush=True)
    return paths, durs


def load_real_data():
    d = load()
    jc = json.loads((RICH / "jacobian_contraction.json").read_text(encoding="utf-8"))
    runs = [r for r in d["runs"] if r["iters_to_solve"] is not None]
    ratios = np.array([r["dfa_n"] / r["H"] for r in runs], float)
    dec = {}
    for key in ("k1_out", "k1", "k1_in"):
        y = np.array([peak_minus_final(r, key) for r in runs], float)
        x, m, se = binned(ratios, y, EDGES)
        dec[key] = (x.tolist(), m.tolist(), se.tolist())
    jac = {}
    for key in ("j_spec_mid", "j_spec_start", "j_spec_end"):
        y = np.array([(jc.get(r.get("_key", ""), {}) or {}).get(key, np.nan) for r in runs], float)
        x, m, se = binned(ratios, y, EDGES)
        jac[key] = (x.tolist(), m.tolist(), se.tolist())
    return dec, jac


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
    fig.text(0.04, 0.945, step_num, color=AMBER, fontsize=10, fontweight="bold", va="top")
    fig.text(0.155, 0.95, title, color=FG, fontsize=13.5, fontweight="bold", va="top")
    fig.text(0.04, 0.89, subtitle, color=MUTED, fontsize=9.2, va="top")


# ------------------------------------------------------------------ 7 Clean Scenes

def scene1(fig, p: float):
    draw_header(
        fig, "PART 1 / 7",
        "The Puzzle: Selective Forgetting Without a Reset Gate",
        "Plain Elman RNNs trained on unsegmented character streams erase previous words only when H < |Q_min|"
    )
    ax = fig.add_axes([0.04, 0.08, 0.92, 0.76])
    ax.set_facecolor(BG); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.4)

    stream = list("catplumhat")
    word_col = [CORAL]*3 + [CYAN]*4 + [GREEN]*3
    ax.text(5.0, 6.02, "Unsegmented character stream (no spaces, no boundary markers):",
            color=MUTED, fontsize=9.8, ha="center")
    for idx, (ch, col) in enumerate(zip(stream, word_col)):
        x = 1.45 + idx * 0.78
        a = ease((p - idx * 0.025) / 0.12)
        rect = FancyBboxPatch((x - 0.27, 5.05), 0.54, 0.62, boxstyle="round,pad=0.05",
                              facecolor=PANEL_BG, edgecolor=col, lw=1.6, alpha=a)
        ax.add_patch(rect)
        ax.text(x, 5.36, ch, color=col, fontsize=14.5, fontweight="bold", ha="center", va="center", alpha=a)

    if p > 0.22:
        a = ease((p - 0.22) / 0.14)
        for bx in (3.40, 6.52):
            ax.plot([bx, bx], [4.88, 5.78], color=AMBER, ls="--", lw=1.8, alpha=a)
            ax.text(bx, 4.68, "boundary", color=AMBER, fontsize=8.8, ha="center", alpha=a)

    if p > 0.34:
        a1 = ease((p - 0.34) / 0.14)
        ax.add_patch(FancyBboxPatch((0.35, 1.85), 4.35, 2.45, boxstyle="round,pad=0.12",
                                    facecolor=PANEL_BG, edgecolor=CYAN, lw=1.6, alpha=a1))
        ax.text(2.52, 3.92, "Ample capacity  (H > |Q_min|)", color=CYAN, fontsize=11, fontweight="bold", ha="center", alpha=a1)
        ax.text(2.52, 3.25, "Current word ('plum'):  REMEMBERED", color=FG, fontsize=9.6, ha="center", alpha=a1)
        ax.text(2.52, 2.72, "Previous word ('cat'):   FADING ECHO", color=GREEN, fontsize=9.6, fontweight="bold", ha="center", alpha=a1)
        ax.text(2.52, 2.15, "Extra dimensions hold leftover history\nharmlessly without hurting predictions.",
                color=MUTED, fontsize=8.6, ha="center", alpha=a1)

    if p > 0.54:
        a2 = ease((p - 0.54) / 0.14)
        ax.add_patch(FancyBboxPatch((5.30, 1.85), 4.35, 2.45, boxstyle="round,pad=0.12",
                                    facecolor=PANEL_BG, edgecolor=AMBER, lw=1.6, alpha=a2))
        ax.text(7.48, 3.92, "Tight capacity  (H < |Q_min|)", color=AMBER, fontsize=11, fontweight="bold", ha="center", alpha=a2)
        ax.text(7.48, 3.25, "Current word ('plum'):  REMEMBERED", color=FG, fontsize=9.6, ha="center", alpha=a2)
        ax.text(7.48, 2.72, "Previous word ('cat'):   ACTIVELY ERASED!", color=CORAL, fontsize=9.6, fontweight="bold", ha="center", alpha=a2)
        ax.text(7.48, 2.15, "Previous-word letters vanish across the\nboundary, while within-word letters survive.",
                color=MUTED, fontsize=8.6, ha="center", alpha=a2)

    if p > 0.76:
        a3 = ease((p - 0.76) / 0.14)
        ax.add_patch(FancyBboxPatch((0.55, 0.30), 8.9, 1.05, boxstyle="round,pad=0.10",
                                    facecolor="#172554", edgecolor=AMBER, lw=1.8, alpha=a3))
        ax.text(5.0, 0.82, "A plain Elman RNN has NO reset gate (no GRU / LSTM).\nHow does a single tanh layer selectively erase history at word boundaries?",
                color=FG, fontsize=9.6, fontweight="bold", ha="center", va="center", alpha=a3)


def scene2(fig, p: float):
    draw_header(
        fig, "PART 2 / 7",
        "Two Past Histories, Same Next Letter",
        "When both streams receive the exact same input x_t, only W_hh can carry their difference forward"
    )
    ax = fig.add_axes([0.04, 0.08, 0.92, 0.76])
    ax.set_facecolor(BG); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.4)

    a1 = ease(p / 0.18)
    for y, lbl, hist, st, col in [
        (4.55, "Stream A", "...cat",  r"$\mathbf{h}_{t-1}^{(A)}$", CYAN),
        (2.40, "Stream B", "...plum", r"$\mathbf{h}_{t-1}^{(B)}$", AMBER),
    ]:
        ax.add_patch(FancyBboxPatch((0.25, y - 0.55), 2.35, 1.10, boxstyle="round,pad=0.08",
                                    facecolor=PANEL_BG, edgecolor=col, lw=1.6, alpha=a1))
        ax.text(1.42, y + 0.22, f"{lbl}: '{hist}'", color=col, fontsize=10.5, fontweight="bold", ha="center", alpha=a1)
        ax.text(1.42, y - 0.22, f"state  {st}", color=FG, fontsize=10.5, ha="center", alpha=a1)

    if p > 0.18:
        ad = ease((p - 0.18) / 0.15)
        ax.annotate("", xy=(1.42, 3.95), xytext=(1.42, 3.00),
                    arrowprops=dict(arrowstyle="<->", color=CORAL, lw=2.3, alpha=ad))
        ax.text(1.62, 3.48, r"$\boldsymbol{\delta}_{t-1}$",
                color=CORAL, fontsize=11.5, fontweight="bold", va="center", alpha=ad)

    if p > 0.35:
        ai = ease((p - 0.35) / 0.15)
        ax.add_patch(FancyBboxPatch((3.95, 5.20), 2.30, 0.78, boxstyle="round,pad=0.08",
                                    facecolor=PANEL_BG, edgecolor=GREEN, lw=1.6, alpha=ai))
        ax.text(5.10, 5.59, r"Same next letter  $\mathbf{x}_t$", color=GREEN, fontsize=10.2,
                fontweight="bold", ha="center", va="center", alpha=ai)
        ax.annotate("", xy=(5.10, 4.52), xytext=(5.10, 5.16),
                    arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.0, alpha=ai))

    if p > 0.48:
        au = ease((p - 0.48) / 0.15)
        ax.add_patch(FancyBboxPatch((3.35, 2.55), 3.55, 1.90, boxstyle="round,pad=0.10",
                                    facecolor="#172554", edgecolor=CYAN, lw=1.8, alpha=au))
        ax.text(5.12, 4.10, "Elman RNN update", color=CYAN, fontsize=10.5, fontweight="bold", ha="center", alpha=au)
        ax.text(5.12, 3.48, r"$\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + \mathbf{b}_h + W_{hh}\mathbf{h}_{t-1})$",
                color=FG, fontsize=11.0, ha="center", va="center", alpha=au)
        ax.text(5.12, 2.86, "W_xh x_t + b_h is identical -> cancels out!", color=GREEN,
                fontsize=8.0, fontweight="bold", ha="center", alpha=au)
        ax.annotate("", xy=(3.32, 4.10), xytext=(2.65, 4.45), arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.8, alpha=au))
        ax.annotate("", xy=(3.32, 2.90), xytext=(2.65, 2.55), arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8, alpha=au))

    if p > 0.68:
        ao = ease((p - 0.68) / 0.15)
        ax.annotate("", xy=(7.55, 4.45), xytext=(6.95, 4.00), arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.8, alpha=ao))
        ax.annotate("", xy=(7.55, 2.55), xytext=(6.95, 3.00), arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8, alpha=ao))
        for y, lbl, col in [(4.55, r"$\mathbf{h}_t^{(A)}$", CYAN), (2.40, r"$\mathbf{h}_t^{(B)}$", AMBER)]:
            ax.add_patch(FancyBboxPatch((7.60, y - 0.42), 1.95, 0.84, boxstyle="round,pad=0.08",
                                        facecolor=PANEL_BG, edgecolor=col, lw=1.6, alpha=ao))
            ax.text(8.57, y, lbl, color=FG, fontsize=12, fontweight="bold", ha="center", va="center", alpha=ao)
        ax.annotate("", xy=(8.57, 4.08), xytext=(8.57, 2.88),
                    arrowprops=dict(arrowstyle="<->", color=CORAL, lw=2.3, alpha=ao))
        ax.text(8.78, 3.48, r"$\boldsymbol{\delta}_t$", color=CORAL, fontsize=12, fontweight="bold", va="center", alpha=ao)

        ax.add_patch(FancyBboxPatch((0.55, 0.35), 8.9, 1.15, boxstyle="round,pad=0.10",
                                    facecolor=PANEL_BG, edgecolor=CORAL, lw=1.5, alpha=ao))
        ax.text(5.0, 0.92, "Only the recurrent term  W_hh h_{t-1}  differs between Stream A and Stream B.\nSo how big is the new difference  delta_t  after tanh?",
                color=FG, fontsize=9.4, fontweight="bold", ha="center", va="center", alpha=ao)


def scene3(fig, p: float):
    draw_header(
        fig, "PART 3 / 7",
        "Deriving the Local Jacobian  J_t  (Chain Rule)",
        "Two steps turn the old difference delta_{t-1} into the new difference delta_t"
    )
    ax = fig.add_axes([0.04, 0.08, 0.92, 0.76])
    ax.set_facecolor(BG); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.6)

    a1 = ease(p / 0.18)
    ax.add_patch(FancyBboxPatch((0.35, 4.80), 9.30, 1.45, boxstyle="round,pad=0.10",
                                facecolor=PANEL_BG, edgecolor=CYAN, lw=1.6, alpha=a1))
    ax.text(0.65, 5.92, "STEP 1:  Linear recurrent step (before tanh)", color=CYAN, fontsize=10.5, fontweight="bold", alpha=a1)
    ax.text(5.0, 5.28, r"$\Delta \mathbf{z}_t \;=\; W_{hh}\,\boldsymbol{\delta}_{t-1}$     (shift in pre-activation)",
            color=FG, fontsize=12.2, ha="center", va="center", alpha=a1)

    if p > 0.30:
        a2 = ease((p - 0.30) / 0.18)
        ax.add_patch(FancyBboxPatch((0.35, 2.95), 9.30, 1.50, boxstyle="round,pad=0.10",
                                    facecolor=PANEL_BG, edgecolor=GREEN, lw=1.6, alpha=a2))
        ax.text(0.65, 4.10, "STEP 2:  Nonlinear tanh step (first-order Taylor / chain rule)", color=GREEN, fontsize=10.5, fontweight="bold", alpha=a2)
        ax.text(5.0, 3.45, r"$\tanh(z_i + \Delta z_i) - \tanh(z_i) \;\approx\; (1 - h_{t,i}^2)\,\Delta z_i$     since $\tanh'(z) = 1 - \tanh^2(z)$",
                color=FG, fontsize=11.4, ha="center", va="center", alpha=a2)

    if p > 0.58:
        a3 = ease((p - 0.58) / 0.18)
        ax.add_patch(FancyBboxPatch((0.35, 0.45), 9.30, 2.15, boxstyle="round,pad=0.12",
                                    facecolor="#172554", edgecolor=AMBER, lw=2.0, alpha=a3))
        ax.text(0.65, 2.25, "COMBINE THEM:  The Local Jacobian  J_t", color=AMBER, fontsize=10.8, fontweight="bold", alpha=a3)
        ax.text(5.0, 1.60, r"$\boldsymbol{\delta}_t \;\approx\; J_t\,\boldsymbol{\delta}_{t-1}, \qquad J_t \;=\; \mathrm{diag}(1 - \mathbf{h}_t^2)\, W_{hh}$",
                color=FG, fontsize=13.0, ha="center", va="center", alpha=a3)
        ax.text(5.0, 0.85, "W_hh is fixed after training, while (1 - h_{t,i}^2) scales row i dynamically at every step t.",
                color=CYAN, fontsize=9.6, fontweight="bold", ha="center", alpha=a3)


def scene4(fig, p: float):
    """Worked Pedagogical Example directly on the tanh(z) curve!"""
    draw_header(
        fig, "PART 4 / 7",
        "Worked Example: Same Weight w = 2, Same Gap  delta = 0.2",
        "Before tanh, w = 2 doubles delta = 0.2 into a horizontal gap dz = 0.4 — watch what tanh does in two regimes"
    )
    # Clean formula banner
    fig.text(
        0.50, 0.805,
        r"Start:  $\delta_{t-1} = 0.2$   $\times\; (w = 2)$   $\rightarrow$   $\Delta z = 0.4$      |      Output gap:   $\delta_t \approx (1 - h^2)\cdot 2 \cdot \delta_{t-1} = J_t \cdot \delta_{t-1}$",
        color=FG, fontsize=10.3, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=PANEL_BG, edgecolor=CYAN, lw=1.2),
    )

    ax1 = fig.add_axes([0.08, 0.15, 0.39, 0.56])
    ax2 = fig.add_axes([0.55, 0.15, 0.39, 0.56])
    z = np.linspace(-3.5, 3.5, 300)
    y = np.tanh(z)

    # Left: Within-word (zA = -0.2, zB = +0.2 -> dz = 0.4, dh = 0.395 ~ 0.40)
    setup_ax(ax1)
    ax1.plot(z, y, color=CYAN, lw=2.3)
    ax1.set_xlim(-3.2, 3.2); ax1.set_ylim(-1.22, 1.22)
    ax1.set_xlabel("pre-activation  z"); ax1.set_ylabel("output  h = tanh(z)")
    ax1.set_title("Within-word:  steep middle of tanh", fontsize=10.5, fontweight="bold", color=CYAN, pad=8)

    if p > 0.14:
        a = ease((p - 0.14) / 0.20)
        zA, zB = -0.20, 0.20
        hA, hB = np.tanh(zA), np.tanh(zB)
        ax1.plot([zA, zA], [-1.22, hA], color=CORAL, ls=":", lw=1.4, alpha=a)
        ax1.plot([zB, zB], [-1.22, hB], color=GREEN, ls=":", lw=1.4, alpha=a)
        ax1.plot([-3.2, zA], [hA, hA], color=CORAL, ls=":", lw=1.4, alpha=a)
        ax1.plot([-3.2, zB], [hB, hB], color=GREEN, ls=":", lw=1.4, alpha=a)
        ax1.scatter([zA, zB], [hA, hB], color=[CORAL, GREEN], s=65, zorder=6, alpha=a)
        # Horizontal gap dz = 0.4
        ax1.annotate("", xy=(zB, -0.95), xytext=(zA, -0.95),
                     arrowprops=dict(arrowstyle="<->", color=AMBER, lw=2.2, alpha=a))
        ax1.text(0.0, -1.13, "dz = 0.4", color=AMBER, fontsize=9.2, fontweight="bold", ha="center", alpha=a)
        # Vertical gap dh = 0.40
        ax1.annotate("", xy=(-2.45, hB), xytext=(-2.45, hA),
                     arrowprops=dict(arrowstyle="<->", color=CYAN, lw=2.4, alpha=a))
        ax1.text(-1.55, 0.0, "dh = 0.40\n(DOUBLED!)", color=CYAN, fontsize=9.2, fontweight="bold", va="center", alpha=a)
        ax1.text(1.55, -0.68, "slope (1 - h^2) ~ 1.0\nJ_t = 1.0 x 2 = 2.0\n0.2 -> 0.40",
                 color=FG, fontsize=8.8, fontweight="bold", ha="center", va="center", alpha=a,
                 bbox=dict(boxstyle="round,pad=0.32", facecolor=BG, edgecolor=CYAN, lw=1.1, alpha=a))

    # Right: Word-end boundary (zA = 2.0, zB = 2.4 -> SAME dz = 0.4, dh = 0.020!)
    setup_ax(ax2)
    ax2.plot(z, y, color=CYAN, lw=2.3)
    ax2.set_xlim(-3.2, 3.2); ax2.set_ylim(-1.22, 1.22)
    ax2.set_xlabel("pre-activation  z")
    ax2.set_title("Word-end boundary:  flat tail of tanh", fontsize=10.5, fontweight="bold", color=AMBER, pad=8)

    if p > 0.48:
        a = ease((p - 0.48) / 0.22)
        zA, zB = 2.00, 2.40
        hA, hB = np.tanh(zA), np.tanh(zB)
        ax2.plot([zA, zA], [-1.22, hA], color=CORAL, ls=":", lw=1.4, alpha=a)
        ax2.plot([zB, zB], [-1.22, hB], color=GREEN, ls=":", lw=1.4, alpha=a)
        ax2.plot([-3.2, zA], [hA, hA], color=CORAL, ls=":", lw=1.4, alpha=a)
        ax2.plot([-3.2, zB], [hB, hB], color=GREEN, ls=":", lw=1.4, alpha=a)
        ax2.scatter([zA, zB], [hA, hB], color=[CORAL, GREEN], s=65, zorder=6, alpha=a)
        # Same horizontal gap dz = 0.4
        ax2.annotate("", xy=(zB, -0.95), xytext=(zA, -0.95),
                     arrowprops=dict(arrowstyle="<->", color=AMBER, lw=2.2, alpha=a))
        ax2.text(2.20, -1.13, "SAME dz = 0.4", color=AMBER, fontsize=8.8, fontweight="bold", ha="center", alpha=a)
        # Tiny vertical gap dh = 0.02
        ax2.annotate("dh = 0.02\n(10x SMALLER!)", xy=(-2.35, 0.5*(hA+hB)), xytext=(-1.95, 0.42),
                     color=AMBER, fontsize=9.2, fontweight="bold", ha="left", va="center", alpha=a,
                     arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8, alpha=a))
        ax2.text(-0.55, -0.68, "slope (1 - h^2) ~ 0.05\nJ_t = 0.05 x 2 = 0.10 < 1\n0.2 -> 0.02  (ERASED!)",
                 color=FG, fontsize=8.8, fontweight="bold", ha="center", va="center", alpha=a,
                 bbox=dict(boxstyle="round,pad=0.32", facecolor=BG, edgecolor=AMBER, lw=1.1, alpha=a))


def scene5(fig, p: float):
    """From 1D slope to H-dimensional ||J_t||_2 + why |h| alone isn't enough."""
    draw_header(
        fig, "PART 5 / 7",
        "In H Dimensions: Spectral Norm  ||J_t||_2  vs.  |h|",
        "||J_t||_2 is the worst-case stretch across all H directions — combining (1 - h^2) with W_hh"
    )
    ax1 = fig.add_axes([0.06, 0.16, 0.38, 0.60])
    setup_ax(ax1)
    ax1.set_xlim(-2.5, 2.5); ax1.set_ylim(-2.5, 2.5); ax1.set_aspect("equal")
    ax1.axhline(0, color=GRID, lw=0.8); ax1.axvline(0, color=GRID, lw=0.8)

    theta = np.linspace(0, 2 * np.pi, 160)
    circ = np.vstack([np.cos(theta), np.sin(theta)])
    if p < 0.44:
        s = ease(p / 0.30)
        sx, sy, ang = 1.0 + 1.2 * s, 1.0 - 0.2 * s, 0.35 * s
        col = CYAN
        tag = "||J_t||_2 > 1: some directions stretch"
    else:
        s = ease((p - 0.46) / 0.30)
        sx, sy, ang = 2.2 - 1.75 * s, 0.80 - 0.48 * s, 0.35 * (1 - 0.5 * s)
        col = AMBER if sx < 1.0 else CYAN
        tag = "||J_t||_2 < 1: EVERY direction shrinks!" if sx < 1.0 else "Shrinking inside unit circle..."

    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    ell = (R @ np.diag([sx, sy])) @ circ
    ax1.plot(circ[0], circ[1], color=MUTED, ls=":", lw=1.4)
    ax1.plot(ell[0], ell[1], color=col, lw=2.4)
    ax1.fill(ell[0], ell[1], color=col, alpha=0.18)
    vmax = R @ np.array([sx, 0.0])
    ax1.annotate("", xy=vmax, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=CORAL, lw=2.5))
    ax1.text(0.0, 2.15, tag, color=col, fontsize=9.0, fontweight="bold", ha="center")
    ax1.text(0.0, -2.22, f"longest axis  ||J_t||_2 = {sx:.2f}", color=CORAL, fontsize=9.8, fontweight="bold", ha="center")
    ax1.set_title("Unit sphere -> ellipse under J_t", fontsize=10.2, fontweight="bold", pad=8)
    ax1.set_xlabel("hidden dim 1"); ax1.set_ylabel("hidden dim 2")

    # Right side: Why |h| alone isn't enough (clean structured card)
    ax2 = fig.add_axes([0.49, 0.14, 0.47, 0.64])
    ax2.set_facecolor(BG); ax2.axis("off"); ax2.set_xlim(0, 10); ax2.set_ylim(0, 6.4)

    a2 = ease((p - 0.35) / 0.22)
    ax2.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 6.0, boxstyle="round,pad=0.14",
                                 facecolor=PANEL_BG, edgecolor=AMBER, lw=1.6, alpha=a2))
    ax2.text(5.0, 5.75, "Why not just measure  |h|  alone?",
             color=AMBER, fontsize=10.5, fontweight="bold", ha="center", alpha=a2)
    ax2.text(5.0, 5.05, "Because  ||W_hh||  ALSO grows with DFA size!",
             color=FG, fontsize=9.4, fontweight="bold", ha="center", alpha=a2)

    ax2.add_patch(FancyBboxPatch((0.55, 2.90), 8.9, 1.65, boxstyle="round,pad=0.10",
                                 facecolor=BG, edgecolor=CYAN, lw=1.2, alpha=a2))
    ax2.text(5.0, 4.18, "Within-word at tight capacity:", color=CYAN, fontsize=9.2, fontweight="bold", ha="center", alpha=a2)
    ax2.text(5.0, 3.45, "mean |h| = 0.84  (looks saturated!)\nbut W_hh beats (1 - h^2) -> ||J_t||_2 = 2.74 > 1",
             color=FG, fontsize=8.4, ha="center", va="center", alpha=a2)

    ax2.add_patch(FancyBboxPatch((0.55, 0.70), 8.9, 1.75, boxstyle="round,pad=0.10",
                                 facecolor=BG, edgecolor=AMBER, lw=1.2, alpha=a2))
    ax2.text(5.0, 2.08, "Word-end boundary at tight capacity:", color=AMBER, fontsize=9.2, fontweight="bold", ha="center", alpha=a2)
    ax2.text(5.0, 1.30, "mean |h| = 0.97  ->  (1 - h^2) ~ 0.06\noverpowers W_hh -> ||J_t||_2 < 1 (reset!)",
             color=FG, fontsize=8.4, ha="center", va="center", alpha=a2)


def scene6(fig, p: float):
    """Why tight capacity forces boundary reset + 2D schematic cloud."""
    draw_header(
        fig, "PART 6 / 7",
        "Why Tight Capacity Forces This Reset at Word Boundaries",
        "No spare dimensions when H < |Q_min| -> leftover history adds loss -> SGD crushes it at the boundary hub"
    )
    fig.text(
        0.50, 0.805,
        "Ample (H > |Q_min|): spare dims hold echoes   |   Tight (H < |Q_min|): echoes add loss -> SGD erases them",
        color=FG, fontsize=8.8, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.34", facecolor=PANEL_BG, edgecolor=AMBER, lw=1.1),
    )

    ax1 = fig.add_axes([0.07, 0.12, 0.39, 0.58])
    ax2 = fig.add_axes([0.54, 0.12, 0.39, 0.58])

    rng = np.random.default_rng(7)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rad = 0.65 + 0.35 * rng.uniform(-1, 1, size=24)
    pts0 = np.vstack([rad * np.cos(ang), rad * np.sin(ang)])
    colors = plt.cm.hsv(np.linspace(0, 0.92, 24))

    s1 = ease((p - 0.22) / 0.30) if p > 0.22 else 0.0
    s2 = ease((p - 0.58) / 0.30) if p > 0.58 else 0.0

    R1 = np.array([[np.cos(0.45 * s1), -np.sin(0.45 * s1)], [np.sin(0.45 * s1), np.cos(0.45 * s1)]])
    pts_mid = R1 @ (pts0 * (1.0 + 0.38 * s1 + 0.22 * s2))
    pts_end = pts0 * ((1.0 - 0.55 * s1) * (1.0 - 0.55 * s2))

    for ax, pts, title, col, note in [
        (ax1, pts_mid, "Schematic: Within-word  (||J_t||_2 ~ 2.9)", CYAN,
         "24 past histories stay distinct\n(current-word letters preserved)"),
        (ax2, pts_end, "Schematic: Word-end  (||J_t||_2 ~ 0.45)", AMBER,
         "24 past histories collapse to hub\n(previous word actively erased!)"),
    ]:
        setup_ax(ax)
        ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2); ax.set_aspect("equal")
        ax.axhline(0, color=GRID, lw=0.8); ax.axvline(0, color=GRID, lw=0.8)
        ax.scatter(pts0[0], pts0[1], c=colors, s=18, alpha=0.20)
        for i in range(24):
            ax.plot([pts0[0, i], pts[0, i]], [pts0[1, i], pts[1, i]], color=colors[i], lw=0.9, alpha=0.45)
        ax.scatter(pts[0], pts[1], c=colors, s=52, edgecolors=BG, linewidths=0.6, zorder=5)
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=col, pad=8)
        spread = float(np.sqrt(np.mean(np.sum(pts ** 2, axis=0))))
        ax.text(0.0, -1.96, f"cloud radius = {spread:.2f}", color=col, fontsize=9.8, fontweight="bold", ha="center")
        ax.text(0.0, 1.94, note, color=FG, fontsize=8.5, ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.26", facecolor=BG, edgecolor=col, lw=1.0, alpha=0.9))
        ax.set_xlabel("schematic hidden dim 1")
    ax1.set_ylabel("schematic hidden dim 2")


def scene7(fig, p: float, dec: dict, jac: dict):
    draw_header(
        fig, "PART 7 / 7",
        "Real Data Across All 2,223 Trained RNNs  (Figures 5H & 5I)",
        "Cross-boundary forgetting (left) is driven directly by word-end Jacobian contraction below 1.0 (right)"
    )
    ax1 = fig.add_axes([0.08, 0.16, 0.39, 0.62])
    ax2 = fig.add_axes([0.56, 0.16, 0.39, 0.62])
    ticks = [0.1, 0.25, 0.5, 1, 2, 5]
    for ax in (ax1, ax2):
        setup_ax(ax)
        ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.set_xlim(0.07, 6.5)
        ax.axvline(1.0, color=CORAL, ls="--", lw=1.6, alpha=0.9)
        ax.set_xlabel("capacity load   DFA / H")

    p_l = ease(p / 0.44)
    for key, col, lbl in [
        ("k1_out", CORAL, "previous word (1-back)"),
        ("k1",     MUTED, "all letters (1-back)"),
        ("k1_in",  CYAN,  "current word (1-back)"),
    ]:
        x, m, se = dec[key]
        k = max(1, int(round(p_l * len(x))))
        if p_l > 0.01:
            ax1.errorbar(x[:k], m[:k], se[:k], fmt="-o", color=col, ms=4.5, lw=2.3, capsize=2, label=lbl)
    ax1.set_ylim(-0.02, 0.74); ax1.set_ylabel("post-peak decay (peak − final)")
    ax1.set_title("Fig 5H: Active forgetting is cross-boundary", fontsize=10.3, fontweight="bold", pad=8)
    if p_l > 0.02:
        ax1.legend(frameon=False, labelcolor=FG, loc="upper left", fontsize=8.6)

    ax2.axhline(1.0, color=MUTED, ls=":", lw=1.4)
    ax2.axhspan(0.25, 1.0, color=AMBER, alpha=0.09)
    ax2.text(0.08, 0.86, "CONTRACTION  (||J_t||_2 < 1)", color=AMBER, fontsize=8.2, fontweight="bold")
    p_r1 = ease((p - 0.36) / 0.30)
    p_r2 = ease((p - 0.52) / 0.30)
    for key, col, lbl, pr in [
        ("j_spec_mid",   CYAN,  "within-word (rises -> 2.9)", p_r1),
        ("j_spec_start", CORAL, "word-start  (rises -> 3.1)", p_r1),
        ("j_spec_end",   AMBER, "word-end    (drops -> 0.45)", p_r2),
    ]:
        x, m, se = jac[key]
        k = max(1, int(round(pr * len(x))))
        if pr > 0.01:
            ax2.errorbar(x[:k], m[:k], se[:k], fmt="-o", color=col, ms=4.5, lw=2.3, capsize=2, label=lbl)
    ax2.set_ylim(0.25, 3.45); ax2.set_ylabel(r"local Jacobian norm  $\|J_t\|_2$")
    ax2.set_title("Fig 5I: Boundary reset via Jacobian contraction", fontsize=9.6, fontweight="bold", pad=8)
    if p_r1 > 0.02:
        ax2.legend(frameon=False, labelcolor=FG, loc="upper left", fontsize=8.5)

    if p > 0.80:
        a = ease((p - 0.80) / 0.14)
        ax2.annotate(
            "Emergent reset gate\n||J_t||_2 = 0.45",
            xy=(4.85, 0.46), xytext=(0.18, 0.46),
            color=AMBER, fontsize=8.6, fontweight="bold", alpha=a,
            arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8, alpha=a),
            bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=AMBER, lw=1.1, alpha=a),
        )


def draw_scene(fig, s_idx: int, p: float, dec, jac):
    if s_idx == 1: scene1(fig, p)
    elif s_idx == 2: scene2(fig, p)
    elif s_idx == 3: scene3(fig, p)
    elif s_idx == 4: scene4(fig, p)
    elif s_idx == 5: scene5(fig, p)
    elif s_idx == 6: scene6(fig, p)
    else: scene7(fig, p, dec, jac)


def render_scene_worker(args):
    s_idx, n_f, f_start, total_frames, dec, jac = args
    out_seg = TMP_DIR / f"seg_{s_idx}.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W_PX}x{H_PX}", "-pix_fmt", "rgba",
        "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-preset", "fast",
        str(out_seg),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)
    try:
        for k in range(n_f):
            fig.clf(); fig.patch.set_facecolor(BG)
            draw_scene(fig, s_idx, k / max(1, n_f - 1), dec, jac)
            prog_ax = fig.add_axes([0.0, 0.0, 1.0, 0.008])
            prog_ax.set_facecolor(PANEL_BG); prog_ax.axis("off")
            prog_ax.barh([0], [(f_start + k) / max(1, total_frames - 1)], color=AMBER, height=1.0)
            prog_ax.set_xlim(0, 1); prog_ax.set_ylim(-0.5, 0.5)
            fig.canvas.draw()
            proc.stdin.write(fig.canvas.buffer_rgba())
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace")
        ret = proc.wait()
        plt.close(fig)
        if ret != 0:
            raise RuntimeError(f"ffmpeg scene {s_idx} failed ({ret}):\n{err}")
    return s_idx, str(out_seg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="Render 7 PNG keyframes at p=1.0 only")
    args = ap.parse_args()

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    dec, jac = load_real_data()

    if args.preview:
        fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)
        for s_idx in range(1, 8):
            fig.clf(); fig.patch.set_facecolor(BG)
            draw_scene(fig, s_idx, 1.0, dec, jac)
            p_out = TMP_DIR / f"preview_s{s_idx}.png"
            fig.savefig(p_out, dpi=DPI, facecolor=BG)
            print("Saved", p_out)
        plt.close(fig)
        return

    print("1) Synthesizing 7 neural voiceover tracks...", flush=True)
    audio_paths, audio_durs = asyncio.run(synth_all())
    scene_durs = [dur + PAD_SEC for dur in audio_durs]

    audio_full = TMP_DIR / "audio_full.m4a"
    print("2) Concatenating audio track...", flush=True)
    inputs, af, al = [], [], []
    for i, (ap_, td) in enumerate(zip(audio_paths, scene_durs)):
        inputs += ["-i", str(ap_)]
        af.append(f"[{i}:a]aresample=44100,apad=pad_dur={PAD_SEC:.3f},atrim=0:{td:.3f},asetpts=PTS-STARTPTS[a{i}]")
        al.append(f"[a{i}]")
    fc = ";".join(af) + f";{''.join(al)}concat=n={len(audio_paths)}:v=0:a=1[aout]"
    subprocess.run([
        "ffmpeg", "-y", *inputs, "-filter_complex", fc, "-map", "[aout]",
        "-c:a", "aac", "-b:a", "160k", str(audio_full),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    frame_counts = [int(round(td * FPS)) for td in scene_durs]
    total_frames = sum(frame_counts)
    starts = [0] + list(np.cumsum(frame_counts)[:-1])
    jobs = [(i + 1, frame_counts[i], int(starts[i]), total_frames, dec if i == 6 else None, jac if i == 6 else None)
            for i in range(7)]

    print(f"3) Rendering {total_frames} frames ({sum(scene_durs):.1f}s @ {FPS}fps) across 7 workers...", flush=True)
    segs = {}
    with ProcessPoolExecutor(max_workers=7) as ex:
        for s_idx, seg_path in ex.map(render_scene_worker, jobs):
            segs[s_idx] = seg_path
            print(f"  finished scene {s_idx}/7", flush=True)

    concat_list = TMP_DIR / "concat.txt"
    concat_list.write_text("\n".join(f"file '{segs[i]}'" for i in range(1, 8)), encoding="utf-8")
    print(f"4) Concatenating + muxing audio -> {OUT_MP4}...", flush=True)
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-i", str(audio_full),
        "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart",
        str(OUT_MP4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"Saved {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
