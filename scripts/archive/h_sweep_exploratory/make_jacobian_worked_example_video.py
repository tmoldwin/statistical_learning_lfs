"""Generate a crystal-clear, 5-scene narrated 720p worked-example explainer video on
Local Jacobian Contraction:
  Scene 1: Setup of a concrete 2-unit RNN with explicit 2x2 numbers (W_hh, h_A, h_B, delta = 0.20).
  Scene 2: Full hand-worked Case A (within-word step): exact tanh arithmetic (0.20 -> 0.403)
           vs hand-computed J_t (||J_t||_2 = 2.04 -> predicts 0.408).
  Scene 3: Full hand-worked Case B (word-end boundary, SAME W_hh & SAME delta = 0.20):
           exact tanh arithmetic (0.20 -> 0.0297) vs hand-computed J_t (||J_t||_2 = 0.15 -> predicts 0.029).
  Scene 4: Live letter-by-letter trace on a REAL trained tight RNN (DFA=48, H=16):
           'felhdo' vs 'hanfrs' followed by 'hthtno' — distance crashes 33x (5.79 -> 0.17)
           right on the word-end character where |h| hits 0.987 and ||J_t||_2 dives to 0.20!
  Scene 5: Same real words on Ample (H=100) vs Tight (H=16) + full 2,223-run Fig 5I summary.

Output: paper/figures/compare/jacobian_contraction_worked_example.mp4
"""
from __future__ import annotations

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
from plot_100x100_rich import EDGES, binned, load  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT_MP4 = REPO / "paper" / "figures" / "compare" / "jacobian_contraction_worked_example.mp4"
TMP_DIR = Path(r"C:\Users\tmold\.gemini\antigravity\brain\19a837ea-82db-4d0f-9c34-aec614fa02cf\scratch\worked_example")

FPS = 15
W_PX, H_PX = 1280, 720
DPI = 160
FIG_W, FIG_H = W_PX / DPI, H_PX / DPI
VOICE = "en-US-AndrewNeural"
PAD_SEC = 0.8

BG = "#0F172A"
PANEL_BG = "#1E293B"
FG = "#F8FAFC"
MUTED = "#94A3B8"
GRID = "#334155"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
CORAL = "#FB7185"
GREEN = "#34D399"

# Concrete 2-unit toy RNN numbers (exact!)
W_TOY = np.array([[2.0, 0.5], [-0.5, 2.0]])
H_A0 = np.array([0.10, 0.00])
H_B0 = np.array([-0.10, 0.00])
DELTA0 = H_A0 - H_B0  # [0.20, 0.00], norm = 0.20

U_MID = np.array([0.10, 0.10])
U_END = np.array([2.00, -2.00])

SCRIPTS = [
    # Scene 1: Setup of the 2-unit worked example
    (
        "Let's work through a complete numerical example by hand, and then watch the exact same thing "
        "happen letter by letter inside one of our real trained RNNs. "
        "Start with a tiny two-unit Elman RNN so we can see every single number. "
        "Its recurrent weight matrix W h h is fixed: two point zero, zero point five on the top row, "
        "and minus zero point five, two point zero on the bottom row. "
        "Suppose two different past words leave slightly different hidden states at step t minus one. "
        "History A is at zero point one zero, zero. History B is at minus zero point one zero, zero. "
        "The difference vector between them, delta t minus one, is zero point two zero, zero—a distance of "
        "zero point two zero. Now let's pass both histories through one step of the RNN in two different cases."
    ),
    # Scene 2: Case A (Within-word, exact arithmetic + Jacobian check)
    (
        "Case A: a within-word letter, where the input drive W x h times x t plus bias is small, just zero point one, "
        "zero point one. Let's compute both hidden states directly. "
        "Multiply W h h by history A and add the input: you get pre-activation z A equals zero point three zero, "
        "zero point zero five. Apply tanh, and h A lands at zero point two nine one, zero point zero five zero. "
        "Do the same for history B: z B is minus zero point one zero, zero point one five, so h B lands at "
        "minus zero point one zero zero, zero point one four nine. "
        "Measure the exact distance between h A and h B: it grew from zero point two zero up to zero point four zero three—"
        "doubling in size! "
        "Now check the Jacobian formula on the right. Near the midpoint, h is around zero point one, so one minus h squared "
        "is zero point nine nine for both units. Multiplying each row of W h h by zero point nine nine gives J t with "
        "spectral norm two point zero four. Multiply two point zero four by the starting distance zero point two zero, "
        "and you get zero point four zero eight—matching the exact nonlinear answer!"
    ),
    # Scene 3: Case B (Word-end boundary, exact arithmetic + Jacobian contraction check)
    (
        "Now look at Case B: a word-end boundary letter. We keep the exact same W h h matrix and the exact same "
        "starting difference of zero point two zero. The only thing that changes is a strong input drive at the "
        "word ending: plus two point zero, minus two point zero. "
        "Compute the new pre-activations: z A is two point two zero, minus two point zero five; z B is one point eight zero, "
        "minus one point nine five. They are still just as far apart before tanh! "
        "Now apply tanh. Because both are deep on the flat tails of tanh, h A lands at zero point nine seven six, "
        "minus zero point nine six seven, and h B lands at zero point nine four seven, minus zero point nine six zero. "
        "The exact distance between them just collapsed from zero point two zero all the way down to zero point zero three zero—"
        "nearly seven times smaller in a single step! "
        "Check the Jacobian on the right: at h equals zero point nine six four, the slope one minus h squared is only "
        "zero point zero seven one. Scaling every row of W h h by zero point zero seven one shrinks J t's norm all the "
        "way down to zero point one five—far below one! Zero point one five times zero point two zero predicts "
        "zero point zero two nine, matching the exact collapse to three decimal places."
    ),
    # Scene 4: Real trained tight RNN (DFA=48, H=16) letter-by-letter trace
    (
        "Now let's watch this exact mechanism fire live inside one of our real trained networks: "
        "a tight-capacity RNN with forty-eight DFA states and only sixteen hidden units. "
        "We feed two completely different six-letter words from its vocabulary—f e l h d o versus h a n f r s—"
        "followed by the exact same next word, h t h t n o. "
        "Watch the three traces step through each letter. During the first five letters, the two hidden states are "
        "far apart, at a distance around five, while the Jacobian norm stays between two point three and three point five. "
        "Now watch step five—the final letter of each word. Mean tanh saturation spikes to zero point nine eight seven. "
        "The local Jacobian norm plunges from two point two eight straight down to zero point two zero. "
        "And on that exact single letter, the distance between the two histories crashes thirty-three-fold, "
        "from five point seven nine down to zero point one seven! "
        "Then on step six, as the next word starts, the Jacobian pops right back up to nearly three—keeping the new word "
        "alive while the previous word is already gone."
    ),
    # Scene 5: Compare Tight (H=16) vs Ample (H=100) on the exact same words + Fig 5I
    (
        "Finally, compare that tight sixteen-unit network against an ample one-hundred-unit network trained on the "
        "exact same forty-eight-state vocabulary and fed the exact same words. "
        "On the left, at word-end step five, the ample network never slams into saturation—its Jacobian stays above one, "
        "so a clear distance between the two previous words lingers right through the next word as a fading echo. "
        "In the tight network, the boundary Jacobian dives to zero point two zero and wipes the previous word clean. "
        "And on the right is Figure five I across all two thousand two hundred solved networks: as capacity tightens "
        "past D F A over H equals one, within-word Jacobians climb toward three, while only the word-end boundary "
        "contracts below one—turning tanh saturation into an emergent reset gate."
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
        p = TMP_DIR / f"we_scene_{i}.mp3"
        if not p.exists() or p.stat().st_size == 0:
            comm = edge_tts.Communicate(text, VOICE, rate="+0%")
            await comm.save(str(p))
        dur = probe_duration(p)
        paths.append(p); durs.append(dur)
        print(f"Scene {i} audio: {dur:.2f}s", flush=True)
    return paths, durs


def extract_real_traces():
    """Extract real letter-by-letter traces for vid=44 (DFA=48) at H=16 (tight) and H=100 (ample)."""
    ph = json.loads((REPO / "experiments/sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in ph["vocabs"]}
    vid = 44
    v = vocabs[vid]
    c2i = {c: idx for idx, c in enumerate(v["chars"])}
    w0, wA, wB, wNext = "ddgelc", "felhdo", "hanfrs", "hthtno"
    sA, sB = w0 + wA + wNext, w0 + wB + wNext

    traces = {}
    for target_H in (16, 100):
        found = None
        for bi in range(4):
            rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
            for i, r in enumerate(rr):
                if r["vid"] == vid and r["H"] == target_H and r["iters_to_solve"] is not None:
                    found = (bi, i)
                    break
            if found:
                break
        bi, i = found
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        H, V = target_H, len(v["chars"])
        Wxh = w["Wxh"][-1, i, :H, :V].astype(float)
        Whh = w["Whh"][-1, i, :H, :H].astype(float)
        bh = w["bh"][-1, i, :H].astype(float)
        hA, hB = np.zeros(H), np.zeros(H)
        dists, jnorms, sats, labels = [], [], [], []
        for t, (cA, cB) in enumerate(zip(sA, sB)):
            hA = np.tanh(Wxh[:, c2i[cA]] + Whh @ hA + bh)
            hB = np.tanh(Wxh[:, c2i[cB]] + Whh @ hB + bh)
            if t >= len(w0):
                dists.append(float(np.linalg.norm(hA - hB)))
                jnorms.append(float(np.linalg.norm((1.0 - hA ** 2)[:, None] * Whh, 2)))
                sats.append(float(np.abs(hA).mean()))
                labels.append(f"{cA}/{cB}" if cA != cB else cA)
        traces[target_H] = {"dists": dists, "jnorms": jnorms, "sats": sats, "labels": labels}

    # Also load Fig 5I binned curves
    d = load()
    jc = json.loads((RICH / "jacobian_contraction.json").read_text(encoding="utf-8"))
    runs = [r for r in d["runs"] if r["iters_to_solve"] is not None]
    ratios = np.array([r["dfa_n"] / r["H"] for r in runs], float)
    jac = {}
    for key in ("j_spec_mid", "j_spec_start", "j_spec_end"):
        y = np.array([(jc.get(r.get("_key", ""), {}) or {}).get(key, np.nan) for r in runs], float)
        x, m, se = binned(ratios, y, EDGES)
        jac[key] = (x.tolist(), m.tolist(), se.tolist())
    return traces, jac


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
    fig.text(0.04, 0.94, step_num, color=AMBER, fontsize=10, fontweight="bold", va="top")
    fig.text(0.155, 0.945, title, color=FG, fontsize=14, fontweight="bold", va="top")
    fig.text(0.04, 0.88, subtitle, color=MUTED, fontsize=9.6, va="top")


# ------------------------------------------------------------------ Scenes

def scene1(fig, p: float):
    """Setup of concrete 2-unit RNN with explicit 2x2 numbers."""
    draw_header(
        fig, "PART 1 / 5",
        "Worked Example Setup: A Concrete 2-Unit RNN",
        "Explicit 2x2 numbers so we can check every step by hand before looking at a real 16-unit RNN"
    )
    ax = fig.add_axes([0.05, 0.09, 0.90, 0.74])
    ax.set_facecolor(BG); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.5)

    # Box 1: Fixed W_hh
    a1 = ease(p / 0.22)
    b1 = FancyBboxPatch((0.35, 3.65), 4.35, 2.45, boxstyle="round,pad=0.14",
                        facecolor=PANEL_BG, edgecolor=CYAN, lw=1.7, alpha=a1)
    ax.add_patch(b1)
    ax.text(2.52, 5.75, "1. Fixed recurrent weights (H = 2)", color=CYAN, fontsize=11, fontweight="bold", ha="center", alpha=a1)
    ax.text(2.52, 4.78, "W_hh  =   [  2.0   +0.5 ]\n          [ -0.5    2.0 ]",
            color=FG, fontsize=13.5, family="monospace", fontweight="bold", ha="center", va="center", alpha=a1)
    ax.text(2.52, 3.92, r"$\mathbf{h}_t = \tanh(W_{hh}\mathbf{h}_{t-1} + \mathbf{u}_t)$",
            color=MUTED, fontsize=10.5, ha="center", alpha=a1)

    # Box 2: Two starting histories
    if p > 0.32:
        a2 = ease((p - 0.32) / 0.22)
        b2 = FancyBboxPatch((5.25, 3.65), 4.40, 2.45, boxstyle="round,pad=0.14",
                            facecolor=PANEL_BG, edgecolor=AMBER, lw=1.7, alpha=a2)
        ax.add_patch(b2)
        ax.text(7.45, 5.75, "2. Two past histories at step t - 1", color=AMBER, fontsize=11, fontweight="bold", ha="center", alpha=a2)
        ax.text(7.45, 4.98, "History A:   h_A = (+0.10,  0.00)",
                color=CYAN, fontsize=12, family="monospace", fontweight="bold", ha="center", va="center", alpha=a2)
        ax.text(7.45, 4.22, "History B:   h_B = (-0.10,  0.00)",
                color=CORAL, fontsize=12, family="monospace", fontweight="bold", ha="center", va="center", alpha=a2)

    # Bottom: Starting difference + two cases preview
    if p > 0.60:
        a3 = ease((p - 0.60) / 0.20)
        b3 = FancyBboxPatch((0.8, 0.55), 8.4, 2.45, boxstyle="round,pad=0.14",
                            facecolor="#172554", edgecolor=GREEN, lw=1.8, alpha=a3)
        ax.add_patch(b3)
        ax.text(5.0, 2.60, "Starting difference between History A and History B:", color=GREEN,
                fontsize=11, fontweight="bold", ha="center", alpha=a3)
        ax.text(5.0, 1.85,
                "delta_{t-1} = h_A - h_B = (0.20, 0.00)     ===>     ||delta_{t-1}||_2 = 0.20",
                color=FG, fontsize=12.5, family="monospace", fontweight="bold", ha="center", va="center", alpha=a3)
        ax.text(5.0, 0.95,
                "Next: pass BOTH through the exact same W_hh under (Case A) weak within-word input vs (Case B) strong word-end input!",
                color=AMBER, fontsize=9.8, fontweight="bold", ha="center", alpha=a3)


def worked_case_scene(fig, p: float, case_num: str, title: str, subtitle: str,
                      u_vec: np.ndarray, accent: str, tag_text: str):
    """Shared layout for Scene 2 (Case A) and Scene 3 (Case B): exact numbers left, Jacobian check right."""
    draw_header(fig, case_num, title, subtitle)

    zA = W_TOY @ H_A0 + u_vec
    zB = W_TOY @ H_B0 + u_vec
    hA = np.tanh(zA)
    hB = np.tanh(zB)
    dist_exact = float(np.linalg.norm(hA - hB))

    h_mid = np.tanh(W_TOY @ (0.5 * (H_A0 + H_B0)) + u_vec)
    g = 1.0 - h_mid ** 2
    J = g[:, None] * W_TOY
    j_norm = float(np.linalg.norm(J, 2))
    dist_pred = float(np.linalg.norm(J @ DELTA0))

    ax = fig.add_axes([0.04, 0.08, 0.92, 0.76])
    ax.set_facecolor(BG); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.6)

    # LEFT CARD: Exact nonlinear calculation
    a1 = ease(p / 0.14)
    bL = FancyBboxPatch((0.15, 0.30), 4.65, 6.05, boxstyle="round,pad=0.12",
                        facecolor=PANEL_BG, edgecolor=CYAN, lw=1.6, alpha=a1)
    ax.add_patch(bL)
    ax.text(2.47, 6.02, "EXACT RNN CALCULATION", color=CYAN, fontsize=11, fontweight="bold", ha="center", alpha=a1)
    ax.text(2.47, 5.52, f"Input drive:   u_t = ({u_vec[0]:+.2f}, {u_vec[1]:+.2f})", color=AMBER,
            fontsize=10.5, fontweight="bold", ha="center", alpha=a1)

    if p > 0.15:
        a2 = ease((p - 0.15) / 0.14)
        ax.text(0.42, 4.92, "History A  (h = +0.10, 0.00):", color=CYAN, fontsize=9.8, fontweight="bold", alpha=a2)
        ax.text(0.55, 4.46, f"z_A = W_hh h_A + u_t = ({zA[0]:+.2f}, {zA[1]:+.2f})", color=FG, fontsize=9.8, alpha=a2)
        ax.text(0.55, 4.02, f"h_A = tanh(z_A)      = ({hA[0]:+.3f}, {hA[1]:+.3f})", color=GREEN, fontsize=10, fontweight="bold", alpha=a2)

    if p > 0.30:
        a3 = ease((p - 0.30) / 0.14)
        ax.text(0.42, 3.32, "History B  (h = -0.10, 0.00):", color=CORAL, fontsize=9.8, fontweight="bold", alpha=a3)
        ax.text(0.55, 2.86, f"z_B = W_hh h_B + u_t = ({zB[0]:+.2f}, {zB[1]:+.2f})", color=FG, fontsize=9.8, alpha=a3)
        ax.text(0.55, 2.42, f"h_B = tanh(z_B)      = ({hB[0]:+.3f}, {hB[1]:+.3f})", color=GREEN, fontsize=10, fontweight="bold", alpha=a3)

    if p > 0.45:
        a4 = ease((p - 0.45) / 0.14)
        resL = FancyBboxPatch((0.40, 0.58), 4.15, 1.42, boxstyle="round,pad=0.10",
                              facecolor="#0F172A", edgecolor=accent, lw=1.8, alpha=a4)
        ax.add_patch(resL)
        ax.text(2.47, 1.62, "EXACT NEW DISTANCE:", color=MUTED, fontsize=9.2, fontweight="bold", ha="center", alpha=a4)
        ax.text(2.47, 1.18, f"0.200  --->  {dist_exact:.4f}", color=accent, fontsize=13.5, fontweight="bold", ha="center", alpha=a4)
        ax.text(2.47, 0.75, tag_text, color=FG, fontsize=9.5, fontweight="bold", ha="center", alpha=a4)

    # RIGHT CARD: Hand-computed Jacobian J_t
    if p > 0.54:
        a5 = ease((p - 0.54) / 0.14)
        bR = FancyBboxPatch((5.20, 0.30), 4.65, 6.05, boxstyle="round,pad=0.12",
                            facecolor=PANEL_BG, edgecolor=accent, lw=1.6, alpha=a5)
        ax.add_patch(bR)
        ax.text(7.52, 6.02, "JACOBIAN PREDICTION  J_t", color=accent, fontsize=11, fontweight="bold", ha="center", alpha=a5)
        ax.text(5.45, 5.42, f"Midpoint h ~ ({h_mid[0]:+.3f}, {h_mid[1]:+.3f})", color=FG, fontsize=9.8, alpha=a5)
        ax.text(5.45, 4.92, f"Slopes (1 - h^2) = ({g[0]:.3f}, {g[1]:.3f})", color=AMBER, fontsize=10.5, fontweight="bold", alpha=a5)

    if p > 0.68:
        a6 = ease((p - 0.68) / 0.14)
        ax.text(7.52, 4.18,
                f"Multiply row 1 by {g[0]:.3f}, row 2 by {g[1]:.3f}:",
                color=MUTED, fontsize=9.5, ha="center", va="center", alpha=a6)
        ax.text(7.52, 3.30,
                f"J_t  =  [ {J[0,0]:+5.2f}   {J[0,1]:+5.2f} ]\n        [ {J[1,0]:+5.2f}   {J[1,1]:+5.2f} ]",
                color=accent, fontsize=13.0, family="monospace", fontweight="bold", ha="center", va="center", alpha=a6)
        ax.text(7.52, 2.30, f"Spectral norm   ||J_t||_2  =  {j_norm:.2f}",
                color=accent, fontsize=12, fontweight="bold", ha="center", alpha=a6)

    if p > 0.80:
        a7 = ease((p - 0.80) / 0.14)
        resR = FancyBboxPatch((5.45, 0.58), 4.15, 1.42, boxstyle="round,pad=0.10",
                              facecolor="#0F172A", edgecolor=GREEN, lw=1.8, alpha=a7)
        ax.add_patch(resR)
        ax.text(7.52, 1.62, "JACOBIAN PREDICTION  ||J_t delta||:", color=MUTED, fontsize=9.2, fontweight="bold", ha="center", alpha=a7)
        ax.text(7.52, 1.18, f"{j_norm:.2f} x 0.200  =  {dist_pred:.4f}", color=GREEN, fontsize=13, fontweight="bold", ha="center", alpha=a7)
        ax.text(7.52, 0.75, f"Matches exact {dist_exact:.4f}!", color=FG, fontsize=9.5, fontweight="bold", ha="center", alpha=a7)


def scene4(fig, p: float, tr16: dict):
    """Live letter-by-letter trace on real trained DFA=48, H=16 RNN."""
    draw_header(
        fig, "PART 4 / 5",
        "Real Trained RNN (DFA = 48, H = 16): Live Letter-by-Letter Trace",
        "Stream A: 'felhdo' + 'hthtno'   vs.   Stream B: 'hanfrs' + 'hthtno'   (same next word after step 5!)"
    )
    dists, jnorms, sats, labels = tr16["dists"], tr16["jnorms"], tr16["sats"], tr16["labels"]
    n = len(dists)
    xs = np.arange(n)

    # Reveal letters progressively from step 0..11 across p in [0.05, 0.88]
    prog = ease((p - 0.04) / 0.84)
    k = max(1, min(n, int(np.floor(prog * n)) + 1))

    ax1 = fig.add_axes([0.10, 0.61, 0.84, 0.21])
    ax2 = fig.add_axes([0.10, 0.35, 0.84, 0.21])
    ax3 = fig.add_axes([0.10, 0.09, 0.84, 0.21])

    for ax in (ax1, ax2, ax3):
        setup_ax(ax)
        ax.set_xlim(-0.4, n - 0.6)
        ax.set_xticks(xs)
        ax.axvline(5, color=AMBER, ls="--", lw=1.6, alpha=0.85)
        ax.axvline(11, color=AMBER, ls="--", lw=1.6, alpha=0.85)
        ax.axvspan(4.65, 5.35, color=AMBER, alpha=0.12)
        ax.axvspan(10.65, 11.35, color=AMBER, alpha=0.12)

    # Top: distance ||hA - hB||
    ax1.plot(xs[:k], dists[:k], "-o", color=CORAL, lw=2.5, ms=6)
    ax1.set_ylim(-0.2, 6.6); ax1.set_xticklabels([])
    ax1.set_ylabel("||h_A - h_B||_2", fontsize=9.5)
    ax1.text(2.0, 6.0, "Different words ('felhdo' vs 'hanfrs')", color=CORAL, fontsize=9, fontweight="bold", ha="center")
    ax1.text(8.2, 6.0, "Same next word ('hthtno')", color=CYAN, fontsize=9, fontweight="bold", ha="center")
    if k > 5:
        ax1.annotate("33x collapse!\n5.79 -> 0.17", xy=(5, dists[5]), xytext=(5.9, 3.2),
                     color=AMBER, fontsize=9.5, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.8),
                     bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=AMBER, lw=1.1))

    # Middle: Jacobian norm ||J_t||_2
    ax2.axhline(1.0, color=MUTED, ls=":", lw=1.4)
    ax2.axhspan(0.0, 1.0, color=AMBER, alpha=0.08)
    ax2.plot(xs[:k], jnorms[:k], "-o", color=CYAN, lw=2.5, ms=6)
    if k > 5:
        ax2.scatter([5], [jnorms[5]], color=AMBER, s=95, zorder=6)
        ax2.text(5.2, 0.35, "||J||_2 = 0.20!", color=AMBER, fontsize=9.5, fontweight="bold")
    if k > 11:
        ax2.scatter([11], [jnorms[11]], color=AMBER, s=95, zorder=6)
    ax2.set_ylim(0.0, 3.9); ax2.set_xticklabels([])
    ax2.set_ylabel("||J_t||_2", fontsize=9.5)

    # Bottom: Mean saturation |h_t|
    ax3.plot(xs[:k], sats[:k], "-o", color=GREEN, lw=2.5, ms=6)
    if k > 5:
        ax3.scatter([5], [sats[5]], color=AMBER, s=95, zorder=6)
        ax3.text(5.2, 0.955, "|h| = 0.987", color=AMBER, fontsize=9.2, fontweight="bold")
    ax3.set_ylim(0.55, 1.04)
    ax3.set_ylabel("mean |h_t|", fontsize=9.5)
    ax3.set_xticklabels([f"t={t}\n{lb}" for t, lb in enumerate(labels)], fontsize=8.5)
    ax3.set_xlabel("letter step  (orange highlight = word-end boundary)", fontsize=9.5)


def scene5(fig, p: float, tr16: dict, tr100: dict, jac: dict):
    """Compare Tight (H=16) vs Ample (H=100) on the exact same words + Fig 5I summary."""
    draw_header(
        fig, "PART 5 / 5",
        "Same Words: Tight (H = 16) vs. Ample (H = 100)  &  All 2,223 Runs",
        "Only tight capacity contracts the boundary Jacobian below 1.0 to erase the previous word"
    )
    ax1 = fig.add_axes([0.08, 0.16, 0.39, 0.62])
    ax2 = fig.add_axes([0.56, 0.16, 0.39, 0.62])
    setup_ax(ax1); setup_ax(ax2)

    # Left: Normalized distance ||hA - hB|| / max_dist for H=16 vs H=100
    xs = np.arange(len(tr16["dists"]))
    d16 = np.array(tr16["dists"]) / max(tr16["dists"][:5])
    d100 = np.array(tr100["dists"]) / max(tr100["dists"][:5])
    p_l = ease(p / 0.45)
    k = max(1, min(len(xs), int(np.floor(p_l * len(xs))) + 1))

    ax1.axvline(5, color=AMBER, ls="--", lw=1.6)
    ax1.axvspan(4.65, 5.35, color=AMBER, alpha=0.12)
    ax1.plot(xs[:k], d100[:k], "-o", color=CYAN, lw=2.4, ms=5,
             label=f"Ample H=100  (word-end ||J||={tr100['jnorms'][5]:.2f})")
    ax1.plot(xs[:k], d16[:k], "-o", color=AMBER, lw=2.4, ms=5,
             label=f"Tight H=16   (word-end ||J||={tr16['jnorms'][5]:.2f})")
    ax1.set_xlim(-0.4, 11.4); ax1.set_ylim(-0.04, 1.15)
    ax1.set_xticks(xs); ax1.set_xticklabels([f"{t}\n{lb}" for t, lb in enumerate(tr16["labels"])], fontsize=7.5)
    ax1.set_ylabel("relative distance  ||h_A - h_B|| / peak")
    ax1.set_xlabel("letter step  (step 5 = word-end boundary)")
    ax1.set_title("Same DFA=48 words: echo vs reset", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(frameon=False, labelcolor=FG, loc="upper right", fontsize=8.4)

    # Right: Fig 5I across all 2,223 solved runs
    ticks = [0.1, 0.25, 0.5, 1, 2, 5]
    ax2.set_xscale("log"); ax2.set_xticks(ticks); ax2.set_xticklabels([f"{t:g}" for t in ticks])
    ax2.set_xlim(0.07, 6.5); ax2.set_ylim(0.25, 3.45)
    ax2.axvline(1.0, color=CORAL, ls="--", lw=1.6)
    ax2.axhline(1.0, color=MUTED, ls=":", lw=1.4)
    ax2.axhspan(0.25, 1.0, color=AMBER, alpha=0.09)
    ax2.text(0.08, 0.86, "CONTRACTION  (||J_t||_2 < 1)", color=AMBER, fontsize=8.2, fontweight="bold")

    p_r = ease((p - 0.35) / 0.50)
    for key, col, lbl in [
        ("j_spec_mid",   CYAN,  "within-word (rises -> 2.9)"),
        ("j_spec_start", CORAL, "word-start  (rises -> 3.1)"),
        ("j_spec_end",   AMBER, "word-end    (drops -> 0.45)"),
    ]:
        x, m, se = jac[key]
        kk = max(1, int(round(p_r * len(x))))
        if p_r > 0.01:
            ax2.errorbar(x[:kk], m[:kk], se[:kk], fmt="-o", color=col, ms=4.5, lw=2.3, capsize=2, label=lbl)
    ax2.set_xlabel("capacity load   DFA / H")
    ax2.set_ylabel(r"local Jacobian norm  $\|J_t\|_2$")
    ax2.set_title("Fig 5I: All 2,223 trained networks", fontsize=10.5, fontweight="bold", pad=8)
    if p_r > 0.02:
        ax2.legend(frameon=False, labelcolor=FG, loc="upper left", fontsize=8.5)


def render_worker(args):
    s_idx, n_f, f_start, total_frames, tr16, tr100, jac = args
    out_seg = TMP_DIR / f"we_seg_{s_idx}.mp4"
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
            fig.clf()
            fig.patch.set_facecolor(BG)
            p = k / max(1, n_f - 1)
            if s_idx == 1:
                scene1(fig, p)
            elif s_idx == 2:
                worked_case_scene(
                    fig, p, "PART 2 / 5",
                    "Case A: Within-Word Step (Unsaturated)",
                    "Weak input drive keeps units near the middle of tanh -> Jacobian norm > 1 -> difference GROWS",
                    U_MID, CYAN, "Difference GREW 2.0x  (memory preserved!)"
                )
            elif s_idx == 3:
                worked_case_scene(
                    fig, p, "PART 3 / 5",
                    "Case B: Word-End Boundary (Saturated) — SAME W_hh!",
                    "Strong input drive pushes units onto the flat tails of tanh -> ||J_t||_2 = 0.15 < 1 -> difference COLLAPSES",
                    U_END, AMBER, "Difference SHRANK 6.7x  (past erased!)"
                )
            elif s_idx == 4:
                scene4(fig, p, tr16)
            else:
                scene5(fig, p, tr16, tr100, jac)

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
    print("1) Synthesizing 5 neural voiceover tracks...", flush=True)
    audio_paths, audio_durs = asyncio.run(synth_all())

    scene_durs = [dur + PAD_SEC for dur in audio_durs]
    audio_full = TMP_DIR / "we_audio_full.m4a"
    print("2) Concatenating audio track...", flush=True)
    inputs, af, al = [], [], []
    for i, (ap, td) in enumerate(zip(audio_paths, scene_durs)):
        inputs += ["-i", str(ap)]
        af.append(f"[{i}:a]aresample=44100,apad=pad_dur={PAD_SEC:.3f},atrim=0:{td:.3f},asetpts=PTS-STARTPTS[a{i}]")
        al.append(f"[a{i}]")
    fc = ";".join(af) + f";{''.join(al)}concat=n={len(audio_paths)}:v=0:a=1[aout]"
    subprocess.run([
        "ffmpeg", "-y", *inputs, "-filter_complex", fc, "-map", "[aout]",
        "-c:a", "aac", "-b:a", "160k", str(audio_full),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    print("3) Extracting real DFA=48 (H=16 & H=100) traces + Fig 5I curves...", flush=True)
    traces, jac = extract_real_traces()

    frame_counts = [int(round(td * FPS)) for td in scene_durs]
    total_frames = sum(frame_counts)
    starts = [0] + list(np.cumsum(frame_counts)[:-1])
    jobs = [
        (i + 1, frame_counts[i], int(starts[i]), total_frames,
         traces[16] if i >= 3 else None,
         traces[100] if i == 4 else None,
         jac if i == 4 else None)
        for i in range(5)
    ]

    print(f"4) Rendering {total_frames} frames ({sum(scene_durs):.1f}s @ {FPS}fps) across 5 workers...", flush=True)
    segs = {}
    with ProcessPoolExecutor(max_workers=5) as ex:
        for s_idx, seg_path in ex.map(render_worker, jobs):
            segs[s_idx] = seg_path
            print(f"  finished scene {s_idx}/5", flush=True)

    concat_list = TMP_DIR / "we_concat.txt"
    concat_list.write_text("\n".join(f"file '{segs[i]}'" for i in range(1, 6)), encoding="utf-8")
    print(f"5) Concatenating + muxing audio -> {OUT_MP4}...", flush=True)
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-i", str(audio_full),
        "-c:v", "copy", "-c:a", "copy", "-shortest", "-movflags", "+faststart",
        str(OUT_MP4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    print(f"Saved {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
