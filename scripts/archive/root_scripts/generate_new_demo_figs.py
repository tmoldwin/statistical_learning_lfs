"""Generate Figures 1C, 2, 3, and S1 for the new 8-word diagnostic lexicon:
    ['ate', 'hat', 'hate', 'late', 'plate', 'plum', 'slate', 'slum']
using the trained seed-1 H=50 RNN checkpoint in experiments/eight_word_rich_demo_ns/.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.decomposition import PCA

REPO = Path(r"c:\Code\statistical_learning")
DATA_DIR = REPO / "experiments" / "eight_word_rich_demo_ns"
FIG_DEMO = REPO / "paper" / "figures" / "demo"
FIG_MAIN = REPO / "paper" / "figures" / "main"
sys.path.insert(0, str(REPO))

from vocab_diagrams import build_minimized_vocabulary_automaton
from unit_selectivity import peak_selectivity_index

WORDS = ["ate", "hat", "hate", "late", "plate", "plum", "slate", "slum"]
FEATURES = ("char", "dfa", "position", "position_from_end", "word")
BAR_ORDER = ("dfa", "char", "position", "position_from_end", "word")
BAR_LABELS = {"dfa": "DFA", "char": "char", "position": "pos begin", "position_from_end": "pos end", "word": "word"}
FEATURE_COLORS = {
    "char": "#E69F00",
    "dfa": "#0072B2",
    "position": "#009E73",
    "position_from_end": "#CC79A7",
    "word": "#D55E00",
}

# Distinct colorblind-friendly palette for the 11 minimal DFA states
DFA_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#393b79", "#e7969c",
]


def load_seed1():
    npz = np.load(DATA_DIR / "model_seed1.npz", allow_pickle=True)
    summary = json.loads((DATA_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    return npz, summary


def forward_stream(npz, seq_words: list[str], burn_words: int = 12):
    Wxh = npz["weights_input_to_hidden"]
    Whh = npz["weights_hidden_to_hidden"]
    Why = npz["weights_hidden_to_output"]
    bh = npz["bias_hidden"].reshape(-1)
    by = npz["bias_output"].reshape(-1)
    chars = [str(c) for c in npz["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    dfa = build_minimized_vocabulary_automaton(list(WORDS))

    rng = np.random.default_rng(7)
    burn_list = [WORDS[int(rng.integers(0, len(WORDS)))] for _ in range(burn_words)]
    full_words = burn_list + list(seq_words)

    H = Whh.shape[0]
    h = np.zeros(H, dtype=float)
    hs, probs, chs, w_lbl, pb, pe, ds, prefs = [], [], [], [], [], [], [], []
    for wi, w in enumerate(full_words):
        st = dfa.dfa.start
        L = len(w)
        for i, ch in enumerate(w):
            st = dfa.dfa.transition(st, ch)
            h = np.tanh(Wxh[:, c2i[ch]] + Whh @ h + bh)
            logits = Why @ h + by
            logits -= logits.max()
            p = np.exp(logits)
            p /= p.sum()
            if wi >= burn_words:
                hs.append(h.copy())
                probs.append(p.copy())
                chs.append(ch)
                w_lbl.append(w)
                pb.append(i)
                pe.append(L - 1 - i)
                ds.append(st)
                prefs.append(w[: i + 1])

    return (
        np.asarray(hs),
        np.asarray(probs),
        chars,
        dfa,
        {"char": chs, "dfa": ds, "position": pb, "position_from_end": pe, "word": w_lbl, "prefix": prefs},
    )


def place_flier_labels(anchors: np.ndarray, texts: list[str], char_w=0.032, box_h=0.088, n_iters=550) -> np.ndarray:
    n = len(anchors)
    widths = np.array([max(2, len(t)) * char_w + 0.025 for t in texts])
    heights = np.full(n, box_h)
    cx, cy = anchors[:, 0].mean(), anchors[:, 1].mean()
    pos = anchors.copy()
    for i in range(n):
        dx = anchors[i, 0] - cx
        dy = anchors[i, 1] - cy
        ang = np.arctan2(dy, dx) + 0.35 * ((i % 7) - 3)
        pos[i, 0] += 0.11 * np.cos(ang)
        pos[i, 1] += 0.11 * np.sin(ang)

    for _ in range(n_iters):
        forces = np.zeros_like(pos)
        for i in range(n):
            d = anchors[i] - pos[i]
            dist = np.hypot(d[0], d[1]) + 1e-6
            if dist > 0.13:
                forces[i] += 0.045 * d
            elif dist < 0.065:
                forces[i] -= 0.055 * (d / dist)
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[i, 0] - pos[j, 0]
                dy = pos[i, 1] - pos[j, 1]
                ox = 0.5 * (widths[i] + widths[j]) + 0.015 - abs(dx)
                oy = 0.5 * (heights[i] + heights[j]) + 0.014 - abs(dy)
                if ox > 0 and oy > 0:
                    sx = 1.0 if dx >= 0 else -1.0
                    sy = 1.0 if dy >= 0 else -1.0
                    if ox < oy:
                        forces[i, 0] += 0.36 * ox * sx
                        forces[j, 0] -= 0.36 * ox * sx
                    else:
                        forces[i, 1] += 0.36 * oy * sy
                        forces[j, 1] -= 0.36 * oy * sy
        for i in range(n):
            for j in range(n):
                dx = pos[i, 0] - anchors[j, 0]
                dy = pos[i, 1] - anchors[j, 1]
                ox = 0.5 * widths[i] + 0.024 - abs(dx)
                oy = 0.5 * heights[i] + 0.024 - abs(dy)
                if ox > 0 and oy > 0:
                    sx = 1.0 if dx >= 0 else -1.0
                    sy = 1.0 if dy >= 0 else -1.0
                    forces[i, 0] += 0.22 * ox * sx
                    forces[i, 1] += 0.22 * oy * sy
        pos += forces
        for i in range(n):
            hw = 0.5 * widths[i] + 0.015
            hh = 0.5 * heights[i] + 0.015
            pos[i, 0] = np.clip(pos[i, 0], hw, 1.0 - hw)
            pos[i, 1] = np.clip(pos[i, 1], hh, 1.0 - hh)
    return pos


# =====================================================================
# 1. Patch Figure 1C with new 8-word learning curve & before/after text
# =====================================================================
def build_fig1c(npz):
    src = FIG_DEMO / "fig01_dfa_rnn_learning.jpg"
    out = FIG_DEMO / "fig01_dfa_rnn_learning_rich8w.jpg"
    base = Image.open(src).convert("RGB")
    W, H_img = base.size

    loss_it = np.asarray(npz["loss_iterations"], dtype=float)
    loss_win = np.asarray(npz["loss_window"], dtype=float)
    m_it = np.asarray(npz["metric_iterations"], dtype=float)
    m_val = np.asarray(npz["metric_val_ce"], dtype=float)
    m_oov = 100.0 * np.asarray(npz["metric_word_error_frac"], dtype=float)
    m_tv = 100.0 * np.asarray(npz["metric_tv_dist"], dtype=float)
    before = str(npz["sample_before"])[:36]
    after = str(npz["sample_after"])[:36]

    x0, x1 = 1160, 1980
    y0, y1 = 858, H_img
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
    ax1 = fig.add_axes([0.145, 0.44, 0.700, 0.485])

    l_tr, = ax1.plot(loss_it, loss_win, color="#4B84B4", lw=0.95, alpha=0.35, zorder=2, label="train cross-entropy / char")
    ax1.plot(m_it, m_val, color="white", lw=4.5, alpha=0.88, zorder=4)
    l_val, = ax1.plot(m_it, m_val, color="#008C5A", lw=2.6, zorder=5, label="val cross-entropy / char")
    ax1.set_title("Training: loss, word error & distribution error", pad=6)
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("cross-entropy / char")
    ax1.set_xlim(0, float(loss_it[-1]) + 10)
    ax1.set_ylim(0.15, 2.75)
    ax1.grid(True, alpha=0.25, zorder=0)

    ax2 = ax1.twinx()
    ax2.plot(m_it, m_oov, color="white", lw=4.0, alpha=0.82, zorder=5)
    l_oov, = ax2.plot(m_it, m_oov, color="#E66100", lw=2.3, ls="--", marker="o", markersize=3.2,
                      markerfacecolor="#E66100", markeredgecolor="white", markeredgewidth=0.45, zorder=6,
                      label="% chars outside vocab")
    ax2.plot(m_it, m_tv, color="white", lw=4.0, alpha=0.82, zorder=6)
    l_tv, = ax2.plot(m_it, m_tv, color="#4B3B99", lw=2.4, ls=":", marker="s", markersize=3.0,
                     markerfacecolor="#4B3B99", markeredgecolor="white", markeredgewidth=0.45, zorder=7,
                     label="TV dist. from uniform (%)")
    ax2.set_ylabel("% outside vocab / TV dist. (%)")
    ax2.set_ylim(-2.0, 104.0)
    ax2.tick_params(axis="y", labelsize=8.8)

    handles = [l_tr, l_val, l_oov, l_tv]
    leg = ax2.legend(handles, [h.get_label() for h in handles], loc="upper right",
                     frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=8.2, handlelength=2.2)
    leg.legend_handles[0].set_alpha(0.75)
    leg.legend_handles[0].set_linewidth(1.5)

    # Render clean 'Generation before vs after learning' snippet underneath
    ax_txt = fig.add_axes([0.11, 0.04, 0.84, 0.34])
    ax_txt.axis("off")
    ax_txt.text(0.0, 0.98, "Generation before vs after learning", fontsize=11.0, fontweight="bold", va="top", color="#111")
    ax_txt.text(0.0, 0.84, ", ".join(WORDS), fontsize=9.8, fontweight="bold", va="top", color="#333")
    ax_txt.text(0.0, 0.67, "Before training", fontsize=9.8, fontweight="bold", va="top", color="#111")
    ax_txt.text(0.0, 0.56, "high out-of-vocabulary rate", fontsize=8.4, va="top", color="#666")
    ax_txt.text(0.0, 0.44, before, fontsize=10.0, family="DejaVu Sans Mono", va="top", color="#C62828")
    ax_txt.text(0.0, 0.27, "After training", fontsize=9.8, fontweight="bold", va="top", color="#111")
    ax_txt.text(0.0, 0.16, "valid variable-length words across all endings", fontsize=8.4, va="top", color="#666")

    # Color each character of `after` green if in-vocab else red
    sorted_w = sorted(WORDS, key=len, reverse=True)
    valid_mask = [False] * len(after)
    i = 0
    while i < len(after):
        hit = None
        for w in sorted_w:
            if after.startswith(w, i):
                hit = w
                break
        if hit:
            for k in range(len(hit)):
                valid_mask[i + k] = True
            i += len(hit)
        else:
            i += 1
    x_pos = 0.0
    dx = 0.0255
    for ch, ok in zip(after, valid_mask):
        ax_txt.text(x_pos, 0.02, ch, fontsize=10.2, family="DejaVu Sans Mono", va="top",
                    color="#2E7D32" if ok else "#C62828", fontweight="medium")
        x_pos += dx
    ax_txt.text(0.0, -0.10, "■ in-vocabulary     ", fontsize=8.2, color="#2E7D32", va="top")
    ax_txt.text(0.26, -0.10, "■ out-of-vocabulary", fontsize=8.2, color="#C62828", va="top")
    ax_txt.set_ylim(-0.18, 1.02)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    panel_img = Image.open(buf).convert("RGB").resize((pw, ph), Image.LANCZOS)

    res = base.copy()
    res.paste(panel_img, (x0, y0))
    res.save(out, quality=95)
    print(f"Saved {out}", flush=True)


# =====================================================================
# 2. Build Figure 2 (2x2: Minimal DFA, sequential h+P, corr matrix, prefix h+P)
# =====================================================================
def build_fig2(npz):
    out = FIG_DEMO / "fig02_dfa_act_prob_corr_rich8w.jpg"
    dfa = build_minimized_vocabulary_automaton(list(WORDS))
    states = sorted(dfa.dfa.states)
    state_to_color = {s: DFA_PALETTE[i % len(DFA_PALETTE)] for i, s in enumerate(states)}

    # Gather rich teacher-forced stream for prefix condensation
    rng = np.random.default_rng(11)
    long_words = [WORDS[int(rng.integers(0, len(WORDS)))] for _ in range(450)]
    hs_all, probs_all, chars, _, lbl_all = forward_stream(npz, long_words)

    # Sequential excerpt showcasing every phenomenon (branching, nesting, different endings)
    seq_words = ["slum", "plate", "hat", "hate", "plum", "slate", "ate"]
    hs_seq, probs_seq, _, _, lbl_seq = forward_stream(npz, seq_words)

    # Prefix-condensed matrices (25 unique prefixes)
    uniq_p = sorted(set(lbl_all["prefix"]))
    groups = [np.array([t for t, x in enumerate(lbl_all["prefix"]) if x == u], dtype=int) for u in uniq_p]
    cond_h = np.vstack([hs_all[g].mean(axis=0) for g in groups])
    cond_p = np.vstack([probs_all[g].mean(axis=0) for g in groups])
    cond_dfa = [lbl_all["dfa"][g[0]] for g in groups]

    # Cluster prefixes for C and D
    p_order = leaves_list(linkage(cond_h, method="average", metric="correlation"))
    u_order = leaves_list(linkage(cond_h.T, method="average", metric="euclidean"))
    u_order_seq = leaves_list(linkage(hs_seq.T, method="average", metric="euclidean"))

    fig = plt.figure(figsize=(16.0, 14.4), facecolor="white")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.9})

    # Panel A (top-left): Minimal DFA diagram (11 states, cleanly laid out by depth)
    axA = fig.add_axes([0.03, 0.54, 0.44, 0.41])
    axA.axis("off")
    fig.text(0.018, 0.968, "A", fontsize=17, fontweight="bold", va="top")
    axA.set_title("Minimal DFA (11 states; 8 words: ate, hat, hate, late, plate, plum, slate, slum)",
                  fontsize=10.8, fontweight="bold", pad=8)

    # Group prefixes by DFA state
    st_prefs = {s: [] for s in states}
    for p, s in zip(uniq_p, cond_dfa):
        st_prefs[s].append(p)
    st_prefs[dfa.dfa.start].insert(0, "ε")

    # Hand-crafted clean planar layout by logical depth for this exact 11-state DFA
    # Find state IDs by representative prefix
    def find_st(pref):
        if pref == "ε":
            return dfa.dfa.start
        for p, s in zip(uniq_p, cond_dfa):
            if p == pref:
                return s
        return dfa.dfa.start

    coords = {
        find_st("ε"): (0.05, 0.50),
        find_st("h"): (0.24, 0.84),
        find_st("ha"): (0.45, 0.84),
        find_st("hat"): (0.67, 0.84),
        find_st("l"): (0.24, 0.56),
        find_st("p"): (0.22, 0.25),
        find_st("pl"): (0.40, 0.25),
        find_st("plu"): (0.64, 0.14),
        find_st("a"): (0.50, 0.50),
        find_st("at"): (0.71, 0.50),
        find_st("ate"): (0.91, 0.50),
    }

    # Draw transitions
    accept_set = set(dfa.dfa.finals)
    edge_labels = {}
    for (s0, ch), s1 in dfa.dfa.delta.items():
        edge_labels.setdefault((s0, s1), []).append(ch)
    for (s0, s1), chs_e in edge_labels.items():
        if s0 not in coords or s1 not in coords:
            continue
        x0, y0 = coords[s0]
        x1, y1 = coords[s1]
        rad = 0.0
        if s0 == find_st("ε") and s1 == find_st("a"):
            rad = -0.14
        elif s0 == find_st("pl") and s1 == find_st("a"):
            rad = -0.10
        elif s0 == find_st("hat") and s1 == find_st("ate"):
            rad = -0.14
        elif s0 == find_st("plu") and s1 == find_st("ate"):
            rad = 0.16
        arr = FancyArrowPatch(
            (x0, y0), (x1, y1),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>", mutation_scale=13, lw=1.35, color="#444444",
            shrinkA=23, shrinkB=23, zorder=2,
        )
        axA.add_patch(arr)
        mx = 0.5 * (x0 + x1) + (0.04 if rad < 0 else (-0.03 if rad > 0 else 0.0))
        my = 0.5 * (y0 + y1) + (0.045 if abs(y1 - y0) < 0.05 else 0.025)
        axA.text(mx, my, "/".join(sorted(chs_e)), fontsize=8.8, fontweight="bold",
                 ha="center", va="center", color="#222",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=4)

    # Draw state nodes colored to match heatmaps & PCA
    for s, (x, y) in coords.items():
        col = state_to_color[s]
        is_acc = s in accept_set
        r_outer = 0.088 if len(st_prefs[s]) >= 5 else 0.054
        axA.add_patch(Circle((x, y), r_outer, fc="white", ec=col, lw=2.6, zorder=3))
        if is_acc:
            axA.add_patch(Circle((x, y), r_outer - 0.011, fc="none", ec=col, lw=1.4, zorder=3))
        lbls = [p for p in st_prefs[s] if p != "ε"] if len(st_prefs[s]) > 1 else st_prefs[s]
        if len(lbls) > 4:
            txt = "\n".join([", ".join(lbls[:2]), ", ".join(lbls[2:5]), ", ".join(lbls[5:])])
            fs = 7.0
        elif len(lbls) > 2:
            txt = "\n".join([", ".join(lbls[:2]), ", ".join(lbls[2:])])
            fs = 8.0
        else:
            txt = "\n".join(lbls)
            fs = 8.8
        axA.text(x, y, txt, fontsize=fs, fontweight="bold" if is_acc else "medium",
                 ha="center", va="center", color="#111111", zorder=5)
    axA.set_xlim(-0.04, 1.04)
    axA.set_ylim(0.0, 1.0)

    # Panel B (top-right): Sequential h aligned directly above P(next char)
    fig.text(0.505, 0.968, "B", fontsize=17, fontweight="bold", va="top")
    axB1 = fig.add_axes([0.555, 0.695, 0.39, 0.255])
    axB2 = fig.add_axes([0.555, 0.550, 0.39, 0.132])
    imB1 = axB1.imshow(hs_seq[:, u_order_seq].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axB1.set_title("Sequential stream: slum plate hat hate plum slate ate", fontsize=10.5, fontweight="bold", pad=6)
    axB1.set_ylabel("hidden units", fontsize=9.5)
    axB1.set_xticks([])
    axB1.set_yticks([0, 24, 49])
    cbB1 = fig.colorbar(imB1, ax=axB1, cax=fig.add_axes([0.952, 0.70, 0.010, 0.24]))
    cbB1.set_label("tanh", fontsize=8.5)
    cbB1.ax.tick_params(labelsize=8)

    imB2 = axB2.imshow(probs_seq.T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    # Overlay actual next character as red dots
    c2i = {c: i for i, c in enumerate(chars)}
    for t in range(len(lbl_seq["char"]) - 1):
        nxt_idx = c2i[lbl_seq["char"][t + 1]]
        axB2.scatter([t], [nxt_idx], s=14, color="#FF3B30", edgecolors="white", linewidths=0.35, zorder=5)
    axB2.set_ylabel("P(next)", fontsize=9.5)
    axB2.set_yticks(np.arange(len(chars)))
    axB2.set_yticklabels(chars, fontsize=8.5, fontweight="bold")
    axB2.set_xticks(np.arange(len(lbl_seq["char"])))
    axB2.set_xticklabels(lbl_seq["char"], fontsize=8.5, fontweight="bold")
    for tick, st in zip(axB2.get_xticklabels(), lbl_seq["dfa"]):
        tick.set_color(state_to_color[st])
    cbB2 = fig.colorbar(imB2, ax=axB2, cax=fig.add_axes([0.952, 0.552, 0.010, 0.128]))
    cbB2.set_label("prob", fontsize=8.5)
    cbB2.ax.tick_params(labelsize=8)

    # Panel C (bottom-left): 25x25 Prefix correlation matrix
    fig.text(0.018, 0.485, "C", fontsize=17, fontweight="bold", va="top")
    axC = fig.add_axes([0.075, 0.065, 0.365, 0.385])
    C_mat = np.corrcoef(cond_h[p_order])
    imC = axC.imshow(C_mat, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axC.set_title("Prefix correlation matrix (25 prefixes, clustered)", fontsize=10.8, fontweight="bold", pad=6)
    ord_p = [uniq_p[i] for i in p_order]
    ord_st = [cond_dfa[i] for i in p_order]
    axC.set_xticks(np.arange(len(ord_p)))
    axC.set_xticklabels(ord_p, rotation=60, ha="right", fontsize=8.2, fontweight="bold")
    axC.set_yticks(np.arange(len(ord_p)))
    axC.set_yticklabels(ord_p, fontsize=8.2, fontweight="bold")
    for tk, st in zip(axC.get_xticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    for tk, st in zip(axC.get_yticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    cbC = fig.colorbar(imC, cax=fig.add_axes([0.448, 0.08, 0.010, 0.35]))
    cbC.set_label("Pearson r", fontsize=8.5)
    cbC.ax.tick_params(labelsize=8)

    # Panel D (bottom-right): Prefix-condensed clustered h aligned above P(next char)
    fig.text(0.505, 0.485, "D", fontsize=17, fontweight="bold", va="top")
    axD1 = fig.add_axes([0.555, 0.220, 0.39, 0.235])
    axD2 = fig.add_axes([0.555, 0.080, 0.39, 0.128])
    imD1 = axD1.imshow(cond_h[p_order][:, u_order].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axD1.set_title("Prefix-condensed activity & next-char predictions (25 prefixes)", fontsize=10.5, fontweight="bold", pad=6)
    axD1.set_ylabel("hidden units", fontsize=9.5)
    axD1.set_xticks([])
    axD1.set_yticks([0, 24, 49])
    cbD1 = fig.colorbar(imD1, cax=fig.add_axes([0.952, 0.222, 0.010, 0.23]))
    cbD1.set_label("tanh", fontsize=8.5)
    cbD1.ax.tick_params(labelsize=8)

    imD2 = axD2.imshow(cond_p[p_order].T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    axD2.set_ylabel("P(next)", fontsize=9.5)
    axD2.set_yticks(np.arange(len(chars)))
    axD2.set_yticklabels(chars, fontsize=8.5, fontweight="bold")
    axD2.set_xticks(np.arange(len(ord_p)))
    axD2.set_xticklabels(ord_p, rotation=60, ha="right", fontsize=8.2, fontweight="bold")
    for tk, st in zip(axD2.get_xticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    cbD2 = fig.colorbar(imD2, cax=fig.add_axes([0.952, 0.082, 0.010, 0.124]))
    cbD2.set_label("prob", fontsize=8.5)
    cbD2.ax.tick_params(labelsize=8)

    fig.savefig(out, dpi=180, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {out}", flush=True)


# =====================================================================
# 3. Build Figure 3 (A: 2x3 PCA with fliers + 5 features; B: seed-1 L2 + PCA + neurons)
# =====================================================================
def build_fig3(npz, summary):
    out = FIG_DEMO / "fig03_pca_and_decoding_rich8w.jpg"
    rng = np.random.default_rng(11)
    long_words = [WORDS[int(rng.integers(0, len(WORDS)))] for _ in range(450)]
    hs_all, _, chars, dfa, lbl_all = forward_stream(npz, long_words)

    uniq_p = sorted(set(lbl_all["prefix"]))
    groups = [np.array([t for t, x in enumerate(lbl_all["prefix"]) if x == u], dtype=int) for u in uniq_p]
    cond_h = np.vstack([hs_all[g].mean(axis=0) for g in groups])
    cond_lbl = {f: [lbl_all[f][g[0]] for g in groups] for f in FEATURES}

    pca = PCA(n_components=2).fit(cond_h)
    pts = pca.transform(cond_h)
    evr = 100.0 * pca.explained_variance_ratio_

    states = sorted(dfa.dfa.states)
    state_to_color = {s: DFA_PALETTE[i % len(DFA_PALETTE)] for i, s in enumerate(states)}

    fig = plt.figure(figsize=(15.5, 14.2), facecolor="white")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.9})

    fig.text(0.015, 0.980, "A", fontsize=17, fontweight="bold", va="top")
    fig.text(0.50, 0.976,
             f"hidden state h · PCA · 8-word vocabulary ({', '.join(WORDS)})  (condensed: {len(uniq_p)} prefixes)",
             fontsize=11.0, ha="center", va="top", color="#111")

    gsA = gridspec.GridSpec(2, 3, left=0.06, right=0.98, top=0.935, bottom=0.395, wspace=0.22, hspace=0.32)

    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
    x_pad = 0.25 * (x_max - x_min)
    y_pad = 0.25 * (y_max - y_min)
    xlim = (x_min - x_pad, x_max + x_pad)
    ylim = (y_min - y_pad, y_max + y_pad)

    # A1: Annotated prefixes with non-overlapping fliers
    axA1 = fig.add_subplot(gsA[0, 0])
    anchors_norm = np.column_stack([
        (pts[:, 0] - xlim[0]) / (xlim[1] - xlim[0]),
        (pts[:, 1] - ylim[0]) / (ylim[1] - ylim[0]),
    ])
    lbl_norm = place_flier_labels(anchors_norm, uniq_p, char_w=0.031, box_h=0.088, n_iters=600)
    lbl_xy = np.column_stack([
        xlim[0] + lbl_norm[:, 0] * (xlim[1] - xlim[0]),
        ylim[0] + lbl_norm[:, 1] * (ylim[1] - ylim[0]),
    ])
    word_set = set(WORDS)
    for i, p in enumerate(uniq_p):
        col = state_to_color[cond_lbl["dfa"][i]]
        is_w = p in word_set
        axA1.scatter(pts[i, 0], pts[i, 1], s=48 if is_w else 36, color=col, edgecolors="#222", lw=0.7, zorder=4)
        axA1.annotate(
            p, xy=(pts[i, 0], pts[i, 1]), xytext=(lbl_xy[i, 0], lbl_xy[i, 1]),
            fontsize=8.6, fontweight="bold" if is_w else "normal", color="#111",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.95, alpha=0.94),
            arrowprops=dict(arrowstyle="-", color="#8c929a", lw=0.7, shrinkA=2, shrinkB=3),
            zorder=5,
        )
    axA1.set_title("PCA · prefixes (annotated)", fontsize=10.5, fontweight="bold")
    axA1.set_xlabel(f"PC1 ({evr[0]:.1f}%)", fontsize=9.2)
    axA1.set_ylabel(f"PC2 ({evr[1]:.1f}%)", fontsize=9.2)
    axA1.set_xlim(xlim)
    axA1.set_ylim(ylim)
    axA1.grid(True, linestyle=":", alpha=0.28)
    axA1.spines["top"].set_visible(False)
    axA1.spines["right"].set_visible(False)

    # A2..A6: Colored by 5 features
    panel_specs = [
        ((0, 1), "dfa", "PCA · DFA state", FEATURE_COLORS["dfa"]),
        ((0, 2), "char", "current char", FEATURE_COLORS["char"]),
        ((1, 0), "word", "word identity", FEATURE_COLORS["word"]),
        ((1, 1), "position", "position from beginning", FEATURE_COLORS["position"]),
        ((1, 2), "position_from_end", "position from end", FEATURE_COLORS["position_from_end"]),
    ]
    for (r, c), feat, title, tcol in panel_specs:
        ax = fig.add_subplot(gsA[r, c])
        vals = cond_lbl[feat]
        if feat == "dfa":
            cols = [state_to_color[v] for v in vals]
        elif feat in ("position", "position_from_end"):
            cmap_p = plt.get_cmap("YlGnBu" if feat == "position" else "OrRd")
            vmax = max(vals)
            cols = [cmap_p(0.18 + 0.78 * (v / max(vmax, 1))) for v in vals]
        else:
            uniq_v = sorted(set(vals), key=str)
            cmap_c = plt.get_cmap("tab10")
            v2c = {v: cmap_c(i % 10) for i, v in enumerate(uniq_v)}
            cols = [v2c[v] for v in vals]
        ax.scatter(pts[:, 0], pts[:, 1], s=58, c=cols, edgecolors="#222", lw=0.65, zorder=4)
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=tcol)
        ax.set_xlabel(f"PC1 ({evr[0]:.1f}%)", fontsize=9.2)
        ax.set_ylabel(f"PC2 ({evr[1]:.1f}%)", fontsize=9.2)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.grid(True, linestyle=":", alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ================= ROW B (Seed 1): Shared legend + L2 bars + PCA + random neurons =================
    fig.text(0.015, 0.340, "B", fontsize=17, fontweight="bold", va="top")
    leg_handles = [
        Line2D([0], [0], color=FEATURE_COLORS[f], lw=2.2, label=lbl)
        for f, lbl in [
            ("char", "current char"), ("dfa", "DFA state"), ("position", "position from beginning"),
            ("position_from_end", "position from end"), ("word", "word identity"),
        ]
    ] + [Line2D([0], [0], color="#666666", lw=1.2, ls="--", label="DFA-state oracle")]
    fig.legend(handles=leg_handles, loc="center", bbox_to_anchor=(0.52, 0.326),
               ncol=6, frameon=False, fontsize=9.6, handlelength=1.8, columnspacing=1.4)

    gsB = gridspec.GridSpec(1, 3, left=0.065, right=0.980, top=0.278, bottom=0.062, wspace=0.26)
    s1 = summary["1"]
    l2 = s1["l2_sep"]
    dec1 = s1["decoding"]

    # B1: L2 distances (seed 1)
    axB1 = fig.add_subplot(gsB[0, 0])
    xs = np.arange(len(BAR_ORDER))
    bw = 0.26
    for i, f in enumerate(BAR_ORDER):
        col = FEATURE_COLORS[f]
        axB1.bar(i - bw, l2[f]["within"], width=bw, color=col, alpha=0.95, edgecolor=col, lw=0.6, zorder=3)
        axB1.bar(i, l2[f]["between"], width=bw, color=col, alpha=0.45, edgecolor=col, lw=0.6, zorder=3)
        axB1.bar(i + bw, l2[f]["shuffle"], width=bw, color=col, alpha=0.20, edgecolor=col, lw=0.7, hatch="//", zorder=3)
    bar_leg = [
        Patch(facecolor="#444444", alpha=0.95, edgecolor="#444444", label="within"),
        Patch(facecolor="#444444", alpha=0.45, edgecolor="#444444", label="between"),
        Patch(facecolor="#444444", alpha=0.20, edgecolor="#444444", hatch="//", label="shuffle within"),
    ]
    axB1.legend(handles=bar_leg, loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.6)
    axB1.set_title(f"Pairwise within / between / shuffle\n(seed 1, n={len(uniq_p)} prefixes)", fontsize=9.6, pad=5)
    axB1.set_ylabel("L2 distance (hidden state)", fontsize=9.2)
    axB1.set_xticks(xs)
    axB1.set_xticklabels([BAR_LABELS[f] for f in BAR_ORDER], rotation=32, ha="right", fontsize=8.8)
    axB1.grid(True, axis="y", alpha=0.22, zorder=0)

    # B2 & B3: top-k PCA and random neurons (seed 1, broken axis 1..20 // 50)
    ks = np.arange(1, 21)
    x_full = 23.8
    for col, (field, full_field, std_field, title, xlabel) in enumerate([
        ("by_k", "full_hidden", None, "top-k PCA (seed 1)", "# PCs  |  ★ = full (50)"),
        ("by_k_neurons", "full_hidden_neurons", "by_k_neurons_std", "random neurons (seed 1)", "# neurons  |  ★ = full (50)  |  15 draws"),
    ]):
        ax = fig.add_subplot(gsB[0, col + 1])
        for f in FEATURES:
            if f != "dfa":
                ax.axhline(dec1[f]["dfa_oracle_cc"], color=FEATURE_COLORS[f], ls="--", lw=1.1, alpha=0.75, zorder=2)
        for f in FEATURES:
            col_c = FEATURE_COLORS[f]
            fd = dec1[f]
            ch = float(fd["null_chance"])
            ym = (np.asarray(fd[field], dtype=float)[:20] - ch) / (1.0 - ch)
            if std_field is not None:
                ys = np.asarray(fd[std_field], dtype=float)[:20] / (1.0 - ch)
                ax.fill_between(ks, np.clip(ym - ys, -0.02, 1.02), np.clip(ym + ys, -0.02, 1.02),
                                color=col_c, alpha=0.18, zorder=3)
            ax.plot(ks, ym, color=col_c, lw=2.2, zorder=4)
            fm = (float(fd[full_field]) - ch) / (1.0 - ch)
            ax.plot([20, x_full], [ym[-1], fm], color=col_c, ls=":", lw=1.05, alpha=0.60, zorder=3)
            ax.scatter([x_full], [fm], marker="*", s=95, color=col_c, edgecolors="white", linewidths=0.4, zorder=6)

        ax.axvline(21.9, color="#DDDDDD", ls="-", lw=3.8, zorder=1)
        ax.text(21.9, -0.04, "//", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#555555", clip_on=False, zorder=8)
        ax.set_title(title, fontsize=10.2, pad=6)
        ax.set_xlabel(xlabel, fontsize=9.2)
        ax.set_ylabel("(accuracy − chance) / (1 − chance)", fontsize=9.0)
        ax.set_xlim(1, 25.3)
        ax.set_xticks([1, 5, 10, 15, 20, x_full])
        ax.set_xticklabels(["1", "5", "10", "15", "20", "50"])
        ax.set_ylim(-0.04, 1.06)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.22)

    fig.savefig(out, dpi=180, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {out} (PC1={evr[0]:.1f}%, PC2={evr[1]:.1f}%)", flush=True)


# =====================================================================
# 4. Build Supplementary Figure S1: Top exemplar single units for each feature
# =====================================================================
def build_fig_s1(npz):
    out = FIG_MAIN / "fig_example_units_rich8w.jpg"
    rng = np.random.default_rng(11)
    long_words = [WORDS[int(rng.integers(0, len(WORDS)))] for _ in range(450)]
    hs_all, _, _, dfa, lbl_all = forward_stream(npz, long_words)

    uniq_p = sorted(set(lbl_all["prefix"]))
    groups = [np.array([t for t, x in enumerate(lbl_all["prefix"]) if x == u], dtype=int) for u in uniq_p]
    cond_h = np.vstack([hs_all[g].mean(axis=0) for g in groups])
    cond_lbl = {f: [lbl_all[f][g[0]] for g in groups] for f in FEATURES}

    # Compute SI per unit per feature
    si_mat = {}
    for f in FEATURES:
        cats = sorted(set(cond_lbl[f]), key=str)
        means = np.vstack([cond_h[[v == c for v in cond_lbl[f]]].mean(axis=0) for c in cats])
        si_mat[f] = np.array([peak_selectivity_index(means[:, u]) for u in range(cond_h.shape[1])])

    seq_words = ["slum", "plate", "hat", "hate", "plum", "slate", "ate", "late"]
    hs_seq, _, _, _, lbl_seq = forward_stream(npz, seq_words)
    T = len(lbl_seq["char"])
    ts = np.arange(T)

    fig, axes = plt.subplots(5, 1, figsize=(13.5, 9.2), sharex=True, facecolor="white")
    fig.suptitle(f"Top exemplar single hidden units per feature (8-word lexicon: {', '.join(WORDS)}, H=50, seed 1)",
                 fontsize=11.5, fontweight="bold", y=0.98)

    order_s1 = [
        ("dfa", "DFA state"),
        ("char", "current char"),
        ("position", "position from beginning"),
        ("position_from_end", "position from end"),
        ("word", "word identity"),
    ]
    used_u = set()
    for ax, (f, name) in zip(axes, order_s1):
        rank = np.argsort(si_mat[f])[::-1]
        u = int(next(x for x in rank if int(x) not in used_u))
        used_u.add(u)
        si_v = float(si_mat[f][u])
        y = hs_seq[:, u]
        col = FEATURE_COLORS[f]
        ax.axhline(0.0, color="#CCCCCC", lw=0.8)
        ax.plot(ts, y, color=col, lw=1.8, marker="o", markersize=4.2, zorder=4)
        ax.set_ylabel(f"{name}\nh{u} (SI={si_v:.2f})", fontsize=9.2, fontweight="bold", color=col)
        ax.set_ylim(-1.12, 1.12)
        ax.set_yticks([-1, 0, 1])
        ax.grid(True, axis="x", alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xticks(ts)
    axes[-1].set_xticklabels(lbl_seq["char"], fontsize=9.2, fontweight="bold")
    axes[-1].set_xlabel("stream character (slum · plate · hat · hate · plum · slate · ate · late)", fontsize=9.8)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out, dpi=180, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def main():
    npz, summary = load_seed1()
    build_fig1c(npz)
    build_fig2(npz)
    build_fig3(npz, summary)
    build_fig_s1(npz)


if __name__ == "__main__":
    main()
