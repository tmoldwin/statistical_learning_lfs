"""Generate Figures 1C, 2, 3 (with cosine in 3B & no panel titles), and S1 for the 7-word / 23-prefix C3 lexicon:
    ['ate', 'cat', 'hat', 'plate', 'plum', 'slate', 'slum']
using experiments/seven_word_c3_demo_ns/model_seed1.npz and analysis_summary.json.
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

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from rnn.variant import act, EXP, FIGS  # noqa: E402
DATA_DIR = EXP / "seven_word_c3_demo_ns"
FIG_DEMO = FIGS / "demo"
FIG_MAIN = FIGS / "main"

from vocab_diagrams import build_minimized_vocabulary_automaton
sys.path.insert(0, str(REPO / "scripts"))
from trie_oracle import sample_labels, empirical_oracle_cc
from unit_selectivity import peak_selectivity_index

WORDS = ["ate", "cat", "hat", "plate", "plum", "slate", "slum"]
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
DFA_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def load_seed1():
    import os
    seed = int(os.environ.get("DEMO_SEED", "1"))
    npz = np.load(DATA_DIR / f"model_seed{seed}.npz", allow_pickle=True)
    sp = DATA_DIR / "analysis_summary.json"               # only used by archived decoding panels
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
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
            h = act(Wxh[:, c2i[ch]] + Whh @ h + bh)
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


def place_flier_labels(anchors: np.ndarray, texts: list[str], char_w=0.032, box_h=0.082, n_iters=650) -> np.ndarray:
    n = len(anchors)
    widths = np.array([max(2, len(t)) * char_w + 0.024 for t in texts])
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
            if dist > 0.12:
                forces[i] += 0.045 * d
            elif dist < 0.045:
                forces[i] -= 0.06 * (d / dist)
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[i, 0] - pos[j, 0]
                dy = pos[i, 1] - pos[j, 1]
                ox = 0.5 * (widths[i] + widths[j]) + 0.014 - abs(dx)
                oy = 0.5 * (heights[i] + heights[j]) + 0.014 - abs(dy)
                if ox > 0 and oy > 0:
                    if ox < oy:
                        sgn = 1.0 if dx >= 0 else -1.0
                        forces[i, 0] += 0.52 * ox * sgn
                        forces[j, 0] -= 0.52 * ox * sgn
                    else:
                        sgn = 1.0 if dy >= 0 else -1.0
                        forces[i, 1] += 0.52 * oy * sgn
                        forces[j, 1] -= 0.52 * oy * sgn
        for i in range(n):
            for j in range(n):
                dx = pos[i, 0] - anchors[j, 0]
                dy = pos[i, 1] - anchors[j, 1]
                ox = 0.5 * widths[i] + 0.025 - abs(dx)
                oy = 0.5 * heights[i] + 0.025 - abs(dy)
                if ox > 0 and oy > 0:
                    if ox < oy:
                        forces[i, 0] += 0.35 * ox * (1.0 if dx >= 0 else -1.0)
                    else:
                        forces[i, 1] += 0.35 * oy * (1.0 if dy >= 0 else -1.0)
        pos += forces
        for i in range(n):
            hw = 0.5 * widths[i] + 0.012
            hh = 0.5 * heights[i] + 0.012
            pos[i, 0] = np.clip(pos[i, 0], hw, 1.0 - hw)
            pos[i, 1] = np.clip(pos[i, 1], hh, 1.0 - hh)
    return pos


def build_fig1c(npz):
    """Render Fig 1C from npz onto the demo base image; returns the saved path."""
    src = FIG_DEMO / "fig01_dfa_rnn_learning.jpg"
    if not src.exists():
        src = REPO / "paper" / "figures" / "archive" / "demo" / src.name
    FIG_DEMO.mkdir(parents=True, exist_ok=True)
    out = FIG_DEMO / "fig01_dfa_rnn_learning_c3.jpg"
    base = Image.open(src).convert("RGB")
    W, H_img = base.size

    m_it = np.asarray(npz["metric_iterations"], dtype=float)
    m_tr = np.asarray(npz["metric_train_ce"], dtype=float)
    m_val = np.asarray(npz["metric_val_ce"], dtype=float)
    m_oov = 100.0 * np.asarray(npz["metric_word_err"], dtype=float)
    m_tv = 100.0 * np.asarray(npz["metric_tv"], dtype=float)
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
    })

    fig = plt.figure(figsize=(pw / dpi, ph / dpi), dpi=dpi, facecolor="white")
    ax1 = fig.add_axes([0.145, 0.495, 0.700, 0.465])

    l_tr, = ax1.plot(m_it, m_tr, color="#4B84B4", lw=1.1, alpha=0.40, zorder=2, label="train cross-entropy / char")
    ax1.plot(m_it, m_val, color="white", lw=4.5, alpha=0.88, zorder=4)
    l_val, = ax1.plot(m_it, m_val, color="#008C5A", lw=2.6, zorder=5, label="val cross-entropy / char")
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("cross-entropy / char")
    ax1.set_xlim(0, float(m_it[-1]) + 10)
    ax1.set_ylim(0.10, 2.55)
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
    # Legend sits in the empty mid-right region (curves are high only early in training)
    leg = ax2.legend(handles, [h.get_label() for h in handles], loc="center right", bbox_to_anchor=(0.995, 0.64),
                     frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=7.6, handlelength=2.0)
    leg.legend_handles[0].set_alpha(0.75)
    leg.legend_handles[0].set_linewidth(1.5)

    from fig_overlap_check import report_overlaps
    report_overlaps(fig)
    ax_txt = fig.add_axes([0.11, 0.04, 0.84, 0.33])
    ax_txt.axis("off")
    ax_txt.text(0.0, 0.98, "Generation before vs after learning", fontsize=11.0, fontweight="bold", va="top", color="#111")
    ax_txt.text(0.0, 0.84, ", ".join(WORDS), fontsize=10.0, fontweight="bold", va="top", color="#333")
    ax_txt.text(0.0, 0.67, "Before training", fontsize=9.8, fontweight="bold", va="top", color="#111")
    ax_txt.text(0.0, 0.56, "high out-of-vocabulary rate", fontsize=8.4, va="top", color="#666")
    ax_txt.text(0.0, 0.44, before, fontsize=10.0, family="DejaVu Sans Mono", va="top", color="#C62828")
    ax_txt.text(0.0, 0.27, "After training", fontsize=9.8, fontweight="bold", va="top", color="#111")
    ax_txt.text(0.0, 0.16, "valid words across all three endings", fontsize=8.4, va="top", color="#666")

    sorted_w = sorted(WORDS, key=len, reverse=True)
    valid_mask = [False] * len(after)
    i = 0
    while i < len(after):
        hit = next((w for w in sorted_w if after.startswith(w, i)), None)
        if hit:
            for k in range(len(hit)):
                valid_mask[i + k] = True
            i += len(hit)
        else:
            i += 1
    x_pos = 0.0
    for ch, ok in zip(after, valid_mask):
        ax_txt.text(x_pos, 0.02, ch, fontsize=10.0, family="DejaVu Sans Mono", va="top",
                    color="#2E7D32" if ok else "#C62828", fontweight="medium")
        x_pos += 0.0255
    ax_txt.text(0.0, -0.10, "■ in-vocabulary", fontsize=8.2, color="#2E7D32", va="top")
    ax_txt.text(0.36, -0.10, "■ out-of-vocabulary", fontsize=8.2, color="#C62828", va="top")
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
    return out


def build_fig2(npz):
    out = FIG_DEMO / "fig02_dfa_act_prob_corr_c3_v3.jpg"
    dfa = build_minimized_vocabulary_automaton(list(WORDS))
    states = sorted(dfa.dfa.states)
    state_to_color = {s: DFA_PALETTE[i % len(DFA_PALETTE)] for i, s in enumerate(states)}

    rng = np.random.default_rng(11)
    long_words = [WORDS[int(rng.integers(0, len(WORDS)))] for _ in range(450)]
    hs_all, probs_all, chars, _, lbl_all = forward_stream(npz, long_words)

    seq_words = ["plum", "plate", "cat", "hat", "ate", "slum", "slate"]
    hs_seq, probs_seq, _, _, lbl_seq = forward_stream(npz, seq_words)

    uniq_p = sorted(set(lbl_all["prefix"]))  # 23 prefixes!
    groups = [np.array([t for t, x in enumerate(lbl_all["prefix"]) if x == u], dtype=int) for u in uniq_p]
    cond_h = np.vstack([hs_all[g].mean(axis=0) for g in groups])
    cond_p = np.vstack([probs_all[g].mean(axis=0) for g in groups])
    cond_dfa = [lbl_all["dfa"][g[0]] for g in groups]

    p_order = leaves_list(linkage(cond_h, method="average", metric="correlation"))
    u_order = leaves_list(linkage(cond_h.T, method="average", metric="euclidean"))
    u_order_seq = leaves_list(linkage(hs_seq.T, method="average", metric="euclidean"))

    fig = plt.figure(figsize=(16.0, 14.0), facecolor="white")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.9})

    # Panel A: Color-matched Prefix Tree (Trie: 23 prefixes, top) above Minimal DFA (9 states, bottom)
    axA_top = fig.add_axes([0.025, 0.742, 0.455, 0.232])
    axA_bot = fig.add_axes([0.025, 0.518, 0.455, 0.215])
    axA_top.axis("off")
    axA_bot.axis("off")
    fig.text(0.018, 0.976, "A", fontsize=17, fontweight="bold", va="top")

    st_prefs = {s: [] for s in states}
    for p, s in zip(uniq_p, cond_dfa):
        st_prefs[s].append(p)
    st_prefs[dfa.dfa.start].insert(0, "ε")

    def find_st(pref):
        if pref == "ε":
            return dfa.dfa.start
        for p, s in zip(uniq_p, cond_dfa):
            if p == pref:
                return s
        return dfa.dfa.start

    accept_set = set(dfa.dfa.finals)

    # --- Top of Panel A: Unfolded Prefix Tree (Trie, 23 prefixes, colored by minimal DFA state) ---
    axA_top.text(0.01, 0.96, "Prefix tree (trie; 23 prefixes, colored by minimal DFA state)",
                 fontsize=9.2, fontweight="bold", color="#332288", va="top")
    trie_pos = {
        "ε":     (0.04, 0.47),
        "c":     (0.20, 0.84), "ca":  (0.39, 0.84), "cat":  (0.58, 0.84),
        "h":     (0.20, 0.69), "ha":  (0.39, 0.69), "hat":  (0.58, 0.69),
        "a":     (0.20, 0.54), "at":  (0.39, 0.54), "ate":  (0.58, 0.54),
        "p":     (0.20, 0.34), "pl":  (0.37, 0.34),
        "pla":   (0.56, 0.41), "plat":(0.75, 0.41), "plate":(0.93, 0.41),
        "plu":   (0.56, 0.28), "plum":(0.75, 0.28),
        "s":     (0.20, 0.14), "sl":  (0.37, 0.14),
        "sla":   (0.56, 0.19), "slat":(0.75, 0.19), "slate":(0.93, 0.19),
        "slu":   (0.56, 0.06), "slum":(0.75, 0.06),
    }
    trie_edges = [
        ("ε", "c"), ("c", "ca"), ("ca", "cat"),
        ("ε", "h"), ("h", "ha"), ("ha", "hat"),
        ("ε", "a"), ("a", "at"), ("at", "ate"),
        ("ε", "p"), ("p", "pl"), ("pl", "pla"), ("pla", "plat"), ("plat", "plate"),
        ("pl", "plu"), ("plu", "plum"),
        ("ε", "s"), ("s", "sl"), ("sl", "sla"), ("sla", "slat"), ("slat", "slate"),
        ("sl", "slu"), ("slu", "slum"),
    ]
    for p0, p1 in trie_edges:
        x0, y0 = trie_pos[p0]
        x1, y1 = trie_pos[p1]
        axA_top.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8.5,
            lw=1.0, color="#666666", shrinkA=11, shrinkB=11, zorder=2,
        ))
    word_set = set(WORDS)
    for p, (x, y) in trie_pos.items():
        st = find_st(p)
        col = state_to_color[st]
        is_w = p in word_set
        axA_top.text(
            x, y, p, fontsize=7.6 if len(p) <= 3 else 7.0,
            fontweight="bold" if is_w else "medium",
            ha="center", va="center", color="#111111",
            bbox=dict(boxstyle="round,pad=0.22" if not is_w else "round,pad=0.24",
                      fc="white", ec=col, lw=2.2 if is_w else 1.5),
            zorder=4,
        )
    axA_top.set_xlim(-0.02, 1.01)
    axA_top.set_ylim(-0.02, 1.01)

    # --- Bottom of Panel A: Minimal DFA (9 states, exact matching colors) ---
    axA_bot.text(0.01, 0.98, "Minimal DFA (9 states)", fontsize=9.2, fontweight="bold", color="#0072B2", va="top")
    coords = {
        find_st("ε"):   (0.06, 0.48),
        find_st("c"):   (0.28, 0.82),
        find_st("ca"):  (0.58, 0.82),
        find_st("p"):   (0.20, 0.19),
        find_st("pl"):  (0.38, 0.19),
        find_st("plu"): (0.64, 0.12),
        find_st("a"):   (0.49, 0.48),
        find_st("at"):  (0.71, 0.48),
        find_st("ate"): (0.91, 0.48),
    }

    edge_labels = {}
    for (s0, ch), s1 in dfa.dfa.delta.items():
        edge_labels.setdefault((s0, s1), []).append(ch)
    for (s0, s1), chs_e in edge_labels.items():
        if s0 not in coords or s1 not in coords:
            continue
        x0, y0 = coords[s0]
        x1, y1 = coords[s1]
        rad = -0.14 if (s0 == find_st("ca") and s1 == find_st("ate")) else (0.16 if (s0 == find_st("plu") and s1 == find_st("ate")) else 0.0)
        axA_bot.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>", mutation_scale=11, lw=1.25, color="#444444",
            shrinkA=18, shrinkB=18, zorder=2,
        ))
        mx = 0.5 * (x0 + x1) + (0.032 if rad < 0 else (-0.022 if rad > 0 else 0.0))
        my = 0.5 * (y0 + y1) + (0.055 if abs(y1 - y0) < 0.05 else 0.028)
        axA_bot.text(mx, my, "/".join(sorted(chs_e)), fontsize=8.4, fontweight="bold",
                     ha="center", va="center", color="#222",
                     bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=4)

    for s, (x, y) in coords.items():
        col = state_to_color[s]
        is_acc = s in accept_set
        lbls = [p for p in st_prefs[s] if p != "ε"] if len(st_prefs[s]) > 1 else st_prefs[s]
        if len(lbls) >= 5:
            txt = "\n".join([", ".join(lbls[:2]), ", ".join(lbls[2:5]), ", ".join(lbls[5:])])
            fs = 6.9
        elif len(lbls) >= 3:
            txt = "\n".join(lbls)
            fs = 7.5
        else:
            txt = "\n".join(lbls)
            fs = 8.2
        axA_bot.text(
            x, y, txt, fontsize=fs, fontweight="bold" if is_acc else "medium",
            ha="center", va="center", color="#111111",
            bbox=dict(boxstyle="round,pad=0.32" if is_acc else "circle,pad=0.28",
                      fc="white", ec=col, lw=2.6 if is_acc else 2.2),
            zorder=5,
        )
    axA_bot.set_xlim(-0.02, 1.02)
    axA_bot.set_ylim(-0.04, 1.04)

    # Panel B: Sequential h + P(next) (no panel title)
    fig.text(0.505, 0.968, "B", fontsize=17, fontweight="bold", va="top")
    axB1 = fig.add_axes([0.555, 0.700, 0.39, 0.258])
    axB2 = fig.add_axes([0.555, 0.552, 0.39, 0.134])
    imB1 = axB1.imshow(hs_seq[:, u_order_seq].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axB1.set_ylabel("hidden units", fontsize=9.5)
    axB1.set_xticks([])
    axB1.set_yticks([0, 24, 49])
    cbB1 = fig.colorbar(imB1, cax=fig.add_axes([0.952, 0.704, 0.010, 0.245]))
    cbB1.set_label("tanh", fontsize=8.5)
    cbB1.ax.tick_params(labelsize=8)

    imB2 = axB2.imshow(probs_seq.T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    c2i = {c: i for i, c in enumerate(chars)}
    for t in range(len(lbl_seq["char"]) - 1):
        axB2.scatter([t], [c2i[lbl_seq["char"][t + 1]]], s=14, color="#FF3B30", edgecolors="white", linewidths=0.35, zorder=5)
    axB2.set_ylabel("P(next)", fontsize=9.5)
    axB2.set_yticks(np.arange(len(chars)))
    axB2.set_yticklabels(chars, fontsize=8.6, fontweight="bold")
    axB2.set_xticks(np.arange(len(lbl_seq["char"])))
    axB2.set_xticklabels(lbl_seq["char"], fontsize=8.5, fontweight="bold")
    for tick, st in zip(axB2.get_xticklabels(), lbl_seq["dfa"]):
        tick.set_color(state_to_color[st])
    cbB2 = fig.colorbar(imB2, cax=fig.add_axes([0.952, 0.554, 0.010, 0.130]))
    cbB2.set_label("prob", fontsize=8.5)
    cbB2.ax.tick_params(labelsize=8)

    ord_p = [uniq_p[i] for i in p_order]
    ord_st = [cond_dfa[i] for i in p_order]

    # Panel C (bottom-left): 23-prefix condensed h + P(next) (no panel title)
    fig.text(0.018, 0.485, "C", fontsize=17, fontweight="bold", va="top")
    axC1 = fig.add_axes([0.070, 0.222, 0.375, 0.242])
    axC2 = fig.add_axes([0.070, 0.078, 0.375, 0.132])
    imC1 = axC1.imshow(cond_h[p_order][:, u_order].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axC1.set_ylabel("hidden units", fontsize=9.5)
    axC1.set_xticks([])
    axC1.set_yticks([0, 24, 49])
    cbC1 = fig.colorbar(imC1, cax=fig.add_axes([0.452, 0.224, 0.010, 0.236]))
    cbC1.set_label("tanh", fontsize=8.5)
    cbC1.ax.tick_params(labelsize=8)

    imC2 = axC2.imshow(cond_p[p_order].T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    axC2.set_ylabel("P(next)", fontsize=9.5)
    axC2.set_yticks(np.arange(len(chars)))
    axC2.set_yticklabels(chars, fontsize=8.6, fontweight="bold")
    axC2.set_xticks(np.arange(len(ord_p)))
    axC2.set_xticklabels(ord_p, rotation=45, ha="right", fontsize=8.8, fontweight="bold")
    for tk, st in zip(axC2.get_xticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    cbC2 = fig.colorbar(imC2, cax=fig.add_axes([0.452, 0.080, 0.010, 0.128]))
    cbC2.set_label("prob", fontsize=8.5)
    cbC2.ax.tick_params(labelsize=8)

    # Panel D (bottom-right): 23x23 Prefix correlation matrix (no panel title)
    fig.text(0.505, 0.485, "D", fontsize=17, fontweight="bold", va="top")
    axD = fig.add_axes([0.560, 0.072, 0.365, 0.390])
    C_mat = np.corrcoef(cond_h[p_order])
    imD = axD.imshow(C_mat, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axD.set_xticks(np.arange(len(ord_p)))
    axD.set_xticklabels(ord_p, rotation=45, ha="right", fontsize=8.8, fontweight="bold")
    axD.set_yticks(np.arange(len(ord_p)))
    axD.set_yticklabels(ord_p, fontsize=8.8, fontweight="bold")
    for tk, st in zip(axD.get_xticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    for tk, st in zip(axD.get_yticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    cbD = fig.colorbar(imD, cax=fig.add_axes([0.933, 0.085, 0.010, 0.36]))
    cbD.set_label("Pearson r", fontsize=8.5)
    cbD.ax.tick_params(labelsize=8)

    fig.savefig(out, dpi=180, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def build_fig3(npz, summary):
    out = FIG_DEMO / "fig03_pca_and_decoding_c3_v3.jpg"
    rng = np.random.default_rng(11)
    long_words = [WORDS[int(rng.integers(0, len(WORDS)))] for _ in range(450)]
    hs_all, _, chars, dfa, lbl_all = forward_stream(npz, long_words)

    uniq_p = sorted(set(lbl_all["prefix"]))  # 23 prefixes!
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

    gsA = gridspec.GridSpec(2, 3, left=0.06, right=0.98, top=0.955, bottom=0.395, wspace=0.22, hspace=0.32)
    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
    xlim = (x_min - 0.25 * (x_max - x_min), x_max + 0.25 * (x_max - x_min))
    ylim = (y_min - 0.25 * (y_max - y_min), y_max + 0.25 * (y_max - y_min))

    axA1 = fig.add_subplot(gsA[0, 0])
    anchors_norm = np.column_stack([
        (pts[:, 0] - xlim[0]) / (xlim[1] - xlim[0]),
        (pts[:, 1] - ylim[0]) / (ylim[1] - ylim[0]),
    ])
    lbl_norm = place_flier_labels(anchors_norm, uniq_p, char_w=0.032, box_h=0.082, n_iters=650)
    lbl_xy = np.column_stack([
        xlim[0] + lbl_norm[:, 0] * (xlim[1] - xlim[0]),
        ylim[0] + lbl_norm[:, 1] * (ylim[1] - ylim[0]),
    ])
    word_set = set(WORDS)
    for i, p in enumerate(uniq_p):
        col = state_to_color[cond_lbl["dfa"][i]]
        is_w = p in word_set
        axA1.scatter(pts[i, 0], pts[i, 1], s=54 if is_w else 40, color=col, edgecolors="#222", lw=0.75, zorder=4)
        axA1.annotate(
            p, xy=(pts[i, 0], pts[i, 1]), xytext=(lbl_xy[i, 0], lbl_xy[i, 1]),
            fontsize=9.2, fontweight="bold" if is_w else "normal", color="#111",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.95, alpha=0.94),
            arrowprops=dict(arrowstyle="-", color="#8c929a", lw=0.7, shrinkA=2, shrinkB=3),
            zorder=5,
        )
    axA1.set_title("prefixes (annotated)", fontsize=10.2, fontweight="bold")
    axA1.set_xlabel(f"PC1 ({evr[0]:.1f}%)", fontsize=9.2)
    axA1.set_ylabel(f"PC2 ({evr[1]:.1f}%)", fontsize=9.2)
    axA1.set_xlim(xlim)
    axA1.set_ylim(ylim)
    axA1.grid(True, linestyle=":", alpha=0.28)
    axA1.spines["top"].set_visible(False)
    axA1.spines["right"].set_visible(False)

    for (r, c), feat, title, tcol in [
        ((0, 1), "dfa", "DFA state", FEATURE_COLORS["dfa"]),
        ((0, 2), "char", "current char", FEATURE_COLORS["char"]),
        ((1, 0), "word", "word identity", FEATURE_COLORS["word"]),
        ((1, 1), "position", "position from beginning", FEATURE_COLORS["position"]),
        ((1, 2), "position_from_end", "position from end", FEATURE_COLORS["position_from_end"]),
    ]:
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
        ax.scatter(pts[:, 0], pts[:, 1], s=62, c=cols, edgecolors="#222", lw=0.7, zorder=4)
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=tcol)
        ax.set_xlabel(f"PC1 ({evr[0]:.1f}%)", fontsize=9.2)
        ax.set_ylabel(f"PC2 ({evr[1]:.1f}%)", fontsize=9.2)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.grid(True, linestyle=":", alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    DEC_FEATURES = ("char", "dfa", "position", "position_from_end", "word", "prefix")
    DEC_COLORS = {**FEATURE_COLORS, "prefix": "#332288"}

    fig.text(0.015, 0.340, "B", fontsize=17, fontweight="bold", va="top")
    leg_handles = [
        Line2D([0], [0], color=DEC_COLORS[f], lw=2.2, label=lbl)
        for f, lbl in [
            ("char", "current char"), ("dfa", "DFA state"), ("position", "position from beginning"),
            ("position_from_end", "position from end"), ("word", "word identity"), ("prefix", "prefix (trie state)"),
        ]
    ] + [Line2D([0], [0], color="#666666", lw=1.2, ls="--", label="trie oracle")]
    fig.legend(handles=leg_handles, loc="center", bbox_to_anchor=(0.52, 0.326),
               ncol=7, frameon=False, fontsize=8.8, handlelength=1.6, columnspacing=1.1)

    # Panel B: NO panel titles; Panel B1 = 6-feature single-timestep cosine similarity
    # (prefix = same trie node repeats; DFA/char/pos/word = same feature across DISTINCT prefixes)
    gsB = gridspec.GridSpec(1, 3, left=0.065, right=0.980, top=0.295, bottom=0.062, wspace=0.26)
    s1 = summary["1"]
    dec1 = s1["decoding"]
    # Trie (prefix) oracle on the decoders' own sample (train_demo_c3.evaluate_seed_metrics:
    # rng seed 42, burn 200, first 600 of 2000 steps). Equals 1 for char/DFA/position/prefix.
    _lab = sample_labels(list(WORDS), n_steps=2000, burn=200, seed=42, dfa_obj=dfa)
    _lab = {f: v[:600] for f, v in _lab.items()}
    trie_oc = {f: empirical_oracle_cc(_lab["prefix"], _lab[f]) for f in _lab}

    hs_t = hs_all[:600]
    u_t = hs_t / (np.linalg.norm(hs_t, axis=1, keepdims=True) + 1e-12)
    C_t = u_t @ u_t.T
    iu_t, ju_t = np.triu_indices(len(hs_t), k=1)
    pref_arr = np.array(lbl_all["prefix"][:600])
    same_p_mask = (pref_arr[iu_t] == pref_arr[ju_t])
    rng_sh = np.random.default_rng(0)

    BAR6_ORDER = ("prefix", "dfa", "char", "position", "position_from_end", "word")
    BAR6_LABELS = {
        "prefix": "prefix\n(trie)", "dfa": "DFA\n(diff pref)", "char": "char",
        "position": "pos begin", "position_from_end": "pos end", "word": "word",
    }

    axB1 = fig.add_subplot(gsB[0, 0])
    xs = np.arange(len(BAR6_ORDER))
    bw = 0.25
    for i, f in enumerate(BAR6_ORDER):
        col = DEC_COLORS[f]
        arr = np.array(lbl_all[f][:600])
        same = (arr[iu_t] == arr[ju_t])
        w_mask = same if f == "prefix" else (same & (~same_p_mask))
        b_mask = ~same
        w_val = float(C_t[iu_t[w_mask], ju_t[w_mask]].mean())
        b_val = float(C_t[iu_t[b_mask], ju_t[b_mask]].mean())
        sh_vals = []
        for _ in range(30):
            perm = rng_sh.permutation(arr)
            sm_p = (perm[iu_t] == perm[ju_t])
            sh_vals.append(float(C_t[iu_t[sm_p], ju_t[sm_p]].mean()))
        s_val = float(np.mean(sh_vals))
        axB1.bar(i - bw, w_val, width=bw, color=col, alpha=0.95, edgecolor=col, lw=0.6, zorder=3)
        axB1.bar(i, b_val, width=bw, color=col, alpha=0.45, edgecolor=col, lw=0.6, zorder=3)
        axB1.bar(i + bw, s_val, width=bw, color=col, alpha=0.20, edgecolor=col, lw=0.7, hatch="//", zorder=3)
    axB1.axhline(0.0, color="#666666", lw=0.8, zorder=2)
    bar_leg = [
        Patch(facecolor="#444444", alpha=0.95, edgecolor="#444444", label="within"),
        Patch(facecolor="#444444", alpha=0.45, edgecolor="#444444", label="between"),
        Patch(facecolor="#444444", alpha=0.20, edgecolor="#444444", hatch="//", label="shuffle within"),
    ]
    axB1.legend(handles=bar_leg, loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.4)
    axB1.set_ylabel("Cosine similarity", fontsize=9.2)
    axB1.set_xticks(xs)
    axB1.set_xticklabels([BAR6_LABELS[f] for f in BAR6_ORDER], rotation=28, ha="right", fontsize=8.2)
    axB1.set_ylim(-0.18, 1.05)
    axB1.grid(True, axis="y", alpha=0.22, zorder=0)

    ks = np.arange(1, 21)
    x_full = 23.8
    for col, (field, full_field, std_field, xlabel) in enumerate([
        ("by_k", "full_hidden", None, "# PCs  |  ★ = full (50)"),
        ("by_k_neurons", "full_hidden_neurons", "by_k_neurons_std", "# neurons  |  ★ = full (50)  |  15 draws"),
    ]):
        ax = fig.add_subplot(gsB[0, col + 1])
        for f in DEC_FEATURES:
            if f in dec1 and trie_oc[f] < 0.999:
                ax.axhline(trie_oc[f], color=DEC_COLORS[f], ls="--", lw=1.1, alpha=0.75, zorder=2)
        for f in DEC_FEATURES:
            if f not in dec1:
                continue
            col_c = DEC_COLORS[f]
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


def build_fig_s1(npz):
    from scipy.stats import gaussian_kde

    out = FIG_DEMO / "fig_example_units_c3_v3.jpg"
    rng = np.random.default_rng(11)
    long_words = [WORDS[int(rng.integers(0, len(WORDS)))] for _ in range(450)]
    hs_all, _, chars, dfa, lbl_all = forward_stream(npz, long_words)

    # Compute SI across all 6 C3 seeds for Panel B (300 units total) + seed 1 for Panel A
    all_seeds = [1, 2, 3, 5, 7, 8]
    si_pooled = {f: [] for f in FEATURES}
    si_seed1 = {}
    for s in all_seeds:
        npz_s = np.load(DATA_DIR / f"model_seed{s}.npz", allow_pickle=True)
        hs_s, _, _, _, lbl_s = forward_stream(npz_s, long_words)
        uniq_ps = sorted(set(lbl_s["prefix"]))
        grps = [np.array([t for t, x in enumerate(lbl_s["prefix"]) if x == u], dtype=int) for u in uniq_ps]
        ch_s = np.vstack([hs_s[g].mean(axis=0) for g in grps])
        cl_s = {f: [lbl_s[f][g[0]] for g in grps] for f in FEATURES}
        for f in FEATURES:
            cats = sorted(set(cl_s[f]), key=str)
            means = np.vstack([ch_s[[v == c for v in cl_s[f]]].mean(axis=0) for c in cats])
            sis = np.array([peak_selectivity_index(means[:, u]) for u in range(ch_s.shape[1])], dtype=float)
            si_pooled[f].append(sis)
            if s == 1:
                si_seed1[f] = sis

    # Seed 1 sequence for Panel A lollipops
    seq_words = ["plum", "plate", "cat", "hat", "ate", "slum", "slate"]
    hs_seq, _, _, _, lbl_seq = forward_stream(npz, seq_words)
    T = len(lbl_seq["char"])
    ts = np.arange(T)

    # Build consistent category color maps matching Figure 3A
    states = sorted(dfa.dfa.states)
    dfa_c = {s: DFA_PALETTE[i % len(DFA_PALETTE)] for i, s in enumerate(states)}
    dfa_short = {s: f"s{i+1}" for i, s in enumerate(states)}

    def cat_palette(feat, vals_all):
        uniq_v = sorted(set(vals_all), key=lambda x: (int(x) if isinstance(x, (int, np.integer)) else str(x)))
        if feat == "dfa":
            return uniq_v, {v: dfa_c[v] for v in uniq_v}, [dfa_short[v] for v in uniq_v]
        elif feat == "position":
            cmap_p = plt.get_cmap("YlGnBu")
            vmax = max(uniq_v)
            return uniq_v, {v: cmap_p(0.18 + 0.78 * (v / max(vmax, 1))) for v in uniq_v}, [str(v) for v in uniq_v]
        elif feat == "position_from_end":
            uniq_rev = list(reversed(uniq_v))
            cmap_p = plt.get_cmap("OrRd")
            vmax = max(uniq_v)
            return uniq_rev, {v: cmap_p(0.18 + 0.78 * (v / max(vmax, 1))) for v in uniq_rev}, [str(v) for v in uniq_rev]
        else:
            cmap_c = plt.get_cmap("tab10")
            return uniq_v, {v: cmap_c(i % 10) for i, v in enumerate(uniq_v)}, [str(v) for v in uniq_v]

    fig = plt.figure(figsize=(13.6, 12.2), facecolor="white")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.9})

    gs_top = gridspec.GridSpec(5, 2, width_ratios=[1.55, 1.0], left=0.095, right=0.975, top=0.965, bottom=0.285, wspace=0.18, hspace=0.44)
    gs_bot = gridspec.GridSpec(1, 1, left=0.095, right=0.975, top=0.205, bottom=0.060)

    fig.text(0.015, 0.985, "A", fontsize=16, fontweight="bold", va="top")
    fig.text(0.015, 0.228, "B", fontsize=16, fontweight="bold", va="top")

    used_u = set()
    picked = []
    row_specs = [
        ("dfa", "DFA"),
        ("char", "char"),
        ("position", "pos→"),
        ("position_from_end", "←pos"),
        ("word", "word"),
    ]
    for r_idx, (f, short_name) in enumerate(row_specs):
        rank = np.argsort(si_seed1[f])[::-1]
        u = int(next(x for x in rank if int(x) not in used_u))
        used_u.add(u)
        si_v = float(si_seed1[f][u])
        picked.append((f, u, si_v))
        fcol = FEATURE_COLORS[f]

        cats, c_map, cat_lbls = cat_palette(f, lbl_all[f])

        # Left: category-colored lollipop trace
        axL = fig.add_subplot(gs_top[r_idx, 0])
        axL.axhline(0.0, color="#CCCCCC", lw=0.8, zorder=1)
        for t in range(T):
            v = hs_seq[t, u]
            cc = c_map[lbl_seq[f][t]]
            axL.plot([t, t], [0.0, v], color=cc, lw=1.6, zorder=2)
            axL.scatter([t], [v], s=32, color=cc, edgecolors="#222222", linewidths=0.45, zorder=3)
        axL.set_xlim(-0.7, T - 0.3)
        axL.set_ylim(-1.14, 1.14)
        axL.set_yticks([-1, 0, 1])
        axL.set_xticks(ts)
        axL.set_xticklabels(lbl_seq["char"], fontsize=8.4, fontweight="bold")
        axL.set_ylabel(f"{short_name}\nh{u} (SI={si_v:.2f})", fontsize=9.0, fontweight="bold", color=fcol)
        axL.grid(True, axis="y", alpha=0.22, zorder=0)
        axL.spines["top"].set_visible(False)
        axL.spines["right"].set_visible(False)

        # Right: category mean +/- s.d. bars (computed across the full 450-word stream)
        axR = fig.add_subplot(gs_top[r_idx, 1])
        axR.axhline(0.0, color="#CCCCCC", lw=0.8, zorder=1)
        xs = np.arange(len(cats))
        means, sds, bcols = [], [], []
        for c in cats:
            idx = [t for t, x in enumerate(lbl_all[f]) if x == c]
            vals = hs_all[idx, u]
            means.append(float(np.mean(vals)))
            sds.append(float(np.std(vals)))
            bcols.append(c_map[c])
        axR.bar(xs, means, yerr=sds, width=0.72, color=bcols, edgecolor="#222222", linewidth=0.5,
                error_kw=dict(ecolor="#222222", elinewidth=0.9, capsize=2.0), zorder=3)
        axR.set_xticks(xs)
        rot = 25 if f == "word" else 0
        axR.set_xticklabels(cat_lbls, fontsize=8.4, rotation=rot, ha="right" if rot else "center")
        axR.set_ylim(-1.14, 1.14)
        axR.set_yticks([-1, 0, 1])
        axR.set_ylabel("mean ± s.d.", fontsize=8.2, color="#444444")
        axR.grid(True, axis="y", alpha=0.22, zorder=0)
        axR.spines["top"].set_visible(False)
        axR.spines["right"].set_visible(False)

    # Panel B: Overall single-unit SI distribution across all 6 C3 seeds (300 units)
    axB = fig.add_subplot(gs_bot[0, 0])
    x_grid = np.linspace(0.0, 1.0, 300)
    feat_order = ("dfa", "char", "position", "position_from_end", "word")
    feat_names = {
        "dfa": "DFA state", "char": "current char",
        "position": "position from beginning", "position_from_end": "position from end",
        "word": "word identity",
    }
    for f in feat_order:
        vals = np.concatenate(si_pooled[f])
        vals = vals[np.isfinite(vals) & (vals > 0)]
        col = FEATURE_COLORS[f]
        kde = gaussian_kde(vals, bw_method=0.28)
        y = kde(x_grid)
        axB.plot(x_grid, y, color=col, lw=2.3, label=f"{feat_names[f]} (mean {vals.mean():.2f})", zorder=3)
        axB.axvline(float(vals.mean()), color=col, ls="--", lw=1.2, alpha=0.75, zorder=2)
    axB.set_xlim(0.0, 1.0)
    axB.set_ylim(bottom=0.0)
    axB.set_xlabel("single-unit selectivity index (SI; pooled across 6 seeds, 300 units)", fontsize=9.6)
    axB.set_ylabel("density", fontsize=9.6)
    axB.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.8, ncol=2)
    axB.grid(True, alpha=0.22)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)

    fig.savefig(out, dpi=180, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {out} | units={picked}", flush=True)


def main():
    npz, summary = load_seed1()
    build_fig1c(npz)
    build_fig2(npz)
    build_fig3(npz, summary)
    build_fig_s1(npz)
    print("ALL C3 DEMO FIGURES BUILT!", flush=True)


if __name__ == "__main__":
    main()
