"""Generate unified Figure 1 (v3) and full-width stacked Figure 2 (v5) for the 7-word diagnostic lexicon.

Figure 1 (v3):
  Top (A):     7-word Prefix tree (trie; 23 prefixes, left) + Minimal DFA (9 states, right) -- no other demos!
  Bottom-left (B):  Elman RNN + BPTT diagram (preserved cleanly from fig01_dfa_rnn_learning_c3_v2.jpg)
  Bottom-right (C): 7-word learning curve + before/after generation (preserved cleanly from fig01_dfa_rnn_learning_c3_v2.jpg)

Figure 2 (v5):
  Top (A, full width):    Sequential stream hidden activations + P(next)
  Bottom (B, full width): Prefix-condensed hidden activations + P(next) (23 prefixes)
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_demo_c3_figs as g3  # noqa: E402
import generate_fig2_fig3_clean as g23  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402

_DEMO_SRC = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning_c3_v2.jpg"
_ARCH_SRC = REPO / "paper" / "figures" / "archive" / "demo" / "fig01_dfa_rnn_learning_c3_v2.jpg"
SRC_FIG1 = _DEMO_SRC if _DEMO_SRC.exists() else _ARCH_SRC
OUT_FIG1 = REPO / "paper" / "figures" / "demo" / "fig01_dfa_rnn_learning_c3_v3.jpg"
OUT_FIG2 = REPO / "paper" / "figures" / "demo" / "fig02_dfa_act_prob_c3_v5.jpg"
COL_DFA = "#0072B2"
COL_TRIE = "#7B3294"
COL_LOOK = "#238443"
K_COLS_U = {0: "#A6D96A", 1: "#66BD63", 2: "#238443", 3: "#2B8CBE", 4: "#084081"}


def _automaton_data() -> dict:
    words = list(g3.WORDS)
    dfa = build_minimized_vocabulary_automaton(words)
    states = sorted(dfa.dfa.states)
    state_to_color = {s: g3.DFA_PALETTE[i % len(g3.DFA_PALETTE)] for i, s in enumerate(states)}
    uniq_p = sorted({w[: i + 1] for w in words for i in range(len(w))})
    cond_dfa = []
    for p in uniq_p:
        st = dfa.dfa.start
        for ch in p:
            st = dfa.dfa.transition(st, ch)
        cond_dfa.append(st)
    return {
        "dfa": dfa,
        "states": states,
        "state_to_color": state_to_color,
        "uniq_p": uniq_p,
        "cond_dfa": cond_dfa,
    }


def render_top_row_fig1(D: dict | None = None, width_px: int = 2000, height_px: int = 960, dpi: int = 200) -> Image.Image:
    """Render Panel A showing all 3 hypotheses:
    (1) k-letter lookback buffer (monochrome, no word boundaries) on top,
    (2) lookback reset at word boundaries -> current-word prefix / trie (bottom left), and
    (3) color-matched minimal DFA merging equivalent prefixes (bottom right).
    """
    if D is None:
        D = _automaton_data()
    dfa = D["dfa"]
    states = D["states"]
    state_to_color = D["state_to_color"]
    uniq_p, cond_dfa = D["uniq_p"], D["cond_dfa"]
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
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="white")

    fig.text(0.014, 0.975, "A", fontsize=19.0, fontweight="bold", va="top")

    # ---- Top strip: (1) k-letter lookback buffer (simple monochrome, no word boundaries) ----
    axT = fig.add_axes([0.045, 0.715, 0.935, 0.265])
    axT.axis("off")
    axT.set_xlim(0.0, 1.0)
    axT.set_ylim(0.0, 1.0)
    axT.text(0.0, 0.96, "(1) k-letter lookback buffer (last k characters, no word boundaries)",
             fontsize=12.4, fontweight="bold", color="#1F2937", va="top")

    stream = list("catplumplateha")
    t_cur = 8  # 'l' in 'plate'
    x0_s, dx_s = 0.082, 0.064
    tile_w, tile_h = 0.048, 0.28
    y_tile = 0.33

    xs_c = [x0_s + i * dx_s for i in range(len(stream))]
    axT.text(xs_c[0] - 0.048, y_tile + tile_h / 2, "…", fontsize=14, color="#6B7280", ha="center", va="center")
    axT.text(xs_c[-1] + 0.048, y_tile + tile_h / 2, "…", fontsize=14, color="#6B7280", ha="center", va="center")

    for i, ch in enumerate(stream):
        xc = xs_c[i]
        lag = t_cur - i
        if lag == 0:
            fc, ec, lw, tc = "#D1D5DB", "#111827", 2.0, "#111827"
        elif 1 <= lag <= 4:
            fc, ec, lw, tc = "#E5E7EB", "#374151", 1.5, "#111827"
        else:
            fc, ec, lw, tc = "#F9FAFB", "#D1D5DB", 1.0, "#6B7280"
        box = FancyBboxPatch(
            (xc - tile_w / 2, y_tile), tile_w, tile_h,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        axT.add_patch(box)
        axT.text(xc, y_tile + tile_h / 2, ch, fontsize=12.5,
                 fontweight="bold" if 0 <= lag <= 4 else "medium",
                 color=tc, ha="center", va="center", zorder=4)

        if 0 <= lag <= 4:
            lbl = "t" if lag == 0 else f"t−{lag}"
            axT.text(xc, y_tile + tile_h + 0.045, lbl, fontsize=9.6,
                     fontweight="bold" if lag == 0 else "medium",
                     color="#111827" if lag == 0 else "#374151", ha="center", va="bottom", zorder=4)

    xl_k = xs_c[t_cur - 4] - tile_w * 0.45
    xr_k = xs_c[t_cur] + tile_w * 0.45
    axT.plot([xl_k, xl_k, xr_k, xr_k], [0.27, 0.20, 0.20, 0.27], color="#374151", lw=1.4, zorder=3)
    axT.text(0.5 * (xl_k + xr_k), 0.04, "last k characters retained (e.g., k = 4)", fontsize=9.8,
             fontweight="bold", color="#374151", ha="center", va="bottom")

    # Subtle horizontal divider between (1) and (2)/(3)
    fig.add_artist(plt.Line2D([0.032, 0.980], [0.695, 0.695], color="#E5E7EB", lw=1.2, transform=fig.transFigure))

    # ---- Bottom-left: (2) Current-word prefix / trie (lookback reset at boundaries) ----
    axL = fig.add_axes([0.032, 0.02, 0.455, 0.655])
    axL.axis("off")
    axL.text(0.01, 0.985, "(2) Current-word prefix / trie (reset at boundaries)",
             fontsize=11.2, fontweight="bold", color=COL_TRIE, va="top")

    # Mini-stream showing boundary reset: ... p l u m | p l a t e ...
    mini_stream = list("plumplate")
    dx_m, tile_wm, tile_hm, y_m = 0.051, 0.041, 0.072, 0.780
    xs_m = [0.062 + i * dx_m + (0.022 if i >= 4 else 0.0) for i in range(len(mini_stream))]
    axL.text(xs_m[0] - 0.042, y_m + tile_hm / 2, "…", fontsize=11, color="#9CA3AF", ha="center", va="center")
    axL.text(xs_m[-1] + 0.042, y_m + tile_hm / 2, "…", fontsize=11, color="#9CA3AF", ha="center", va="center")
    for i, ch in enumerate(mini_stream):
        xm = xs_m[i]
        if i < 4:
            fc, ec, lw, tc = "#F3F4F6", "#D1D5DB", 0.9, "#9CA3AF"
        elif i <= 5:
            fc, ec, lw, tc = "#F3E8FF", COL_TRIE, 1.6, "#111827"
        else:
            fc, ec, lw, tc = "#F9FAFB", "#D1D5DB", 0.9, "#6B7280"
        axL.add_patch(FancyBboxPatch(
            (xm - tile_wm / 2, y_m), tile_wm, tile_hm,
            boxstyle="round,pad=0.002,rounding_size=0.008",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        ))
        axL.text(xm, y_m + tile_hm / 2, ch, fontsize=9.6,
                 fontweight="bold" if 4 <= i <= 5 else "medium",
                 color=tc, ha="center", va="center", zorder=4)
    xb_m = 0.5 * (xs_m[3] + xs_m[4])
    axL.plot([xb_m, xb_m], [y_m - 0.018, y_m + tile_hm + 0.018], color="#6B7280", ls="--", lw=1.3, zorder=2)
    axL.text(xb_m, y_m + tile_hm + 0.024, "boundary", fontsize=7.8, color="#4B5563", ha="center", va="bottom")
    axL.text(xs_m[-1] + 0.072, y_m + tile_hm / 2, '→ prefix "pl"', fontsize=9.4,
             fontweight="bold", color=COL_TRIE, ha="left", va="center")

    trie_pos = {
        "ε":     (0.05, 0.365),
        "c":     (0.21, 0.680), "ca":  (0.41, 0.680), "cat":  (0.61, 0.680),
        "h":     (0.21, 0.565), "ha":  (0.41, 0.565), "hat":  (0.61, 0.565),
        "a":     (0.21, 0.450), "at":  (0.41, 0.450), "ate":  (0.61, 0.450),
        "p":     (0.21, 0.285), "pl":  (0.38, 0.285),
        "pla":   (0.57, 0.335), "plat":(0.76, 0.335), "plate":(0.94, 0.335),
        "plu":   (0.57, 0.230), "plum":(0.76, 0.230),
        "s":     (0.21, 0.095), "sl":  (0.38, 0.095),
        "sla":   (0.57, 0.145), "slat":(0.76, 0.145), "slate":(0.94, 0.145),
        "slu":   (0.57, 0.045), "slum":(0.76, 0.045),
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
        axL.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10.5,
            lw=1.3, color="#666666", shrinkA=13, shrinkB=13, zorder=2,
        ))
    word_set = set(g23.g3.WORDS)
    for p, (x, y) in trie_pos.items():
        col = state_to_color[find_st(p)]
        is_w = p in word_set
        axL.text(
            x, y, p, fontsize=9.4 if len(p) <= 3 else 8.6,
            fontweight="bold" if is_w else "medium",
            ha="center", va="center", color="#111111",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=col, lw=2.2 if is_w else 1.6),
            zorder=4,
        )
    axL.set_xlim(-0.02, 1.02); axL.set_ylim(-0.02, 1.02)

    # ---- Bottom-right: (3) Minimal DFA (9 states) ----
    axR = fig.add_axes([0.515, 0.02, 0.465, 0.655])
    axR.axis("off")
    axR.text(0.01, 0.98, "(3) Minimal DFA (9 states, color-matched)",
             fontsize=11.6, fontweight="bold", color=COL_DFA, va="top")
    axR.text(0.01, 0.895, "merges prefixes with identical continuations (e.g., pl & sl)",
             fontsize=9.2, color="#4B5563", va="top")

    coords = {
        find_st("ε"):   (0.06, 0.41),
        find_st("c"):   (0.28, 0.70),
        find_st("ca"):  (0.57, 0.70),
        find_st("p"):   (0.20, 0.14),
        find_st("pl"):  (0.39, 0.14),
        find_st("plu"): (0.64, 0.09),
        find_st("a"):   (0.49, 0.41),
        find_st("at"):  (0.71, 0.41),
        find_st("ate"): (0.91, 0.41),
    }
    edge_labels = {}
    for (s0, ch), s1 in dfa.dfa.delta.items():
        edge_labels.setdefault((s0, s1), []).append(ch)
    for (s0, s1), chs_e in edge_labels.items():
        if s0 not in coords or s1 not in coords:
            continue
        x0, y0 = coords[s0]
        x1, y1 = coords[s1]
        rad = -0.15 if (s0 == find_st("ca") and s1 == find_st("ate")) else (0.17 if (s0 == find_st("plu") and s1 == find_st("ate")) else 0.0)
        axR.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>", mutation_scale=12, lw=1.4, color="#444444",
            shrinkA=21, shrinkB=21, zorder=2,
        ))
        mx = 0.5 * (x0 + x1) + (0.036 if rad < 0 else (-0.024 if rad > 0 else 0.0))
        my = 0.5 * (y0 + y1) + (0.052 if abs(y1 - y0) < 0.05 else 0.030)
        if s0 == find_st("ε") and s1 == find_st("p"):
            mx -= 0.018
        axR.text(mx, my, "/".join(sorted(chs_e)), fontsize=9.8, fontweight="bold",
                 ha="center", va="center", color="#222222",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=1.0), zorder=4)

    for s, (x, y) in coords.items():
        col = state_to_color[s]
        is_acc = s in accept_set
        lbls = [p for p in st_prefs[s] if p != "ε"] if len(st_prefs[s]) > 1 else st_prefs[s]
        if len(lbls) >= 5:
            txt = "\n".join([", ".join(lbls[:2]), ", ".join(lbls[2:5]), ", ".join(lbls[5:])])
            fs = 8.4
        elif len(lbls) >= 3:
            txt = "\n".join(lbls)
            fs = 9.0
        else:
            txt = "\n".join(lbls)
            fs = 9.8
        axR.text(
            x, y, txt, fontsize=fs, fontweight="bold" if is_acc else "medium",
            ha="center", va="center", color="#111111",
            bbox=dict(boxstyle="round,pad=0.28" if is_acc else "circle,pad=0.26",
                      fc="white", ec=col, lw=2.4 if is_acc else 2.0),
            zorder=5,
        )
    axR.set_xlim(-0.02, 1.03); axR.set_ylim(-0.04, 1.04)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_fig1(D: dict) -> None:
    base = Image.open(SRC_FIG1).convert("RGB")
    W, H = base.size
    # Bottom half (B + C) starts around y = 0.455 * H
    y_split = int(round(0.455 * H))
    bot = base.crop((0, y_split, W, H))
    top_h = int(round(0.44 * H))
    top = render_top_row_fig1(D, W, top_h, dpi=200)
    out = Image.new("RGB", (W, top.height + bot.height), "white")
    out.paste(top, (0, 0))
    out.paste(bot, (0, top.height))
    out.save(OUT_FIG1, quality=95)
    print("Saved", OUT_FIG1)


def build_fig2_stacked(D: dict) -> None:
    state_to_color = D["state_to_color"]
    uniq_p, cond_dfa = D["uniq_p"], D["cond_dfa"]
    chars = D["chars"]
    hs_seq, probs_seq, lbl_seq = D["hs_seq"], D["probs_seq"], D["lbl_seq"]
    cond_h, cond_p = D["cond_h"], D["cond_p"]
    p_order, u_order, u_order_seq = D["p_order"], D["u_order"], D["u_order_seq"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.9})
    fig = plt.figure(figsize=(12.6, 10.6), facecolor="white")

    # ---- Panel A (top, full width): Sequential stream h + P(next) ----
    fig.text(0.014, 0.975, "A", fontsize=16, fontweight="bold", va="top")
    axA1 = fig.add_axes([0.070, 0.710, 0.855, 0.235])
    axA2 = fig.add_axes([0.070, 0.555, 0.855, 0.140])
    axA1.set_title("Sequential stream activations and next-character predictions", fontsize=11.0, fontweight="bold", pad=7)
    imA1 = axA1.imshow(hs_seq[:, u_order_seq].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axA1.set_ylabel("hidden units", fontsize=10.0)
    axA1.set_xticks([]); axA1.set_yticks([0, 24, 49])
    cbA1 = fig.colorbar(imA1, cax=fig.add_axes([0.935, 0.712, 0.013, 0.230]))
    cbA1.set_label("tanh", fontsize=9.0); cbA1.ax.tick_params(labelsize=8.5)

    imA2 = axA2.imshow(probs_seq.T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    c2i = {c: i for i, c in enumerate(chars)}
    for t in range(len(lbl_seq["char"]) - 1):
        axA2.scatter([t], [c2i[lbl_seq["char"][t + 1]]], s=18, color="#FF3B30", edgecolors="white", linewidths=0.4, zorder=5)
    axA2.set_ylabel("P(next)", fontsize=10.0)
    axA2.set_yticks(np.arange(len(chars))); axA2.set_yticklabels(chars, fontsize=9.0, fontweight="bold")
    axA2.set_xticks(np.arange(len(lbl_seq["char"])))
    axA2.set_xticklabels(lbl_seq["char"], fontsize=9.5, fontweight="bold")
    for tick, st in zip(axA2.get_xticklabels(), lbl_seq["dfa"]):
        tick.set_color(state_to_color[st])
    cbA2 = fig.colorbar(imA2, cax=fig.add_axes([0.935, 0.557, 0.013, 0.136]))
    cbA2.set_label("prob", fontsize=9.0); cbA2.ax.tick_params(labelsize=8.5)

    # ---- Panel B (bottom, full width): Prefix-condensed h + P(next) ----
    ord_p = [uniq_p[i] for i in p_order]
    ord_st = [cond_dfa[i] for i in p_order]
    fig.text(0.014, 0.490, "B", fontsize=16, fontweight="bold", va="top")
    axB1 = fig.add_axes([0.070, 0.230, 0.855, 0.235])
    axB2 = fig.add_axes([0.070, 0.075, 0.855, 0.140])
    axB1.set_title("Prefix-condensed activations and predictions (23 unique prefixes)", fontsize=11.0, fontweight="bold", pad=7)
    imB1 = axB1.imshow(cond_h[p_order][:, u_order].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axB1.set_ylabel("hidden units", fontsize=10.0)
    axB1.set_xticks([]); axB1.set_yticks([0, 24, 49])
    cbB1 = fig.colorbar(imB1, cax=fig.add_axes([0.935, 0.232, 0.013, 0.230]))
    cbB1.set_label("tanh", fontsize=9.0); cbB1.ax.tick_params(labelsize=8.5)

    imB2 = axB2.imshow(cond_p[p_order].T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    axB2.set_ylabel("P(next)", fontsize=10.0)
    axB2.set_yticks(np.arange(len(chars))); axB2.set_yticklabels(chars, fontsize=9.0, fontweight="bold")
    axB2.set_xticks(np.arange(len(ord_p)))
    axB2.set_xticklabels(ord_p, rotation=38, ha="right", fontsize=9.5, fontweight="bold")
    for tk, st in zip(axB2.get_xticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    cbB2 = fig.colorbar(imB2, cax=fig.add_axes([0.935, 0.077, 0.013, 0.136]))
    cbB2.set_label("prob", fontsize=9.0); cbB2.ax.tick_params(labelsize=8.5)

    fig.savefig(OUT_FIG2, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG2)


if __name__ == "__main__":
    D = g23.compute_shared_data()
    build_fig1(D)
    build_fig2_stacked(D)
