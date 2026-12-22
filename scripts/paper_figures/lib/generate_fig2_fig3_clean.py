"""Generate redesigned Figure 2 (v4) and Figure 3 (v5) for the 7-word diagnostic lexicon.

Figure 2 (2x2):
  A (top-left):     Prefix tree (trie; 23 prefixes, colored by minimal DFA) -- FULL panel!
  B (top-right):    Minimal DFA (9 states, color-matched) -- FULL panel!
  C (bottom-left):  Sequential stream hidden activations + P(next)
  D (bottom-right): Prefix-condensed hidden activations + P(next)

Figure 3 (3x2, top panel spans 2 columns):
  A (row 0, spans 2 cols): 23x23 Prefix correlation matrix (Pearson r)
  B (row 1, col 0):        2D PCA surface geometry (annotated by prefix, colored by minimal DFA)
  C (row 1, col 1):        Single-timestep cosine similarity (prefix vs. minimal DFA)
  D (row 2, col 0):        Linear decoding by top-k PCs (minimal DFA vs. trie)
  E (row 2, col 1):        Linear decoding by random units (minimal DFA vs. trie)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.decomposition import PCA

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_demo_c3_figs as g3  # noqa: E402
from trie_oracle import sample_labels, empirical_oracle_cc  # noqa: E402

OUT_FIG2 = REPO / "paper" / "figures" / "demo" / "fig02_dfa_act_prob_c3_v4.jpg"
OUT_FIG3 = REPO / "paper" / "figures" / "demo" / "fig03_pca_and_decoding_c3_v5.jpg"
COL_DFA = "#0072B2"
COL_TRIE = "#332288"


def compute_shared_data():
    npz, summary = g3.load_seed1()
    dfa = g3.build_minimized_vocabulary_automaton(list(g3.WORDS))
    states = sorted(dfa.dfa.states)
    state_to_color = {s: g3.DFA_PALETTE[i % len(g3.DFA_PALETTE)] for i, s in enumerate(states)}

    rng = np.random.default_rng(11)
    long_words = [g3.WORDS[int(rng.integers(0, len(g3.WORDS)))] for _ in range(450)]
    hs_all, probs_all, chars, _, lbl_all = g3.forward_stream(npz, long_words)

    seq_words = ["plum", "plate", "cat", "hat", "ate", "slum", "slate"]
    hs_seq, probs_seq, _, _, lbl_seq = g3.forward_stream(npz, seq_words)

    uniq_p = sorted(set(lbl_all["prefix"]))
    groups = [np.array([t for t, x in enumerate(lbl_all["prefix"]) if x == u], dtype=int) for u in uniq_p]
    cond_h = np.vstack([hs_all[g].mean(axis=0) for g in groups])
    cond_p = np.vstack([probs_all[g].mean(axis=0) for g in groups])
    cond_dfa = [lbl_all["dfa"][g[0]] for g in groups]

    p_order = leaves_list(linkage(cond_h, method="average", metric="correlation"))
    u_order = leaves_list(linkage(cond_h.T, method="average", metric="euclidean"))
    u_order_seq = leaves_list(linkage(hs_seq.T, method="average", metric="euclidean"))

    return {
        "npz": npz, "summary": summary, "dfa": dfa, "states": states,
        "state_to_color": state_to_color, "chars": chars,
        "hs_all": hs_all, "lbl_all": lbl_all,
        "hs_seq": hs_seq, "probs_seq": probs_seq, "lbl_seq": lbl_seq,
        "uniq_p": uniq_p, "cond_h": cond_h, "cond_p": cond_p, "cond_dfa": cond_dfa,
        "p_order": p_order, "u_order": u_order, "u_order_seq": u_order_seq,
    }


def build_fig2(D: dict) -> None:
    dfa = D["dfa"]
    states = D["states"]
    state_to_color = D["state_to_color"]
    uniq_p, cond_dfa = D["uniq_p"], D["cond_dfa"]
    chars = D["chars"]
    hs_seq, probs_seq, lbl_seq = D["hs_seq"], D["probs_seq"], D["lbl_seq"]
    cond_h, cond_p = D["cond_h"], D["cond_p"]
    p_order, u_order, u_order_seq = D["p_order"], D["u_order"], D["u_order_seq"]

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

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.9})
    fig = plt.figure(figsize=(15.6, 11.4), facecolor="white")

    # ---- Panel A (top-left, FULL panel): Prefix Tree (Trie, 23 prefixes) ----
    axA = fig.add_axes([0.025, 0.545, 0.455, 0.415])
    axA.axis("off")
    fig.text(0.016, 0.975, "A", fontsize=16, fontweight="bold", va="top")
    axA.text(0.02, 0.98, "Prefix tree (trie; 23 prefixes, colored by minimal DFA state)",
             fontsize=10.8, fontweight="bold", color=COL_TRIE, va="top")

    trie_pos = {
        "ε":     (0.05, 0.47),
        "c":     (0.21, 0.85), "ca":  (0.41, 0.85), "cat":  (0.61, 0.85),
        "h":     (0.21, 0.71), "ha":  (0.41, 0.71), "hat":  (0.61, 0.71),
        "a":     (0.21, 0.57), "at":  (0.41, 0.57), "ate":  (0.61, 0.57),
        "p":     (0.21, 0.37), "pl":  (0.38, 0.37),
        "pla":   (0.57, 0.44), "plat":(0.76, 0.44), "plate":(0.94, 0.44),
        "plu":   (0.57, 0.30), "plum":(0.76, 0.30),
        "s":     (0.21, 0.14), "sl":  (0.38, 0.14),
        "sla":   (0.57, 0.20), "slat":(0.76, 0.20), "slate":(0.94, 0.20),
        "slu":   (0.57, 0.06), "slum":(0.76, 0.06),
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
        axA.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
            lw=1.25, color="#666666", shrinkA=15, shrinkB=15, zorder=2,
        ))
    word_set = set(g3.WORDS)
    for p, (x, y) in trie_pos.items():
        col = state_to_color[find_st(p)]
        is_w = p in word_set
        axA.text(
            x, y, p, fontsize=9.6 if len(p) <= 3 else 9.0,
            fontweight="bold" if is_w else "medium",
            ha="center", va="center", color="#111111",
            bbox=dict(boxstyle="round,pad=0.28" if not is_w else "round,pad=0.30",
                      fc="white", ec=col, lw=2.4 if is_w else 1.8),
            zorder=4,
        )
    axA.set_xlim(-0.02, 1.02)
    axA.set_ylim(-0.02, 1.02)

    # ---- Panel B (top-right, FULL panel): Minimal DFA (9 states) ----
    axB = fig.add_axes([0.515, 0.545, 0.465, 0.415])
    axB.axis("off")
    fig.text(0.505, 0.975, "B", fontsize=16, fontweight="bold", va="top")
    axB.text(0.02, 0.98, "Minimal DFA (9 states, color-matched)",
             fontsize=10.8, fontweight="bold", color=COL_DFA, va="top")

    coords = {
        find_st("ε"):   (0.06, 0.48),
        find_st("c"):   (0.28, 0.80),
        find_st("ca"):  (0.57, 0.80),
        find_st("p"):   (0.20, 0.18),
        find_st("pl"):  (0.39, 0.18),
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
        rad = -0.15 if (s0 == find_st("ca") and s1 == find_st("ate")) else (0.17 if (s0 == find_st("plu") and s1 == find_st("ate")) else 0.0)
        axB.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>", mutation_scale=13, lw=1.5, color="#444444",
            shrinkA=23, shrinkB=23, zorder=2,
        ))
        mx = 0.5 * (x0 + x1) + (0.036 if rad < 0 else (-0.024 if rad > 0 else 0.0))
        my = 0.5 * (y0 + y1) + (0.055 if abs(y1 - y0) < 0.05 else 0.032)
        axB.text(mx, my, "/".join(sorted(chs_e)), fontsize=9.8, fontweight="bold",
                 ha="center", va="center", color="#222222",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9), zorder=4)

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
        axB.text(
            x, y, txt, fontsize=fs, fontweight="bold" if is_acc else "medium",
            ha="center", va="center", color="#111111",
            bbox=dict(boxstyle="round,pad=0.38" if is_acc else "circle,pad=0.34",
                      fc="white", ec=col, lw=2.8 if is_acc else 2.4),
            zorder=5,
        )
    axB.set_xlim(-0.02, 1.03)
    axB.set_ylim(-0.04, 1.04)

    # ---- Panel C (bottom-left): Sequential stream h + P(next) ----
    fig.text(0.016, 0.495, "C", fontsize=16, fontweight="bold", va="top")
    axC1 = fig.add_axes([0.068, 0.240, 0.375, 0.228])
    axC2 = fig.add_axes([0.068, 0.088, 0.375, 0.138])
    axC1.set_title("Sequential stream activations and predictions", fontsize=10.2, fontweight="bold", pad=6)
    imC1 = axC1.imshow(hs_seq[:, u_order_seq].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axC1.set_ylabel("hidden units", fontsize=9.5)
    axC1.set_xticks([]); axC1.set_yticks([0, 24, 49])
    cbC1 = fig.colorbar(imC1, cax=fig.add_axes([0.450, 0.242, 0.010, 0.222]))
    cbC1.set_label("tanh", fontsize=8.5); cbC1.ax.tick_params(labelsize=8)

    imC2 = axC2.imshow(probs_seq.T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    c2i = {c: i for i, c in enumerate(chars)}
    for t in range(len(lbl_seq["char"]) - 1):
        axC2.scatter([t], [c2i[lbl_seq["char"][t + 1]]], s=14, color="#FF3B30", edgecolors="white", linewidths=0.35, zorder=5)
    axC2.set_ylabel("P(next)", fontsize=9.5)
    axC2.set_yticks(np.arange(len(chars))); axC2.set_yticklabels(chars, fontsize=8.5, fontweight="bold")
    axC2.set_xticks(np.arange(len(lbl_seq["char"])))
    axC2.set_xticklabels(lbl_seq["char"], fontsize=8.5, fontweight="bold")
    for tick, st in zip(axC2.get_xticklabels(), lbl_seq["dfa"]):
        tick.set_color(state_to_color[st])
    cbC2 = fig.colorbar(imC2, cax=fig.add_axes([0.450, 0.090, 0.010, 0.134]))
    cbC2.set_label("prob", fontsize=8.5); cbC2.ax.tick_params(labelsize=8)

    # ---- Panel D (bottom-right): Prefix-condensed h + P(next) ----
    ord_p = [uniq_p[i] for i in p_order]
    ord_st = [cond_dfa[i] for i in p_order]
    fig.text(0.505, 0.495, "D", fontsize=16, fontweight="bold", va="top")
    axD1 = fig.add_axes([0.558, 0.240, 0.375, 0.228])
    axD2 = fig.add_axes([0.558, 0.088, 0.375, 0.138])
    axD1.set_title("Prefix-condensed activations and predictions (23 prefixes)", fontsize=10.2, fontweight="bold", pad=6)
    imD1 = axD1.imshow(cond_h[p_order][:, u_order].T, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axD1.set_ylabel("hidden units", fontsize=9.5)
    axD1.set_xticks([]); axD1.set_yticks([0, 24, 49])
    cbD1 = fig.colorbar(imD1, cax=fig.add_axes([0.940, 0.242, 0.010, 0.222]))
    cbD1.set_label("tanh", fontsize=8.5); cbD1.ax.tick_params(labelsize=8)

    imD2 = axD2.imshow(cond_p[p_order].T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    axD2.set_ylabel("P(next)", fontsize=9.5)
    axD2.set_yticks(np.arange(len(chars))); axD2.set_yticklabels(chars, fontsize=8.5, fontweight="bold")
    axD2.set_xticks(np.arange(len(ord_p)))
    axD2.set_xticklabels(ord_p, rotation=45, ha="right", fontsize=8.8, fontweight="bold")
    for tk, st in zip(axD2.get_xticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    cbD2 = fig.colorbar(imD2, cax=fig.add_axes([0.940, 0.090, 0.010, 0.134]))
    cbD2.set_label("prob", fontsize=8.5); cbD2.ax.tick_params(labelsize=8)

    fig.savefig(OUT_FIG2, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG2)


def build_fig3(D: dict) -> None:
    dfa = D["dfa"]
    state_to_color = D["state_to_color"]
    uniq_p, cond_h, cond_dfa = D["uniq_p"], D["cond_h"], D["cond_dfa"]
    p_order = D["p_order"]
    hs_all, lbl_all, summary = D["hs_all"], D["lbl_all"], D["summary"]

    ord_p = [uniq_p[i] for i in p_order]
    ord_st = [cond_dfa[i] for i in p_order]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig_w, fig_h = 10.6, 13.8
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

    # ---- Panel A (Row 0, spanning 2 columns, cleanly centered square heatmap) ----
    sq_in = 5.45
    aw, ah = sq_in / fig_w, sq_in / fig_h
    cb_gap, cb_w = 0.016, 0.018
    a_left = 0.5 - 0.5 * (aw + cb_gap + cb_w) + 0.025
    a_bot = 0.955 - ah
    axA = fig.add_axes([a_left, a_bot, aw, ah])
    axA.spines["top"].set_visible(True); axA.spines["right"].set_visible(True)
    C_mat = np.corrcoef(cond_h[p_order])
    imA = axA.imshow(C_mat, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axA.set_xticks(np.arange(len(ord_p)))
    axA.set_xticklabels(ord_p, rotation=45, ha="right", fontsize=9.2, fontweight="bold")
    axA.set_yticks(np.arange(len(ord_p)))
    axA.set_yticklabels(ord_p, fontsize=9.2, fontweight="bold")
    for tk, st in zip(axA.get_xticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    for tk, st in zip(axA.get_yticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    axA.set_title("Prefix-by-prefix correlation matrix (23 prefixes, colored by minimal DFA state)", fontsize=10.4, fontweight="bold", pad=10)
    cbA = fig.colorbar(imA, cax=fig.add_axes([a_left + aw + cb_gap, a_bot, cb_w, ah]))
    cbA.set_label("Pearson r", fontsize=9.2)
    cbA.ax.tick_params(labelsize=8.5)
    fig.text(0.025, 0.972, "A", fontsize=15, fontweight="bold", va="top")

    gs = gridspec.GridSpec(
        2, 2,
        height_ratios=[1.05, 0.95],
        left=0.085, right=0.965, top=a_bot - 0.075, bottom=0.050,
        wspace=0.28, hspace=0.35,
    )

    # ---- Panel B (Row 1, Col 0): 2D PCA surface geometry ----
    axB = fig.add_subplot(gs[0, 0])
    pca = PCA(n_components=2).fit(cond_h)
    pts = pca.transform(cond_h)
    evr = 100.0 * pca.explained_variance_ratio_
    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
    xlim = (x_min - 0.25 * (x_max - x_min), x_max + 0.25 * (x_max - x_min))
    ylim = (y_min - 0.25 * (y_max - y_min), y_max + 0.25 * (y_max - y_min))
    anchors_norm = np.column_stack([(pts[:, 0] - xlim[0]) / (xlim[1] - xlim[0]),
                                    (pts[:, 1] - ylim[0]) / (ylim[1] - ylim[0])])
    lbl_norm = g3.place_flier_labels(anchors_norm, uniq_p, char_w=0.032, box_h=0.082, n_iters=650)
    lbl_xy = np.column_stack([xlim[0] + lbl_norm[:, 0] * (xlim[1] - xlim[0]),
                              ylim[0] + lbl_norm[:, 1] * (ylim[1] - ylim[0])])
    word_set = set(g3.WORDS)
    for i, p in enumerate(uniq_p):
        col = state_to_color[cond_dfa[i]]
        is_w = p in word_set
        axB.scatter(pts[i, 0], pts[i, 1], s=50 if is_w else 38, color=col, edgecolors="#222", lw=0.75, zorder=4)
        axB.annotate(
            p, xy=(pts[i, 0], pts[i, 1]), xytext=(lbl_xy[i, 0], lbl_xy[i, 1]),
            fontsize=8.2, fontweight="bold" if is_w else "normal", color="#111",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.13", fc="white", ec=col, lw=0.95, alpha=0.94),
            arrowprops=dict(arrowstyle="-", color="#8c929a", lw=0.7, shrinkA=2, shrinkB=3),
            zorder=5,
        )
    axB.set_title("Surface geometry (2D PCA, colored by minimal DFA)", fontsize=9.8, fontweight="bold")
    axB.set_xlabel(f"PC1 ({evr[0]:.1f}%)", fontsize=9.2)
    axB.set_ylabel(f"PC2 ({evr[1]:.1f}%)", fontsize=9.2)
    axB.set_xlim(xlim); axB.set_ylim(ylim); axB.grid(True, linestyle=":", alpha=0.28)
    axB.text(-0.15, 1.07, "B", transform=axB.transAxes, fontsize=15, fontweight="bold")

    # ---- Panel C (Row 1, Col 1): Single-timestep cosine similarity ----
    axC = fig.add_subplot(gs[0, 1])
    hs_t = hs_all[:600]
    u_t = hs_t / (np.linalg.norm(hs_t, axis=1, keepdims=True) + 1e-12)
    C_t = u_t @ u_t.T
    iu_t, ju_t = np.triu_indices(len(hs_t), k=1)
    pref_arr = np.array(lbl_all["prefix"][:600])
    dfa_arr = np.array(lbl_all["dfa"][:600])
    same_p = pref_arr[iu_t] == pref_arr[ju_t]
    same_d = dfa_arr[iu_t] == dfa_arr[ju_t]
    rng_sh = np.random.default_rng(0)

    bars = [
        ("prefix (trie)\nexact repeats", COL_TRIE, same_p, ~same_p, pref_arr),
        ("minimal DFA\ndistinct prefixes", COL_DFA, same_d & (~same_p), ~same_d, dfa_arr),
    ]
    bw = 0.24
    for i, (_, col, w_mask, b_mask, arr) in enumerate(bars):
        w_val = float(C_t[iu_t[w_mask], ju_t[w_mask]].mean())
        b_val = float(C_t[iu_t[b_mask], ju_t[b_mask]].mean())
        sh_vals = [float(C_t[iu_t[(p := rng_sh.permutation(arr))[iu_t] == p[ju_t]],
                             ju_t[p[iu_t] == p[ju_t]]].mean()) for _ in range(30)]
        s_val = float(np.mean(sh_vals))
        axC.bar(i - bw, w_val, width=bw, color=col, alpha=0.95, edgecolor=col, lw=0.6, zorder=3)
        axC.bar(i, b_val, width=bw, color=col, alpha=0.42, edgecolor=col, lw=0.6, zorder=3)
        axC.bar(i + bw, s_val, width=bw, color=col, alpha=0.18, edgecolor=col, lw=0.7, hatch="//", zorder=3)
        axC.text(i - bw, w_val + 0.025, f"{w_val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)
        axC.text(i, b_val + 0.025, f"{b_val:.2f}", ha="center", va="bottom", fontsize=8.2, color="#444444")
    axC.axhline(0.0, color="#666666", lw=0.8)
    axC.set_xticks([0, 1]); axC.set_xticklabels([b[0] for b in bars], fontsize=9.2)
    axC.set_ylabel("Cosine similarity", fontsize=9.2)
    axC.set_ylim(-0.08, 1.08); axC.grid(True, axis="y", alpha=0.22)
    axC.set_title("Single-timestep population alignment", fontsize=9.8, fontweight="bold")
    axC.legend(handles=[
        Patch(facecolor="#444444", alpha=0.95, edgecolor="#444444", label="within"),
        Patch(facecolor="#444444", alpha=0.42, edgecolor="#444444", label="between"),
        Patch(facecolor="#444444", alpha=0.18, edgecolor="#444444", hatch="//", label="shuffle"),
    ], loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.2)
    axC.text(-0.15, 1.07, "C", transform=axC.transAxes, fontsize=15, fontweight="bold")

    # ---- Panels D & E (Row 2): Minimal DFA vs Trie decoding ----
    dec1 = summary["1"]["decoding"]
    _lab = sample_labels(list(g3.WORDS), n_steps=2000, burn=200, seed=42, dfa_obj=dfa)
    _lab = {f: v[:600] for f, v in _lab.items()}
    dfa_oracle_for_prefix = empirical_oracle_cc(_lab["dfa"], _lab["prefix"])

    ks = np.arange(1, 21)
    x_full = 23.8
    for col_i, (panel_lbl, title, field, full_field, std_field, xlabel) in enumerate([
        ("D", "Linear decoding by top-k PCs", "by_k", "full_hidden", None, "# PCs  |  ★ = full (50)"),
        ("E", "Linear decoding by random units", "by_k_neurons", "full_hidden_neurons", "by_k_neurons_std", "# units  |  ★ = full (50)  |  15 draws"),
    ]):
        ax = fig.add_subplot(gs[1, col_i])
        ax.axhline(dfa_oracle_for_prefix, color=COL_TRIE, ls="--", lw=1.2, alpha=0.75, zorder=2)
        for f, col_c, lbl in (("dfa", COL_DFA, "minimal DFA state"), ("prefix", COL_TRIE, "prefix (trie state)")):
            fd = dec1[f]
            ch = float(fd["null_chance"])
            ym = (np.asarray(fd[field], dtype=float)[:20] - ch) / (1.0 - ch)
            if std_field is not None:
                ys = np.asarray(fd[std_field], dtype=float)[:20] / (1.0 - ch)
                ax.fill_between(ks, np.clip(ym - ys, 0, 1.02), np.clip(ym + ys, 0, 1.02), color=col_c, alpha=0.18, zorder=3)
            ax.plot(ks, ym, color=col_c, lw=2.3, label=lbl, zorder=4)
            fm = (float(fd[full_field]) - ch) / (1.0 - ch)
            ax.plot([20, x_full], [ym[-1], fm], color=col_c, ls=":", lw=1.1, alpha=0.6, zorder=3)
            ax.scatter([x_full], [fm], marker="*", s=110, color=col_c, edgecolors="white", linewidths=0.4, zorder=6)

        ax.axvline(21.9, color="#DDDDDD", lw=3.8, zorder=1)
        ax.text(21.9, -0.02, "//", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#555555", clip_on=False)
        ax.set_xticks([1, 5, 10, 15, 20, x_full])
        ax.set_xticklabels(["1", "5", "10", "15", "20", "50"])
        ax.set_xlim(1, 25.3); ax.set_ylim(0.0, 1.05); ax.grid(True, alpha=0.24)
        ax.set_xlabel(xlabel, fontsize=9.2)
        ax.set_ylabel("decoding (chance-corr.)", fontsize=9.2)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        if col_i == 0:
            ax.legend(handles=[
                Line2D([0], [0], color=COL_DFA, lw=2.3, label="minimal DFA state"),
                Line2D([0], [0], color=COL_TRIE, lw=2.3, label="prefix (trie state)"),
                Line2D([0], [0], color=COL_TRIE, lw=1.2, ls="--", label=f"DFA-only oracle for trie ({dfa_oracle_for_prefix:.2f})"),
            ], loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)
        ax.text(-0.15, 1.07, panel_lbl, transform=ax.transAxes, fontsize=15, fontweight="bold")

    fig.savefig(OUT_FIG3, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG3)


if __name__ == "__main__":
    D = compute_shared_data()
    build_fig2(D)
    build_fig3(D)
