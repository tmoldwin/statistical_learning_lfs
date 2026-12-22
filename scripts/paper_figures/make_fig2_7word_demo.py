"""Generate compact, high-legibility combined Figure 2 for the NeurIPS manuscript,
merging prefix-condensed activations/predictions with the 23x23 prefix correlation
matrix, 2D PCA, closed-loop trajectories, cosine alignment, and linear decoding.

Layout (3 rows x 2 cols, large axis labels for 5.5in NeurIPS column):
  A (row 0, col 0): Prefix-condensed hidden activations & P(next) (23 prefixes)
  B (row 0, col 1): 23x23 prefix-by-prefix Pearson correlation matrix
  C (row 1, col 0): 2D PCA surface geometry (colored by minimal DFA)
  D (row 1, col 1): Closed-loop word trajectories in the same PCA plane
  E (row 2, col 0): Single-timestep cosine similarity (prefix vs. minimal DFA)
  F (row 2, col 1): Linear decoding (top-k PCs vs. random k units + DFA oracle)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from sklearn.decomposition import PCA

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent / "lib")]
from rnn.variant import FIGS, RATE_LABEL, RELU, rate_kw  # noqa: E402

import generate_fig2_fig3_clean as g23  # noqa: E402
from generate_fig3_v6_with_trajs import (  # noqa: E402
    closed_loop_rollout_words,
    parse_word_spans,
)
from trie_oracle import empirical_oracle_cc, sample_labels  # noqa: E402

OUT_FIG = FIGS / "fig2_7word_demo.jpg"


def repel_from_markers(lbl, anchors, texts, char_w=0.052, box_h=0.135, margin=0.040, n_iter=450):
    """Push label boxes (normalized axes coords) off every marker and off each other."""
    lbl = lbl.copy()
    w = np.array([max(2, len(t)) * char_w + 0.03 for t in texts])
    for _ in range(n_iter):
        moved = False
        for i in range(len(lbl)):
            for a in anchors:
                dx, dy = lbl[i, 0] - a[0], lbl[i, 1] - a[1]
                ox, oy = 0.5 * w[i] + margin - abs(dx), 0.5 * box_h + margin - abs(dy)
                if ox > 0 and oy > 0:
                    if oy <= ox:
                        lbl[i, 1] += (oy + 1e-3) * (1 if dy >= 0 else -1)
                    else:
                        lbl[i, 0] += (ox + 1e-3) * (1 if dx >= 0 else -1)
                    moved = True
            for j in range(len(lbl)):
                if j == i:
                    continue
                dx, dy = lbl[i, 0] - lbl[j, 0], lbl[i, 1] - lbl[j, 1]
                ox = 0.5 * (w[i] + w[j]) + 0.01 - abs(dx)
                oy = box_h + 0.01 - abs(dy)
                if ox > 0 and oy > 0:
                    if oy <= ox:
                        lbl[i, 1] += 0.5 * (oy + 1e-3) * (1 if dy >= 0 else -1)
                    else:
                        lbl[i, 0] += 0.5 * (ox + 1e-3) * (1 if dx >= 0 else -1)
                    moved = True
        lbl = np.clip(lbl, 0.06, 0.94)
        if not moved:
            break
    return lbl


def main() -> None:
    D = g23.compute_shared_data()
    npz, dfa = D["npz"], D["dfa"]
    state_to_color = D["state_to_color"]
    uniq_p, cond_h, cond_p, cond_dfa = D["uniq_p"], D["cond_h"], D["cond_p"], D["cond_dfa"]
    p_order, u_order = D["p_order"], D["u_order"]
    chars = D["chars"]
    hs_all, lbl_all, summary = D["hs_all"], D["lbl_all"], D["summary"]

    ord_p = [uniq_p[i] for i in p_order]
    ord_st = [cond_dfa[i] for i in p_order]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(10.4, 11.4), facecolor="white")
    outer = gridspec.GridSpec(
        3, 2,
        height_ratios=[1.16, 1.28, 0.88],
        left=0.085, right=0.945, top=0.96, bottom=0.06,
        wspace=0.38, hspace=0.35,
    )

    # ---- Panel A (Row 0, Col 0): Prefix-condensed activations (top) & P(next) (bottom) ----
    gsA = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.55, 1.0], hspace=0.07)
    axA1 = fig.add_subplot(gsA[0])
    axA2 = fig.add_subplot(gsA[1])
    for ax in (axA1, axA2):
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    imA1 = axA1.imshow(cond_h[p_order][:, u_order].T, aspect="auto", interpolation="nearest", **rate_kw(cond_h))
    axA1.set_title("Prefix activations & predictions", fontsize=11.2, fontweight="bold", pad=7)
    axA1.set_ylabel("hidden units", fontsize=10.2)
    axA1.set_xticks([])
    axA1.set_yticks([0, 24, 49])
    axA1.tick_params(axis="y", labelsize=9.2)

    imA2 = axA2.imshow(cond_p[p_order].T, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    axA2.set_ylabel("P(next)", fontsize=10.2)
    axA2.set_yticks(np.arange(len(chars)))
    axA2.set_yticklabels(chars, fontsize=8.0, fontweight="bold")
    axA2.set_xticks(np.arange(len(ord_p)))
    axA2.set_xticklabels(ord_p, rotation=52, ha="right", fontsize=7.8, fontweight="bold")
    for tk, st in zip(axA2.get_xticklabels(), ord_st):
        tk.set_color(state_to_color[st])

    # Crisp colorbars tucked right beside Panel A
    posA1 = axA1.get_position()
    posA2 = axA2.get_position()
    cbA1 = fig.colorbar(imA1, cax=fig.add_axes([posA1.x1 + 0.008, posA1.y0, 0.013, posA1.height]))
    cbA1.set_label(RATE_LABEL, fontsize=9.2)
    if not RELU:
        cbA1.set_ticks([-1, 0, 1])
    cbA1.ax.tick_params(labelsize=8.5)

    cbA2 = fig.colorbar(imA2, cax=fig.add_axes([posA2.x1 + 0.008, posA2.y0, 0.013, posA2.height]))
    cbA2.set_label("prob", fontsize=9.2)
    cbA2.set_ticks([0, 0.5, 1])
    cbA2.ax.tick_params(labelsize=8.5)

    axA1.text(-0.18, 1.12, "A", transform=axA1.transAxes, fontsize=15.5, fontweight="bold")

    # ---- Panel B (Row 0, Col 1): 23x23 Prefix correlation matrix ----
    axB = fig.add_subplot(outer[0, 1])
    axB.spines["top"].set_visible(True)
    axB.spines["right"].set_visible(True)
    C_mat = np.corrcoef(cond_h[p_order])
    imB = axB.imshow(C_mat, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest", aspect="auto")
    axB.set_xticks(np.arange(len(ord_p)))
    axB.set_xticklabels(ord_p, rotation=52, ha="right", fontsize=7.8, fontweight="bold")
    axB.set_yticks(np.arange(len(ord_p)))
    axB.set_yticklabels(ord_p, fontsize=7.8, fontweight="bold")
    for tk, st in zip(axB.get_xticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    for tk, st in zip(axB.get_yticklabels(), ord_st):
        tk.set_color(state_to_color[st])
    axB.set_title("Prefix correlation matrix (23 prefixes)", fontsize=11.2, fontweight="bold", pad=7)
    posB = axB.get_position()
    cbB = fig.colorbar(imB, cax=fig.add_axes([posB.x1 + 0.008, posB.y0, 0.013, posB.height]))
    cbB.set_label("Pearson r", fontsize=9.2)
    cbB.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbB.ax.tick_params(labelsize=8.5)
    axB.text(-0.20, 1.07, "B", transform=axB.transAxes, fontsize=15.5, fontweight="bold")

    # ---- Panel C (Row 1, Col 0): 2D PCA surface geometry ----
    axC = fig.add_subplot(outer[1, 0])
    pca = PCA(n_components=2).fit(cond_h)
    pts = pca.transform(cond_h)
    evr = 100.0 * pca.explained_variance_ratio_
    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
    xlim = (x_min - 0.25 * (x_max - x_min), x_max + 0.25 * (x_max - x_min))
    ylim = (y_min - 0.25 * (y_max - y_min), y_max + 0.25 * (y_max - y_min))
    anchors_norm = np.column_stack([(pts[:, 0] - xlim[0]) / (xlim[1] - xlim[0]),
                                    (pts[:, 1] - ylim[0]) / (ylim[1] - ylim[0])])
    lbl_norm = g23.g3.place_flier_labels(anchors_norm, uniq_p, char_w=0.052, box_h=0.125, n_iters=900)
    lbl_norm = repel_from_markers(lbl_norm, anchors_norm, uniq_p, box_h=0.125)
    lbl_xy = np.column_stack([xlim[0] + lbl_norm[:, 0] * (xlim[1] - xlim[0]),
                              ylim[0] + lbl_norm[:, 1] * (ylim[1] - ylim[0])])
    word_set = set(g23.g3.WORDS)
    for i, p in enumerate(uniq_p):
        col = state_to_color[cond_dfa[i]]
        is_w = p in word_set
        axC.scatter(pts[i, 0], pts[i, 1], s=48 if is_w else 36, color=col, edgecolors="#222", lw=0.8, zorder=4)
        axC.annotate(
            p, xy=(pts[i, 0], pts[i, 1]), xytext=(lbl_xy[i, 0], lbl_xy[i, 1]),
            fontsize=8.4, fontweight="bold" if is_w else "normal", color="#111",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=col, lw=1.0, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color="#8c929a", lw=0.75, shrinkA=2, shrinkB=3),
            zorder=5,
        )
    axC.set_title("Surface geometry (2D PCA, minimal DFA)", fontsize=11.2, fontweight="bold", pad=7)
    axC.set_xlabel(f"PC1 ({evr[0]:.1f}%)", fontsize=10.2)
    axC.set_ylabel(f"PC2 ({evr[1]:.1f}%)", fontsize=10.2)
    axC.tick_params(labelsize=9.2)
    axC.set_xlim(xlim); axC.set_ylim(ylim); axC.grid(True, linestyle=":", alpha=0.28)
    axC.text(-0.18, 1.07, "C", transform=axC.transAxes, fontsize=15.5, fontweight="bold")

    # ---- Panel D (Row 1, Col 1): Closed-loop word trajectories (1 trajectory per word) ----
    axD = fig.add_subplot(outer[1, 1])
    hs_cl, stream_cl = closed_loop_rollout_words(npz, n_steps=160, burn=80, seed=7)
    pts_cl = pca.transform(hs_cl)
    spans = parse_word_spans(stream_cl, list(g23.g3.WORDS))
    word_colors = {
        "ate": "#1f77b4", "cat": "#ff7f0e", "hat": "#2ca02c",
        "plate": "#d62728", "plum": "#9467bd", "slate": "#8c564b", "slum": "#e377c2",
    }
    chosen_spans = []
    for w in g23.g3.WORDS:
        cands = [(k, sp) for k, sp in enumerate(spans) if sp[2] == w]
        if not cands:
            continue
        pick = next(((k, sp) for k, sp in cands if k > 0 and spans[k - 1][1] == sp[0]), cands[0])
        chosen_spans.append(pick)
    for k, (i0, i1, w) in chosen_spans:
        col_w = word_colors[w]
        if k > 0 and spans[k - 1][1] == i0:
            axD.plot([pts_cl[i0 - 1, 0], pts_cl[i0, 0]], [pts_cl[i0 - 1, 1], pts_cl[i0, 1]],
                     color="#777777", ls=":", lw=1.2, alpha=0.65, zorder=2)
        for j in range((i1 - i0) - 1):
            axD.annotate(
                "", xy=(pts_cl[i0 + j + 1, 0], pts_cl[i0 + j + 1, 1]),
                xytext=(pts_cl[i0 + j, 0], pts_cl[i0 + j, 1]),
                arrowprops=dict(arrowstyle="-|>", color=col_w, lw=2.0, alpha=0.90, mutation_scale=15),
                zorder=3,
            )
        axD.scatter(pts_cl[i0, 0], pts_cl[i0, 1], s=50, marker="o", color=col_w,
                    edgecolors="#222", lw=0.7, zorder=5)
        axD.scatter(pts_cl[i1 - 1, 0], pts_cl[i1 - 1, 1], s=135, marker="*", color=col_w,
                    edgecolors="#222", lw=0.6, zorder=6)

    axD.set_title("Closed-loop word trajectories", fontsize=11.2, fontweight="bold", pad=7)
    axD.set_xlabel(f"PC1 ({evr[0]:.1f}%)", fontsize=10.2)
    axD.set_ylabel(f"PC2 ({evr[1]:.1f}%)", fontsize=10.2)
    axD.tick_params(labelsize=9.2)
    axD.set_xlim(xlim); axD.set_ylim(ylim); axD.grid(True, linestyle=":", alpha=0.28)
    axD.legend(handles=[Line2D([0], [0], color=word_colors[w], lw=2.2, label=w) for w in g23.g3.WORDS],
               loc="upper center", ncol=4, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD", fontsize=8.0,
               handlelength=1.1, columnspacing=0.7, borderpad=0.32)
    axD.text(-0.20, 1.07, "D", transform=axD.transAxes, fontsize=15.5, fontweight="bold")

    # ---- Panel E (Row 2, Col 0): Single-timestep per-unit RMS Euclidean distance ----
    axE = fig.add_subplot(outer[2, 0])
    sl_e = slice(4, 604)
    hs_t = hs_all[sl_e]
    diff_t = hs_t[:, None, :] - hs_t[None, :, :]
    D_t = np.sqrt(np.mean(diff_t ** 2, axis=2))
    iu_t, ju_t = np.triu_indices(len(hs_t), k=1)
    pref_arr = np.array(lbl_all["prefix"][sl_e])
    dfa_arr = np.array(lbl_all["dfa"][sl_e])
    ch_full = np.array(lbl_all["char"])
    same_p = pref_arr[iu_t] == pref_arr[ju_t]
    same_d = dfa_arr[iu_t] == dfa_arr[ju_t]
    rng_sh = np.random.default_rng(0)
    sh_val = float(np.mean([D_t[iu_t[(p := rng_sh.permutation(dfa_arr))[iu_t] == p[ju_t]],
                                ju_t[p[iu_t] == p[ju_t]]].mean() for _ in range(30)]))

    # DFA-only oracle: replace each h_t with its minimal-DFA state centroid
    hs_orc = np.empty_like(hs_t)
    for s_id in np.unique(dfa_arr):
        m_s = (dfa_arr == s_id)
        hs_orc[m_s] = hs_t[m_s].mean(axis=0)
    D_orc = np.sqrt(np.mean((hs_orc[:, None, :] - hs_orc[None, :, :]) ** 2, axis=2))

    COL_DFA_U = "#111111"
    COL_PREF_U = "#7B3294"
    K_COLS_U = {0: "#A6D96A", 1: "#66BD63", 2: "#238443", 3: "#2B8CBE", 4: "#084081"}

    bars = [
        ("min.\nDFA", "dfa", COL_DFA_U, same_d & (~same_p), ~same_d),
        ("prefix\n(exact)", "prefix", COL_PREF_U, same_p, ~same_p),
    ]
    for k in range(5):
        ck = ch_full[4 - k : 604 - k]
        sm_k = ck[iu_t] == ck[ju_t]
        bars.append((f"{k} back" if k > 0 else "0 back\n(cur)", f"k{k}", K_COLS_U[k], sm_k, ~sm_k))

    from scipy.stats import ttest_rel

    def class_wb_means(labels_arr, exclude_same_pref=False):
        ws, bs = [], []
        for c_val in np.unique(labels_arr):
            idx = np.where(labels_arr == c_val)[0]
            if len(idx) < 2:
                continue
            ii_l, jj_l = np.triu_indices(len(idx), k=1)
            ii, jj = idx[ii_l], idx[jj_l]
            if exclude_same_pref:
                keep = pref_arr[ii] != pref_arr[jj]
                if not keep.any():
                    continue
                ii, jj = ii[keep], jj[keep]
            ws.append(float(D_t[ii, jj].mean()))
            other = np.where(labels_arr != c_val)[0]
            bs.append(float(D_t[np.ix_(idx, other)].mean()))
        return np.array(ws), np.array(bs)

    bar_labels_arr = {
        "dfa": (dfa_arr, True),
        "prefix": (pref_arr, False),
        **{f"k{k}": (ch_full[4 - k : 604 - k], False) for k in range(5)},
    }

    bw = 0.34
    for i, (_, key_b, col, w_mask, b_mask) in enumerate(bars):
        w_ii, w_jj = iu_t[w_mask], ju_t[w_mask]
        w_val = float(D_t[w_ii, w_jj].mean())
        b_val = float(D_t[iu_t[b_mask], ju_t[b_mask]].mean())
        axE.bar(i - bw / 2, w_val, width=bw, color=col, alpha=0.90, edgecolor="#222222", lw=0.6, zorder=3)
        axE.bar(i + bw / 2, b_val, width=bw, color=col, alpha=0.35, edgecolor=col, lw=0.6, zorder=3)
        w_cls, b_cls = class_wb_means(*bar_labels_arr[key_b])
        pval_wb = float(ttest_rel(w_cls, b_cls, alternative="less").pvalue)
        stars_wb = "***" if pval_wb < 1e-3 else ("**" if pval_wb < 1e-2 else ("*" if pval_wb < 5e-2 else ""))
        if stars_wb:
            axE.text(i + bw / 2, b_val + 0.014, stars_wb, ha="center", va="bottom", fontsize=8.0,
                     fontweight="bold", color="#555555")
    axE.set_xticks(range(len(bars))); axE.set_xticklabels([b[0] for b in bars], fontsize=8.4)
    axE.set_ylabel("per-unit RMS distance", fontsize=10.0)
    axE.tick_params(axis="y", labelsize=9.2)
    axE.set_ylim(0.0, 1.08); axE.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8]); axE.grid(True, axis="y", alpha=0.22)
    axE.set_title("Single-timestep population distance", fontsize=11.2, fontweight="bold", pad=7)
    axE.legend(handles=[
        Patch(facecolor="#444444", alpha=0.90, edgecolor="#222222", label="within"),
        Patch(facecolor="#444444", alpha=0.35, edgecolor="#444444", label="between"),
    ], loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.4, ncol=2, columnspacing=0.9, handlelength=1.3)
    axE.text(-0.18, 1.07, "E", transform=axE.transAxes, fontsize=15.5, fontweight="bold")

    # ---- Panel F (Row 2, Col 1): Full-state linear decoding bar chart (LDA) vs DFA oracle ----
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import StratifiedKFold
    from scipy.stats import binomtest
    axF = fig.add_subplot(outer[2, 1])

    def cv_cc_lda_stats(X_in: np.ndarray, y_in: np.ndarray) -> tuple[float, int, int, float]:
        classes = np.unique(y_in)
        hits = 0
        for tr, te in StratifiedKFold(n_splits=3, shuffle=True, random_state=0).split(X_in, y_in):
            clf = LinearDiscriminantAnalysis().fit(X_in[tr], y_in[tr])
            hits += int((clf.predict(X_in[te]) == y_in[te]).sum())
        ch = 1.0 / len(classes)
        return float((hits / len(y_in) - ch) / (1.0 - ch)), hits, len(y_in), ch

    sl_f = slice(4, len(hs_all))
    X_f = hs_all[sl_f]
    dfa_raw_f = list(lbl_all["dfa"][sl_f])
    pref_raw_f = list(lbl_all["prefix"][sl_f])
    ch_all_f = list(lbl_all["char"])
    n_f = len(dfa_raw_f)
    k_raw_f = {k: ch_all_f[4 - k : 4 - k + n_f] for k in range(5)}

    _, y_dfa_f = np.unique(np.array(dfa_raw_f), return_inverse=True)
    _, y_pref_f = np.unique(np.array(pref_raw_f), return_inverse=True)
    y_k_f = {k: np.unique(np.array(k_raw_f[k]), return_inverse=True)[1] for k in range(5)}

    orcs_f = {
        "prefix": float(empirical_oracle_cc(dfa_raw_f, pref_raw_f)),
        "dfa": 1.0,
        **{f"k{k}": float(empirical_oracle_cc(dfa_raw_f, k_raw_f[k])) for k in range(5)},
    }

    bar_targets = [
        ("min.\nDFA",       "dfa",    y_dfa_f,  COL_DFA_U),
        ("prefix\n(exact)", "prefix", y_pref_f, COL_PREF_U),
    ] + [
        (f"{k} back" if k > 0 else "0 back\n(cur)", f"k{k}", y_k_f[k], K_COLS_U[k])
        for k in range(5)
    ]

    bw_f = 0.56
    for i, (_, key_t, y_t, col_t) in enumerate(bar_targets):
        acc_t, hits_t, n_t, ch_t = cv_cc_lda_stats(X_f, y_t)
        orc_t = orcs_f[key_t]
        axF.bar(i, acc_t, width=bw_f, color=col_t, alpha=0.90, edgecolor="#222222", lw=0.6, zorder=3)
        if key_t != "dfa":
            lc_f = "#FFFFFF" if col_t in (COL_PREF_U, "#238443", "#2B8CBE", "#084081") else "#111111"
            axF.plot([i - bw_f / 2, i + bw_f / 2], [orc_t, orc_t], color=lc_f, ls=":", lw=2.0, zorder=5)
            p_raw_orc = min(1.0, max(0.0, ch_t + (1.0 - ch_t) * orc_t))
            pval = float(binomtest(hits_t, n_t, p=p_raw_orc, alternative="greater").pvalue)
            stars = "***" if pval < 1e-3 else ("**" if pval < 1e-2 else ("*" if pval < 5e-2 else ""))
            if stars:
                axF.text(i, acc_t + 0.015, stars, ha="center", va="bottom", fontsize=9.5,
                         fontweight="bold", color="#222222")

    axF.set_xticks(range(len(bar_targets))); axF.set_xticklabels([b[0] for b in bar_targets], fontsize=8.4)
    axF.set_ylabel("linear decoding (chance-corr.)", fontsize=10.0)
    axF.tick_params(axis="y", labelsize=9.2)
    axF.set_ylim(0.0, 1.32); axF.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]); axF.grid(True, axis="y", alpha=0.22)
    axF.set_title("Linear decoding (full hidden state)", fontsize=11.2, fontweight="bold", pad=7)
    axF.legend(handles=[
        Patch(facecolor="#444444", alpha=0.90, edgecolor="#222222", label="network (LDA)"),
        Line2D([0], [0], color="#111111", lw=2.0, ls=":", label="DFA-only oracle"),
    ], loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.2, ncol=2, columnspacing=0.8)
    axF.text(-0.20, 1.07, "F", transform=axF.transAxes, fontsize=15.5, fontweight="bold")

    from fig_overlap_check import report_overlaps
    report_overlaps(fig, ignore=("//",))
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


if __name__ == "__main__":
    main()
