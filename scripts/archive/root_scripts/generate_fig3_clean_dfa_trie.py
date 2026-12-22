"""Generate clean 2x2 Figure 3 focused solely on Minimal DFA vs. Prefix (Trie) on the 7-word diagnostic lexicon."""
from __future__ import annotations

import json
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import generate_demo_c3_figs as g3  # noqa: E402
from trie_oracle import sample_labels, empirical_oracle_cc  # noqa: E402

OUT = REPO / "paper" / "figures" / "demo" / "fig03_pca_and_decoding_c3_v4.jpg"
COL_DFA = "#0072B2"
COL_TRIE = "#332288"


def main() -> None:
    npz, summary = g3.load_seed1()
    rng = np.random.default_rng(11)
    long_words = [g3.WORDS[int(rng.integers(0, len(g3.WORDS)))] for _ in range(450)]
    hs_all, _, _, dfa, lbl_all = g3.forward_stream(npz, long_words)

    uniq_p = sorted(set(lbl_all["prefix"]))
    groups = [np.array([t for t, x in enumerate(lbl_all["prefix"]) if x == u], dtype=int) for u in uniq_p]
    cond_h = np.vstack([hs_all[g].mean(axis=0) for g in groups])
    cond_dfa = [lbl_all["dfa"][g[0]] for g in groups]

    pca = PCA(n_components=2).fit(cond_h)
    pts = pca.transform(cond_h)
    evr = 100.0 * pca.explained_variance_ratio_
    states = sorted(dfa.dfa.states)
    state_to_color = {s: g3.DFA_PALETTE[i % len(g3.DFA_PALETTE)] for i, s in enumerate(states)}

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.linewidth": 0.9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(11.5, 8.6), facecolor="white")
    gs = gridspec.GridSpec(2, 2, left=0.075, right=0.98, top=0.94, bottom=0.08, wspace=0.28, hspace=0.34)

    # Panel A: 2D PCA annotated by prefix, colored by minimal DFA state
    axA = fig.add_subplot(gs[0, 0])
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
        axA.scatter(pts[i, 0], pts[i, 1], s=54 if is_w else 40, color=col, edgecolors="#222", lw=0.75, zorder=4)
        axA.annotate(
            p, xy=(pts[i, 0], pts[i, 1]), xytext=(lbl_xy[i, 0], lbl_xy[i, 1]),
            fontsize=8.6, fontweight="bold" if is_w else "normal", color="#111",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.95, alpha=0.94),
            arrowprops=dict(arrowstyle="-", color="#8c929a", lw=0.7, shrinkA=2, shrinkB=3),
            zorder=5,
        )
    axA.set_title("Surface geometry (2D PCA, colored by minimal DFA)", fontsize=9.8, fontweight="bold")
    axA.set_xlabel(f"PC1 ({evr[0]:.1f}%)", fontsize=9.2)
    axA.set_ylabel(f"PC2 ({evr[1]:.1f}%)", fontsize=9.2)
    axA.set_xlim(xlim); axA.set_ylim(ylim); axA.grid(True, linestyle=":", alpha=0.28)
    axA.text(-0.14, 1.06, "A", transform=axA.transAxes, fontsize=14, fontweight="bold")

    # Panel B: Cosine similarity for exact prefix repeats vs same-DFA distinct prefixes
    axB = fig.add_subplot(gs[0, 1])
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
        axB.bar(i - bw, w_val, width=bw, color=col, alpha=0.95, edgecolor=col, lw=0.6, zorder=3)
        axB.bar(i, b_val, width=bw, color=col, alpha=0.42, edgecolor=col, lw=0.6, zorder=3)
        axB.bar(i + bw, s_val, width=bw, color=col, alpha=0.18, edgecolor=col, lw=0.7, hatch="//", zorder=3)
        axB.text(i - bw, w_val + 0.025, f"{w_val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)
        axB.text(i, b_val + 0.025, f"{b_val:.2f}", ha="center", va="bottom", fontsize=8.2, color="#444444")
    axB.axhline(0.0, color="#666666", lw=0.8)
    axB.set_xticks([0, 1])
    axB.set_xticklabels([b[0] for b in bars], fontsize=9.2)
    axB.set_ylabel("Cosine similarity", fontsize=9.2)
    axB.set_ylim(-0.08, 1.08); axB.grid(True, axis="y", alpha=0.22)
    axB.set_title("Single-timestep population alignment", fontsize=9.8, fontweight="bold")
    axB.legend(handles=[
        Patch(facecolor="#444444", alpha=0.95, edgecolor="#444444", label="within"),
        Patch(facecolor="#444444", alpha=0.42, edgecolor="#444444", label="between"),
        Patch(facecolor="#444444", alpha=0.18, edgecolor="#444444", hatch="//", label="shuffle"),
    ], loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.2)
    axB.text(-0.14, 1.06, "B", transform=axB.transAxes, fontsize=14, fontweight="bold")

    # Panels C & D: Minimal DFA vs Prefix (Trie) decoding across PCs and random units
    dec1 = summary["1"]["decoding"]
    _lab = sample_labels(list(g3.WORDS), n_steps=2000, burn=200, seed=42, dfa_obj=dfa)
    _lab = {f: v[:600] for f, v in _lab.items()}
    dfa_oracle_for_prefix = empirical_oracle_cc(_lab["dfa"], _lab["prefix"])

    ks = np.arange(1, 21)
    x_full = 23.8
    for col_i, (panel_lbl, title, field, full_field, std_field, xlabel) in enumerate([
        ("C", "Linear decoding by top-k PCs", "by_k", "full_hidden", None, "# PCs  |  ★ = full (50)"),
        ("D", "Linear decoding by random units", "by_k_neurons", "full_hidden_neurons", "by_k_neurons_std", "# units  |  ★ = full (50)  |  15 draws"),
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
            ], loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.2)
        ax.text(-0.14, 1.06, panel_lbl, transform=ax.transAxes, fontsize=14, fontweight="bold")

    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    print("Saved", OUT)


if __name__ == "__main__":
    main()
