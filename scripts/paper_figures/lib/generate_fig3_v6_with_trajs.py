"""Generate Figure 3 (v6) for the 7-word diagnostic lexicon (5 panels: A spanning 2 cols, B|C, D|E).

  A (row 0, spans 2 cols): 23x23 Prefix correlation matrix (Pearson r)
  B (row 1, col 0):        2D PCA surface geometry (annotated by prefix, colored by minimal DFA)
  C (row 1, col 1):        Closed-loop word trajectories in the same 2D PCA plane (+ same/diff cosine inset)
  D (row 2, col 0):        Single-timestep cosine similarity (prefix vs. minimal DFA)
  E (row 2, col 1):        Condensed linear decoding: top-k PCs (solid) and random k units (dashed)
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

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from rnn.variant import act, FIGS  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_fig2_fig3_clean as g23  # noqa: E402
from trie_oracle import sample_labels, empirical_oracle_cc  # noqa: E402

OUT_FIG3 = FIGS / "demo" / "fig03_pca_and_decoding_c3_v6.jpg"
COL_DFA = "#0072B2"
COL_TRIE = "#332288"


def closed_loop_rollout_words(npz, n_steps: int = 160, burn: int = 80, seed: int = 7):
    Wxh = npz["weights_input_to_hidden"]
    Whh = npz["weights_hidden_to_hidden"]
    Why = npz["weights_hidden_to_output"]
    bh = npz["bias_hidden"].reshape(-1)
    by = npz["bias_output"].reshape(-1)
    chars = [str(c) for c in npz["chars"]]
    V, H = Wxh.shape[1], Whh.shape[0]
    rng = np.random.default_rng(seed)
    h = np.zeros(H, dtype=float)
    idx = int(rng.integers(0, V))
    hs, out_ch = [], []
    for t in range(n_steps + burn):
        h = act(Wxh[:, idx] + Whh @ h + bh)
        logits = Why @ h + by
        logits -= logits.max()
        p = np.exp(logits); p /= p.sum()
        if t >= burn:
            hs.append(h.copy())
            out_ch.append(chars[idx])
        idx = int(rng.choice(V, p=p))
    return np.asarray(hs), "".join(out_ch)


def parse_word_spans(stream: str, words: list[str]):
    sorted_w = sorted(words, key=len, reverse=True)
    spans = []
    i = 0
    while i < len(stream):
        hit = next((w for w in sorted_w if stream.startswith(w, i)), None)
        if hit:
            spans.append((i, i + len(hit), hit))
            i += len(hit)
        else:
            i += 1
    return spans


def trajectory_cosine_same_diff(hs: np.ndarray, spans: list[tuple[int, int, str]], n_pts: int = 10):
    vecs = []
    for i0, i1, w in spans:
        traj = hs[i0:i1]
        t_old = np.linspace(0.0, 1.0, len(traj))
        t_new = np.linspace(0.0, 1.0, n_pts)
        res = np.column_stack([np.interp(t_new, t_old, traj[:, j]) for j in range(traj.shape[1])]).reshape(-1)
        vecs.append((w, res / (np.linalg.norm(res) + 1e-12)))
    same, diff = [], []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            c = float(np.dot(vecs[i][1], vecs[j][1]))
            (same if vecs[i][0] == vecs[j][0] else diff).append(c)
    return float(np.mean(same)), float(np.std(same)), float(np.mean(diff)), float(np.std(diff))


def main() -> None:
    D = g23.compute_shared_data()
    npz, dfa = D["npz"], D["dfa"]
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
    lbl_norm = g23.g3.place_flier_labels(anchors_norm, uniq_p, char_w=0.032, box_h=0.082, n_iters=650)
    lbl_xy = np.column_stack([xlim[0] + lbl_norm[:, 0] * (xlim[1] - xlim[0]),
                              ylim[0] + lbl_norm[:, 1] * (ylim[1] - ylim[0])])
    word_set = set(g23.g3.WORDS)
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

    # ---- Panel C (Row 1, Col 1): Closed-loop word trajectories in the same 2D PCA plane ----
    axC = fig.add_subplot(gs[0, 1])
    hs_cl, stream_cl = closed_loop_rollout_words(npz, n_steps=160, burn=80, seed=7)
    pts_cl = pca.transform(hs_cl)
    spans = parse_word_spans(stream_cl, list(g23.g3.WORDS))
    word_colors = {
        "ate": "#1f77b4", "cat": "#ff7f0e", "hat": "#2ca02c",
        "plate": "#d62728", "plum": "#9467bd", "slate": "#8c564b", "slum": "#e377c2",
    }

    # Draw word-end return arrows (dotted grey) and in-word trajectories (colored by word, bigger arrows)
    for k, (i0, i1, w) in enumerate(spans):
        L = i1 - i0
        col_w = word_colors[w]
        for j in range(L - 1):
            axC.annotate(
                "", xy=(pts_cl[i0 + j + 1, 0], pts_cl[i0 + j + 1, 1]),
                xytext=(pts_cl[i0 + j, 0], pts_cl[i0 + j, 1]),
                arrowprops=dict(arrowstyle="-|>", color=col_w, lw=1.35, alpha=0.72, mutation_scale=13),
                zorder=3,
            )
        if k + 1 < len(spans) and spans[k + 1][0] == i1:
            axC.plot([pts_cl[i1 - 1, 0], pts_cl[i1, 0]], [pts_cl[i1 - 1, 1], pts_cl[i1, 1]],
                     color="#888888", ls=":", lw=0.85, alpha=0.45, zorder=2)

    # Mark accept hub points (completed words)
    end_idx = [i1 - 1 for _, i1, _ in spans]
    axC.scatter(pts_cl[end_idx, 0], pts_cl[end_idx, 1], s=26, color="#004D40", edgecolors="white", lw=0.4, zorder=5)

    # Compact inset: same-word vs diff-word trajectory cosine in full H=50 space
    hs_cl_long, stream_long = closed_loop_rollout_words(npz, n_steps=600, burn=80, seed=19)
    spans_long = parse_word_spans(stream_long, list(g23.g3.WORDS))
    sm, ss, dm, ds = trajectory_cosine_same_diff(hs_cl_long, spans_long)
    ax_in = axC.inset_axes([0.74, 0.70, 0.24, 0.26])
    ax_in.bar([0, 1], [sm, dm], yerr=[ss, ds], color=[COL_DFA, "#888888"], width=0.58, capsize=2.0, edgecolor="#222", lw=0.5)
    ax_in.set_xticks([0, 1]); ax_in.set_xticklabels(["same", "diff"], fontsize=6.8)
    ax_in.set_ylim(0, 1.15); ax_in.set_yticks([0, 1.0]); ax_in.tick_params(axis="y", labelsize=6.6)
    ax_in.set_title("traj. cos", fontsize=7.0, pad=1.5)
    ax_in.spines["top"].set_visible(False); ax_in.spines["right"].set_visible(False)

    axC.set_title("Closed-loop word trajectories (colored by word)", fontsize=9.8, fontweight="bold")
    axC.set_xlabel(f"PC1 ({evr[0]:.1f}%)", fontsize=9.2)
    axC.set_ylabel(f"PC2 ({evr[1]:.1f}%)", fontsize=9.2)
    axC.set_xlim(xlim); axC.set_ylim(ylim); axC.grid(True, linestyle=":", alpha=0.28)
    axC.legend(handles=[Line2D([0], [0], color=word_colors[w], lw=1.8, label=w) for w in g23.g3.WORDS],
               loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=6.8,
               handlelength=1.2, columnspacing=0.8, borderpad=0.35)
    axC.text(-0.15, 1.07, "C", transform=axC.transAxes, fontsize=15, fontweight="bold")

    # ---- Panel D (Row 2, Col 0): Single-timestep cosine similarity ----
    axD = fig.add_subplot(gs[1, 0])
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
        axD.bar(i - bw, w_val, width=bw, color=col, alpha=0.95, edgecolor=col, lw=0.6, zorder=3)
        axD.bar(i, b_val, width=bw, color=col, alpha=0.42, edgecolor=col, lw=0.6, zorder=3)
        axD.bar(i + bw, s_val, width=bw, color=col, alpha=0.18, edgecolor=col, lw=0.7, hatch="//", zorder=3)
        axD.text(i - bw, w_val + 0.025, f"{w_val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)
        axD.text(i, b_val + 0.025, f"{b_val:.2f}", ha="center", va="bottom", fontsize=8.2, color="#444444")
    axD.axhline(0.0, color="#666666", lw=0.8)
    axD.set_xticks([0, 1]); axD.set_xticklabels([b[0] for b in bars], fontsize=9.2)
    axD.set_ylabel("Cosine similarity", fontsize=9.2)
    axD.set_ylim(-0.08, 1.08); axD.grid(True, axis="y", alpha=0.22)
    axD.set_title("Single-timestep population alignment", fontsize=9.8, fontweight="bold")
    axD.legend(handles=[
        Patch(facecolor="#444444", alpha=0.95, edgecolor="#444444", label="within"),
        Patch(facecolor="#444444", alpha=0.42, edgecolor="#444444", label="between"),
        Patch(facecolor="#444444", alpha=0.18, edgecolor="#444444", hatch="//", label="shuffle"),
    ], loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.2)
    axD.text(-0.15, 1.07, "D", transform=axD.transAxes, fontsize=15, fontweight="bold")

    # ---- Panel E (Row 2, Col 1): Condensed linear decoding (top-k PCs solid + random k units dashed) ----
    axE = fig.add_subplot(gs[1, 1])
    dec1 = summary["1"]["decoding"]
    _lab = sample_labels(list(g23.g3.WORDS), n_steps=2000, burn=200, seed=42, dfa_obj=dfa)
    _lab = {f: v[:600] for f, v in _lab.items()}
    dfa_oracle_for_prefix = empirical_oracle_cc(_lab["dfa"], _lab["prefix"])

    ks = np.arange(1, 21)
    x_full = 23.8
    axE.axhline(dfa_oracle_for_prefix, color=COL_TRIE, ls=":", lw=1.2, alpha=0.8, zorder=2)

    for f, col_c in (("dfa", COL_DFA), ("prefix", COL_TRIE)):
        fd = dec1[f]
        ch = float(fd["null_chance"])
        # Top-k PCs (solid)
        ym_pc = (np.asarray(fd["by_k"], float)[:20] - ch) / (1.0 - ch)
        fm_pc = (float(fd["full_hidden"]) - ch) / (1.0 - ch)
        axE.plot(ks, ym_pc, color=col_c, lw=2.3, ls="-", zorder=5)
        axE.plot([20, x_full], [ym_pc[-1], fm_pc], color=col_c, ls=":", lw=1.0, alpha=0.6, zorder=3)
        axE.scatter([x_full], [fm_pc], marker="*", s=110, color=col_c, edgecolors="white", linewidths=0.4, zorder=6)

        # Random k units (dashed + shaded s.d.)
        ym_u = (np.asarray(fd["by_k_neurons"], float)[:20] - ch) / (1.0 - ch)
        ys_u = np.asarray(fd["by_k_neurons_std"], float)[:20] / (1.0 - ch)
        axE.fill_between(ks, np.clip(ym_u - ys_u, 0, 1.02), np.clip(ym_u + ys_u, 0, 1.02), color=col_c, alpha=0.14, zorder=2)
        axE.plot(ks, ym_u, color=col_c, lw=1.8, ls="--", alpha=0.88, zorder=4)

    axE.axvline(21.9, color="#DDDDDD", lw=3.8, zorder=1)
    axE.text(21.9, -0.02, "//", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#555555", clip_on=False)
    axE.set_xticks([1, 5, 10, 15, 20, x_full])
    axE.set_xticklabels(["1", "5", "10", "15", "20", "50"])
    axE.set_xlim(1, 25.3); axE.set_ylim(0.0, 1.05); axE.grid(True, alpha=0.24)
    axE.set_xlabel("# PCs or random units  |  ★ = full (50)", fontsize=9.2)
    axE.set_ylabel("decoding (chance-corr.)", fontsize=9.2)
    axE.set_title("Linear decoding: top-k PCs vs. random units", fontsize=9.8, fontweight="bold")
    axE.legend(handles=[
        Line2D([0], [0], color=COL_DFA, lw=2.3, label="minimal DFA"),
        Line2D([0], [0], color=COL_TRIE, lw=2.3, label="prefix (trie)"),
        Line2D([0], [0], color="#444444", lw=2.1, ls="-", label="top-k PCs"),
        Line2D([0], [0], color="#444444", lw=1.8, ls="--", label="random k units"),
        Line2D([0], [0], color=COL_TRIE, lw=1.2, ls=":", label=f"DFA oracle ({dfa_oracle_for_prefix:.2f})"),
    ], loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.5, columnspacing=0.9)
    axE.text(-0.15, 1.07, "E", transform=axE.transAxes, fontsize=15, fontweight="bold")

    fig.savefig(OUT_FIG3, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG3}")


if __name__ == "__main__":
    main()
