"""Analyze and plot the controlled 5-vocab real-English DFA-vs-Trie cross experiment.

Measures across 5 seeds x H in {32, 100}:
  1. Learning difficulty: full word-accuracy learning curves + exact iterations to <= 5% and <= 3% word error.
  2. Network dimensionality: participation ratio (PR) and d_90 on teacher-forced & free-running activity,
     both at convergence AND over training iterations (from saved weight snapshots).
  3. Unit decorrelation (<|r|>) and between-DFA-state cosine (orthogonal state packing).
  4. Surface vs. below-the-surface: Minimal DFA vs. Trie linear decoding across top-k PCs.
"""
from __future__ import annotations

import json
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "experiments" / "dfa_vs_trie_cross_sgd_ns"
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent / "lib"), str(REPO / "scripts" / "sweep" / "dfa_vs_trie_cross")]

from trie_oracle import sample_labels  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from vocabs import META, VOCABS  # noqa: E402

N_EVAL, BURN = 4000, 100
N_DIM_SNAP = 1500
N_CKPT = 20
PC_KS = (1, 2, 3, 5, 8, 12, 16, 24, 32)


def unpack(vec, H, V):
    Wxh = vec[: H * V].reshape(H, V)
    rest = vec[H * V:].reshape(H, H + V)
    Whh = rest[:, :H].T
    return Wxh.astype(np.float64), Whh.astype(np.float64)


def rollout(Wxh, Whh, bh, xi):
    H = len(bh)
    h = np.zeros(H)
    hs = np.empty((len(xi), H))
    for t, c in enumerate(xi):
        h = np.tanh(Wxh[:, c] + Whh @ h + bh)
        hs[t] = h
    return hs


def pca_metrics(X: np.ndarray):
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = (s ** 2) / max(len(Xc) - 1, 1)
    tot = float(ev.sum())
    if tot <= 0:
        return 1.0, 1, np.zeros_like(ev), Xc @ Vt.T
    vr = ev / tot
    pr = float((ev.sum() ** 2) / (ev ** 2).sum())
    d90 = int(np.searchsorted(np.cumsum(vr), 0.90) + 1)
    return pr, d90, vr, Xc @ Vt.T


def mean_abs_unit_corr(X: np.ndarray) -> float:
    std = X.std(axis=0)
    keep = std > 1e-8
    if keep.sum() < 2:
        return float("nan")
    C = np.corrcoef(X[:, keep], rowvar=False)
    iu = np.triu_indices(C.shape[0], k=1)
    return float(np.nanmean(np.abs(C[iu])))


def dfa_cosine_geom(X: np.ndarray, dfa_labels: list[str], prefix_labels: list[str]):
    """Within-DFA (across distinct prefixes) vs between-DFA cosine on prefix-averaged hidden states."""
    by_pref: dict[str, list[int]] = {}
    pref_to_dfa: dict[str, str] = {}
    for i, (p, d) in enumerate(zip(prefix_labels, dfa_labels)):
        by_pref.setdefault(p, []).append(i)
        pref_to_dfa[p] = d
    prefs = sorted(by_pref.keys())
    means = np.array([X[by_pref[p]].mean(axis=0) for p in prefs])
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    U = means / np.maximum(norms, 1e-12)
    sim = U @ U.T
    within, between = [], []
    for i in range(len(prefs)):
        for j in range(i + 1, len(prefs)):
            if pref_to_dfa[prefs[i]] == pref_to_dfa[prefs[j]]:
                within.append(sim[i, j])
            else:
                between.append(sim[i, j])
    return float(np.mean(within)) if within else float("nan"), float(np.mean(between)) if between else float("nan")


def cv_cc(X: np.ndarray, y: list[str]) -> float:
    y_arr = np.asarray(y)
    cnt = Counter(y_arr)
    keep = np.array([cnt[v] >= 5 for v in y_arr])
    X, y_arr = X[keep], y_arr[keep]
    classes = sorted(set(y_arr))
    if len(classes) < 2:
        return float("nan")
    yi = np.searchsorted(classes, y_arr)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=300, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def first_iter_below(iters, errs, thresh):
    for it, er in zip(iters, errs):
        if er <= thresh:
            return int(it)
    return None


def analyze_one(path: Path) -> dict:
    vocab, h_s = path.parent.name.rsplit("_h", 1)
    H = int(h_s)
    seed = int(path.stem.removeprefix("model_seed"))
    z = np.load(path, allow_pickle=True)
    words = VOCABS[vocab]
    dfa = build_minimized_vocabulary_automaton(words)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}

    lab = sample_labels(words, N_EVAL + BURN, 0, 42, dfa)
    xi = np.array([c2i[c] for c in lab["char"]])
    Wxh = z["weights_input_to_hidden"]
    Whh = z["weights_hidden_to_hidden"]
    bh = z["bias_hidden"].reshape(-1)
    hs = rollout(Wxh, Whh, bh, xi)[BURN:]

    dfa_y = [str(v) for v in lab["dfa"][BURN:]]
    pre_y = [str(v) for v in lab["prefix"][BURN:]]

    pr, d90, vr, Z = pca_metrics(hs)
    unit_corr = mean_abs_unit_corr(hs)
    cos_within, cos_between = dfa_cosine_geom(hs, dfa_y, pre_y)

    # Top-k PC decoding for DFA vs Trie
    ks = [k for k in PC_KS if k < H] + [H]
    pc_dfa = {str(k): cv_cc(Z[:, :k], dfa_y) for k in ks}
    pc_trie = {str(k): cv_cc(Z[:, :k], pre_y) for k in ks}

    # Dimensionality & unit decorrelation over training snapshots
    it_all = np.asarray(z["weight_snap_iterations"])
    targets = np.unique(np.round(np.geomspace(1, max(int(it_all[-1]), 2), N_CKPT)).astype(int))
    pick = sorted({0} | {int(np.argmin(np.abs(it_all - t))) for t in targets})
    xi_s = xi[: N_DIM_SNAP + BURN]
    snap_dim = []
    for j in pick:
        Ws_xh, Ws_hh = unpack(z["weight_snap_outgoing"][j], H, len(chars))
        bs_h = z["weight_snap_bias_hidden"][j].reshape(-1).astype(np.float64)
        hs_s = rollout(Ws_xh, Ws_hh, bs_h, xi_s)[BURN:]
        pr_s, d90_s, _, _ = pca_metrics(hs_s)
        snap_dim.append({"iter": int(it_all[j]), "pr": pr_s, "d90": d90_s, "unit_corr": mean_abs_unit_corr(hs_s)})

    m_iters = [int(v) for v in z["metric_iterations"]]
    m_errs = [float(v) for v in z["metric_word_error_frac"]]

    return {
        "vocab": vocab,
        "H": H,
        "seed": seed,
        "dfa_n": META[vocab]["dfa"],
        "trie_n": META[vocab]["trie"],
        "final_word_acc": float(1.0 - m_errs[-1]),
        "iter_err05": first_iter_below(m_iters, m_errs, 0.05),
        "iter_err03": first_iter_below(m_iters, m_errs, 0.03),
        "metric_iters": m_iters,
        "metric_word_acc": [1.0 - e for e in m_errs],
        "pr": pr,
        "d90": d90,
        "vr": [float(v) for v in vr[:30]],
        "unit_corr": unit_corr,
        "cos_within_dfa": cos_within,
        "cos_between_dfa": cos_between,
        "pc_dfa": pc_dfa,
        "pc_trie": pc_trie,
        "snap_dim": snap_dim,
    }


def plot_main(res: list[dict], H_plot: int = 100) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    subH = [d for d in res if d["H"] == H_plot]
    arms = [
        ("Vary Minimal DFA (Fixed Trie = 60, N = 12)", ["dfa13_trie60", "dfa25_trie60", "dfa49_trie60"],
         ["#2CA02C", "#1F77B4", "#D62728"]),
        ("Vary Trie Size (Fixed Minimal DFA = 25)", ["dfa25_trie30", "dfa25_trie60", "dfa25_trie120"],
         ["#FF7F0E", "#1F77B4", "#9467BD"]),
    ]

    fig, axs = plt.subplots(2, 4, figsize=(14.4, 7.2), facecolor="white")

    for r, (arm_title, vlist, cols) in enumerate(arms):
        tmax = max(max(d["metric_iters"]) for d in subH if d["vocab"] in vlist)
        grid = np.unique(np.concatenate([[0.0], np.geomspace(1, tmax, 160)]))

        # Col 0: Word accuracy over training
        ax0 = axs[r, 0]
        for v, col in zip(vlist, cols):
            runs = [d for d in subH if d["vocab"] == v]
            cs = np.array([np.interp(grid, d["metric_iters"], d["metric_word_acc"], right=d["metric_word_acc"][-1]) for d in runs])
            m, se = cs.mean(0), cs.std(0) / np.sqrt(len(cs))
            meta_v = META[v]
            lbl_v = f"DFA {meta_v['dfa']}, Trie {meta_v['trie']} ({meta_v['n_words']}w)"
            ax0.plot(grid, m, color=col, lw=2.2, label=lbl_v)
            ax0.fill_between(grid, m - se, m + se, color=col, alpha=0.16, lw=0)
        ax0.axhline(0.97, color="#666666", ls="--", lw=0.9)
        ax0.set_xscale("symlog", linthresh=100)
        ax0.set_xticks([0, 100, 1000, 10000])
        ax0.set_xlim(0, tmax); ax0.set_ylim(-0.02, 1.03); ax0.grid(True, alpha=0.22)
        ax0.set_ylabel("word accuracy (free gen.)")
        ax0.legend(frameon=True, facecolor="white", edgecolor="#DDD", fontsize=8.0, loc="upper left")
        ax0.text(-0.40, 0.5, arm_title.replace(" (", "\n("), transform=ax0.transAxes, rotation=90,
                 ha="center", va="center", fontsize=10.0, fontweight="bold")
        if r == 0: ax0.set_title("A. Learning curves", fontweight="bold")
        if r == 1: ax0.set_xlabel("training iteration")

        # Col 1: Effective dimensionality (PR) over training
        ax1 = axs[r, 1]
        for v, col in zip(vlist, cols):
            runs = [d for d in subH if d["vocab"] == v]
            cs = np.array([np.interp(grid, [q["iter"] for q in d["snap_dim"]], [q["pr"] for q in d["snap_dim"]],
                                     right=d["snap_dim"][-1]["pr"]) for d in runs])
            m, se = cs.mean(0), cs.std(0) / np.sqrt(len(cs))
            ax1.plot(grid, m, color=col, lw=2.2)
            ax1.fill_between(grid, m - se, m + se, color=col, alpha=0.16, lw=0)
        ax1.set_xscale("symlog", linthresh=100)
        ax1.set_xticks([0, 100, 1000, 10000])
        ax1.set_xlim(0, tmax); ax1.set_ylim(0, None); ax1.grid(True, alpha=0.22)
        ax1.set_ylabel("effective dimension (PR)")
        if r == 0: ax1.set_title("B. Dimensionality over training", fontweight="bold")
        if r == 1: ax1.set_xlabel("training iteration")

        # Col 2: Final cumulative PCA variance spectrum
        ax2 = axs[r, 2]
        pcs = np.arange(1, 26)
        for v, col in zip(vlist, cols):
            runs = [d for d in subH if d["vocab"] == v]
            cum = np.array([np.cumsum(d["vr"][:25]) for d in runs])
            m, se = cum.mean(0), cum.std(0) / np.sqrt(len(cum))
            pr_m = np.mean([d["pr"] for d in runs])
            uc_m = np.mean([d["unit_corr"] for d in runs])
            ax2.plot(pcs, m, color=col, lw=2.2, label=f"PR={pr_m:.1f}, <|r|>={uc_m:.2f}")
            ax2.fill_between(pcs, m - se, m + se, color=col, alpha=0.16, lw=0)
        ax2.axhline(0.90, color="#666666", ls="--", lw=0.9)
        ax2.set_xlim(1, 25); ax2.set_ylim(0, 1.03); ax2.grid(True, alpha=0.22)
        ax2.set_ylabel("cumulative PC variance")
        ax2.legend(frameon=False, fontsize=8.2, loc="lower right")
        if r == 0: ax2.set_title("C. Final PCA spectrum", fontweight="bold")
        if r == 1: ax2.set_xlabel("number of top PCs")

        # Col 3: Surface vs below-the-surface decoding (DFA solid, Trie dashed)
        ax3 = axs[r, 3]
        ks = sorted([int(k) for k in subH[0]["pc_dfa"].keys()])
        x_idx = np.arange(len(ks))
        for v, col in zip(vlist, cols):
            runs = [d for d in subH if d["vocab"] == v]
            m_d = [np.mean([d["pc_dfa"][str(k)] for d in runs]) for k in ks]
            m_t = [np.mean([d["pc_trie"][str(k)] for d in runs]) for k in ks]
            ax3.plot(x_idx, m_d, color=col, lw=2.2, ls="-", marker="o", ms=3.5)
            ax3.plot(x_idx, m_t, color=col, lw=1.8, ls="--", marker="s", ms=3.0, alpha=0.85)
        ax3.set_xticks(x_idx)
        ax3.set_xticklabels([str(k) if k < H_plot else f"All\n({H_plot})" for k in ks], fontsize=8.4)
        ax3.set_ylim(0.0, 1.04); ax3.grid(True, alpha=0.22)
        ax3.set_ylabel("linear decoding (chance-corr.)")
        if r == 0:
            ax3.set_title("D. Surface vs. deeper PCs", fontweight="bold")
            ax3.legend(handles=[
                Line2D([0], [0], color="#444444", lw=2.2, ls="-", marker="o", ms=4, label="Minimal DFA"),
                Line2D([0], [0], color="#444444", lw=1.8, ls="--", marker="s", ms=3.5, label="Trie (prefix)"),
            ], frameon=False, fontsize=8.6, loc="lower right")
        if r == 1: ax3.set_xlabel("top-k PCs")

    fig.suptitle(f"Controlled Real-English Cross: Minimal DFA vs. Trie Scaling (H = {H_plot}, 5 seeds)", fontsize=12.0, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.89, bottom=0.11, wspace=0.38, hspace=0.36)
    out = REPO / ("paper/figures/figA2_english_cross.jpg" if H_plot == 100 else f"paper/figures/archive/compare/fig_dfa_vs_trie_cross_h{H_plot}.jpg")
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    print("Saved", out)


def plot_summary(res: list[dict]) -> None:
    """Head-to-head comparison of DFA effect (1x->2x->4x at Trie=60) vs Trie effect (1x->2x->4x at DFA=25)."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 4, figsize=(14.5, 3.6), facecolor="white")
    arm_dfa = ["dfa13_trie60", "dfa25_trie60", "dfa49_trie60"]
    arm_trie = ["dfa25_trie30", "dfa25_trie60", "dfa25_trie120"]
    xs = np.array([1, 2, 4])

    specs = [
        ("iter_err03", "Steps to ≤ 3% word error", True),
        ("pr", "Effective dimension (PR)", False),
        ("unit_corr", "Unit correlation (<|r|>)", False),
        ("cos_between_dfa", "Between-DFA cosine", False),
    ]
    for ax, (key, title, logy) in zip(axs, specs):
        for H, ls, mk, alpha in ((100, "-", "o", 1.0), (32, "--", "s", 0.75)):
            for arm, col, lbl in ((arm_dfa, "#D62728", "Vary DFA (Trie=60)"), (arm_trie, "#9467BD", "Vary Trie (DFA=25)")):
                vals = [[d[key] for d in res if d["H"] == H and d["vocab"] == v and d[key] is not None] for v in arm]
                means = [np.mean(vs) if vs else np.nan for vs in vals]
                sems = [np.std(vs) / np.sqrt(len(vs)) if len(vs) > 1 else 0.0 for vs in vals]
                ax.errorbar(xs, means, yerr=sems, color=col, ls=ls, marker=mk, ms=5.5, lw=2.1, alpha=alpha, capsize=3)
        if logy:
            ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_xticks(xs); ax.set_xticklabels(["1×\n(low)", "2×\n(center)", "4×\n(high)"])
        ax.minorticks_off(); ax.grid(True, alpha=0.25)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("relative state count")

    fig.legend(handles=[
        Line2D([0], [0], color="#D62728", lw=2.2, marker="o", label="Vary DFA 13→25→49 (fixed Trie=60)"),
        Line2D([0], [0], color="#9467BD", lw=2.2, marker="o", label="Vary Trie 30→60→120 (fixed DFA=25)"),
        Line2D([0], [0], color="#444444", lw=2.0, ls="-", marker="o", label="H = 100"),
        Line2D([0], [0], color="#444444", lw=2.0, ls="--", marker="s", alpha=0.75, label="H = 32"),
    ], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=8.8)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.22, wspace=0.28)
    out = REPO / "paper/figures/archive/compare/fig_dfa_vs_trie_cross_summary.jpg"
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    print("Saved", out)


if __name__ == "__main__":
    if "--plot-only" in sys.argv and (ROOT / "analysis.json").exists():
        res = json.loads((ROOT / "analysis.json").read_text(encoding="utf-8"))
    else:
        paths = sorted(ROOT.glob("dfa*_h*/model_seed*.npz"))
        with ProcessPoolExecutor(max_workers=12) as ex:
            res = list(ex.map(analyze_one, paths))
        (ROOT / "analysis.json").write_text(json.dumps(res), encoding="utf-8")
    plot_main(res, 100)
    plot_main(res, 32)
    plot_summary(res)
