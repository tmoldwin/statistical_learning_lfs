"""Generate standalone 1x2 Figure 7: linear word-identity readout as a function of position
within the word across mixed-length English vocabularies (H=100, n=46 vocabularies with >=3 words).

A: Position from word start (0 = start .. 5).
B: Letters remaining until word end (5 .. 0 = word end).
Compares full hidden state (all 100 units), top 5 PCs (dominant DFA subspace), and the DFA-state oracle.
"""

from __future__ import annotations

import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(r"c:\Code\statistical_learning")
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
CKPT_DIR = SCRATCH / "checkpoints"
OUT_PATH = REPO / "paper" / "figures" / "compare" / "fig07_word_readout_by_position.jpg"

sys.path.insert(0, str(SCRATCH))
sys.path.insert(0, str(REPO))

import vocab_mixed_dfa as vmd
from vocab_diagrams import build_minimized_vocabulary_automaton


def rollout_model(npz, words: list[str], n_steps: int = 1800, burn: int = 200, seed: int = 42):
    Wxh = npz["weights_input_to_hidden"]
    Whh = npz["weights_hidden_to_hidden"]
    bh = npz["bias_hidden"].reshape(-1)
    chars = [str(c) for c in npz["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    dfa = build_minimized_vocabulary_automaton(list(words))
    rng = np.random.default_rng(seed)

    seq_c, w_lbl, pb, pe, ds, prefs = [], [], [], [], [], []
    while len(seq_c) < n_steps + burn:
        w = words[int(rng.integers(0, len(words)))]
        L = len(w)
        st = dfa.dfa.start
        for i, ch in enumerate(w):
            st = dfa.dfa.transition(st, ch)
            seq_c.append(ch)
            w_lbl.append(w)
            pb.append(i)
            pe.append(L - 1 - i)
            ds.append(st)
            prefs.append(w[: i + 1])

    H = Whh.shape[0]
    h = np.zeros(H, dtype=float)
    hs = np.empty((len(seq_c), H), dtype=float)
    for t, ch in enumerate(seq_c):
        h = np.tanh(Wxh[:, c2i[ch]] + Whh @ h + bh)
        hs[t] = h

    s = slice(burn, burn + n_steps)
    return (
        hs[s],
        np.array(w_lbl[s]),
        np.array(pb[s], dtype=int),
        np.array(pe[s], dtype=int),
        np.array(ds[s]),
        np.array(prefs[s]),
    )


def eval_word_by_pos(hs: np.ndarray, words_t: np.ndarray, pos_t: np.ndarray, dfa_t: np.ndarray, pref_t: np.ndarray, max_pos: int = 6):
    uniq_w = sorted(set(words_t))
    if len(uniq_w) < 2:
        return None
    w2i = {w: i for i, w in enumerate(uniq_w)}
    y = np.array([w2i[w] for w in words_t], dtype=int)
    K = len(uniq_w)
    chance = 1.0 / K

    pca10_all = PCA(n_components=min(10, hs.shape[1])).fit_transform(hs)
    pca5 = pca10_all[:, : min(5, pca10_all.shape[1])]
    pca10 = pca10_all
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    pred_full = np.empty_like(y)
    pred_pca10 = np.empty_like(y)
    pred_pca5 = np.empty_like(y)
    for tr, te in skf.split(hs, y):
        clf_f = LogisticRegression(max_iter=300, C=2.0)
        clf_f.fit(hs[tr], y[tr])
        pred_full[te] = clf_f.predict(hs[te])

        clf_10 = LogisticRegression(max_iter=300, C=2.0)
        clf_10.fit(pca10[tr], y[tr])
        pred_pca10[te] = clf_10.predict(pca10[te])

        clf_5 = LogisticRegression(max_iter=300, C=2.0)
        clf_5.fit(pca5[tr], y[tr])
        pred_pca5[te] = clf_5.predict(pca5[te])

    dfa_majority = {st: Counter(y[dfa_t == st]).most_common(1)[0][0] for st in set(dfa_t)}
    pred_oracle = np.array([dfa_majority[st] for st in dfa_t], dtype=int)

    pref_majority = {pf: Counter(y[pref_t == pf]).most_common(1)[0][0] for pf in set(pref_t)}
    pred_pref_oracle = np.array([pref_majority[pf] for pf in pref_t], dtype=int)

    acc_full = np.full(max_pos, np.nan)
    acc_pca10 = np.full(max_pos, np.nan)
    acc_pca5 = np.full(max_pos, np.nan)
    acc_orac = np.full(max_pos, np.nan)
    acc_pref = np.full(max_pos, np.nan)
    for p in range(max_pos):
        idx = np.where(pos_t == p)[0]
        if len(idx) < 20 or len(set(y[idx])) < 2:
            continue
        acc_full[p] = (float(np.mean(pred_full[idx] == y[idx])) - chance) / (1.0 - chance)
        acc_pca10[p] = (float(np.mean(pred_pca10[idx] == y[idx])) - chance) / (1.0 - chance)
        acc_pca5[p] = (float(np.mean(pred_pca5[idx] == y[idx])) - chance) / (1.0 - chance)
        acc_orac[p] = (float(np.mean(pred_oracle[idx] == y[idx])) - chance) / (1.0 - chance)
        acc_pref[p] = (float(np.mean(pred_pref_oracle[idx] == y[idx])) - chance) / (1.0 - chance)
    return acc_full, acc_pca10, acc_pca5, acc_orac, acc_pref


def mean_sem(arr: np.ndarray):
    n = np.maximum(np.sum(np.isfinite(arr), axis=0), 1)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(n)


def main():
    runs = list(vmd.iter_runs())
    m_beg = {"full": [], "pca5": [], "orac": []}
    m_end = {"full": [], "pca5": [], "orac": []}
    n_used = 0
    for r in runs:
        words = list(r["words"])
        if len(words) < 3:
            continue
        rid = f"r{int(r['run_id']):02d}"
        npz = np.load(CKPT_DIR / f"{rid}_seed1.npz", allow_pickle=True)
        hs, w_t, pb, pe, ds = rollout_model(npz, words, n_steps=1800, seed=42)
        rb = eval_word_by_pos(hs, w_t, pb, ds, max_pos=6)
        re = eval_word_by_pos(hs, w_t, pe, ds, max_pos=6)
        if rb is None or re is None:
            continue
        n_used += 1
        for k, arr in zip(("full", "pca5", "orac"), rb):
            m_beg[k].append(arr)
        for k, arr in zip(("full", "pca5", "orac"), re):
            m_end[k].append(arr)

    print(f"Evaluated {n_used} mixed-length vocabularies.", flush=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.4,
        "ytick.labelsize": 9.4,
        "axes.labelsize": 10.2,
    })
    fig = plt.figure(figsize=(11.4, 4.35), facecolor="white")
    gs = gridspec.GridSpec(1, 2, left=0.085, right=0.975, top=0.895, bottom=0.255, wspace=0.22)

    COL_FULL = "#D55E00"
    COL_PCA5 = "#0072B2"
    COL_ORAC = "#444444"
    xs = np.arange(6)

    for col, (data_dict, reverse_x, xlabel, letter) in enumerate([
        (m_beg, False, "position from word start", "A"),
        (m_end, True, "letters remaining until word end", "B"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        for key, col_c, ls, mk in [
            ("full", COL_FULL, "-", "o"),
            ("pca5", COL_PCA5, "-", "s"),
            ("orac", COL_ORAC, "--", "^"),
        ]:
            arr = np.asarray(data_dict[key], dtype=float)
            ym, yse = mean_sem(arr)
            if reverse_x:
                ym, yse = ym[::-1], yse[::-1]
            mask = np.isfinite(ym)
            ax.fill_between(xs[mask], ym[mask] - yse[mask], ym[mask] + yse[mask], color=col_c, alpha=0.16, zorder=2)
            ax.plot(xs[mask], ym[mask], color=col_c, ls=ls, lw=2.3, marker=mk, markersize=6.0,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=4)

        ax.set_xticks(xs)
        if reverse_x:
            ax.set_xticklabels([f"{int(v)}" + ("\n(end)" if v == 0 else "") for v in xs[::-1]])
        else:
            ax.set_xticklabels([f"{int(v)}" + ("\n(start)" if v == 0 else "") for v in xs])
        ax.set_xlabel(xlabel)
        if col == 0:
            ax.set_ylabel("word readout (chance-corr.)")
        ax.set_ylim(-0.06, 1.06)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.24)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(-0.13 if col == 0 else -0.10, 1.05, letter, transform=ax.transAxes,
                fontsize=14.5, fontweight="bold", va="bottom", ha="left", color="#111111")

    handles = [
        Line2D([0], [0], color=COL_FULL, lw=2.3, marker="o", markersize=6.2, label="full hidden state (all 100 units)"),
        Line2D([0], [0], color=COL_PCA5, lw=2.3, marker="s", markersize=6.2, label="top 5 PCs (dominant DFA subspace)"),
        Line2D([0], [0], color=COL_ORAC, lw=2.0, ls="--", marker="^", markersize=6.2, label="DFA-state oracle"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.02),
               ncol=3, frameon=False, fontsize=9.8, handlelength=2.2, columnspacing=2.0)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
