"""Compare:
  1. Direct word-identity readout from the RNN hidden state (linear classifier h_t -> word)
  2. Word-identity readout induced by the network's TRIE readout:
       P_via_trie(w | h_t) = sum_p P(w | trie=p) * P_net(trie=p | h_t)
  3. Word-identity readout induced by the network's DFA readout:
       P_via_dfa(w | h_t)  = sum_q P(w | dfa=q)  * P_net(dfa=q  | h_t)

Evaluated on all 162 models of the controlled DFA 13/25/49 x H=8..128 sweep
AND all 30 models of the 7-letter rise-then-fall English vocab (curable/comment/caption...).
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
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "h_sweep"))

from scripts.dfa_vs_trie_cross.vocabs import META, VOCABS
from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
from scripts.h_sweep.run_rise_fall_word_id import WORDS as RF_WORDS

MULTI_ROOT = REPO / "experiments" / "sgd_multi_dfa_decay"
RF_ROOT = REPO / "experiments" / "sgd_rise_fall_7let"
OUT_JSON = MULTI_ROOT / "word_vs_trie_readout.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_word_direct_vs_trie.jpg"

VNAMES = ("dfa13_trie60", "dfa25_trie60", "dfa49_trie60")
HS = (8, 12, 16, 24, 32, 48, 64, 96, 128)
SEEDS = (1, 2, 3, 4, 5, 6)


def eval_direct_vs_induced(X: np.ndarray, words_y: np.ndarray, trie_y: np.ndarray, dfa_y: np.ndarray,
                           pos_y: np.ndarray, L: int) -> dict:
    """5-fold CV (stratified on trie state so every fold has every prefix) evaluating:
      - direct word readout: linear(h -> word)
      - via-trie word readout: sum_p P(word | trie=p) * P_linear(trie=p | h)
      - via-dfa word readout:  sum_q P(word | dfa=q)  * P_linear(dfa=q  | h)
    Returns both pooled (overall) and per-position (1..L) chance-corrected accuracies.
    """
    w_classes = sorted(set(words_y))
    t_classes = sorted(set(trie_y))
    d_classes = sorted(set(dfa_y))
    wi = np.searchsorted(w_classes, words_y)
    ti = np.searchsorted(t_classes, trie_y)
    di = np.searchsorted(d_classes, dfa_y)
    nw, nt, nd = len(w_classes), len(t_classes), len(d_classes)
    ch = 1.0 / nw

    # Empirical exact transition matrices P(word | trie) and P(word | dfa) from the stream
    P_w_given_t = np.zeros((nt, nw), dtype=np.float64)
    for t_id, w_id in zip(ti, wi):
        P_w_given_t[t_id, w_id] += 1.0
    P_w_given_t /= np.maximum(P_w_given_t.sum(axis=1, keepdims=True), 1.0)

    P_w_given_d = np.zeros((nd, nw), dtype=np.float64)
    for d_id, w_id in zip(di, wi):
        P_w_given_d[d_id, w_id] += 1.0
    P_w_given_d /= np.maximum(P_w_given_d.sum(axis=1, keepdims=True), 1.0)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    pred_direct = np.empty_like(wi)
    pred_trie = np.empty_like(wi)
    pred_dfa = np.empty_like(wi)

    for tr, te in skf.split(X, ti):
        clf_w = LogisticRegression(max_iter=200, C=1.0).fit(X[tr], wi[tr])
        pred_direct[te] = clf_w.predict(X[te])

        clf_t = LogisticRegression(max_iter=200, C=1.0).fit(X[tr], ti[tr])
        pt = clf_t.predict_proba(X[te])
        # Map columns in case any class missing (shouldn't happen with stratified on ti)
        P_wt_sub = P_w_given_t[clf_t.classes_]
        pred_trie[te] = np.argmax(pt @ P_wt_sub, axis=1)

        clf_d = LogisticRegression(max_iter=200, C=1.0).fit(X[tr], di[tr])
        pd = clf_d.predict_proba(X[te])
        P_wd_sub = P_w_given_d[clf_d.classes_]
        pred_dfa[te] = np.argmax(pd @ P_wd_sub, axis=1)

    def cc(pred, mask=None):
        if mask is None:
            acc = float(np.mean(pred == wi))
        else:
            acc = float(np.mean(pred[mask] == wi[mask]))
        return (acc - ch) / (1.0 - ch)

    out = {
        "direct_all": cc(pred_direct),
        "trie_all": cc(pred_trie),
        "dfa_all": cc(pred_dfa),
        "direct_pos": {str(p + 1): cc(pred_direct, pos_y == p) for p in range(L)},
        "trie_pos": {str(p + 1): cc(pred_trie, pos_y == p) for p in range(L)},
        "dfa_pos": {str(p + 1): cc(pred_dfa, pos_y == p) for p in range(L)},
    }
    return out


def analyze_job(job: tuple[str, int, int]) -> dict:
    vname, H, seed = job
    if vname == "rise_fall_7let":
        words = list(RF_WORDS)
        mp = RF_ROOT / f"h{H}" / f"model_seed{seed}.npz"
        L = 7
        n_steps, burn = 4900, 140
    else:
        words = list(VOCABS[vname])
        mp = MULTI_ROOT / vname / f"h{H}" / f"model_seed{seed}.npz"
        L = 5
        n_steps, burn = 3500, 100

    z = np.load(mp, allow_pickle=True)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}

    lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(words, n_steps, burn, seed=42)
    xi = np.array([c2i[c] for c in lab["char"]], dtype=np.int32)
    T = np.arange(burn, len(xi))

    Wxh = z["weights_input_to_hidden"].astype(np.float64)
    Whh = z["weights_hidden_to_hidden"].astype(np.float64)
    bh = z["bias_hidden"].reshape(-1).astype(np.float64)

    h = np.zeros(H)
    hs = np.empty((len(xi), H))
    for t, c in enumerate(xi):
        h = np.tanh(Wxh[:, c] + Whh @ h + bh)
        hs[t] = h

    X = hs[T]
    trie_y = np.array([str(v) for v in lab["prefix"][burn:]])
    dfa_y = np.array([str(v) for v in lab["dfa"][burn:]])
    res = eval_direct_vs_induced(X, cur_w[T], trie_y, dfa_y, pos_in_w[T], L)
    return {"vname": vname, "H": H, "seed": seed, "L": L, **res}


def plot_figure(runs: list[dict]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 1, figsize=(6.8, 4.5), facecolor="white")

    hs_arr = np.array(HS, dtype=float)
    sub3 = [r for r in runs if r["vname"] in VNAMES]

    def curve_stats(key):
        means, ses = [], []
        for H in HS:
            per_seed = [
                np.mean([r[key] for r in sub3 if r["H"] == H and r["seed"] == s])
                for s in SEEDS
            ]
            means.append(np.mean(per_seed))
            ses.append(np.std(per_seed) / np.sqrt(len(per_seed)))
        return np.array(means), np.array(ses)

    m_tri, se_tri = curve_stats("trie_all")
    m_dir, se_dir = curve_stats("direct_all")
    m_dfa, se_dfa = curve_stats("dfa_all")

    ax.errorbar(hs_arr, m_tri, yerr=se_tri, color="#CC79A7", ls="--", marker="s", ms=6.2, lw=2.4, capsize=3.0,
                label="word via trie readout", zorder=4)
    ax.errorbar(hs_arr, m_dir, yerr=se_dir, color="#2171b5", ls="-", marker="o", ms=6.4, lw=2.6, capsize=3.0,
                label="direct word readout", zorder=5)
    ax.errorbar(hs_arr, m_dfa, yerr=se_dfa, color="#D62728", ls=":", marker="+", ms=7.6, lw=2.4, capsize=2.5,
                label="word via DFA readout", zorder=3)

    ax.fill_between(hs_arr, m_dir, m_tri, color="#CC79A7", alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(0.25, 0.92); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (network capacity)")
    ax.set_ylabel("word-identity decoding\n(chance-corrected)")
    ax.set_title("No word clusters: direct word readout lags trie readout at every H\n(mean across DFA 13, 25, 49; 12 five-letter words, 6 seeds)",
                 fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.8, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG)


if __name__ == "__main__":
    if "--plot-only" in sys.argv and OUT_JSON.exists():
        plot_figure(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    else:
        jobs = [(v, H, s) for v in VNAMES for H in HS for s in SEEDS]
        jobs += [("rise_fall_7let", H, s) for H in (8, 12, 16, 32, 128) for s in SEEDS]
        print(f"Evaluating direct vs. via-trie vs. via-DFA word readout on {len(jobs)} models...", flush=True)
        with ProcessPoolExecutor(max_workers=12) as ex:
            runs = list(ex.map(analyze_job, jobs))
        OUT_JSON.write_text(json.dumps(runs), encoding="utf-8")
        print("Saved", OUT_JSON, flush=True)

        # Print quick summary
        for vn in (*VNAMES, "rise_fall_7let"):
            sub = [r for r in runs if r["vname"] == vn]
            d_all = np.mean([r["direct_all"] for r in sub])
            t_all = np.mean([r["trie_all"] for r in sub])
            q_all = np.mean([r["dfa_all"] for r in sub])
            diff = np.mean([r["direct_all"] - r["trie_all"] for r in sub])
            print(f"  {vn:15s}: direct={d_all:.3f}, via_trie={t_all:.3f}, via_dfa={q_all:.3f}, mean(direct-trie)={diff:+.3f}", flush=True)
        plot_figure(runs)
