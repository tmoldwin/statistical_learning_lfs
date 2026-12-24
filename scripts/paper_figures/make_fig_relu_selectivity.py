"""Deep single-unit selectivity analysis of unconstrained ReLU RNNs across the 100x100 sweep
and the 7-word demo (seed 5).

Panel A: Unit-level selectivity census across all active units (% of active units with
         active-floored SI >= 0.7): raw (uncontrolled) vs. controlling for k0, DFA, and
         both (DFA, k0).
Panel B: Distribution of single-unit within-char DFA SI (init vs. trained).
Panel C: Lifetime sparsity & active DFA states vs. minimal DFA size.
Panel D: Mean single-unit DFA selectivity vs. capacity load (DFA / H).
Panel E: Exact 5-piece Venn variance partition (5-fold block CV R²) vs. capacity load.

Outputs:
  experiments/relu_paper/sgd_2d_100x100_rich/relu_selectivity_deep.json
  paper/figures/relu/fig_relu_selectivity_overview.jpg
  paper/figures/relu/fig_relu_exemplar_units.jpg
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["RNN_VARIANT"] = "relu"
os.environ["DEMO_SEED"] = "5"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO),
    str(REPO / "scripts" / "sweep"),
    str(REPO / "scripts" / "paper_figures" / "lib"),
]

from probe_utils import BURN, build_stream_with_word_meta  # noqa: E402
import rnn.variant  # noqa: E402, F401  (registers no-errorbar legend handler)

RICH = REPO / "experiments" / "relu_paper" / "sgd_2d_100x100_rich"
OUT_JSON = RICH / "relu_selectivity_deep.json"
OUT_FIG = REPO / "paper" / "figures" / "relu" / "fig_relu_selectivity_overview.jpg"
OUT_EX = REPO / "paper" / "figures" / "relu" / "fig_relu_exemplar_units.jpg"

N_PROBE_DEEP = 4000
N_FOLDS = 5
SI_THRESH = 0.70     # preferred state fires >= 5.67x mean of other states
ACT_FLOOR = 0.10     # stratum peak must be >= 10% of unit global peak to avoid silent-state noise


def unit_si_vec(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    states = np.unique(y)
    K = len(states)
    if K < 2:
        return np.full(X.shape[1], np.nan)
    means = np.vstack([X[y == s].mean(axis=0) for s in states])
    rmax = means.max(axis=0)
    rrest = (means.sum(axis=0) - rmax) / (K - 1)
    denom = rmax + rrest
    out = np.full(X.shape[1], np.nan)
    ok = denom > 1e-8
    out[ok] = (rmax[ok] - rrest[ok]) / denom[ok]
    return out


def cond_si_active(X: np.ndarray, y_target: np.ndarray, y_ctrl: np.ndarray,
                   act_floor: float = ACT_FLOOR) -> np.ndarray:
    """Mean per-unit SI over y_target restricted to strata of y_ctrl that contain >=2 values
    of y_target AND where the unit fires meaningfully (rmax_stratum >= act_floor * global_max_u).
    Units that never fire meaningfully in any multi-valued stratum receive 0.0.
    """
    H = X.shape[1]
    gmax = X.max(axis=0)
    per_c = []
    for c in np.unique(y_ctrl):
        m_c = (y_ctrl == c)
        states_c = np.unique(y_target[m_c])
        if len(states_c) < 2:
            continue
        means = np.vstack([X[m_c & (y_target == s)].mean(axis=0) for s in states_c])
        rmax = means.max(axis=0)
        rrest = (means.sum(axis=0) - rmax) / (len(states_c) - 1)
        denom = rmax + rrest
        si_c = np.full(H, np.nan)
        ok = (denom > 1e-8) & (rmax >= act_floor * gmax)
        si_c[ok] = (rmax[ok] - rrest[ok]) / denom[ok]
        per_c.append(si_c)
    if not per_c:
        return np.zeros(H, dtype=np.float64)
    M = np.vstack(per_c)
    out = np.zeros(H, dtype=np.float64)
    for u in range(H):
        v = M[:, u]
        v = v[np.isfinite(v)]
        if len(v) > 0:
            out[u] = float(np.mean(v))
    return out


def within_char_si(X: np.ndarray, y_target: np.ndarray, y_k0: np.ndarray) -> np.ndarray:
    """Mean per-unit SI over y_target within each character k0 (NaN if no active multi-state char)."""
    H = X.shape[1]
    gmax = X.max(axis=0)
    per_c = []
    for c in np.unique(y_k0):
        m_c = (y_k0 == c)
        states_c = np.unique(y_target[m_c])
        if len(states_c) < 2:
            continue
        means = np.vstack([X[m_c & (y_target == s)].mean(axis=0) for s in states_c])
        rmax = means.max(axis=0)
        rrest = (means.sum(axis=0) - rmax) / (len(states_c) - 1)
        denom = rmax + rrest
        si_c = np.full(H, np.nan)
        ok = (denom > 1e-8) & (rmax >= ACT_FLOOR * gmax)
        si_c[ok] = (rmax[ok] - rrest[ok]) / denom[ok]
        per_c.append(si_c)
    if not per_c:
        return np.full(H, np.nan)
    M = np.vstack(per_c)
    out = np.full(H, np.nan)
    for u in range(H):
        v = M[:, u]
        v = v[np.isfinite(v)]
        if len(v) > 0:
            out[u] = float(np.mean(v))
    return out


def _joint(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
    out = y1.astype(np.int64) * (int(y2.max()) + 1) + y2.astype(np.int64)
    return np.unique(out, return_inverse=True)[1]


def cv_group_r2(X: np.ndarray, y: np.ndarray, n_splits: int = N_FOLDS) -> float:
    """Contiguous block K-fold CV R² for a single categorical predictor (mean across active units)."""
    N, _ = X.shape
    sst_all = np.sum((X - X.mean(axis=0)) ** 2, axis=0)
    ok = sst_all > 1e-12
    if not ok.any():
        return float("nan")
    Xa = X[:, ok]
    folds = (np.arange(N) * n_splits) // N
    sse = np.zeros(Xa.shape[1], dtype=np.float64)
    sst = np.zeros(Xa.shape[1], dtype=np.float64)
    K = int(y.max()) + 1
    for f in range(n_splits):
        te = (folds == f)
        tr = ~te
        Xtr, Xte = Xa[tr], Xa[te]
        ytr, yte = y[tr], y[te]
        mu = Xtr.mean(axis=0)
        sst += np.sum((Xte - mu) ** 2, axis=0)
        counts = np.bincount(ytr, minlength=K)
        means = np.broadcast_to(mu, (K, Xa.shape[1])).copy()
        for s in np.where(counts > 0)[0]:
            means[s] = Xtr[ytr == s].mean(axis=0)
        sse += np.sum((Xte - means[yte]) ** 2, axis=0)
    return float(np.mean(1.0 - sse / np.maximum(sst, 1e-12)))


def variance_decomp_4way(X: np.ndarray, y_k0: np.ndarray, y_dfa: np.ndarray, y_trie: np.ndarray):
    """Per-unit in-sample SS decomposition (used for selecting exemplar units in 7-word demo)."""
    H = X.shape[1]
    mu = X.mean(axis=0, keepdims=True)
    ss_tot = np.sum((X - mu) ** 2, axis=0)

    def ss_between(y):
        ss = np.zeros(H, dtype=np.float64)
        for s in np.unique(y):
            m = (y == s)
            ss += m.sum() * (X[m].mean(axis=0) - mu[0]) ** 2
        return ss

    y_k0_dfa = _joint(y_dfa, y_k0)
    ss_k0 = ss_between(y_k0)
    ss_k0_dfa = ss_between(y_k0_dfa)
    ss_trie = ss_between(y_trie)

    r2_k0 = np.full(H, np.nan)
    dr2_dfa = np.full(H, np.nan)
    dr2_trie = np.full(H, np.nan)
    r2_res = np.full(H, np.nan)
    ok = ss_tot > 1e-12
    r2_k0[ok] = np.clip(ss_k0[ok] / ss_tot[ok], 0.0, 1.0)
    r2_dfa_tot = np.clip(ss_k0_dfa[ok] / ss_tot[ok], 0.0, 1.0)
    r2_trie_tot = np.clip(ss_trie[ok] / ss_tot[ok], 0.0, 1.0)
    dr2_dfa[ok] = np.clip(r2_dfa_tot - r2_k0[ok], 0.0, 1.0)
    dr2_trie[ok] = np.clip(r2_trie_tot - r2_dfa_tot, 0.0, 1.0)
    r2_res[ok] = np.clip(1.0 - r2_trie_tot, 0.0, 1.0)
    return r2_k0, dr2_dfa, dr2_trie, r2_res


def active_state_fraction(X: np.ndarray, y_dfa: np.ndarray, thresh: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    states = np.unique(y_dfa)
    means = np.vstack([X[y_dfa == s].mean(axis=0) for s in states])
    rmax = means.max(axis=0)
    ok = rmax > 1e-8
    n_act = np.full(X.shape[1], np.nan)
    f_act = np.full(X.shape[1], np.nan)
    cnt = np.sum(means >= thresh * rmax[None, :], axis=0)
    n_act[ok] = cnt[ok]
    f_act[ok] = cnt[ok] / len(states)
    return f_act, n_act


def eval_one(job):
    dfa_n, H, Wxh0, Whh0, bh0, Wxh1, Whh1, bh1, words, chars, vid = job
    lab, *_ = build_stream_with_word_meta(words, N_PROBE_DEEP, BURN, seed=100 + vid)
    c2i = {c: i for i, c in enumerate(chars)}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    T = np.arange(BURN, L)
    ys = {
        "k0":   seq[T],
        "dfa":  np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)[1],
        "trie": np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)[1],
        "k1":   seq[T - 1],
        "k2":   seq[T - 2],
        "k3":   seq[T - 3],
        "k4":   seq[T - 4],
    }
    y_dk = _joint(ys["dfa"], ys["k0"])

    res = {"dfa_n": dfa_n, "H": H, "ratio": dfa_n / H}
    for tag, (Wxh, Whh, bh) in [("0", (Wxh0, Whh0, bh0)), ("1", (Wxh1, Whh1, bh1))]:
        h = np.zeros(H, dtype=np.float64)
        X = np.empty((L - BURN, H), dtype=np.float64)
        for t in range(L):
            h = np.maximum(0.0, np.clip(Wxh[:, seq[t]] + Whh @ h + bh, -50.0, 50.0))
            if t >= BURN:
                X[t - BURN] = h
        if not np.isfinite(X).all():
            return None
        act = (X.max(axis=0) > 1e-8) & (X.var(axis=0) > 1e-12)
        res[f"n_act_{tag}"] = int(act.sum())
        res[f"zero_{tag}"] = float(np.mean(X <= 1e-8))
        res[f"dead_{tag}"] = float(np.mean(~act))

        si_wc = within_char_si(X, ys["dfa"], ys["k0"])
        fin = np.isfinite(si_wc)
        res[f"si_wc_{tag}"] = float(np.mean(si_wc[fin])) if fin.any() else float("nan")
        res[f"si_wc_units_{tag}"] = [float(x) for x in si_wc[fin]]
        res[f"si_dfa_{tag}"] = float(np.nanmean(unit_si_vec(X, ys["dfa"])))
        # Joint per-unit (SI_{k0|DFA}, SI_{DFA|k0}) for active units (Panel B)
        si_dfa_k0_act = cond_si_active(X, ys["dfa"], ys["k0"])[act]
        si_k0_dfa_act = cond_si_active(X, ys["k0"], ys["dfa"])[act]
        res[f"pair_k0dfa_{tag}"] = [round(float(x), 3) for x in si_k0_dfa_act]
        res[f"pair_dfak0_{tag}"] = [round(float(x), 3) for x in si_dfa_k0_act]

        f_act, n_act = active_state_fraction(X, ys["dfa"], thresh=0.10)
        res[f"fact_{tag}"] = float(np.nanmean(f_act))
        res[f"nact_{tag}"] = float(np.nanmean(n_act))

        # Global 5-piece Venn variance partition (5-fold block CV R², for Panel E: init & trained)
        r_k0 = cv_group_r2(X, ys["k0"])
        r_dfa = cv_group_r2(X, ys["dfa"])
        r_dk = cv_group_r2(X, y_dk)
        r_trie = cv_group_r2(X, ys["trie"])
        res[f"v_shared_{tag}"]   = r_k0 + r_dfa - r_dk
        res[f"v_uniq_dfa_{tag}"] = r_dk - r_k0
        res[f"v_uniq_k0_{tag}"]  = r_dk - r_dfa
        res[f"v_trie_ext_{tag}"] = r_trie - r_dk
        res[f"v_resid_{tag}"]    = 1.0 - r_trie

        # Per-unit selectivity census counts (active units with SI >= SI_THRESH; both init and trained).
        # Controlled counts are strict subsets of raw-selective units (surviving the control),
        # eliminating small-K upward bias in within-DFA strata (where K_stratum ≈ 2-3 vs V ≈ 10).
        for tk, y in ys.items():
            m_raw = np.nan_to_num(unit_si_vec(X, y)[act], nan=0.0) >= SI_THRESH
            res[f"cnt_raw_{tk}_{tag}"] = int(np.sum(m_raw))
            m_k0 = m_raw & (cond_si_active(X, y, ys["k0"])[act] >= SI_THRESH) if tk != "k0" else None
            m_dfa = m_raw & (cond_si_active(X, y, ys["dfa"])[act] >= SI_THRESH) if tk != "dfa" else None
            if m_k0 is not None:
                res[f"cnt_k0_{tk}_{tag}"] = int(np.sum(m_k0))
            if m_dfa is not None:
                res[f"cnt_dfa_{tk}_{tag}"] = int(np.sum(m_dfa))
            if tk not in ("k0", "dfa"):
                m_dk = m_k0 & m_dfa & (cond_si_active(X, y, y_dk)[act] >= SI_THRESH)
                res[f"cnt_dk_{tk}_{tag}"] = int(np.sum(m_dk))
    return res


def plot_overview(rows: list[dict]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig = plt.figure(figsize=(15.4, 4.3), facecolor="white", layout="constrained")
    axs = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.22, 0.96, 1.05]})

    # Consistent palette across Panels A and C
    C_RAW         = "#C8C8C8"
    C_DFA_BASE    = "#1E6FD9"
    C_K0_BASE     = "#E63946"
    C_BEYOND      = "#222222"
    C_SHARED_LINE = "#936EA8"
    C_RESID       = "#E69F00"

    # ---- A: Selective units by target, paired init (left) vs. trained (right) ----
    ax = axs[0]
    targs = [
        ("k0",   "0 back\n(cur)"),
        ("dfa",  "min.\nDFA"),
        ("trie", "prefix\n(trie)"),
        ("k1",   "1 back"),
        ("k2",   "2 back"),
        ("k3",   "3 back"),
        ("k4",   "4 back"),
    ]
    dx = 0.20
    ws = (0.37, 0.28, 0.19, 0.11)
    for side, tag in [(-dx, "0"), (+dx, "1")]:
        n_act_tot = sum(r[f"n_act_{tag}"] for r in rows)
        for i, (tk, _) in enumerate(targs):
            p_raw = 100.0 * sum(r[f"cnt_raw_{tk}_{tag}"] for r in rows) / n_act_tot
            p_k0  = None if tk == "k0"  else 100.0 * sum(r[f"cnt_k0_{tk}_{tag}"]  for r in rows) / n_act_tot
            p_dfa = None if tk == "dfa" else 100.0 * sum(r[f"cnt_dfa_{tk}_{tag}"] for r in rows) / n_act_tot
            p_dk  = None if tk in ("k0", "dfa") else 100.0 * sum(r[f"cnt_dk_{tk}_{tag}"] for r in rows) / n_act_tot
            x = i + side
            ax.bar(x, p_raw, width=ws[0], color=C_RAW, alpha=0.50, edgecolor="#555", lw=0.5, zorder=2)
            if p_k0 is not None:
                ax.bar(x, p_k0, width=ws[1], color=C_DFA_BASE, alpha=0.86, edgecolor="#1A3B6E", lw=0.5, zorder=3)
            if p_dfa is not None:
                ax.bar(x, p_dfa, width=ws[2], color=C_K0_BASE, alpha=0.90, edgecolor="#6E1A22", lw=0.5, zorder=4)
            if p_dk is not None:
                ax.bar(x, p_dk, width=ws[3], color=C_BEYOND, alpha=0.95, edgecolor="#111", lw=0.5, zorder=5)
    n0 = sum(r["n_act_0"] for r in rows)
    n1 = sum(r["n_act_1"] for r in rows)
    ax.text(0 - dx, 100.0 * sum(r["cnt_raw_k0_0"] for r in rows) / n0 + 1.8, "init", ha="center", va="bottom", fontsize=7.2, color="#333")
    ax.text(0 + dx, 100.0 * sum(r["cnt_raw_k0_1"] for r in rows) / n1 + 1.8, "trained", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#111")
    ax.axvline(2.5, color="#AAAAAA", ls=":", lw=1.0)
    ax.set_xticks(range(len(targs)))
    ax.set_xticklabels([l for _, l in targs], fontsize=8.3)
    ax.set_ylim(0, 96)
    ax.set_ylabel(f"% of active units selective (SI ≥ {SI_THRESH:.1f})")
    ax.set_title("A. Selective units by target (init vs. trained)", fontweight="bold", loc="left", fontsize=9.8)
    ax.grid(True, axis="y", alpha=0.22)
    leg_a = [
        Patch(facecolor=C_RAW, alpha=0.50, edgecolor="#666", label="uncontrolled (raw)"),
        Patch(facecolor=C_DFA_BASE, alpha=0.84, edgecolor="#1A3B6E", label="controlling for k0"),
        Patch(facecolor=C_K0_BASE, alpha=0.90, edgecolor="#6E1A22", label="controlling for DFA"),
        Patch(facecolor=C_BEYOND, alpha=0.95, edgecolor="#111", label="controlling for both"),
    ]
    ax.legend(handles=leg_a, frameon=False, loc="upper right", fontsize=7.9)

    # ---- B: Distribution of single-unit SI_{DFA|k0} across all units ----
    ax = axs[1]
    u0 = np.concatenate([r["si_wc_units_0"] for r in rows])
    u1 = np.concatenate([r["si_wc_units_1"] for r in rows])
    bins = np.linspace(0, 1, 32)
    ax.hist(u0, bins=bins, density=True, color="#888888", alpha=0.45, edgecolor="none",
            label=f"init (med {np.median(u0):.2f})")
    ax.hist(u1, bins=bins, density=True, color="#D62728", alpha=0.65, edgecolor="#222", lw=0.3,
            label=f"trained (med {np.median(u1):.2f})")
    ax.axvline(SI_THRESH, color="#222222", ls=":", lw=1.3, label=f"SI = {SI_THRESH:.1f} threshold")
    ax.axvline(np.median(u1), color="#900", ls="--", lw=1.4)
    ax.set_xlabel(r"unit within-char DFA SI  ($\mathrm{SI}_{\mathrm{DFA}|k_0}$)")
    ax.set_ylabel("density")
    ax.set_title(f"B. Within-char DFA SI (n={len(u1):,})", fontweight="bold", loc="left", fontsize=9.8)
    ax.grid(True, alpha=0.20)
    ax.legend(frameon=False, loc="upper center", fontsize=8.0)

    # ---- C: Exact 5-piece variance partition vs capacity load (trained vs init) ----
    ratios = np.array([r["ratio"] for r in rows], float)
    edges = np.geomspace(0.08, 5.5, 11)
    rx = []
    agg_keys = (
        "v_shared_0", "v_uniq_dfa_0", "v_uniq_k0_0", "v_trie_ext_0", "v_resid_0",
        "v_shared_1", "v_uniq_dfa_1", "v_uniq_k0_1", "v_trie_ext_1", "v_resid_1",
    )
    agg_r = {k: ([], []) for k in agg_keys}
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ratios >= a) & (ratios < b)
        if m.sum() >= 3:
            rx.append(np.sqrt(a * b))
            for k in agg_keys:
                vs = np.array([rows[i][k] for i in np.where(m)[0]], float)
                agg_r[k][0].append(float(np.nanmean(vs)))
                agg_r[k][1].append(float(np.nanstd(vs) / np.sqrt(m.sum())))

    ax = axs[2]
    comps = [
        ("v_shared",   "shared (DFA & k0)",     C_SHARED_LINE, dict(fmt="-o",  alpha=0.85, lw=2.0, ms=4.5, zorder=4),
                                                               dict(fmt=":o",  alpha=0.55, lw=1.5, ms=3.6, mfc="white", mew=1.1, zorder=2)),
        ("v_uniq_dfa", "DFA only (beyond k0)",  C_DFA_BASE,    dict(fmt="-o",  alpha=0.90, lw=2.0, ms=4.5, zorder=4),
                                                               dict(fmt=":o",  alpha=0.55, lw=1.5, ms=3.6, mfc="white", mew=1.1, zorder=2)),
        ("v_uniq_k0",  "k0 only (beyond DFA)",  C_K0_BASE,     dict(fmt="-o",  alpha=0.90, lw=2.0, ms=4.5, zorder=5),
                                                               dict(fmt=":o",  alpha=0.60, lw=1.5, ms=3.6, mfc="white", mew=1.1, zorder=3)),
        ("v_trie_ext", "trie beyond (DFA, k0)", C_BEYOND,      dict(fmt="--s", alpha=0.95, lw=1.8, ms=6.0, mfc="none", mew=1.4, zorder=7),
                                                               dict(fmt=":s",  alpha=0.45, lw=1.2, ms=3.5, mfc="none", mew=1.0, zorder=1)),
        ("v_resid",    "residual (prev-word)",  C_RESID,       dict(fmt="-o",  alpha=0.92, lw=2.0, ms=4.0, zorder=6),
                                                               dict(fmt=":o",  alpha=0.45, lw=1.2, ms=3.2, mfc="white", mew=1.0, zorder=1)),
    ]
    comp_handles = []
    for key, lbl, col, kw1, kw0 in comps:
        eb1 = ax.errorbar(rx, agg_r[f"{key}_1"][0], agg_r[f"{key}_1"][1], color=col, capsize=2.2, label=lbl, **kw1)
        ax.errorbar(rx, agg_r[f"{key}_0"][0], agg_r[f"{key}_0"][1], color=col, capsize=1.8, **kw0)
        comp_handles.append(eb1)
    ax.axvline(1.0, color="#D62728", ls="--", lw=1.2, alpha=0.75)
    ax.text(1.04, 1.01, "DFA = H", color="#D62728", fontsize=7.6, va="top", ha="left", alpha=0.85)
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "5"])
    ax.set_ylim(-0.03, 1.05); ax.set_xlabel("capacity load  DFA / H"); ax.set_ylabel("fraction of single-unit variance")
    ax.set_title("C. Variance components vs. capacity load", fontweight="bold", loc="left", fontsize=9.8)
    ax.grid(True, alpha=0.22)
    style_handles = [
        Line2D([0], [0], color="none", label=""),
        Line2D([0], [0], color="#777777", lw=2.0, ls="-", marker="o", ms=4.5, label="trained"),
        Line2D([0], [0], color="#777777", lw=1.5, ls=":", marker="o", ms=3.8, mfc="white", mew=1.2, label="init"),
    ]
    ax.legend(handles=comp_handles + style_handles, frameon=False,
              loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.9)

    fig.suptitle(f"Unconstrained ReLU: single-unit selectivity & variance decomposition ({len(rows)} tightly-solved 100×100 runs)",
                 fontsize=11.4, fontweight="bold")
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


def plot_exemplars_7word() -> None:
    """Plot 8 exemplar units from the 7-word ReLU demo (seed 5) across all 23 prefixes, colored by minimal DFA state."""
    import generate_fig2_fig3_clean as g23
    D = g23.compute_shared_data()
    uniq_p, cond_h, cond_dfa = D["uniq_p"], D["cond_h"], D["cond_dfa"]
    p_order, state_to_color = D["p_order"], D["state_to_color"]
    hs_all, lbl_all = D["hs_all"], D["lbl_all"]

    y_dfa = np.unique(np.array(lbl_all["dfa"]), return_inverse=True)[1]
    y_k0 = np.unique(np.array(lbl_all["char"]), return_inverse=True)[1]
    y_trie = np.unique(np.array(lbl_all["prefix"]), return_inverse=True)[1]
    si_wc = within_char_si(hs_all, y_dfa, y_k0)
    _, dr2_dfa, _, _ = variance_decomp_4way(hs_all, y_k0, y_dfa, y_trie)

    valid = [u for u in range(cond_h.shape[1]) if np.isfinite(si_wc[u]) and cond_h[:, u].max() > 0.3]
    valid.sort(key=lambda u: -dr2_dfa[u])
    picks = valid[:8]

    ord_p = [uniq_p[i] for i in p_order]
    ord_cols = [state_to_color[cond_dfa[i]] for i in p_order]
    H_ord = cond_h[p_order]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 4, figsize=(13.6, 5.6), sharex=True, facecolor="white", layout="constrained")
    xs = np.arange(len(ord_p))
    for ax, u in zip(axs.flat, picks):
        ax.bar(xs, H_ord[:, u], color=ord_cols, edgecolor="#222", lw=0.4, width=0.82)
        ax.set_title(rf"Unit {u}:  $\mathrm{{SI}}_{{\mathrm{{DFA}}|k_0}}$={si_wc[u]:.2f},  $\Delta R^2_{{\mathrm{{DFA}}}}$={dr2_dfa[u]:.2f}",
                     fontsize=9.0, fontweight="bold", loc="left")
        ax.grid(True, axis="y", alpha=0.22)
        ax.set_ylim(0, max(0.5, float(H_ord[:, u].max()) * 1.15))
    for ax in axs[:, 0]:
        ax.set_ylabel("mean ReLU rate")
    for ax in axs[1, :]:
        ax.set_xticks(xs)
        ax.set_xticklabels(ord_p, rotation=55, ha="right", fontsize=7.6, fontweight="bold")
        for tk, col in zip(ax.get_xticklabels(), ord_cols):
            tk.set_color(col)
    fig.suptitle("7-word ReLU demo (H = 50, seed 5): top 8 recurrent DFA-selective units (bars colored by minimal DFA state)",
                 fontsize=11.2, fontweight="bold")
    OUT_EX.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_EX, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_EX}")


def main() -> None:
    t0 = time.time()
    ph = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in ph["vocabs"]}

    cand = []
    for bi in range(4):
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        for i, r in enumerate(rr):
            ec = r.get("err_curve") or []
            if r["iters_to_solve"] is not None and ec and float(ec[-1]) <= 0.03:
                cand.append((bi, i, r["vid"], r["dfa_n"], r["H"]))
    cand.sort(key=lambda x: (x[3], x[4], x[2]))
    step = max(1, len(cand) // 140)
    picked = cand[::step][:140]

    jobs = []
    by_bi: dict[int, list] = {}
    for item in picked:
        by_bi.setdefault(item[0], []).append(item)
    for bi, items in by_bi.items():
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        for _, i, vid, dfa_n, H in items:
            v = vocabs[vid]
            V = len(v["chars"])
            jobs.append((
                dfa_n, H,
                w["Wxh"][0, i, :H, :V].astype(np.float64),
                w["Whh"][0, i, :H, :H].astype(np.float64),
                w["bh"][0, i, :H].astype(np.float64),
                w["Wxh"][-1, i, :H, :V].astype(np.float64),
                w["Whh"][-1, i, :H, :H].astype(np.float64),
                w["bh"][-1, i, :H].astype(np.float64),
                v["words"], v["chars"], vid,
            ))

    print(f"Evaluating single-unit selectivity census on {len(jobs)} tightly-solved ReLU runs...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        rows = [r for r in ex.map(eval_one, jobs, chunksize=2) if r is not None]
    print(f"Valid runs: {len(rows)} ({time.time()-t0:.1f}s)", flush=True)

    compact = [{k: v for k, v in r.items() if not k.endswith("_units_0") and not k.endswith("_units_1")
                and not k.startswith("pair_")} for r in rows]
    OUT_JSON.write_text(json.dumps(compact, indent=2), encoding="utf-8")

    for tag, lbl in [("0", "INIT"), ("1", "TRAINED")]:
        n_act = sum(r[f"n_act_{tag}"] for r in rows)
        print(f"\n=== {lbl}: Selective Units by Target (active-floored SI >= {SI_THRESH:.1f}, n={n_act:,} active units) ===")
        print(f"{'Target':<8} {'raw':>7} {'|k0':>7} {'|DFA':>7} {'|(D,k0)':>8}")
        for tk in ("k0", "dfa", "trie", "k1", "k2", "k3", "k4"):
            p_raw = 100.0 * sum(r[f"cnt_raw_{tk}_{tag}"] for r in rows) / n_act
            p_k0  = "-" if tk == "k0"  else f"{100.0 * sum(r[f'cnt_k0_{tk}_{tag}']  for r in rows) / n_act:6.1f}%"
            p_dfa = "-" if tk == "dfa" else f"{100.0 * sum(r[f'cnt_dfa_{tk}_{tag}'] for r in rows) / n_act:6.1f}%"
            p_dk  = "-" if tk in ("k0", "dfa") else f"{100.0 * sum(r[f'cnt_dk_{tk}_{tag}'] for r in rows) / n_act:7.1f}%"
            print(f"{tk:<8} {p_raw:6.1f}% {p_k0:>7} {p_dfa:>7} {p_dk:>8}")

    plot_overview(rows)
    plot_exemplars_7word()


if __name__ == "__main__":
    main()
