"""Generate capacity-scaling phase diagram and 1x3 single-unit selectivity overview
from the full 1,250-network binary-alphabet (V = 2) 100x100 ReLU GPU sweep.

Outputs:
  paper/figures/relu/fig3_binary_capacity_scaling.jpg
  paper/figures/relu/fig_relu_binary_selectivity_overview.jpg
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

BIN_DIR = REPO / "experiments" / "relu_paper" / "binary_100x100"
OUT_CAP = REPO / "paper" / "figures" / "relu" / "fig3_binary_capacity_scaling.jpg"
OUT_SEL = REPO / "paper" / "figures" / "relu" / "fig_relu_binary_selectivity_overview.jpg"

N_PROBE_DEEP = 4000
N_FOLDS = 5
SI_THRESH = 0.70
ACT_FLOOR = 0.10


def _joint(y1: np.ndarray, y2: np.ndarray) -> np.ndarray:
    out = y1.astype(np.int64) * (int(y2.max()) + 1) + y2.astype(np.int64)
    return np.unique(out, return_inverse=True)[1]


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


def cv_group_r2(X: np.ndarray, y: np.ndarray, n_splits: int = N_FOLDS) -> float:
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


def eval_one(job):
    dfa_n, H, Wxh0, Whh0, bh0, Wxh1, Whh1, bh1, words, vid = job
    lab, *_ = build_stream_with_word_meta(words, N_PROBE_DEEP, BURN, seed=100 + vid)
    seq = np.array([0 if c == "0" else 1 for c in lab["char"]], dtype=np.int64)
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
        res[f"si_wc_units_{tag}"] = [round(float(x), 3) for x in cond_si_active(X, ys["dfa"], ys["k0"])[act]]
        res[f"si_kd_units_{tag}"] = [round(float(x), 3) for x in cond_si_active(X, ys["k0"], ys["dfa"])[act]]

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

        r_k0 = cv_group_r2(X, ys["k0"])
        r_dfa = cv_group_r2(X, ys["dfa"])
        r_dk = cv_group_r2(X, y_dk)
        r_trie = cv_group_r2(X, ys["trie"])
        res[f"v_shared_{tag}"] = r_k0 + r_dfa - r_dk
        res[f"v_uniq_dfa_{tag}"] = r_dk - r_k0
        res[f"v_uniq_k0_{tag}"] = r_dk - r_dfa
        res[f"v_trie_ext_{tag}"] = r_trie - r_dk
        res[f"v_resid_{tag}"] = 1.0 - r_trie
    return res


def plot_capacity_scaling(data: dict) -> None:
    runs = data["runs"]
    dfas = data["dfa_targets"]
    hs = data["h_values"]
    d2i = {d: i for i, d in enumerate(dfas)}
    h2i = {h: i for i, h in enumerate(hs)}

    # 2D grids: solve rate and final word accuracy
    grid_acc = np.full((len(dfas), len(hs)), np.nan)
    grid_sol = np.zeros((len(dfas), len(hs)))
    cnt = np.zeros((len(dfas), len(hs)))
    for r in runs:
        di, hi = d2i[r["dfa_n"]], h2i[r["H"]]
        acc = 1.0 - float(r["err_curve"][-1])
        grid_acc[di, hi] = acc if np.isnan(grid_acc[di, hi]) else (grid_acc[di, hi] * cnt[di, hi] + acc) / (cnt[di, hi] + 1)
        grid_sol[di, hi] += 1.0 if (r["iters_to_solve"] is not None and r["err_curve"][-1] <= 0.03) else 0.0
        cnt[di, hi] += 1
    grid_sol /= np.maximum(cnt, 1)

    tight = [r for r in runs if r["iters_to_solve"] is not None and r["err_curve"][-1] <= 0.03]
    ratios = np.array([r["dfa_n"] / r["H"] for r in tight], float)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 2, figsize=(12.6, 8.8), facecolor="white", layout="constrained")

    # ---- A: 2D H x DFA solve heatmap ----
    ax = axs[0, 0]
    im = ax.imshow(grid_acc, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0,
                   extent=[hs[0] - 2, hs[-1] + 2, dfas[0] - 2, dfas[-1] + 2])
    ax.plot([4, 100], [4, 100], color="#FF5555", ls="--", lw=1.6, label="DFA = H")
    ax.plot([4, 50], [8, 100], color="#FFAA44", ls=":", lw=1.4, label="DFA = 2H")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("final word accuracy")
    ax.set_xlabel("hidden size H"); ax.set_ylabel("minimal DFA states")
    ax.set_title(f"A. Binary (V = 2) capacity phase diagram ({len(tight)}/{len(runs)} tightly solved)",
                 fontweight="bold", loc="left", fontsize=9.8)
    ax.legend(frameon=False, loc="lower right", fontsize=8.2, labelcolor="white")

    # Helper for capacity-load binning
    edges = np.geomspace(max(0.05, ratios.min() * 0.95), ratios.max() * 1.05, 11)
    def bin_stats(vals):
        xs, ms, ss = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (ratios >= a) & (ratios < b)
            if m.sum() >= 3:
                xs.append(np.sqrt(a * b))
                ms.append(float(np.nanmean(vals[m])))
                ss.append(float(np.nanstd(vals[m]) / np.sqrt(m.sum())))
        return xs, ms, ss

    # ---- B: Final linear readout accuracy vs DFA/H ----
    ax = axs[0, 1]
    for key, lbl, col, mk in [
        ("dfa",  "minimal DFA", "#1E6FD9", "o"),
        ("trie", "prefix (trie)", "#7B3294", "s"),
        ("k1",   "1-back", "#E69F00", "^"),
        ("k2",   "2-back", "#66A61E", "v"),
        ("k3",   "3-back", "#A6761D", "d"),
        ("k4",   "4-back", "#666666", "p"),
    ]:
        vs = np.array([r["final"][key] for r in tight], float)
        xs, ms, ss = bin_stats(vs)
        ax.errorbar(xs, ms, ss, fmt=f"-{mk}", color=col, lw=1.9, ms=4.6, capsize=2.2, label=lbl)
    ax.axvline(1.0, color="#D62728", ls="--", lw=1.2, alpha=0.75)
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.25, 0.5, 1, 2]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2"])
    ax.set_ylim(0.45, 1.03); ax.set_xlabel("capacity load  DFA / H"); ax.set_ylabel("linear probe accuracy")
    ax.set_title("B. Final linear readouts vs. capacity load", fontweight="bold", loc="left", fontsize=9.8)
    ax.grid(True, alpha=0.22); ax.legend(frameon=False, loc="lower left", fontsize=8.0, ncol=2)

    # ---- C: Within- vs. between-DFA cosine vs DFA/H ----
    ax = axs[1, 0]
    for key, lbl, col, mk in [
        ("cos_within",  "within same minimal DFA", "#1E6FD9", "o"),
        ("cos_between", "between different DFAs",  "#E63946", "s"),
        ("cos_delta",   "separation (Δ cos)",      "#222222", "^"),
    ]:
        vs = np.array([r["final"][key] for r in tight], float)
        xs, ms, ss = bin_stats(vs)
        ax.errorbar(xs, ms, ss, fmt=f"-{mk}", color=col, lw=2.0, ms=4.8, capsize=2.2, label=lbl)
    ax.axvline(1.0, color="#D62728", ls="--", lw=1.2, alpha=0.75)
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.25, 0.5, 1, 2]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2"])
    ax.set_ylim(0.0, 1.05); ax.set_xlabel("capacity load  DFA / H"); ax.set_ylabel("cosine similarity")
    ax.set_title("C. Minimal-DFA state geometry vs. capacity load", fontweight="bold", loc="left", fontsize=9.8)
    ax.grid(True, alpha=0.22); ax.legend(frameon=False, loc="upper right", fontsize=8.2)

    # ---- D: Effective dimensionality (PR & d90) vs DFA/H ----
    ax = axs[1, 1]
    pr_norm = np.array([r["final"]["pr"] / r["dfa_n"] for r in tight], float)
    d90_norm = np.array([r["final"]["d90"] / r["dfa_n"] for r in tight], float)
    pr_h = np.array([r["final"]["pr"] / r["H"] for r in tight], float)
    for vs, lbl, col, mk in [
        (pr_norm,  "PR / DFA",  "#1E6FD9", "o"),
        (d90_norm, "d90 / DFA", "#7B3294", "s"),
        (pr_h,     "PR / H",    "#E69F00", "^"),
    ]:
        xs, ms, ss = bin_stats(vs)
        ax.errorbar(xs, ms, ss, fmt=f"-{mk}", color=col, lw=2.0, ms=4.8, capsize=2.2, label=lbl)
    ax.axvline(1.0, color="#D62728", ls="--", lw=1.2, alpha=0.75)
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.25, 0.5, 1, 2]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2"])
    ax.set_xlabel("capacity load  DFA / H"); ax.set_ylabel("normalized dimensionality")
    ax.set_title("D. Dimensionality scaling vs. capacity load", fontweight="bold", loc="left", fontsize=9.8)
    ax.grid(True, alpha=0.22); ax.legend(frameon=False, loc="upper right", fontsize=8.2)

    fig.suptitle("Binary-alphabet (V = 2) unconstrained ReLU: 100×100 (DFA × H) capacity scaling (1,250 models, 40k steps)",
                 fontsize=11.2, fontweight="bold")
    OUT_CAP.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_CAP, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_CAP}")


def plot_selectivity_overview(rows: list[dict]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig = plt.figure(figsize=(15.4, 4.3), facecolor="white", layout="constrained")
    axs = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.22, 0.98, 1.05]})

    C_RAW         = "#C8C8C8"
    C_DFA_BASE    = "#1E6FD9"
    C_K0_BASE     = "#E63946"
    C_BEYOND      = "#222222"
    C_SHARED_LINE = "#936EA8"
    C_RESID       = "#E69F00"

    # ---- A: Selective units by target (init vs. trained) ----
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
    ax.text(0 - dx - 0.03, 100.0 * sum(r["cnt_raw_k0_0"] for r in rows) / n0 + 1.8, "init", ha="center", va="bottom", fontsize=7.2, color="#333")
    ax.text(0 + dx + 0.06, 100.0 * sum(r["cnt_raw_k0_1"] for r in rows) / n1 + 1.8, "trained", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#111")
    ax.axvline(2.5, color="#AAAAAA", ls=":", lw=1.0)
    ax.set_xticks(range(len(targs)))
    ax.set_xticklabels([l for _, l in targs], fontsize=8.3)
    ax.set_ylim(0, 104)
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

    # ---- B: Hollow step histograms (solid = trained, dashed = init) ----
    ax = axs[1]
    bins = np.linspace(0, 1, 26)
    u0_d = np.concatenate([r["si_wc_units_0"] for r in rows])
    u1_d = np.concatenate([r["si_wc_units_1"] for r in rows])
    u0_k = np.concatenate([r["si_kd_units_0"] for r in rows])
    u1_k = np.concatenate([r["si_kd_units_1"] for r in rows])
    dash = (0, (4.0, 2.5))
    for arr, col, ls, lw, alp in [
        (u0_d, C_DFA_BASE, dash, 1.8, 0.85),
        (u1_d, C_DFA_BASE, "-",  2.2, 1.00),
        (u0_k, C_K0_BASE,  dash, 1.8, 0.85),
        (u1_k, C_K0_BASE,  "-",  2.2, 1.00),
    ]:
        dens, edges_b = np.histogram(arr, bins=bins, density=True)
        ax.stairs(dens, edges_b, color=col, linestyle=ls, linewidth=lw, alpha=alp)
    ax.axvline(SI_THRESH, color="#222222", ls=":", lw=1.3)
    ax.set_xlabel("conditional single-unit SI")
    ax.set_ylabel("density")
    ax.set_title("B. Conditional SI distributions (init vs. trained)", fontweight="bold", loc="left", fontsize=9.8)
    ax.grid(True, alpha=0.20)
    leg_b = [
        Line2D([0], [0], color=C_DFA_BASE, lw=2.2, ls="-",  label=rf"$\mathrm{{SI}}_{{\mathrm{{DFA}}|k_0}}$ (med {np.median(u0_d):.2f}→{np.median(u1_d):.2f})"),
        Line2D([0], [0], color=C_K0_BASE,  lw=2.2, ls="-",  label=rf"$\mathrm{{SI}}_{{k_0|\mathrm{{DFA}}}}$ (med {np.median(u0_k):.2f}→{np.median(u1_k):.2f})"),
        Line2D([0], [0], color="#555555",  lw=2.0, ls="-",  label="trained"),
        Line2D([0], [0], color="#555555",  lw=1.8, ls=dash, label="init"),
        Line2D([0], [0], color="#222222",  lw=1.3, ls=":",  label=f"SI = {SI_THRESH:.1f}"),
    ]
    ax.legend(handles=leg_b, frameon=False, loc="upper center", fontsize=7.6)

    # ---- C: Variance components vs capacity load (spanning past DFA/H = 1!) ----
    ratios = np.array([r["ratio"] for r in rows], float)
    edges = np.geomspace(max(0.05, ratios.min() * 0.95), ratios.max() * 1.05, 10)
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
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.25, 0.5, 1, 2]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2"])
    ax.set_ylim(-0.05, 1.05); ax.set_xlabel("capacity load  DFA / H"); ax.set_ylabel("fraction of single-unit variance")
    ax.set_title("C. Variance components vs. capacity load", fontweight="bold", loc="left", fontsize=9.8)
    ax.grid(True, alpha=0.22)
    style_handles = [
        Line2D([0], [0], color="none", label=""),
        Line2D([0], [0], color="#777777", lw=2.0, ls="-", marker="o", ms=4.5, label="trained"),
        Line2D([0], [0], color="#777777", lw=1.5, ls=":", marker="o", ms=3.8, mfc="white", mew=1.2, label="init"),
    ]
    ax.legend(handles=comp_handles + style_handles, frameon=False,
              loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.9)

    fig.suptitle(f"Binary-alphabet (V = 2) ReLU 100×100 sweep: single-unit selectivity & variance ({len(rows)} tightly-solved runs)",
                 fontsize=11.2, fontweight="bold")
    OUT_SEL.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_SEL, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_SEL}")


def main() -> None:
    t0 = time.time()
    data = json.loads((BIN_DIR / "rich.json").read_text(encoding="utf-8"))
    plot_capacity_scaling(data)

    vocabs = {v["vid"]: v for v in data["vocabs"]}
    cand = []
    for bi in (0, 1):
        rr = json.loads((BIN_DIR / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        for i, r in enumerate(rr):
            ec = r.get("err_curve") or []
            if r["iters_to_solve"] is not None and ec and float(ec[-1]) <= 0.03:
                cand.append((bi, i, r["vid"], r["dfa_n"], r["H"], r["dfa_n"] / r["H"]))
    # Stratify by capacity load DFA/H so both low and high load (>=1) are well represented
    cand.sort(key=lambda x: (x[5], x[3], x[4]))
    step = max(1, len(cand) // 140)
    picked = cand[::step][:140]

    jobs = []
    by_bi: dict[int, list] = {}
    for item in picked:
        by_bi.setdefault(item[0], []).append(item)
    for bi, items in by_bi.items():
        w = np.load(BIN_DIR / f"weights_bucket_{bi}.npz")
        for _, i, vid, dfa_n, H, _ in items:
            v = vocabs[vid]
            jobs.append((
                dfa_n, H,
                w["Wxh"][0, i, :H, :2].astype(np.float64),
                w["Whh"][0, i, :H, :H].astype(np.float64),
                w["bh"][0, i, :H].astype(np.float64),
                w["Wxh"][-1, i, :H, :2].astype(np.float64),
                w["Whh"][-1, i, :H, :H].astype(np.float64),
                w["bh"][-1, i, :H].astype(np.float64),
                v["words"], vid,
            ))

    print(f"Evaluating single-unit selectivity on {len(jobs)} tightly-solved binary 100x100 runs...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        rows = [r for r in ex.map(eval_one, jobs, chunksize=2) if r is not None]
    print(f"Valid runs: {len(rows)} ({time.time()-t0:.1f}s) | max DFA/H = {max(r['ratio'] for r in rows):.2f}", flush=True)

    for tag, lbl in [("0", "INIT"), ("1", "TRAINED")]:
        n_act = sum(r[f"n_act_{tag}"] for r in rows)
        print(f"\n=== BINARY 100x100 {lbl}: Selective Units (SI >= {SI_THRESH:.1f}, n={n_act:,}) ===")
        print(f"{'Target':<8} {'raw':>7} {'|k0':>7} {'|DFA':>7} {'|(D,k0)':>8}")
        for tk in ("k0", "dfa", "trie", "k1", "k2", "k3", "k4"):
            p_raw = 100.0 * sum(r[f"cnt_raw_{tk}_{tag}"] for r in rows) / n_act
            p_k0  = "-" if tk == "k0"  else f"{100.0 * sum(r[f'cnt_k0_{tk}_{tag}']  for r in rows) / n_act:6.1f}%"
            p_dfa = "-" if tk == "dfa" else f"{100.0 * sum(r[f'cnt_dfa_{tk}_{tag}'] for r in rows) / n_act:6.1f}%"
            p_dk  = "-" if tk in ("k0", "dfa") else f"{100.0 * sum(r[f'cnt_dk_{tk}_{tag}'] for r in rows) / n_act:7.1f}%"
            print(f"{tk:<8} {p_raw:6.1f}% {p_k0:>7} {p_dfa:>7} {p_dk:>8}")
        m = lambda k: float(np.nanmean([r[f"{k}_{tag}"] for r in rows]))
        print(f"  Mean variance: shared={m('v_shared'):.3f}, DFA_only={m('v_uniq_dfa'):.3f}, "
              f"k0_only={m('v_uniq_k0'):.3f}, trie_ext={m('v_trie_ext'):.3f}, resid={m('v_resid'):.3f}")

    plot_selectivity_overview(rows)


if __name__ == "__main__":
    main()
