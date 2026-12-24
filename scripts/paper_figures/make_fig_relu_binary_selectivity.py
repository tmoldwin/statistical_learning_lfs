"""Binary-alphabet (V = 2, {0, 1}) single-unit selectivity & variance decomposition
for unconstrained ReLU RNNs across 48 runs spanning DFA = 10..42 and H in {24, 50, 80}.

With V = 2, each bit ('0' or '1') enters 5-21 distinct minimal DFA states, removing the
alphabet-size confound between current character k0 and minimal DFA state.

Outputs:
  experiments/relu_paper/binary_selectivity/results.json
  paper/figures/relu/fig_relu_binary_selectivity_overview.jpg
  paper/figures/relu/fig_relu_binary_unit_types_demo.jpg
"""
from __future__ import annotations

import json
import os
import random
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

from cpu_rnn import forward, generate, train  # noqa: E402
from probe_utils import BURN, build_stream_with_word_meta  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
import rnn.variant  # noqa: E402, F401


def char_stream(words: list[str], c2i: dict[str, int], seed: int, length: int) -> np.ndarray:
    rng = random.Random(seed)
    buf: list[int] = []
    while len(buf) < length:
        w = rng.choice(words)
        buf.extend(c2i[c] for c in w)
    return np.array(buf[:length], dtype=np.int64)


def word_accuracy(gen: str, words: list[str]) -> float:
    wset = set(words)
    max_l = max(len(w) for w in words)
    i, n_ok, n_tot = 0, 0, 0
    while i < len(gen):
        matched = False
        for L in range(1, min(max_l, len(gen) - i) + 1):
            if gen[i:i + L] in wset:
                n_ok += 1
                n_tot += 1
                i += L
                matched = True
                break
        if not matched:
            n_tot += 1
            i += 1
    return n_ok / max(n_tot, 1)

OUT_DIR = REPO / "experiments" / "relu_paper" / "binary_selectivity"
OUT_JSON = OUT_DIR / "results.json"
OUT_FIG = REPO / "paper" / "figures" / "relu" / "fig_relu_binary_selectivity_overview.jpg"
OUT_DEMO = REPO / "paper" / "figures" / "relu" / "fig_relu_binary_unit_types_demo.jpg"

LR = 0.01
T_BPTT = 16
TOTAL_STEPS = 100_000
EVAL_EVERY = 1000
GEN_LEN = 800
TARGET_ACC = 0.97
N_PROBE_DEEP = 4000
N_FOLDS = 5
SI_THRESH = 0.70
ACT_FLOOR = 0.10


def build_binary_vocabs(targets: list[tuple[int, int]], seed: int = 202612) -> list[dict]:
    """Generate prefix-free binary ({0, 1}) vocabularies hitting each target minimal DFA size."""
    rng = random.Random(seed)
    vocabs: list[dict] = []
    seen: set[tuple[str, ...]] = set()
    vid = 0
    for dfa_target, n_want in targets:
        got = 0
        attempts = 0
        while got < n_want:
            attempts += 1
            if attempts > 50_000:
                raise RuntimeError(f"Could not generate {n_want} binary vocabs for DFA={dfa_target}")
            if dfa_target <= 14:
                nw = rng.randint(4, 7)
                lens = (3, 4, 5)
            elif dfa_target <= 24:
                nw = rng.randint(7, 14)
                lens = (5, 6, 7)
            else:
                nw = rng.randint(10, 20)
                lens = (6, 7, 8)
            words: list[str] = []
            tries = 0
            while len(words) < nw and tries < 400:
                tries += 1
                w = "".join(rng.choices("01", k=rng.choice(lens)))
                if any(w.startswith(u) or u.startswith(w) for u in words):
                    continue
                words.append(w)
            if len(words) < 4:
                continue
            wt = tuple(sorted(words))
            if wt in seen:
                continue
            d = len(build_minimized_vocabulary_automaton(list(wt)).dfa.states)
            if abs(d - dfa_target) <= 2:
                seen.add(wt)
                trie_n = len(set(w[:i] for w in words for i in range(1, len(w) + 1)))
                vocabs.append({
                    "vid": vid, "dfa_n": d, "trie_n": trie_n,
                    "n_words": len(words), "words": list(wt), "chars": ["0", "1"],
                })
                vid += 1
                got += 1
    return vocabs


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


def within_char_si(X: np.ndarray, y_target: np.ndarray, y_k0: np.ndarray) -> np.ndarray:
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


def run_one(job: tuple[dict, int, int]) -> dict:
    v, H, save_demo = job
    vid, words, chars = v["vid"], v["words"], v["chars"]
    V = len(chars)
    c2i = {c: i for i, c in enumerate(chars)}

    seed = 900_000 + vid * 1000 + H
    rng = np.random.default_rng(seed)
    Wxh = np.ascontiguousarray(rng.standard_normal((H, V)) * 0.01, np.float32)
    Whh = np.ascontiguousarray(rng.standard_normal((H, H)) * 0.01, np.float32)
    Why = np.ascontiguousarray(rng.standard_normal((V, H)) * 0.01, np.float32)
    bh = np.zeros(H, np.float32)
    by = np.zeros(V, np.float32)
    h = np.zeros(H, np.float32)

    lab, *_ = build_stream_with_word_meta(words, N_PROBE_DEEP, BURN, seed=100 + vid)
    probe_seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(probe_seq) - 1
    T = np.arange(BURN, L)
    ys = {
        "k0":   probe_seq[T],
        "dfa":  np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)[1],
        "trie": np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)[1],
        "k1":   probe_seq[T - 1],
        "k2":   probe_seq[T - 2],
        "k3":   probe_seq[T - 3],
        "k4":   probe_seq[T - 4],
    }
    y_dk = _joint(ys["dfa"], ys["k0"])

    X0, _ = forward(Wxh, Whh, Why, bh, by, probe_seq, BURN, True)
    X0 = X0.astype(np.float64)

    stream = char_stream(words, c2i, 60_000 + vid * 1000 + H, TOTAL_STEPS * T_BPTT + 1)
    rng_gen = np.random.default_rng(seed + 1)
    x0 = chars.index(words[0][0])

    iters_to_solve = None
    last_err = 1.0
    for step in range(EVAL_EVERY, TOTAL_STEPS + 1, EVAL_EVERY):
        train(Wxh, Whh, Why, bh, by, h, stream, LR, step - EVAL_EVERY, EVAL_EVERY, T_BPTT, 0, True, False)
        ids = generate(Wxh, Whh, Why, bh, by, x0, rng_gen.random(GEN_LEN), True)
        acc = word_accuracy("".join(chars[i] for i in ids), words)
        last_err = 1.0 - acc
        if iters_to_solve is None and acc >= TARGET_ACC:
            iters_to_solve = int(step)

    X1, _ = forward(Wxh, Whh, Why, bh, by, probe_seq, BURN, True)
    X1 = X1.astype(np.float64)

    res: dict = {
        "vid": vid, "dfa_n": v["dfa_n"], "trie_n": v["trie_n"], "H": H,
        "ratio": v["dfa_n"] / H, "words": words,
        "solved": iters_to_solve is not None,
        "tight_solved": (iters_to_solve is not None) and (last_err <= 0.03),
        "iters_to_solve": iters_to_solve, "final_err": float(last_err),
    }

    for tag, X in [("0", X0), ("1", X1)]:
        act = (X.max(axis=0) > 1e-8) & (X.var(axis=0) > 1e-12)
        res[f"n_act_{tag}"] = int(act.sum())
        si_wc = cond_si_active(X, ys["dfa"], ys["k0"])[act]
        res[f"si_wc_units_{tag}"] = [round(float(x), 3) for x in si_wc]
        si_kd = cond_si_active(X, ys["k0"], ys["dfa"])[act]
        res[f"si_kd_units_{tag}"] = [round(float(x), 3) for x in si_kd]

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

    if save_demo and res["tight_solved"]:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(OUT_DIR / f"demo_vid{vid}_H{H}.npz", Wxh=Wxh, Whh=Whh, Why=Why, bh=bh, by=by)
    return res


def plot_overview(rows: list[dict]) -> None:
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

    # ---- B: Hollow step histograms of SI_{DFA|k0} (blue) and SI_{k0|DFA} (red), trained (solid) vs. init (dashed) ----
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

    # ---- C: 5-piece variance partition vs capacity load (trained vs init) ----
    ratios = np.array([r["ratio"] for r in rows], float)
    edges = np.geomspace(0.10, 2.8, 9)
    rx = []
    agg_keys = (
        "v_shared_0", "v_uniq_dfa_0", "v_uniq_k0_0", "v_trie_ext_0", "v_resid_0",
        "v_shared_1", "v_uniq_dfa_1", "v_uniq_k0_1", "v_trie_ext_1", "v_resid_1",
    )
    agg_r = {k: ([], []) for k in agg_keys}
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ratios >= a) & (ratios < b)
        if m.sum() >= 2:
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
    ax.set_xscale("log"); ax.set_xticks([0.15, 0.25, 0.5, 1, 2]); ax.set_xticklabels(["0.15", "0.25", "0.5", "1", "2"])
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

    fig.suptitle(f"Binary-alphabet (V = 2) ReLU RNNs: single-unit selectivity & variance decomposition ({len(rows)} tightly-solved runs)",
                 fontsize=11.2, fontweight="bold")
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


def plot_binary_demo(rows: list[dict]) -> None:
    """Plot a 2x3 grid of strictly 1-stimulus exemplar units (1-bit k0 or 1-state DFA;
    zero 2-state units) across two binary ReLU networks (vid=7 and vid=3), with prefixes
    grouped contiguously and colored by minimal DFA state, per-appearance jittered points,
    and within-prefix / within-DFA Fano factors on every panel.
    """
    specs = [
        (7, "Net 1 (DFA=11)", [
            (14, "Unit 14 — pure k0 (bit '1')",     "#C92A35"),
            (58, "Unit 58 — 1-state DFA ('01')",    "#155BB5"),
            (65, "Unit 65 — 1-state DFA ('11')",    "#155BB5"),
        ]),
        (3, "Net 2 (DFA=8)", [
            (36, "Unit 36 — 1-state DFA ('1')",     "#155BB5"),
            (40, "Unit 40 — 1-state DFA ('11')",    "#155BB5"),
            (42, "Unit 42 — 1-state DFA ('101')",   "#155BB5"),
        ]),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 3, figsize=(15.2, 6.8), facecolor="white", layout="constrained")
    rng = np.random.default_rng(7)
    cmap = plt.get_cmap("tab20")

    for row_i, (vid, net_lbl, items) in enumerate(specs):
        cand = [x for x in rows if x["vid"] == vid and x["H"] == 80]
        p_npz = OUT_DIR / f"demo_vid{vid}_H80.npz"
        if not cand or not p_npz.exists():
            continue
        r = cand[0]
        words = r["words"]
        w = np.load(p_npz)
        lab, *_ = build_stream_with_word_meta(words, 1800, BURN, seed=100 + vid)
        seq = np.array([0 if c == "0" else 1 for c in lab["char"]], dtype=np.int64)
        L = len(seq) - 1
        X, _ = forward(w["Wxh"], w["Whh"], w["Why"], w["bh"], w["by"], seq, BURN, True)
        X = X.astype(np.float64)
        H = X.shape[1]
        prefs = np.array([str(x) for x in lab["prefix"][BURN:L]])
        dfas = np.array([int(x) for x in lab["dfa"][BURN:L]])

        uniq_p = sorted(set(prefs.tolist()))
        p_to_dfa = {p: int(dfas[prefs == p][0]) for p in uniq_p}
        wset = set(words)
        hub_d = int(dfas[np.array([p in wset for p in prefs])][0])

        by_dfa: dict[int, list[str]] = {}
        for p in uniq_p:
            by_dfa.setdefault(p_to_dfa[p], []).append(p)
        for d in by_dfa:
            by_dfa[d].sort(key=lambda s: (s[-1], len(s), s))
        ordered_dfas = sorted(
            by_dfa.keys(),
            key=lambda d: (0 if d == hub_d else 1, -len(by_dfa[d]), by_dfa[d][0][-1], d),
        )
        p_order = [p for d in ordered_dfas for p in by_dfa[d]]
        dfa_colors = {d: ("#666666" if d == hub_d else cmap((i * 2) % 20)) for i, d in enumerate(ordered_dfas)}
        dfa_ord = [p_to_dfa[p] for p in p_order]
        seps = [i - 0.5 for i in range(1, len(dfa_ord)) if dfa_ord[i] != dfa_ord[i - 1]]

        p_means = np.vstack([X[prefs == p].mean(axis=0) for p in p_order])
        p_vars  = np.vstack([X[prefs == p].var(axis=0)  for p in p_order])
        d_means = np.vstack([X[dfas == d].mean(axis=0)  for d in ordered_dfas])
        d_vars  = np.vstack([X[dfas == d].var(axis=0)   for d in ordered_dfas])
        mx_p, mx_d = p_means.max(axis=0), d_means.max(axis=0)

        def _ff(means, vars_, mx_):
            out = np.zeros(H)
            for u in range(H):
                m = means[:, u] >= 0.10 * max(mx_[u], 1e-8)
                if m.any():
                    out[u] = float(np.mean(vars_[m, u] / np.maximum(means[m, u], 1e-8)))
            return out

        ff_p = _ff(p_means, p_vars, mx_p)
        ff_d = _ff(d_means, d_vars, mx_d)
        xs = np.arange(len(p_order))

        for col_i, (u, title, tcol) in enumerate(items):
            ax = axs[row_i, col_i]
            for s in seps:
                ax.axvline(s, color="#E2E2E2", ls="-", lw=0.7, zorder=0)
            for xi, p in enumerate(p_order):
                vals = X[prefs == p, u]
                col = dfa_colors[p_to_dfa[p]]
                jit = rng.uniform(-0.24, 0.24, size=len(vals))
                ax.scatter(xi + jit, vals, s=10, color=col, alpha=0.45, edgecolors="none", zorder=3, rasterized=True)
                mu = float(np.mean(vals))
                ax.plot([xi - 0.28, xi + 0.28], [mu, mu], color="#111111", lw=1.7, zorder=4)
            ymax = float(X[:, u].max()) * 1.18
            ax.set_ylim(-0.04 * ymax, ymax)
            ax.set_xticks(xs)
            ax.set_xticklabels(p_order, rotation=55, ha="right", fontsize=7.8, fontweight="bold")
            for tk, p in zip(ax.get_xticklabels(), p_order):
                tk.set_color(dfa_colors[p_to_dfa[p]])
            ax.grid(True, axis="y", alpha=0.22, zorder=0)
            ax.set_title(title, fontweight="bold", loc="left", fontsize=9.2, color=tcol)
            ax.text(0.02, 0.96,
                    f"FF_pref = {ff_p[u]:.4f}\nFF_DFA  = {ff_d[u]:.4f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7.7, color="#222",
                    bbox=dict(facecolor="white", alpha=0.86, edgecolor="#DDD", lw=0.6, pad=2.3))
            if col_i == 0:
                ax.set_ylabel(f"{net_lbl}\nReLU rate", fontweight="bold", color="#222", fontsize=9.0)

    fig.suptitle(
        "Binary-alphabet (V = 2) strict 1-stimulus exemplars (ReLU, H = 80; prefixes grouped & colored by minimal DFA state)",
        fontsize=10.8, fontweight="bold",
    )
    OUT_DEMO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DEMO, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_DEMO}")


def main() -> None:
    if "--demo-only" in sys.argv and OUT_JSON.exists():
        plot_binary_demo(json.loads(OUT_JSON.read_text(encoding="utf-8")))
        return
    t0 = time.time()
    # 24 binary vocabs across 6 DFA sizes (4 per size) x H in {16, 24, 50, 80}
    vocabs = build_binary_vocabs([(10, 4), (14, 4), (18, 4), (24, 4), (32, 4), (42, 4)])
    jobs = []
    for v in vocabs:
        d = v["dfa_n"]
        hs = [16, 24, 50, 80] if d >= 18 else [16, 24, 80]
        for H in hs:
            jobs.append((v, H, False))

    print(f"Training {len(jobs)} binary-alphabet (V=2) unconstrained ReLU runs...", flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        all_rows = list(ex.map(run_one, jobs, chunksize=1))

    solved = [r for r in all_rows if r["tight_solved"]]
    print(f"Done in {time.time()-t0:.1f}s | tightly solved: {len(solved)} / {len(all_rows)}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    compact = [{k: v for k, v in r.items() if not k.startswith("si_wc_units_") and not k.startswith("si_kd_units_")} for r in solved]
    OUT_JSON.write_text(json.dumps(compact, indent=2), encoding="utf-8")

    for tag, lbl in [("0", "INIT"), ("1", "TRAINED")]:
        n_act = sum(r[f"n_act_{tag}"] for r in solved)
        print(f"\n=== BINARY V=2 {lbl}: Selective Units (SI >= {SI_THRESH:.1f}, n={n_act:,} active units) ===")
        print(f"{'Target':<8} {'raw':>7} {'|k0':>7} {'|DFA':>7} {'|(D,k0)':>8}")
        for tk in ("k0", "dfa", "trie", "k1", "k2", "k3", "k4"):
            p_raw = 100.0 * sum(r[f"cnt_raw_{tk}_{tag}"] for r in solved) / n_act
            p_k0  = "-" if tk == "k0"  else f"{100.0 * sum(r[f'cnt_k0_{tk}_{tag}']  for r in solved) / n_act:6.1f}%"
            p_dfa = "-" if tk == "dfa" else f"{100.0 * sum(r[f'cnt_dfa_{tk}_{tag}'] for r in solved) / n_act:6.1f}%"
            p_dk  = "-" if tk in ("k0", "dfa") else f"{100.0 * sum(r[f'cnt_dk_{tk}_{tag}'] for r in solved) / n_act:7.1f}%"
            print(f"{tk:<8} {p_raw:6.1f}% {p_k0:>7} {p_dfa:>7} {p_dk:>8}")
        m = lambda k: float(np.nanmean([r[f"{k}_{tag}"] for r in solved]))
        print(f"  Mean variance: shared={m('v_shared'):.3f}, DFA_only={m('v_uniq_dfa'):.3f}, "
              f"k0_only={m('v_uniq_k0'):.3f}, trie_ext={m('v_trie_ext'):.3f}, resid={m('v_resid'):.3f}")

    plot_overview(solved)
    if "--overview-only" not in sys.argv:
        plot_binary_demo(solved)


if __name__ == "__main__":
    main()
