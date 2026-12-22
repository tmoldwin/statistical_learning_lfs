"""Generate a clean, uniformly sized, publication-grade Figure 5 from the 50 mixed-vocab checkpoints.

Fixes:
1. Uniform panel sizes and exact 4-column alignment across Row 1 (A-D), Row 2 (E rasters), and Row 3 (F-I),
   with the viridis DFA colorbar placed in a dedicated right gutter so Panel D matches A-C in width.
2. Removes open shuffle circles / dashed shuffle curves from bottom row (Panels F & G).
3. Uses the canonical Okabe-Ito feature color palette matching Figures 3B and 6 across all bottom-row panels (F-I).
"""

from __future__ import annotations

from collections import Counter
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import curve_fit
from scipy.stats import gaussian_kde

REPO = Path(r"c:\Code\statistical_learning")
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
CKPT_DIR = REPO / "experiments" / "mixed_vocab_dfa_sgd"
OUT_PATH = REPO / "paper" / "figures" / "compare" / "fig_mixed_scaling_and_geom_v8.jpg"

sys.path.insert(0, str(SCRATCH))
sys.path.insert(0, str(REPO))

# Ensure vocab_mixed_dfa.py and checkpoints exist in scratch
SCRATCH.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
if not (SCRATCH / "vocab_mixed_dfa.py").exists():
    (SCRATCH / "vocab_mixed_dfa.py").write_bytes(
        subprocess.check_output(["git", "show", "26dbc514:vocab_mixed_dfa.py"], cwd=REPO)
    )

import vocab_mixed_dfa as vmd
from vocab_diagrams import build_minimized_vocabulary_automaton
from unit_selectivity import peak_selectivity_index

# Canonical Okabe-Ito palette matching Figure 3B and Figure 6
FEATURES = ("dfa", "char", "position", "position_from_end", "word")
FEATURE_LABELS = {
    "dfa": "DFA state",
    "char": "current char",
    "position": "position from beginning",
    "position_from_end": "position from end",
    "word": "word identity",
}
FEATURE_COLORS = {
    "dfa": "#0072B2",
    "char": "#E69F00",
    "position": "#009E73",
    "position_from_end": "#CC79A7",
    "word": "#D55E00",
}


def ensure_checkpoints(runs):
    for r in runs:
        rid = f"r{int(r['run_id']):02d}"
        out = CKPT_DIR / f"{rid}_seed1.npz"
        if not out.exists():
            data = subprocess.check_output(
                ["git", "show", f"26dbc514:experiments/comparisons/mixed_vocab_dfa_ns/checkpoints/{rid}/rnn/model_seed1.npz"],
                cwd=REPO,
            )
            out.write_bytes(data)


def teacher_forced_rollout(npz, words, n_steps=1500, burn=200, seed=42):
    Wxh = npz["weights_input_to_hidden"]
    Whh = npz["weights_hidden_to_hidden"]
    bh = npz["bias_hidden"].reshape(-1)
    chars = [str(c) for c in npz["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    rng = np.random.default_rng(seed)

    dfa = build_minimized_vocabulary_automaton(list(words))
    seq_chars, word_labels, pos_beg, pos_end, dfa_states, prefixes = [], [], [], [], [], []
    while len(seq_chars) < n_steps + burn:
        w = words[rng.integers(0, len(words))]
        L = len(w)
        st = dfa.dfa.start
        for i, ch in enumerate(w):
            st = dfa.dfa.transition(st, ch)
            seq_chars.append(ch)
            word_labels.append(w)
            pos_beg.append(i)
            pos_end.append(L - 1 - i)
            dfa_states.append(st)
            prefixes.append(w[: i + 1])

    H = Whh.shape[0]
    h = np.zeros(H, dtype=float)
    hs = np.zeros((len(seq_chars), H), dtype=float)
    for t, ch in enumerate(seq_chars):
        h = np.tanh(Wxh[:, c2i[ch]] + Whh @ h + bh)
        hs[t] = h

    s = slice(burn, burn + n_steps)
    hs = hs[s]
    labels = {
        "dfa": dfa_states[s],
        "char": seq_chars[s],
        "position": pos_beg[s],
        "position_from_end": pos_end[s],
        "word": word_labels[s],
        "prefix": prefixes[s],
    }
    return len(dfa.dfa.states), hs, labels


def closed_loop_rollout(npz, n_steps=600, burn=100, seed=7):
    Wxh = npz["weights_input_to_hidden"]
    Whh = npz["weights_hidden_to_hidden"]
    Why = npz["weights_hidden_to_output"]
    bh = npz["bias_hidden"].reshape(-1)
    by = npz["bias_output"].reshape(-1)
    V = Wxh.shape[1]
    H = Whh.shape[0]
    rng = np.random.default_rng(seed)
    h = np.zeros(H, dtype=float)
    idx = int(rng.integers(0, V))
    hs = np.zeros((n_steps + burn, H), dtype=float)
    for t in range(n_steps + burn):
        h = np.tanh(Wxh[:, idx] + Whh @ h + bh)
        hs[t] = h
        logits = Why @ h + by
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        idx = int(rng.choice(V, p=p))
    return hs[burn:]


def condense_by_prefix(hs, labels):
    # Average hidden states by unique prefix (exact protocol used in Figures 2-3 & cosine/SI)
    pref_list = labels["prefix"]
    uniq = sorted(set(pref_list))
    H = hs.shape[1]
    cond_h = np.zeros((len(uniq), H), dtype=float)
    cond_labels = {f: [] for f in FEATURES}
    for i, p in enumerate(uniq):
        idxs = [t for t, x in enumerate(pref_list) if x == p]
        cond_h[i] = hs[idxs].mean(axis=0)
        t0 = idxs[0]
        for f in FEATURES:
            cond_labels[f].append(labels[f][t0])
    return cond_h, cond_labels


def within_between_cosine(cond_h, cond_labels):
    norms = np.linalg.norm(cond_h, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    U = cond_h / norms
    C = U @ U.T
    n = len(cond_h)
    iu, ju = np.triu_indices(n, k=1)
    c_upper = C[iu, ju]

    within, between = {}, {}
    for f in FEATURES:
        vals = cond_labels[f]
        same = np.array([vals[i] == vals[j] for i, j in zip(iu, ju)], dtype=bool)
        within[f] = float(np.mean(c_upper[same])) if np.any(same) else np.nan
        between[f] = float(np.mean(c_upper[~same])) if np.any(~same) else np.nan
    return within, between


def compute_unit_si(cond_h, cond_labels):
    out = {}
    for f in FEATURES:
        vals = cond_labels[f]
        cats = sorted(set(vals), key=str)
        if len(cats) < 2:
            out[f] = np.zeros(cond_h.shape[1])
            continue
        means = np.zeros((len(cats), cond_h.shape[1]), dtype=float)
        for ci, c in enumerate(cats):
            mask = [v == c for v in vals]
            means[ci] = cond_h[mask].mean(axis=0)
        out[f] = np.array([peak_selectivity_index(means[:, u]) for u in range(cond_h.shape[1])])
    return out


def mean_abs_unit_corr(hidden):
    std = np.std(hidden, axis=0)
    keep = std > 1e-12
    if np.count_nonzero(keep) < 2:
        return np.nan
    c = np.corrcoef(hidden[:, keep].T)
    tri = c[np.triu_indices(c.shape[0], k=1)]
    tri = tri[np.isfinite(tri)]
    return float(np.mean(np.abs(tri))) if tri.size else np.nan


def fit_smooth_curve(x, y, kind="poly2"):
    mask = np.isfinite(x) & np.isfinite(y)
    xm, ym = x[mask], y[mask]
    if len(xm) < 4:
        return None, None, np.nan
    xs = np.linspace(xm.min(), xm.max(), 200)
    if kind == "sigmoid":
        def sig(t, a, b, c, d):
            return a + b / (1.0 + np.exp(-c * (t - d)))
        try:
            p0 = [ym.min(), ym.max() - ym.min(), 0.12, np.median(xm)]
            popt, _ = curve_fit(sig, xm, ym, p0=p0, maxfev=10000)
            yhat = sig(xm, *popt)
            r2 = 1.0 - np.sum((ym - yhat) ** 2) / np.sum((ym - ym.mean()) ** 2)
            return xs, sig(xs, *popt), r2
        except Exception:
            kind = "poly2"
    if kind == "log":
        # Fit a + b / x + c * log(x) for smooth saturating curves (between-label cosine)
        X = np.column_stack([np.ones_like(xm), 1.0 / xm, np.log(xm)])
        coef, *_ = np.linalg.lstsq(X, ym, rcond=None)
        Xs = np.column_stack([np.ones_like(xs), 1.0 / xs, np.log(xs)])
        yhat = X @ coef
        r2 = 1.0 - np.sum((ym - yhat) ** 2) / np.sum((ym - ym.mean()) ** 2)
        return xs, Xs @ coef, r2
    deg = 1 if kind == "lin" else 2
    coef = np.polyfit(xm, ym, deg)
    yhat = np.polyval(coef, xm)
    r2 = 1.0 - np.sum((ym - yhat) ** 2) / np.sum((ym - ym.mean()) ** 2)
    return xs, np.polyval(coef, xs), r2


def closed_loop_word_entropy_norm(npz, words, n_chars=12000, burn=200, seed=123):
    if len(words) < 2:
        return np.nan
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
    out_chars = []
    for t in range(n_chars + burn):
        h = np.tanh(Wxh[:, idx] + Whh @ h + bh)
        logits = Why @ h + by
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        idx = int(rng.choice(V, p=p))
        if t >= burn:
            out_chars.append(chars[idx])
    stream = "".join(out_chars)
    sorted_words = sorted(words, key=len, reverse=True)
    counts = Counter()
    i = 0
    while i < len(stream):
        matched = None
        for w in sorted_words:
            if stream.startswith(w, i):
                matched = w
                break
        if matched is not None:
            counts[matched] += 1
            i += len(matched)
        else:
            i += 1
    total = sum(counts.values())
    if total == 0:
        return np.nan
    probs = np.array([counts[w] / total for w in words], dtype=float)
    nz = probs[probs > 0]
    h_bits = -float(np.sum(nz * np.log2(nz)))
    return h_bits / np.log2(len(words))


def resample_trajectory(traj: np.ndarray, n_pts: int = 12) -> np.ndarray:
    L, H = traj.shape
    t_old = np.linspace(0.0, 1.0, L)
    t_new = np.linspace(0.0, 1.0, n_pts)
    out = np.empty((n_pts, H), dtype=float)
    for j in range(H):
        out[:, j] = np.interp(t_new, t_old, traj[:, j])
    return out.reshape(-1)


def word_trajectory_similarity(npz, words: list[str], n_words_stream: int = 160, burn_words: int = 20, seed: int = 19):
    """Time-normalized trajectory cosine similarity: within same word vs. between different words."""
    if len(words) < 2:
        return np.nan, np.nan
    Wxh = npz["weights_input_to_hidden"]
    Whh = npz["weights_hidden_to_hidden"]
    bh = npz["bias_hidden"].reshape(-1)
    chars = [str(c) for c in npz["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    rng = np.random.default_rng(seed)
    H = Whh.shape[0]
    h = np.zeros(H, dtype=float)

    word_vecs = []
    for wi in range(n_words_stream + burn_words):
        w = words[int(rng.integers(0, len(words)))]
        traj = np.empty((len(w), H), dtype=float)
        for i, ch in enumerate(w):
            h = np.tanh(Wxh[:, c2i[ch]] + Whh @ h + bh)
            traj[i] = h
        if wi >= burn_words:
            word_vecs.append((w, resample_trajectory(traj, n_pts=10)))

    M = np.vstack([v for _, v in word_vecs])
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    U = M / np.where(norms < 1e-12, 1.0, norms)
    C = U @ U.T
    iu, ju = np.triu_indices(len(word_vecs), k=1)
    same = np.array([word_vecs[i][0] == word_vecs[j][0] for i, j in zip(iu, ju)], dtype=bool)
    cu = C[iu, ju]
    w_mean = float(np.mean(cu[same])) if np.any(same) else np.nan
    b_mean = float(np.mean(cu[~same])) if np.any(~same) else np.nan
    return w_mean, b_mean


def main():
    runs = list(vmd.iter_runs())
    ensure_checkpoints(runs)

    ent_cache_path = SCRATCH / "word_entropy_norm_cache.json"
    ent_cache = json.loads(ent_cache_path.read_text(encoding="utf-8")) if ent_cache_path.exists() else {}

    records = []
    for r in runs:
        rid = f"r{int(r['run_id']):02d}"
        npz = np.load(CKPT_DIR / f"{rid}_seed1.npz", allow_pickle=True)
        n_dfa, hs, labels = teacher_forced_rollout(npz, r["words"], n_steps=1500, burn=200, seed=42)
        cond_h, cond_labels = condense_by_prefix(hs, labels)
        within_cos, between_cos = within_between_cosine(cond_h, cond_labels)
        si_units = compute_unit_si(cond_h, cond_labels)

        if rid not in ent_cache:
            val = closed_loop_word_entropy_norm(npz, r["words"])
            ent_cache[rid] = None if not np.isfinite(val) else float(val)
        h_norm = np.nan if ent_cache[rid] is None else float(ent_cache[rid])

        traj_w, traj_b = word_trajectory_similarity(npz, r["words"])

        # Closed-loop PC spectrum
        cl_h = closed_loop_rollout(npz, n_steps=600, burn=100, seed=7)
        cl_c = cl_h - cl_h.mean(axis=0, keepdims=True)
        _, sv, _ = np.linalg.svd(cl_c, full_matrices=False)
        var_pct = 100.0 * (sv ** 2) / np.sum(sv ** 2)

        # Learning curves & iters to 3% word error
        iters = np.asarray(npz["metric_iterations"], dtype=float)
        val_ce = np.asarray(npz["metric_val_ce"], dtype=float)
        we = np.asarray(npz["metric_word_error_frac"], dtype=float)
        hit = np.where(we <= 0.03)[0]
        iter_3pct = float(iters[hit[0]]) if len(hit) > 0 else float(iters[-1])

        records.append({
            "rid": rid,
            "dfa": n_dfa,
            "n_words": len(r["words"]),
            "words": r["words"],
            "iters": iters,
            "val_ce": val_ce,
            "we": we,
            "iter_3pct": iter_3pct,
            "var_pct": var_pct[:20],
            "within_cos": within_cos,
            "between_cos": between_cos,
            "si_units": si_units,
            "raster_h": hs[:100],
            "h_norm": h_norm,
            "traj_within": traj_w,
            "traj_between": traj_b,
        })

    ent_cache_path.write_text(json.dumps(ent_cache, indent=2), encoding="utf-8")

    records.sort(key=lambda d: (d["dfa"], d["rid"]))
    dfas = np.array([d["dfa"] for d in records], dtype=float)
    norm = Normalize(vmin=dfas.min(), vmax=dfas.max())
    cmap = plt.get_cmap("viridis")

    # --- Build clean, uniformly aligned 3x4 figure ---
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.2,
    })

    fig = plt.figure(figsize=(16.4, 11.2), facecolor="white")

    # Outer 3 rows with exact same left/right margins for the 4 main columns!
    # Reserve right=[0.055..0.935] for the 4 equal columns, and [0.945..0.960] for the Panel D colorbar.
    gs_top = gridspec.GridSpec(1, 4, left=0.055, right=0.935, top=0.955, bottom=0.695, wspace=0.28)
    gs_mid = gridspec.GridSpec(1, 4, left=0.055, right=0.935, top=0.605, bottom=0.415, wspace=0.28)
    gs_bot = gridspec.GridSpec(1, 4, left=0.055, right=0.935, top=0.310, bottom=0.055, wspace=0.28)

    def add_panel_letter(ax, letter, dx=-0.16, dy=1.07):
        ax.text(
            dx, dy, letter, transform=ax.transAxes,
            fontsize=14.5, fontweight="bold", va="bottom", ha="left", color="#111111",
        )

    # ================= ROW 1: A, B, C, D =================
    # Panel A: iters to 3% word err
    axA = fig.add_subplot(gs_top[0, 0])
    log_it = np.log10(np.clip([d["iter_3pct"] for d in records], 1.0, None))
    axA.scatter(dfas, log_it, s=26, color="#555555", alpha=0.82, edgecolors="white", linewidths=0.35, zorder=3)
    xs_fit, ys_fit, r2_it = fit_smooth_curve(dfas, log_it, kind="sigmoid")
    if xs_fit is not None:
        axA.plot(xs_fit, ys_fit, color="#111111", lw=1.9, zorder=4)
        axA.text(0.06, 0.92, f"$R^2$ = {r2_it:.2f}", transform=axA.transAxes,
                 fontsize=10, va="top", ha="left", color="#111111")
    axA.set_xlabel("DFA states")
    axA.set_ylabel("log10 iters to 3% err")
    axA.set_xlim(2, 52)
    axA.grid(True, alpha=0.25)
    add_panel_letter(axA, "A")

    # Panel B: cross-entropy learning
    axB = fig.add_subplot(gs_top[0, 1])
    for d in records:
        axB.plot(d["iters"], d["val_ce"], color=cmap(norm(d["dfa"])), lw=1.15, alpha=0.82)
    axB.set_xlabel("iteration")
    axB.set_ylabel("val CE / char")
    axB.set_xlim(0, 30500)
    axB.set_xticks([0, 10000, 20000, 30000])
    axB.grid(True, alpha=0.25)
    add_panel_letter(axB, "B")

    # Panel C: word-error learning
    axC = fig.add_subplot(gs_top[0, 2])
    for d in records:
        axC.plot(d["iters"], d["we"], color=cmap(norm(d["dfa"])), lw=1.15, alpha=0.82)
    axC.axhline(0.03, color="#555555", ls="--", lw=1.1, alpha=0.85)
    axC.set_xlabel("iteration")
    axC.set_ylabel("word error")
    axC.set_xlim(0, 30500)
    axC.set_xticks([0, 10000, 20000, 30000])
    axC.set_ylim(-0.02, 1.04)
    axC.grid(True, alpha=0.25)
    add_panel_letter(axC, "C")

    # Panel D: closed-loop PC spectra + dedicated right colorbar
    axD = fig.add_subplot(gs_top[0, 3])
    pc_x = np.arange(1, 21)
    for d in records:
        v = d["var_pct"]
        axD.plot(pc_x[: len(v)], v, color=cmap(norm(d["dfa"])), lw=1.15, alpha=0.85)
    axD.set_xlabel("PC index")
    axD.set_ylabel("% PC variance")
    axD.set_xlim(1, 20)
    axD.set_xticks([5, 10, 15, 20])
    axD.grid(True, alpha=0.25)
    add_panel_letter(axD, "D")

    # Colorbar placed neatly in right gutter, vertically matched to Row 1
    posD = axD.get_position()
    cax = fig.add_axes([0.948, posD.y0 + 0.02, 0.012, posD.height - 0.04])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("DFA", fontsize=10, labelpad=4)
    cb.ax.tick_params(labelsize=9)

    # ================= ROW 2: E (4 rasters aligned to columns 0-3) =================
    target_dfas = (4, 15, 27, 49)
    used = set()
    raster_recs = []
    for t in target_dfas:
        cand = [d for d in records if d["rid"] not in used]
        best = min(cand, key=lambda d: (abs(d["dfa"] - t), d["dfa"]))
        used.add(best["rid"])
        raster_recs.append(best)

    # Row E letter aligned cleanly with Panel A's letter x-position
    posA = axA.get_position()
    fig.text(
        posA.x0 - 0.16 * posA.width, 0.625, "E",
        fontsize=14.5, fontweight="bold", va="bottom", ha="left", color="#111111",
    )

    for col, d in enumerate(raster_recs):
        axE = fig.add_subplot(gs_mid[0, col])
        h = d["raster_h"]
        order = leaves_list(linkage(h.T, method="average", metric="euclidean"))
        h_ord = h[:, order]
        coh = mean_abs_unit_corr(h)
        axE.imshow(
            h_ord.T, aspect="auto", interpolation="nearest",
            cmap="RdBu_r", vmin=-1.0, vmax=1.0,
        )
        axE.set_xticks([])
        axE.set_yticks([])
        for sp in axE.spines.values():
            sp.set_visible(False)
        axE.set_xlabel(f"DFA={d['dfa']}   $\\langle |r| \\rangle$={coh:.2f}", fontsize=10.5, labelpad=6)

    # ================= ROW 3: Shared Legend + F, G, H, I =================
    legend_handles = [
        Line2D([0], [0], marker="o", color=FEATURE_COLORS[f], lw=2.2, markersize=6.2,
               markeredgecolor="white", markeredgewidth=0.4, label=FEATURE_LABELS[f])
        for f in FEATURES
    ]
    fig.legend(
        handles=legend_handles,
        loc="center",
        bbox_to_anchor=(0.495, 0.362),
        ncol=5,
        frameon=False,
        fontsize=10.5,
        handlelength=1.8,
        columnspacing=1.8,
        handletextpad=0.5,
    )

    # Panel F: Within-label cosine (NO open circles, clean Okabe-Ito colors!)
    axF = fig.add_subplot(gs_bot[0, 0])
    for f in FEATURES:
        col = FEATURE_COLORS[f]
        y = np.array([d["within_cos"][f] for d in records], dtype=float)
        mask = np.isfinite(y)
        axF.scatter(dfas[mask], y[mask], s=24, color=col, alpha=0.78, edgecolors="white", linewidths=0.35, zorder=3)
        xs_f, ys_f, _ = fit_smooth_curve(dfas[mask], y[mask], kind="poly2")
        if xs_f is not None:
            axF.plot(xs_f, ys_f, color=col, lw=2.0, zorder=4)
    axF.axhline(0.0, color="#666666", ls=":", lw=0.9, alpha=0.75)
    axF.set_xlabel("DFA states")
    axF.set_ylabel("within-label cosine")
    axF.set_xlim(2, 52)
    axF.set_ylim(-0.22, 1.04)
    axF.grid(True, alpha=0.25)
    add_panel_letter(axF, "F")

    # Panel G: Between-label cosine (NO open circles, clean Okabe-Ito colors!)
    axG = fig.add_subplot(gs_bot[0, 1])
    for f in FEATURES:
        col = FEATURE_COLORS[f]
        y = np.array([d["between_cos"][f] for d in records], dtype=float)
        mask = np.isfinite(y)
        axG.scatter(dfas[mask], y[mask], s=24, color=col, alpha=0.78, edgecolors="white", linewidths=0.35, zorder=3)
        xs_f, ys_f, _ = fit_smooth_curve(dfas[mask], y[mask], kind="log")
        if xs_f is not None:
            axG.plot(xs_f, ys_f, color=col, lw=2.0, zorder=4)
    axG.axhline(0.0, color="#666666", ls=":", lw=0.9, alpha=0.75)
    axG.set_xlabel("DFA states")
    axG.set_ylabel("between-label cosine")
    axG.set_xlim(2, 52)
    axG.set_ylim(-0.42, 0.18)
    axG.grid(True, alpha=0.25)

    # Panel F (right): Within - Between cosine (delta cos) after learning
    axH = fig.add_subplot(gs_bot[0, 2])
    for f in FEATURES:
        col = FEATURE_COLORS[f]
        y = np.array([d["within_cos"][f] - d["between_cos"][f] for d in records], dtype=float)
        mask = np.isfinite(y)
        axH.scatter(dfas[mask], y[mask], s=24, color=col, alpha=0.78, edgecolors="white", linewidths=0.35, zorder=3)
        xs_f, ys_f, _ = fit_smooth_curve(dfas[mask], y[mask], kind="poly2")
        if xs_f is not None:
            axH.plot(xs_f, ys_f, color=col, lw=2.0, zorder=4)
    axH.axhline(0.0, color="#666666", ls=":", lw=0.9, alpha=0.75)
    axH.set_xlabel("DFA states")
    axH.set_ylabel("Δ cosine (within − between)")
    axH.set_xlim(2, 52)
    axH.set_ylim(-0.35, 1.38)
    axH.grid(True, alpha=0.25)

    # Panel G: Per-run single-unit SI vs DFA (DFA >= 10) with +/- s.e.m. error bars on all points
    recs_ge10 = [d for d in records if d["dfa"] >= 10]
    axI = fig.add_subplot(gs_bot[0, 3])
    dfas_ge10 = np.array([d["dfa"] for d in recs_ge10], dtype=float)
    for f in FEATURES:
        col = FEATURE_COLORS[f]
        means, sems = [], []
        for d in recs_ge10:
            vals = d["si_units"][f][d["si_units"][f] > 0]
            means.append(float(np.mean(vals)))
            sems.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
        means = np.array(means, dtype=float)
        sems = np.array(sems, dtype=float)
        axI.errorbar(
            dfas_ge10, means, yerr=sems,
            fmt="o", markersize=4.2, color=col, ecolor=col,
            elinewidth=0.9, capsize=1.5, capthick=0.8,
            alpha=0.72, markeredgecolor="white", markeredgewidth=0.35, zorder=3,
        )
        xs_f, ys_f, _ = fit_smooth_curve(dfas_ge10, means, kind="lin")
        if xs_f is not None:
            axI.plot(xs_f, ys_f, color=col, lw=2.0, zorder=4)
    axI.set_xlabel("DFA states")
    axI.set_ylabel("mean unit SI ± s.e.m.")
    axI.set_xlim(9, 52)
    axI.set_ylim(0.26, 0.54)
    axI.grid(True, alpha=0.25)
    add_panel_letter(axI, "G")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB)")
    print(f"  iters R2 = {r2_it:.3f}, raster DFAs = {[d['dfa'] for d in raster_recs]}")


if __name__ == "__main__":
    main()
