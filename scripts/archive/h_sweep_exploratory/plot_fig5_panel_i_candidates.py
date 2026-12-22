"""Compute and plot 4 candidate designs for Figure 5 Panel I (bottom-right of fig_trie_lookback_dfa_h).

Candidates (all vs. capacity load DFA / H):
  1. Post-peak active forgetting split by current-word (k1_in) vs previous-word (k1_out) 1-back letter.
  2. Local Jacobian contraction ||J_t||_2 at word boundary (word-end / word-start) vs within-word steps.
  3. Subspace readout of previous-word 1-back (k1_out) & trie from S_DFA vs spare subspace S_DFA^perp.
  4. Previous-word identity decoding from last k = 1..4 hidden states (direct companion to Fig 5H).

Uses rep 0 (1 vocabulary per DFA size x all H; ~550 solved runs) for the fresh weight-based probes
(Panels 2-4) so it runs in ~20s, and all solved runs for Panel 1 (from rich.json).
Caches results to experiments/sgd_2d_100x100_rich/fig5_panel_i_candidates.json and saves
paper/figures/compare/fig5_panel_i_candidates.jpg.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]

from probe_utils import BURN, N_PROBE, cv_cc_logreg  # noqa: E402
from plot_100x100_rich import (  # noqa: E402
    DIAG, K_COLS, binned, load, peak_minus_final, ratio_axis,
)

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
CACHE = RICH / "fig5_panel_i_candidates.json"
OUT = REPO / "paper" / "figures" / "compare" / "fig5_panel_i_candidates.jpg"
EDGES = np.geomspace(0.08, 6.0, 12)


def build_vocab_stream(v):
    from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
    lab, w_id, pos_in_w, _, cur_w, prev_w = build_stream_with_word_meta(
        v["words"], N_PROBE, BURN, seed=100 + v["vid"]
    )
    c2i = {c: i for i, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    T = np.arange(BURN, L)
    wl = sorted(v["words"])
    w2i = {w: i for i, w in enumerate(wl)}

    _, y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)
    _, y_trie = np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)
    y_prev_w = np.array([w2i[prev_w[t]] if prev_w[t] in w2i else -1 for t in T], dtype=np.int64)
    y_k1 = seq[T - 1]
    pos = np.array([pos_in_w[t] for t in T], dtype=np.int64)
    # word_end: next char starts a new word (pos_in_w[t+1] == 0)
    is_end = np.array([pos_in_w[t + 1] == 0 for t in T], dtype=bool)
    is_start = (pos == 0)
    is_mid = (~is_start) & (~is_end)
    return {
        "seq": seq, "L": L,
        "y_dfa": y_dfa, "y_trie": y_trie,
        "y_prev_w": y_prev_w, "y_k1": y_k1,
        "is_start": is_start, "is_end": is_end, "is_mid": is_mid,
    }


def eval_one(job):
    key, dfa, H, Wxh, Whh, bh, st = job
    seq, L = st["seq"], st["L"]
    h = np.zeros(H)
    X = np.empty((L - BURN, H), dtype=np.float64)
    for t in range(L):
        h = np.tanh(Wxh[:, seq[t]] + Whh @ h + bh)
        if t >= BURN:
            X[t - BURN] = h

    y_dfa = st["y_dfa"]
    y_trie = st["y_trie"]
    y_k1 = st["y_k1"]
    y_prev_w = st["y_prev_w"]
    is_start = st["is_start"]
    is_end = st["is_end"]
    is_mid = st["is_mid"]

    # --- Panel 2: Local Jacobian contraction J_t = diag(1 - h_t^2) W_hh ---
    # Sample up to 60 steps of each type for exact spectral norm ||J_t||_2, plus full RMS ||J_t||_F/sqrt(H)
    row_norms2 = (Whh ** 2).sum(axis=1)  # (H,)
    g2 = (1.0 - X ** 2) ** 2            # (N, H)
    rms_all = np.sqrt((g2 * row_norms2[None, :]).sum(axis=1) / H)

    def spec_mean(mask, max_n=60):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return float("nan")
        if len(idx) > max_n:
            idx = idx[np.linspace(0, len(idx) - 1, max_n, dtype=int)]
        vals = []
        for ii in idx:
            J = (1.0 - X[ii] ** 2)[:, None] * Whh
            vals.append(float(np.linalg.norm(J, 2)))
        return float(np.mean(vals))

    j_spec_start = spec_mean(is_start)
    j_spec_end = spec_mean(is_end)
    j_spec_mid = spec_mean(is_mid)
    j_rms_start = float(rms_all[is_start].mean()) if is_start.any() else float("nan")
    j_rms_end = float(rms_all[is_end].mean()) if is_end.any() else float("nan")
    j_rms_mid = float(rms_all[is_mid].mean()) if is_mid.any() else float("nan")

    # --- Panel 3: Subspace decomposition S_DFA vs S_DFA^perp ---
    labs = np.unique(y_dfa)
    C = np.array([X[y_dfa == s].mean(0) for s in labs])
    Cc = C - C.mean(0, keepdims=True)
    _, sv, Vt = np.linalg.svd(Cc, full_matrices=True)
    # Effective rank of centered DFA centroids: at most min(|Q_min|-1, H)
    r_dfa = int(np.sum(sv > 1e-6 * sv[0])) if len(sv) and sv[0] > 0 else 0
    r_dfa = min(r_dfa, H)
    Q_par = Vt[:r_dfa].T      # (H, r_dfa)
    Q_perp = Vt[r_dfa:].T     # (H, H - r_dfa)

    Xc = X - C.mean(0, keepdims=True)
    X_par = Xc @ Q_par if r_dfa > 0 else np.zeros((len(X), 0))
    X_perp = Xc @ Q_perp if (H - r_dfa) > 0 else np.zeros((len(X), 0))

    # Previous-word 1-back (at word start, pos_in_w == 0)
    m_out = is_start
    k1out_full = cv_cc_logreg(X[m_out], y_k1[m_out])
    k1out_par = cv_cc_logreg(X_par[m_out], y_k1[m_out]) if X_par.shape[1] > 0 else 0.0
    k1out_perp = cv_cc_logreg(X_perp[m_out], y_k1[m_out]) if X_perp.shape[1] > 0 else 0.0

    # Trie state from S_DFA^perp vs S_DFA
    trie_par = cv_cc_logreg(X_par, y_trie) if X_par.shape[1] > 0 else 0.0
    trie_perp = cv_cc_logreg(X_perp, y_trie) if X_perp.shape[1] > 0 else 0.0

    # --- Panel 4: Previous-word identity from last k = 1..4 hidden states ---
    valid_pw = y_prev_w >= 0
    pw_scores = {}
    for k in (1, 2, 3, 4):
        Xw = np.concatenate([X[k - 1 - j: len(X) - j] for j in range(k)], axis=1)
        yw = y_prev_w[k - 1:]
        mv = valid_pw[k - 1:]
        pw_scores[f"pw{k}"] = cv_cc_logreg(Xw[mv], yw[mv])

    return {
        "key": key, "dfa": dfa, "H": H, "ratio": dfa / H,
        "r_dfa": r_dfa, "r_perp": H - r_dfa,
        "j_spec_start": j_spec_start, "j_spec_end": j_spec_end, "j_spec_mid": j_spec_mid,
        "j_rms_start": j_rms_start, "j_rms_end": j_rms_end, "j_rms_mid": j_rms_mid,
        "k1out_full": k1out_full, "k1out_par": k1out_par, "k1out_perp": k1out_perp,
        "trie_par": trie_par, "trie_perp": trie_perp,
        **pw_scores,
    }


def compute_all():
    if CACHE.exists():
        print("Using cached", CACHE)
        return json.loads(CACHE.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    ph = json.loads((REPO / "experiments/sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    # Subsample stride 2 in DFA and H (13 x 13 grid, rep 0 -> ~140 solved runs) for fast preview
    dfa_keep = set(ph["dfa_targets"][::2])
    h_keep = set(ph["h_values"][::2])
    vocabs = {
        v["vid"]: v for v in ph["vocabs"]
        if v.get("rep", v["vid"] % 4) == 0 and v.get("dfa_target", v.get("dfa_n")) in dfa_keep
    }
    if not vocabs:
        seen = set()
        for v in ph["vocabs"]:
            dn = v.get("dfa_target", v.get("dfa_n"))
            if dn in dfa_keep and dn not in seen:
                seen.add(dn)
                vocabs[v["vid"]] = v
    print(f"Building streams for {len(vocabs)} vocabularies...", flush=True)
    streams = {vid: build_vocab_stream(v) for vid, v in vocabs.items()}

    jobs = []
    for bi in range(4):
        runs = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        Wxh_all, Whh_all, bh_all = w["Wxh"][-1], w["Whh"][-1], w["bh"][-1]
        for i, r in enumerate(runs):
            if r["iters_to_solve"] is None or r["vid"] not in streams or r["H"] not in h_keep:
                continue
            H = r["H"]
            V = len(vocabs[r["vid"]]["chars"])
            jobs.append((
                f"{bi}:{i}", r["dfa_n"], H,
                Wxh_all[i, :H, :V].astype(float),
                Whh_all[i, :H, :H].astype(float),
                bh_all[i, :H].astype(float),
                streams[r["vid"]],
            ))
    print(f"Evaluating {len(jobs)} runs across 12 workers...", flush=True)
    res = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for idx, r_out in enumerate(ex.map(eval_one, jobs, chunksize=2), 1):
            res.append(r_out)
            if idx % 25 == 0 or idx == len(jobs):
                print(f"  {idx}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    CACHE.write_text(json.dumps(res), encoding="utf-8")
    print(f"Saved {len(res)} runs -> {CACHE.name} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return res


def plot_candidates(rich_data, cand):
    plt.rcParams.update({
        "font.size": 9.8, "axes.titlesize": 10.6, "axes.labelsize": 9.8,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 9.2), constrained_layout=True)
    bold = dict(fontweight="bold", fontsize=10.6, pad=10)

    # ---- Panel 1: Post-peak forgetting split by current vs previous word ----
    ax = axs[0, 0]
    runs = [r for r in rich_data["runs"] if r["iters_to_solve"] is not None]
    ratios_all = np.array([r["dfa_n"] / r["H"] for r in runs], float)
    for key, col, lbl in [
        ("k1_out", "#D62728", "previous word (1-back)"),
        ("k1",     "#444444", "all letters (1-back)"),
        ("k1_in",  "#1F77B4", "current word (1-back)"),
    ]:
        y = np.array([peak_minus_final(r, key) for r in runs], float)
        x, m, se = binned(ratios_all, y, EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=col, ms=4.5, lw=2.1, capsize=2, label=lbl)
    ratio_axis(ax)
    ax.set_ylim(-0.02, 0.65)
    ax.set_ylabel("post-peak decay (peak − final)")
    ax.set_title("Option 1: Active forgetting is cross-boundary", **bold)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # ---- Panel 2: Local Jacobian contraction ||J_t||_2 ----
    ax = axs[0, 1]
    cr = np.array([c["ratio"] for c in cand], float)
    for key, col, ls, lbl in [
        ("j_spec_mid",   "#1F77B4", "-",  "within-word steps"),
        ("j_spec_end",   "#E07B00", "-",  "word-end (into boundary)"),
        ("j_spec_start", "#D62728", "-",  "word-start (out of boundary)"),
    ]:
        y = np.array([c[key] for c in cand], float)
        x, m, se = binned(cr, y, EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=col, ls=ls, ms=4.5, lw=2.1, capsize=2, label=lbl)
    ratio_axis(ax)
    ax.set_ylabel(r"local Jacobian norm  $\|J_t\|_2$")
    ax.set_title("Option 2: Jacobian contraction at boundaries vs within-word", **bold)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # ---- Panel 3: Where echoes live (S_DFA vs S_DFA^perp) ----
    ax = axs[1, 0]
    for key, col, ls, lbl in [
        ("k1out_full", "#222222", "-",  "prev-word 1-back: full h"),
        ("k1out_par",  "#1F77B4", "-",  r"prev-word 1-back: $\mathcal{S}_{\mathrm{DFA}}$"),
        ("k1out_perp", "#D62728", "-",  r"prev-word 1-back: $\mathcal{S}_{\mathrm{DFA}}^\perp$ (spare)"),
        ("trie_perp",  "#9467BD", "--", r"trie state: $\mathcal{S}_{\mathrm{DFA}}^\perp$ (spare)"),
    ]:
        y = np.array([c[key] for c in cand], float)
        x, m, se = binned(cr, y, EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=col, ls=ls, ms=4.5, lw=2.1, capsize=2, label=lbl)
    ratio_axis(ax)
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("decoding (chance-corr.)")
    ax.set_title(r"Option 3: Echoes live in spare subspace $\mathcal{S}_{\mathrm{DFA}}^\perp$", **bold)
    ax.legend(frameon=False, fontsize=8.8, loc="upper right")

    # ---- Panel 4: Previous-word identity from last k = 1..4 hidden states ----
    ax = axs[1, 1]
    for k in (1, 2, 3, 4):
        y = np.array([c[f"pw{k}"] for c in cand], float)
        x, m, se = binned(cr, y, EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=K_COLS[k], ms=4.5, lw=2.1, capsize=2,
                    label=f"{k} step{'s' if k > 1 else ''}")
    ratio_axis(ax)
    ax.axhline(0.0, color="#666", ls=":", lw=1.3, label="DFA-only oracle (0)")
    ax.set_ylim(-0.03, 1.05)
    ax.set_ylabel("previous-word decoding (chance-corr.)")
    ax.set_title("Option 4: Previous-word identity from last k states", **bold)
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    fig.suptitle("Candidate panels for Figure 5 Panel I", fontweight="bold", fontsize=12.5)
    fig.savefig(OUT, dpi=180, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT)


if __name__ == "__main__":
    rich_data = load()
    cand = compute_all()
    plot_candidates(rich_data, cand)
