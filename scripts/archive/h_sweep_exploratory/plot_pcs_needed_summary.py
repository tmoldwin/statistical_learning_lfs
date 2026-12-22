"""Summary figure: number of top PCs needed to reach 0.90 chance-corrected linear decoding
(or 90% of full-space decoding) for:
  - minimal DFA           (black square)
  - current-word prefix   (purple diamond)
  - current word 1-back   (dark blue circle)
  - current word 2-back   (light blue circle)
  - previous word 1-back  (dark red triangle)
  - previous word 2-back  (light red triangle)

Panel A: Varying minimal DFA size (8..96) at ample hidden width H = 100.
Panel B: Varying hidden size H (16..100) at fixed minimal DFA = 48.

Caches to: experiments/sgd_2d_100x100_rich/pcs_needed_summary.json
Output:    paper/figures/compare/fig_pcs_needed_summary.jpg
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
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]
from probe_utils import BURN, N_PROBE, cv_cc_logreg  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
CACHE = RICH / "pcs_needed_summary.json"
OUT = REPO / "paper" / "figures" / "compare" / "fig_pcs_needed_summary.jpg"
THRESH = 0.90


def build_stream(v):
    from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
    lab, _, pos_in_w, _, _, _ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + v["vid"])
    c2i = {c: i for i, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    T = np.arange(BURN, L)
    _, y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)
    _, y_pref = np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)
    pos = np.array([pos_in_w[t] for t in T], dtype=np.int64)
    y_k1, y_k2 = seq[T - 1], seq[T - 2]
    return {
        "seq": seq, "L": L, "y_dfa": y_dfa, "y_pref": y_pref,
        "y_k1": y_k1, "y_k2": y_k2,
        "m_k1_in": pos >= 1, "m_k2_in": pos >= 2,
        "m_k1_out": pos == 0, "m_k2_out": pos <= 1,
    }


def k_needed_binary(Z, y, mask, thresh=THRESH):
    """Find smallest k in 1..H where top-k PCs reach `thresh` via binary search (~7 evals!)."""
    H = Z.shape[1]
    Zm = Z if mask is None else Z[mask]
    ym = y if mask is None else y[mask]
    full = cv_cc_logreg(Zm, ym)
    if not np.isfinite(full) or full < thresh:
        return float("nan"), float(full)
    lo, hi = 1, H
    while lo < hi:
        mid = (lo + hi) // 2
        sc = cv_cc_logreg(Zm[:, :mid], ym)
        if np.isfinite(sc) and sc >= thresh:
            hi = mid
        else:
            lo = mid + 1
    return float(lo), float(full)


def eval_job(job):
    tag, dfa_n, H, Wxh, Whh, bh, st = job
    seq, L = st["seq"], st["L"]
    h = np.zeros(H)
    X = np.empty((L - BURN, H), dtype=np.float64)
    for t in range(L):
        h = np.tanh(Wxh[:, seq[t]] + Whh @ h + bh)
        if t >= BURN:
            X[t - BURN] = h
    Xc = X - X.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt.T

    targets = [
        ("dfa",    st["y_dfa"],  None),
        ("prefix", st["y_pref"], None),
        ("k1_in",  st["y_k1"],   st["m_k1_in"]),
        ("k2_in",  st["y_k2"],   st["m_k2_in"]),
        ("k1_out", st["y_k1"],   st["m_k1_out"]),
        ("k2_out", st["y_k2"],   st["m_k2_out"]),
    ]
    out = {"tag": tag, "dfa": dfa_n, "H": H}
    for name, y, mask in targets:
        kn, full = k_needed_binary(Z, y, mask)
        out[f"k_{name}"] = kn
        out[f"full_{name}"] = full
    return out


def compute():
    if CACHE.exists():
        print("Using cached", CACHE)
        return json.loads(CACHE.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    ph = json.loads((REPO / "experiments/sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in ph["vocabs"]}

    dfa_slice = {8, 16, 24, 32, 48, 64, 80, 96}
    h_slice = {16, 24, 32, 48, 64, 80, 100}

    needed_vids = set()
    meta_jobs = []
    for bi in range(4):
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        for i, r in enumerate(rr):
            if r["iters_to_solve"] is None:
                continue
            in_a = (r["H"] == 100 and r["dfa_n"] in dfa_slice)
            in_b = (r["dfa_n"] == 48 and r["H"] in h_slice)
            if in_a or in_b:
                needed_vids.add(r["vid"])
                tag = "both" if (in_a and in_b) else ("A" if in_a else "B")
                meta_jobs.append((bi, i, tag, r["vid"], r["dfa_n"], r["H"]))

    print(f"Building streams for {len(needed_vids)} vocabularies...", flush=True)
    streams = {vid: build_stream(vocabs[vid]) for vid in needed_vids}

    jobs = []
    w_cache = {}
    for bi, i, tag, vid, dfa_n, H in meta_jobs:
        if bi not in w_cache:
            w_cache[bi] = np.load(RICH / f"weights_bucket_{bi}.npz")
        w = w_cache[bi]
        V = len(vocabs[vid]["chars"])
        jobs.append((
            tag, dfa_n, H,
            w["Wxh"][-1, i, :H, :V].astype(float),
            w["Whh"][-1, i, :H, :H].astype(float),
            w["bh"][-1, i, :H].astype(float),
            streams[vid],
        ))
    print(f"Running binary-search #PCs needed on {len(jobs)} runs across 12 workers...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(eval_job, jobs, chunksize=2))
    CACHE.write_text(json.dumps(res), encoding="utf-8")
    print(f"Saved {len(res)} runs -> {CACHE.name} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return res


def plot(res):
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True, sharey=True)

    series = [
        ("dfa",    "#111111", "s", "minimal DFA"),
        ("prefix", "#7B3294", "D", "current-word prefix"),
        ("k1_in",  "#2171B5", "o", "current word (1-back)"),
        ("k2_in",  "#6BAED6", "o", "current word (2-back)"),
        ("k1_out", "#CB181D", "^", "previous word (1-back)"),
        ("k2_out", "#FB6A4A", "^", "previous word (2-back)"),
    ]

    # Panel A: vs DFA size at H = 100
    ax = axs[0]
    sub_a = [r for r in res if r["H"] == 100]
    xs_a = sorted({r["dfa"] for r in sub_a})
    for name, col, mk, lbl in series:
        xs, ms, ses = [], [], []
        for xv in xs_a:
            vals = [r[f"k_{name}"] for r in sub_a if r["dfa"] == xv and np.isfinite(r[f"k_{name}"])]
            if len(vals) >= 2:
                xs.append(xv); ms.append(np.mean(vals)); ses.append(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        if xs:
            ax.errorbar(xs, ms, ses, fmt=f"-{mk}", color=col, lw=2.1, ms=5.2, capsize=2.5, label=lbl)
    ax.set_xlabel("minimal DFA states")
    ax.set_ylabel(f"#PCs needed for ≥ {int(THRESH*100)}% decoding")
    ax.set_title("A. Varying DFA size at ample width (H = 100)", fontweight="bold", pad=10)
    ax.grid(True, alpha=0.22)

    # Panel B: vs H at DFA = 48
    ax = axs[1]
    sub_b = [r for r in res if r["dfa"] == 48]
    xs_b = sorted({r["H"] for r in sub_b})
    for name, col, mk, lbl in series:
        xs, ms, ses = [], [], []
        for xv in xs_b:
            vals = [r[f"k_{name}"] for r in sub_b if r["H"] == xv and np.isfinite(r[f"k_{name}"])]
            if len(vals) >= 2:
                xs.append(xv); ms.append(np.mean(vals)); ses.append(np.std(vals, ddof=1) / np.sqrt(len(vals)))
        if xs:
            ax.errorbar(xs, ms, ses, fmt=f"-{mk}", color=col, lw=2.1, ms=5.2, capsize=2.5, label=lbl)
    ax.axvline(48, color="#D62728", ls="--", lw=1.4, alpha=0.85, label="H = DFA (48)")
    ax.plot([16, 60], [16, 60], ":", color="#777", lw=1.2, label="#PCs = H (ceiling)")
    ax.set_xlabel("hidden size H")
    ax.set_title("B. Varying hidden size H at fixed DFA = 48", fontweight="bold", pad=10)
    ax.grid(True, alpha=0.22)
    ax.set_ylim(0, 62)

    handles = [Line2D([0], [0], color=col, lw=2.1, marker=mk, ms=5.5, label=lbl) for _, col, mk, lbl in series]
    handles += [
        Line2D([0], [0], color="#D62728", lw=1.4, ls="--", label="H = DFA"),
        Line2D([0], [0], color="#777", lw=1.2, ls=":", label="#PCs = H"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.12),
               ncol=4, frameon=False, fontsize=9.2, columnspacing=1.2)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT)


if __name__ == "__main__":
    res = compute()
    plot(res)
