"""Compute scale-free PC depth (k_80 / d_90) across a stratified grid of solved runs
(spanning all DFA sizes and H values, not fixed to any single H or DFA).

For each run and each target (minimal DFA, current-word prefix, current-word 1- & 2-back,
previous-word 1- & 2-back), let `full` be the full-space chance-corrected decoding and `orc`
be the DFA-only oracle (0 for DFA itself). Whenever `full - orc >= 0.10`, binary search for
the smallest k in 1..H where top-k PCs reach `orc + 0.80 * (full - orc)`, and normalize by
the run's own d90:  depth = k_80 / d_90.
  - depth < 1.0 : encoded inside the high-variance d90 surface
  - depth > 1.0 : encoded deeper than d90, in the low-variance spare tail PCs

Caches to: experiments/sgd_2d_100x100_rich/pc_depth_sweep.json
Preview:   paper/figures/compare/fig_pc_depth_panel_g_preview.jpg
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
sys.path[:0] = [
    str(REPO),
    str(REPO / "scripts" / "sweep"),
    str(REPO / "scripts" / "paper_figures"),
    str(REPO / "scripts" / "paper_figures" / "lib"),
]
from rnn.variant import act, EXP, FIGS  # noqa: E402
from probe_utils import BURN, N_PROBE, build_stream_with_word_meta, cv_cc_logreg  # noqa: E402
from make_figs3_4_5_sweep import EDGES, binned, ratio_axis  # noqa: E402

RICH = EXP / "sgd_2d_100x100_rich"
CACHE = RICH / "pc_depth_sweep.json"
OUT = FIGS / "compare" / "fig_pc_depth_panel_g_preview.jpg"
FRAC = 0.80
MIN_GAIN = 0.10


def build_stream(v):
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


def k_for_frac(Z, y, mask, orc_val):
    H = Z.shape[1]
    Zm = Z if mask is None else Z[mask]
    ym = y if mask is None else y[mask]
    full = cv_cc_logreg(Zm, ym)
    if not np.isfinite(full) or (full - orc_val) < MIN_GAIN:
        return float("nan")
    target = orc_val + FRAC * (full - orc_val)
    lo, hi = 1, H
    while lo < hi:
        mid = (lo + hi) // 2
        sc = cv_cc_logreg(Zm[:, :mid], ym)
        if np.isfinite(sc) and sc >= target:
            hi = mid
        else:
            lo = mid + 1
    return float(lo)


def eval_job(job):
    key, dfa_n, H, d90, Wxh, Whh, bh, st, orcs = job
    seq, L = st["seq"], st["L"]
    h = np.zeros(H)
    X = np.empty((L - BURN, H), dtype=np.float64)
    for t in range(L):
        h = act(Wxh[:, seq[t]] + Whh @ h + bh)
        if t >= BURN:
            X[t - BURN] = h
    Xc = X - X.mean(0, keepdims=True)
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt.T
    # Compute exact d90 on this probe stream (for consistent denominator)
    ev = sv ** 2
    cum = np.cumsum(ev) / max(ev.sum(), 1e-12)
    d90_local = float(np.searchsorted(cum, 0.90) + 1)

    targets = [
        ("dfa",    st["y_dfa"],  None,           0.0),
        ("prefix", st["y_pref"], None,           orcs["trie"]),
        ("k1_in",  st["y_k1"],   st["m_k1_in"],  orcs["k1_in"]),
        ("k2_in",  st["y_k2"],   st["m_k2_in"],  orcs["k2_in"]),
        ("k1_out", st["y_k1"],   st["m_k1_out"], orcs["k1_out"]),
        ("k2_out", st["y_k2"],   st["m_k2_out"], orcs["k2_out"]),
    ]
    out = {"key": key, "dfa": dfa_n, "H": H, "ratio": dfa_n / H, "d90": d90_local}
    for name, y, mask, ov in targets:
        k80 = k_for_frac(Z, y, mask, ov)
        out[f"k_{name}"] = k80
        out[f"norm_{name}"] = k80 / max(d90_local, 1.0) if np.isfinite(k80) else float("nan")
    return out


def compute():
    if CACHE.exists():
        print("Using cached", CACHE)
        return json.loads(CACHE.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    ph = json.loads((EXP / "sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    orc = json.loads((RICH / "oracles.json").read_text(encoding="utf-8"))
    dfa_keep = set(ph["dfa_targets"][::2])
    h_keep = set(ph["h_values"][::2])
    vocabs = {
        v["vid"]: v for v in ph["vocabs"]
        if v.get("rep", v["vid"] % 4) == 0 and v.get("dfa_target", v.get("dfa_n")) in dfa_keep
    }
    print(f"Building streams for {len(vocabs)} vocabularies...", flush=True)
    streams = {vid: build_stream(v) for vid, v in vocabs.items()}

    jobs = []
    for bi in range(4):
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        Wxh_all, Whh_all, bh_all = w["Wxh"][-1], w["Whh"][-1], w["bh"][-1]
        for i, r in enumerate(rr):
            if r["iters_to_solve"] is None or not (r.get("err_curve") and r["err_curve"][-1] <= 0.03) or r["vid"] not in streams or r["H"] not in h_keep:
                continue
            H = r["H"]
            V = len(vocabs[r["vid"]]["chars"])
            jobs.append((
                f"{bi}:{i}", r["dfa_n"], H, r["final"]["d90"],
                Wxh_all[i, :H, :V].astype(float),
                Whh_all[i, :H, :H].astype(float),
                bh_all[i, :H].astype(float),
                streams[r["vid"]], orc[str(r["vid"])],
            ))
    print(f"Computing scale-free k80/d90 on {len(jobs)} runs across 12 workers...", flush=True)
    res = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for idx, r_out in enumerate(ex.map(eval_job, jobs, chunksize=2), 1):
            res.append(r_out)
            if idx % 30 == 0 or idx == len(jobs):
                print(f"  {idx}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    CACHE.write_text(json.dumps(res), encoding="utf-8")
    print(f"Saved {len(res)} runs -> {CACHE.name} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return res


def plot_preview(res):
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    ratios = np.array([r["ratio"] for r in res], float)
    series = [
        ("dfa",    "#111111", "s", "DFA"),
        ("prefix", "#7B3294", "D", "prefix"),
        ("k1_in",  "#2171B5", "o", "cur 1-back"),
        ("k2_in",  "#6BAED6", "o", "cur 2-back"),
        ("k1_out", "#CB181D", "^", "prev 1-back"),
        ("k2_out", "#FB6A4A", "^", "prev 2-back"),
    ]
    for name, col, mk, lbl in series:
        y = np.array([r[f"norm_{name}"] for r in res], float)
        x, m, se = binned(ratios, y, EDGES)
        ax.errorbar(x, m, se, fmt=f"-{mk}", color=col, ms=4.8, lw=2.1, capsize=2.2, label=lbl)
    ratio_axis(ax)
    ax.axhline(1.0, color="#444", ls=":", lw=1.4, label=r"$k_{80} = d_{90}$ (surface)")
    ax.set_ylim(0, 3.2)
    ax.set_ylabel(r"PCs needed / $d_{90}$  ($k_{80} / d_{90}$)")
    ax.set_title("Depth in PC spectrum across all (DFA, H)", fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper right", fontsize=8.8, ncol=2)
    fig.savefig(OUT, dpi=180, bbox_inches="tight", pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT)


if __name__ == "__main__":
    res = compute()
    plot_preview(res)
