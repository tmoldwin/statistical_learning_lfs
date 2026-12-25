"""Figures 3, 4, and 5 from the rich 100x100 (DFA x H) artificial sweep:

  Fig 3   fig3_capacity_scaling.jpg    learning time, dimensionality, selectivity, distance, top-k DFA, rasters
  Fig 4   fig4_lookback_vs_prefix.jpg  1-4 back forgetting, same/prev-word, top-k PCs, scale-free depth
  Fig A2  figA2_training_dynamics.jpg  8 per-metric training curves (A-H) + solve-time-aligned universal curve (I)

Usage: python scripts/paper_figures/make_figs3_4_5_sweep.py [--fig 3 4 5]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent / "lib"), str(REPO / "scripts" / "sweep"), str(REPO)]
from rnn.variant import act, EXP, FIGS, RATE_LABEL, rate_kw, DALE, RELU  # noqa: E402
from fig_overlap_check import report_overlaps  # noqa: E402

RICH = EXP / "sgd_2d_100x100_rich"
FIG_DIR = FIGS
OUT3 = FIG_DIR / "fig3_capacity_scaling.jpg"            # Fig 3: learning time, dimensionality, distance, centroids
OUT4 = FIG_DIR / "fig4_lookback_vs_prefix.jpg"          # Fig 4: lookback, forgetting, prefix, PC depth
OUT5 = FIG_DIR / "figA2_training_dynamics.jpg"          # Fig A2: over-training A-H + universal training sequence I

RC = {"font.family": "DejaVu Sans", "font.size": 11.5, "axes.spines.top": False, "axes.spines.right": False}
DIAG = "#FF3B30"
K_COLS = {1: "#A6D96A", 2: "#1A9850", 3: "#2C7FB8", 4: "#253494"}


def load() -> dict:
    # completed buckets (+ partial dumps of a running bucket, dropped below)
    from run_100x100_rich_gpu import SNAP_STEPS, EVAL_EVERY  # noqa
    sip = RICH / "unit_si.json"
    si = json.loads(sip.read_text(encoding="utf-8")) if sip.exists() else {}
    ccp = RICH / "centered_cos.json"                 # mean-centred cosines (override raw ones)
    cc = json.loads(ccp.read_text(encoding="utf-8")) if ccp.exists() else {}
    runs = []
    for b in sorted(RICH.glob("bucket_*.json")) + sorted(RICH.glob("partial_bucket_*.json")):
        try:
            rr = json.loads(b.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        bi = b.stem.split("_")[-1]
        for i, r in enumerate(rr):
            r["_key"] = f"{bi}:{i}"
            r.setdefault("final", {})
            if r.get("final") is not None:
                r["final"].update(si.get(f"{bi}:{i}", {}))
            c = cc.get(f"{bi}:{i}")
            if c:
                for k, src in (("cos_within", "within"), ("cos_between", "between"), ("cos_delta", "delta")):
                    for sn_, v in zip(r["snaps"], c[src]):
                        sn_[k] = v
                    r["final"][k] = c[src][-1]
        runs += rr
    ph = json.loads((EXP / "sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    op = RICH / "oracles.json"
    steps = sorted({r.get("partial_step", 25000) for r in runs})
    n_all = len(runs)
    # don't average still-training runs with finished ones in the same (DFA, H) cell
    runs = [r for r in runs if "partial_step" not in r]          # still-training runs are not shown
    return {"dfa_targets": ph["dfa_targets"], "h_values": ph["h_values"], "snap_steps": SNAP_STEPS,
            "eval_every": EVAL_EVERY, "total_steps": 25000, "vocabs": ph["vocabs"],
            "oracles": json.loads(op.read_text(encoding="utf-8")) if op.exists() else None, "runs": runs,
            "live_note": None if not list(RICH.glob("partial_bucket_*.json")) else f"LIVE: {n_all}/2500 runs ({len(runs)} finished runs shown), latest step {steps[-1] if steps else 0}"}


def F(r, key):
    """final metric, NaN-safe"""
    v = (r.get("final") or {}).get(key)
    return np.nan if v is None else float(v)


def peak_minus_final(r, key):
    xs = np.array([s[key] for s in r["snaps"]], float)
    return float(np.nanmax(xs) - xs[-1]) if np.isfinite(xs).any() else np.nan


def label(ax, s, x=-0.17, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=17, fontweight="bold", va="bottom")


def binned(x, y, edges, min_n=3):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    xs, ms, ses = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (x >= a) & (x < b)
        if s.sum() >= min_n:
            xs.append(np.exp(np.mean(np.log(x[s])))); ms.append(y[s].mean())
            ses.append(y[s].std(ddof=1) / np.sqrt(s.sum()))
    return np.array(xs), np.array(ms), np.array(ses)


def ratio_axis(ax, lo=0.07, hi=6.5):
    ax.set_xscale("log")
    ticks = [t for t in [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25] if lo <= t <= hi]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(lo, hi)
    ax.axvline(1.0, color=DIAG, ls="--", lw=1.6, alpha=0.9, zorder=1)
    ax.set_xlabel("capacity load  DFA / H")
    ax.grid(True, alpha=0.22)


# ------------------------------------------------------------------ shared pieces

def is_solved(r) -> bool:
    ec = r.get("err_curve") or []
    return r["iters_to_solve"] is not None and len(ec) > 0 and float(ec[-1]) <= 0.03


def make_grid(d, fn):
    dfas, hs = d["dfa_targets"], d["h_values"]
    di = {v: i for i, v in enumerate(dfas)}; hi = {v: j for j, v in enumerate(hs)}
    acc = [[[] for _ in hs] for _ in dfas]
    for r in d["runs"]:
        if not is_solved(r):                                         # unsolved runs are not shown
            continue
        v = fn(r)
        if v is not None and np.isfinite(v):
            acc[di[r["dfa_n"]]][hi[r["H"]]].append(v)
    return np.array([[np.median(c) if c else np.nan for c in row] for row in acc])


def heat(fig, ax, d, G, cmap, lo, hi_, title, lb, cbar_label=None, diag_col=DIAG):
    dfas, hs = d["dfa_targets"], d["h_values"]
    dh, dd = hs[1] - hs[0], dfas[1] - dfas[0]
    cm = plt.get_cmap(cmap).copy(); cm.set_bad("#DCDCDC")
    im = ax.imshow(G, origin="lower", extent=[hs[0] - dh / 2, hs[-1] + dh / 2, dfas[0] - dd / 2, dfas[-1] + dd / 2],
                   aspect="equal", cmap=cm, vmin=lo, vmax=hi_, interpolation="nearest")
    ax.plot([4, 100], [4, 100], color=diag_col, ls="--", lw=1.8)
    ax.set_xticks([20, 40, 60, 80, 100]); ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_xlabel("hidden size H"); ax.set_ylabel("minimal DFA states")
    ax.set_title(title, fontsize=10.6, fontweight="bold", pad=6)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=8.4)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=9)
    label(ax, lb, x=-0.30, y=1.02)
    return im


def arrays(d, min_dfa=8):
    runs = [r for r in d["runs"] if r["dfa_n"] >= min_dfa]
    A = {"runs": runs,
         "ratio": np.array([r["dfa_n"] / r["H"] for r in runs], float),
         "dfa": np.array([r["dfa_n"] for r in runs], float),
         "H": np.array([r["H"] for r in runs], float),
         # live runs (still training) are included so curves fill in during training
         "solved": np.array([is_solved(r) for r in runs], dtype=bool),
         "truly_solved": np.array([is_solved(r) for r in runs], dtype=bool)}
    return A


BANDS = [("DFA 8–28", 8, 28, "#9ECAE1"), ("DFA 32–60", 32, 60, "#4292C6"), ("DFA 64–100", 64, 100, "#08306B")]
EDGES = np.geomspace(0.07, 26, 22)


DFA_NORM = matplotlib.colors.Normalize(0, 100)
DFA_CMAP = plt.get_cmap("viridis")


def dfa_col(v):
    return DFA_CMAP(0.92 * DFA_NORM(v))           # stop before the palest yellow


def band_curves(ax, A, y, only_solved=True, legend_loc=None, fig=None, cbar=True):
    """One line per DFA level vs hidden size H (median over reps); dot marks H = DFA on each line."""
    m0 = np.isfinite(y) & (A["solved"] if only_solved else True)
    for dv in sorted(set(A["dfa"].astype(int))):
        m = m0 & (A["dfa"] == dv)
        if m.sum() < 2:
            continue
        hs = np.array(sorted(set(A["H"][m])))
        mu = np.array([np.median(y[m & (A["H"] == h)]) for h in hs])
        col = dfa_col(dv)
        ax.plot(hs, mu, "-", color=col, lw=1.3, alpha=0.9)
        if dv in hs:
            ax.plot([dv], [mu[list(hs).index(dv)]], "o", color=DIAG, ms=3.2, mec="none", zorder=5)
    ax.set_xlim(0, 104); ax.set_xticks([4, 20, 40, 60, 80, 100]); ax.set_xlabel("hidden size H")
    ax.grid(True, alpha=0.22)
    if cbar and fig is not None:
        sm = plt.cm.ScalarMappable(norm=DFA_NORM, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "b", [dfa_col(v) for v in np.linspace(0, 100, 64)]))
        cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("minimal DFA states", fontsize=10.5); cb.ax.tick_params(labelsize=9.5)


H_NORM = matplotlib.colors.Normalize(0, 100)
H_CMAP = plt.get_cmap("Greens")


def h_col(v):
    return H_CMAP(0.25 + 0.75 * H_NORM(v))


def h_curves(ax, A, y, fig=None, cbar=True):
    """One line per hidden size H vs DFA size (median over reps, finished runs); dot marks DFA = H."""
    m0 = np.isfinite(y) & A["solved"]
    diag = []
    for hv in sorted(set(A["H"].astype(int))):
        m = m0 & (A["H"] == hv)
        if m.sum() < 2:
            continue
        ds = np.array(sorted(set(A["dfa"][m])))
        mu = np.array([np.median(y[m & (A["dfa"] == v)]) for v in ds])
        ax.plot(ds, mu, "-", color=h_col(hv), lw=1.3, alpha=0.9)
        if hv in ds:
            ax.plot([hv], [mu[list(ds).index(hv)]], "o", color=DIAG, ms=3.2, mec="none", zorder=5)
            diag.append((hv, mu[list(ds).index(hv)]))
    if diag:
        import matplotlib.patheffects as pe
        ax.plot(*zip(*sorted(diag)), "--o", color=DIAG, lw=2.6, ms=5, mec="white", mew=0.8, zorder=6,
                path_effects=[pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()])
    ax.set_xlim(0, 104); ax.set_xticks([8, 20, 40, 60, 80, 100]); ax.set_xlabel("minimal DFA states")
    ax.grid(True, alpha=0.22)
    if cbar and fig is not None:
        sm = plt.cm.ScalarMappable(norm=H_NORM, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "g", [h_col(v) for v in np.linspace(0, 100, 64)]))
        cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("hidden size H", fontsize=10.5); cb.ax.tick_params(labelsize=9.5)


# ------------------------------------------------------------------ Fig 4: capacity (learning time, dimension, cosine)

RATIO_NORM = LogNorm(0.08, 6)
RATIO_CMAP = plt.get_cmap("viridis")
R_EDGES = np.geomspace(0.08, 6.01, 36)


def ratio_lines(ax, A, get_y, x_of, only_solved=False):
    """Median curve per DFA/H bin, coloured on a continuous log colour scale."""
    for a, b in zip(R_EDGES[:-1], R_EDGES[1:]):
        m = (A["ratio"] >= a) & (A["ratio"] < b)
        m &= A["solved"]
        idx = np.where(m)[0]
        if len(idx) < 2:
            continue
        Ys = [np.asarray(get_y(A["runs"][i]), float) for i in idx]
        n = min(len(y) for y in Ys)
        if n == 0:
            continue
        Y = np.array([y[:n] for y in Ys])
        ax.plot(x_of(n), np.nanmedian(Y, 0), color=RATIO_CMAP(RATIO_NORM(np.sqrt(a * b))), lw=1.5, alpha=0.95)


def dfa_lines(ax, A, get_y, x_of, mask_fn=None):
    """Median curve per DFA size (over all H and reps, finished runs only)."""
    m_base = A["solved"] if mask_fn is None else (A["solved"] & mask_fn(A))
    for dv in sorted(set(A["dfa"].astype(int))):
        idx = np.where(m_base & (A["dfa"] == dv))[0]
        if len(idx) < 2:
            continue
        Ys = [np.asarray(get_y(A["runs"][i]), float) for i in idx]
        n = min(len(y) for y in Ys)
        if n == 0:
            continue
        ax.plot(x_of(n), np.nanmedian(np.array([y[:n] for y in Ys]), 0), color=dfa_col(dv), lw=1.5, alpha=0.95)


def dfa_cbar(fig, ax):
    sm = plt.cm.ScalarMappable(norm=DFA_NORM, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", [dfa_col(v) for v in np.linspace(0, 100, 64)]))
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("minimal DFA states", fontsize=10.5); cb.ax.tick_params(labelsize=9.5)


def ratio_cbar(fig, ax):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=RATIO_NORM, cmap=RATIO_CMAP), ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("capacity load DFA / H", fontsize=10.5); cb.ax.tick_params(labelsize=9.5)
    cb.set_ticks([0.1, 0.25, 0.5, 1, 2, 5]); cb.set_ticklabels(["0.1", "0.25", "0.5", "1", "2", "5"])


_BUCKET_CACHE = {}


def hidden_raster(d, vid, H, rep=0, n_t=120):
    """Hidden states of one finished run (final weights), teacher-forced on its probe stream."""
    from probe_utils import N_PROBE, BURN, build_stream_with_word_meta
    for bi in range(4):
        bj = RICH / f"bucket_{bi}.json"
        if not bj.exists():
            continue
        if bi not in _BUCKET_CACHE:
            _BUCKET_CACHE[bi] = json.loads(bj.read_text(encoding="utf-8"))
        rr = _BUCKET_CACHE[bi]
        hit = [i for i, r in enumerate(rr) if r["vid"] == vid and r["H"] == H and r["rep"] == rep]
        if not hit:
            continue
        i = hit[0]; r = rr[i]
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        v = next(v for v in d["vocabs"] if v["vid"] == vid)
        V = len(v["chars"]); c2i = {c: k for k, c in enumerate(v["chars"])}
        Wxh = w["Wxh"][-1, i, :H, :V].astype(np.float64); Whh = w["Whh"][-1, i, :H, :H].astype(np.float64)
        bh = w["bh"][-1, i, :H].astype(np.float64)
        lab, *_ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + vid)
        seq = [c2i[c] for c in lab["char"]]
        h = np.zeros(H); hs = []
        for t, x in enumerate(seq[:BURN + n_t]):
            h = act(Wxh[:, x] + Whh @ h + bh)
            if t >= BURN:
                hs.append(h.copy())
        X = np.array(hs).T                               # H x T
        u, *_ = np.linalg.svd(X - X.mean(1, keepdims=True), full_matrices=False)
        X = X[np.argsort(u[:, 0])]
        return X, r
    return None, None


def heat_inset(fig, ax, d, G, cmap, pos, lo=None, hi=None, diag_col=DIAG, fmt="{:.0f}", cbar_label=None):
    """Small square DFA x H heatmap inset with a slim colorbar (end ticks only)."""
    ins = ax.inset_axes(pos)
    ins.set_zorder(8)
    dfas, hs = d["dfa_targets"], d["h_values"]; dh, dd = hs[1] - hs[0], dfas[1] - dfas[0]
    cm_ = plt.get_cmap(cmap).copy(); cm_.set_bad("#DCDCDC")
    lo = np.nanmin(G) if lo is None else lo; hi = np.nanmax(G) if hi is None else hi
    im = ins.imshow(G, origin="lower", cmap=cm_, interpolation="nearest", vmin=lo, vmax=hi,
                    extent=[hs[0] - dh / 2, hs[-1] + dh / 2, dfas[0] - dd / 2, dfas[-1] + dd / 2])
    ins.set_aspect("equal", adjustable="box", anchor="NW")
    ins.plot([4, 100], [4, 100], color=diag_col, ls="--", lw=1.2)
    ins.set_xticks([4, 100]); ins.set_yticks([4, 100]); ins.tick_params(labelsize=9.5, pad=1)
    ins.set_xlabel("H", fontsize=10.5, labelpad=-3); ins.set_ylabel("DFA", fontsize=10.5, labelpad=-6)
    cax = ins.inset_axes([1.04, 0, 0.06, 1])
    cax.set_zorder(8)
    cbi = fig.colorbar(im, cax=cax); cbi.set_ticks([lo, hi]); cbi.set_ticklabels([fmt.format(lo), fmt.format(hi)])
    cbi.ax.tick_params(labelsize=9.5, pad=1)
    if cbar_label:
        cbi.set_label(cbar_label, fontsize=9.5, labelpad=2)
    return ins


def fig3_capacity(d, raster_h=48, raster_dfa=(8, 48, 96)):
    A = arrays(d)
    runs = A["runs"]
    it = np.array([np.log10(r["iters_to_solve"]) if r["iters_to_solve"] else np.nan for r in runs])
    pr = np.array([F(r, "d90") for r in runs])
    # SI changes with the number of categories even in untrained networks, so show what training adds
    srp = RICH / "unit_si_snaps_raw.json"
    sraw = json.loads(srp.read_text(encoding="utf-8")) if srp.exists() else {}
    uc = np.array([(lambda v: v[-1] - v[0] if v else np.nan)(sraw.get(r["_key"], [])) for r in runs])

    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(13.4, 12.6), facecolor="white", layout="constrained")
    sf = fig.subfigures(3, 1, height_ratios=[1, 1, 1.08], hspace=0.04)
    r1 = list(sf[0].subplots(1, 3)); r2 = list(sf[1].subplots(1, 3))
    a1 = r1 + [r2[0]]                                       # final values vs DFA size (green = H)
    a3r = [r2[1], r2[2]]                                    # state-centroid directions + spectrum
    a3 = list(sf[2].subplots(1, 3))                         # row 3: hidden-state rasters

    ax = a1[0]
    h_curves(ax, A, it, fig=fig, cbar=False)
    ax.set_ylabel("log₁₀ steps to ≤3% word error"); ax.set_title("Learning time", fontsize=11.8, fontweight="bold")
    label(ax, "A", x=-0.2)
    heat_inset(fig, ax, d, make_grid(d, lambda r: np.log10(r["iters_to_solve"]) if r["iters_to_solve"] else np.nan),
               "plasma_r", [0.54, 0.14, 0.30, 0.30], fmt="{:.1f}", cbar_label="log₁₀ steps")
    ax = a1[1]; h_curves(ax, A, pr, fig=fig, cbar=False); ax.set_ylabel("d90 (PCs for 90% variance)")
    ax.set_title("Dimensionality (d90)", fontsize=11.8, fontweight="bold"); label(ax, "B", x=-0.2)
    heat_inset(fig, ax, d, make_grid(d, lambda r: F(r, "d90")), "cividis", [0.14, 0.62, 0.28, 0.28], cbar_label="d90")
    ax = a1[2]; h_curves(ax, A, uc, fig=fig, cbar=True); ax.set_ylabel("single-unit SI, trained − untrained")
    if RELU:
        ax.axhline(0, color="#777", lw=1)
        ax.set_title("Selectivity gained in training", fontsize=11.8, fontweight="bold")
    else:
        ax.set_ylim(-0.1, 0.1); ax.axhline(0, color="#777", lw=1)
        ax.set_title("No selectivity gained", fontsize=11.8, fontweight="bold")
    label(ax, "C", x=-0.2)
    a1[0].text(0.02, 0.98, "red dashed: DFA = H", transform=a1[0].transAxes, ha="left", va="top", fontsize=11.0, fontweight="bold", color=DIAG)

    ax = a3r[1]
    # PCs beyond H carry exactly zero variance, so pad to 20 with zeros
    pad20 = lambda r: (list((r.get("final") or {}).get("ev_pct") or [])[:20] + [0.0] * 20)[:20] if (r.get("final") or {}).get("ev_pct") else []
    dfa_lines(ax, A, pad20, lambda n: np.arange(1, n + 1))
    ax.set_xlim(1, 20); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("PC index"); ax.set_ylabel("% variance explained")
    ax.set_title("PCA spectrum", fontsize=11.8, fontweight="bold")
    label(ax, "F", x=-0.25)
    dfa_cbar(fig, a3r[1])
    g_pr = make_grid(d, lambda r: F(r, "pr"))
    heat_inset(fig, ax, d, g_pr, "viridis", [0.54, 0.56, 0.30, 0.30], fmt="{:.0f}", cbar_label="PR")

    # ---- DFA-state geometry (per-unit RMS distance within/between DFA states, top-k PC DFA decoding)
    rdp = RICH / "rms_dist.json"
    rd = json.loads(rdp.read_text(encoding="utf-8")) if rdp.exists() else {}
    get_dw = lambda r: rd.get(r["_key"], {}).get("within", [])
    get_db = lambda r: rd.get(r["_key"], {}).get("between", [])
    dw = np.array([(get_dw(r) or [np.nan])[-1] for r in runs], float)
    db = np.array([(get_db(r) or [np.nan])[-1] for r in runs], float)

    diff_f = db - dw
    g_diff = make_grid(d, lambda r: (
        (rd.get(r["_key"], {}).get("between") or [np.nan])[-1] -
        (rd.get(r["_key"], {}).get("within") or [np.nan])[-1]
    ))

    ax = a1[3]; h_curves(ax, A, diff_f, fig=fig, cbar=False)
    ax.axhline(0.0, color="#666666", ls=":", lw=1.0, alpha=0.8)
    if not RELU:
        ax.set_ylim(-0.08, 1.42)
    ax.set_ylabel(r"$d_{\mathrm{between}} - d_{\mathrm{within}}$  (per-unit RMS)")
    ax.set_title("Between − within distance", fontsize=11.8, fontweight="bold"); label(ax, "D", x=-0.2)

    tkp = RICH / "topk_dfa.json"
    tk_data = json.loads(tkp.read_text(encoding="utf-8")) if tkp.exists() else {}
    tk_ks = tk_data.get("ks", [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20])
    tk_runs = tk_data.get("runs", {})

    ax = a3r[0]
    if tk_runs:
        dfa_lines(ax, A, lambda r: tk_runs.get(r["_key"], {}).get("acc", []),
                  lambda n: np.array(tk_ks[:n], float))
        g_k90 = make_grid(d, lambda r: tk_runs.get(r["_key"], {}).get("k90"))
        if np.isfinite(g_k90).any():
            heat_inset(fig, ax, d, g_k90, "cividis", [0.57, 0.14, 0.28, 0.28],
                       fmt="{:.0f}", cbar_label=r"$k_{90}$")
    ax.axhline(0.90, color="#666666", ls=":", lw=1.0, alpha=0.8)
    ax.set_xlim(1, 20); ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("top-k PCs"); ax.set_ylabel("minimal-DFA decoding (chance-corr.)")
    ax.grid(True, alpha=0.22)
    ax.set_title("DFA decoding vs. top-k PCs", fontsize=11.8, fontweight="bold")
    label(ax, "E", x=-0.2)

    # ---- row 3: hidden-state rasters at fixed H, increasing DFA
    im_g = None
    for k, (ax, dv) in enumerate(zip(a3, raster_dfa)):
        vid = next(v["vid"] for v in d["vocabs"] if v["dfa_n"] == dv)
        X, r = hidden_raster(d, vid, raster_h)
        if r is not None:
            r = next((q for q in d["runs"] if q["vid"] == r["vid"] and q["H"] == r["H"] and q["rep"] == r["rep"]), r)
        if X is None:
            ax.text(0.5, 0.5, "not run yet", transform=ax.transAxes, ha="center", color="#999"); ax.axis("off")
            continue
        im_g = ax.imshow(X, aspect="auto", interpolation="nearest", **rate_kw(X))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(f"DFA = {dv},  H = {raster_h}  (DFA/H = {dv / raster_h:.2g})\n"
                      f"d90 = {F(r, 'd90'):.0f}", fontsize=10.5)
        if k == 0:
            ax.set_ylabel("hidden units (sorted by PC1)", fontsize=10.5)
            label(ax, "G", x=-0.12)
    a3[0].set_title("Hidden-state activity over 120 characters (final weights)", loc="left", fontsize=11.8,
                    fontweight="bold")
    if im_g is not None:
        cb_g = sf[2].colorbar(im_g, ax=a3, location="bottom", fraction=0.055, pad=0.14, aspect=46, shrink=0.45)
        if RELU:
            cb_g.set_ticks([im_g.norm.vmin, im_g.norm.vmax]); cb_g.set_ticklabels(["0", "99th pct. of panel"])
            cb_g.set_label(RATE_LABEL, fontsize=10.5)
        else:
            cb_g.set_ticks([-1, 0, 1])
            cb_g.set_label("hidden activation (tanh)", fontsize=10.5)
        cb_g.ax.tick_params(labelsize=9.5)

    if d.get("live_note"):
        fig.text(0.995, -0.004, d["live_note"], ha="right", va="top", fontsize=8, color="#C00")
    report_overlaps(fig)
    fig.savefig(OUT3, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig); print("Saved", OUT3)


def fig5_training(d):
    """Merged Figure 5: 8 individual over-training curves (A-H, 2x4) + solve-time-aligned universal panel (I)."""
    A = arrays(d)
    rdp = RICH / "rms_dist.json"
    rd = json.loads(rdp.read_text(encoding="utf-8")) if rdp.exists() else {}
    wsp = RICH / "weight_spectra.json"
    wj = json.loads(wsp.read_text(encoding="utf-8")) if wsp.exists() else {}

    get_dw = lambda r: rd.get(r["_key"], {}).get("within", [])
    get_db = lambda r: rd.get(r["_key"], {}).get("between", [])
    get_diff = lambda r: [b - w if (w is not None and b is not None) else np.nan
                          for w, b in zip(get_dw(r), get_db(r))]
    wcur = lambda k: (lambda r: [np.nan if v is None else v for v in wj.get(r["_key"], {}).get(k, [])])

    ev = lambda n: np.maximum(np.arange(n) * d["eval_every"], 30)
    sn = lambda n: np.maximum(np.array(d["snap_steps"][:n]), 30)

    plt.rcParams.update({**RC, "font.size": 10.8})
    fig = plt.figure(figsize=(10.6, 8.2), facecolor="white", layout="constrained")
    sf = fig.subfigures(2, 1, height_ratios=[1.55, 1.15], hspace=0.04)

    # ---- Top (A-H): one panel per line in Panel I (viridis by DFA size, solved runs only) ----
    T_ = sf[0].subplots(2, 4)
    specs_top = [
        # (ax, lb, title, get_y, x_of, mask_fn, ylabel, ylim, hline)
        (T_[0, 0], "A", "Minimal-DFA decoding", lambda r: [s_["dfa"] for s_ in r["snaps"]], sn, None,
         "decoding (chance-corr.)", (-0.02, 1.02), None),
        (T_[0, 1], "B", "Prefix (trie) decoding", lambda r: [s_["trie"] for s_ in r["snaps"]], sn, None,
         "", (-0.02, 1.02), None),
        (T_[0, 2], "C", "Prev 1-back (tight)", lambda r: [s_.get("k1_out", np.nan) for s_ in r["snaps"]], sn,
         lambda A_: A_["ratio"] > 1.5, "", (-0.02, 1.02), None),
        (T_[0, 3], "D", "Prev 1-back (ample)", lambda r: [s_.get("k1_out", np.nan) for s_ in r["snaps"]], sn,
         lambda A_: A_["ratio"] < 0.8, "", (-0.02, 1.02), None),
        (T_[1, 0], "E", "Word accuracy", lambda r: 1.0 - np.array(r["err_curve"], float), ev, None,
         "word accuracy (free gen.)", (-0.02, 1.02), (0.97, "--")),
        (T_[1, 1], "F", "Dimensionality (d90)", lambda r: [s_["d90"] for s_ in r["snaps"]], sn, None,
         "d90 (PCs for 90% var.)", None, None),
        (T_[1, 2], "G", r"$W_{hh}$ effective rank", wcur("sv_pr"), sn, None,
         r"effective rank of $W_{hh}$", None, None),
        (T_[1, 3], "H", "Between − within dist.", get_diff, sn, None,
         r"$d_{\mathrm{between}} - d_{\mathrm{within}}$ (RMS)", None, (0.0, ":")),
    ]
    for idx_p, (ax, lb, ttl, get_y, x_of, mfn, ylab, ylim, hl) in enumerate(specs_top):
        dfa_lines(ax, A, get_y, x_of, mask_fn=mfn)
        ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"])
        if ylim is not None:
            ax.set_ylim(*ylim)
        if hl is not None:
            ax.axhline(hl[0], color="#666666", ls=hl[1], lw=1.0, alpha=0.8)
        if ylab:
            ax.set_ylabel(ylab)
        if idx_p >= 4:
            ax.set_xlabel("training iteration")
        ax.grid(True, alpha=0.22)
        ax.set_title(ttl, fontsize=10.4, fontweight="bold")
        ax.text(-0.27, 1.06, lb, transform=ax.transAxes, fontsize=15.0, fontweight="bold", va="bottom")

    sm_t = plt.cm.ScalarMappable(norm=DFA_NORM, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", [dfa_col(v) for v in np.linspace(0, 100, 64)]))
    cb_t = sf[0].colorbar(sm_t, ax=[T_[0, 3], T_[1, 3]], fraction=0.055, pad=0.06)
    cb_t.set_label("minimal DFA states", fontsize=10.0); cb_t.ax.tick_params(labelsize=9.0)

    # ---- Bottom (I): Universal training sequence aligned to t / t_solve ----
    ax = sf[1].subplots(1, 1)
    sn_arr = np.array(d["snap_steps"], float)
    ev_step = d["eval_every"]
    tau_grid = np.geomspace(0.02, 2.5, 60)
    log_tau_g = np.log10(tau_grid)

    def interp_to_tau(steps, vals, t_solve):
        m = np.isfinite(vals) & (steps > 0)
        if m.sum() < 2:
            return np.full_like(tau_grid, np.nan)
        lt = np.log10(steps[m] / t_solve)
        return np.interp(log_tau_g, lt, vals[m], left=np.nan, right=np.nan)

    metrics = ["word_acc", "dfa", "trie", "d90", "sv_pr", "dist_diff", "k1_out"]
    runs_solved = [r for r in d["runs"] if is_solved(r) and r["iters_to_solve"] >= 200]
    loads = np.array([r["dfa_n"] / r["H"] for r in runs_solved], float)
    curves = {m: [] for m in metrics}

    for r in runs_solved:
        ts = float(r["iters_to_solve"])
        key = r["_key"]
        snaps = r["snaps"]
        st = sn_arr[:len(snaps)]

        err_c = np.array(r["err_curve"], float)
        est = np.arange(len(err_c), dtype=float) * ev_step
        curves["word_acc"].append(interp_to_tau(est[1:], 1.0 - err_c[1:], ts))

        dfa_d = np.array([s["dfa"] for s in snaps], float)
        trie_d = np.array([s["trie"] for s in snaps], float)
        k1_o = np.array([s.get("k1_out", np.nan) for s in snaps], float)
        d90 = np.array([s["d90"] for s in snaps], float)
        sv_pr = np.array([np.nan if v is None else v for v in wj.get(key, {}).get("sv_pr", [])], float)
        dw = np.array(rd.get(key, {}).get("within", []), float)
        db = np.array(rd.get(key, {}).get("between", []), float)
        ddiff = np.maximum(0.0, db - dw)

        norm = lambda a: a / np.nanmax(a) if np.nanmax(a) > 0 else a
        curves["dfa"].append(interp_to_tau(st[1:], dfa_d[1:], ts))
        curves["trie"].append(interp_to_tau(st[1:], trie_d[1:], ts))
        curves["k1_out"].append(interp_to_tau(st[1:], k1_o[1:], ts))
        curves["d90"].append(interp_to_tau(st[1:], norm(d90)[1:], ts))
        curves["sv_pr"].append(interp_to_tau(st[1:len(sv_pr)], norm(sv_pr)[1:], ts))
        curves["dist_diff"].append(interp_to_tau(st[1:len(ddiff)], norm(ddiff)[1:], ts))

    for m in metrics:
        curves[m] = np.array(curves[m], float)

    plot_order = [
        ("dfa",       None,        "#111111", "-",  2.5, "minimal DFA",                  6),
        ("trie",      None,        "#7B3294", "-",  2.2, "prefix (trie)",                5),
        ("k1_out",    loads > 1.5, "#CB181D", "-",  2.3, "prev 1-back (tight)",          5),
        ("k1_out",    loads < 0.8, "#CB181D", ":",  2.2, "prev 1-back (ample)",          4),
        ("word_acc",  None,        "#555555", "--", 2.0, "word accuracy",                4),
        ("d90",       None,        "#2171B5", "-.", 2.2, "d90 (norm.)",                  4),
        ("sv_pr",     None,        "#1B9E77", "-.", 2.1, "W_hh rank (norm.)",            3),
        ("dist_diff", None,        "#E66101", "-.", 2.2, "d_between − d_within (norm.)", 4),
    ]
    for m, mask, col, ls, lw, lbl, z in plot_order:
        Y = curves[m] if mask is None else curves[m][mask]
        med = np.nanmedian(Y, 0)
        q25, q75 = np.nanpercentile(Y, 25, 0), np.nanpercentile(Y, 75, 0)
        ax.plot(tau_grid, med, color=col, ls=ls, lw=lw, zorder=z)
        ax.fill_between(tau_grid, q25, q75, color=col, alpha=0.07, lw=0, zorder=1)

    ax.axvline(1.0, color="#444444", ls=":", lw=1.3, alpha=0.8)
    ax.text(1.04, 0.04, "solved\n(t = t_solve)", fontsize=9.0, color="#444444", va="bottom")
    ax.set_xscale("log"); ax.set_xlim(0.025, 2.5)
    ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    ax.set_xticklabels(["0.05×", "0.1×", "0.25×", "0.5×", "1×\n(solve)", "2×"])
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("normalized training time  (t / t_solve)", fontsize=10.8)
    ax.set_ylabel("accuracy / normalized metric\n(median ± IQR)", fontsize=10.5)
    ax.set_title(f"Universal training sequence across all {len(runs_solved):,} solved networks",
                 fontsize=11.4, fontweight="bold", pad=44)
    ax.grid(True, alpha=0.22)
    ax.text(-0.06, 1.22, "I", transform=ax.transAxes, fontsize=16.0, fontweight="bold", va="bottom")

    r1_h = [Line2D([0], [0], color=col, ls=ls, lw=lw, label=lbl) for _, _, col, ls, lw, lbl, _ in plot_order[:4]]
    r2_h = [Line2D([0], [0], color=col, ls=ls, lw=lw, label=lbl) for _, _, col, ls, lw, lbl, _ in plot_order[4:]]
    interleaved = [h for pair in zip(r1_h, r2_h) for h in pair]
    ax.legend(handles=interleaved, loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=4,
              frameon=False, fontsize=9.0, handlelength=1.9, columnspacing=0.9, borderaxespad=0.15)

    if d.get("live_note"):
        fig.text(0.995, -0.004, d["live_note"], ha="right", va="top", fontsize=8, color="#C00")
    report_overlaps(fig)
    fig.savefig(OUT5, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig); print("Saved", OUT5)


# ------------------------------------------------------------------ Fig 4: tries and lookback

def fig4_lookback(d, dfa_row=None, h_tight=16, h_ample=100):
    if dfa_row is None:
        dfa_row = 36 if (RELU and not DALE) else 48
    A = arrays(d)
    runs, s_ = A["runs"], A["solved"]
    orc = d.get("oracles") or {}
    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(14.4, 12.6), facecolor="white", layout="constrained")
    sf = fig.subfigures(3, 1, height_ratios=[1.04, 1.0, 1.02], hspace=0.04)
    G_ = np.array([sf[i].subplots(1, 3) for i in range(3)])
    # row 1: trajectories + forgetting; row 2: k-back all / same word / previous word; row 3: top-k PCs + PC depth
    r1 = [G_[0, 0], G_[0, 1], G_[2, 2]]; r0 = [G_[0, 2], G_[1, 0], G_[1, 1], G_[1, 2]]
    bold = dict(fontsize=11.5, fontweight="bold", pad=8)

    ax = r0[0]
    # C: 2x2 sub-grid (1..4 back) via inset_axes inside Panel C, comparing peak (dashed) vs final (solid)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Peak vs. final k-back decoding", **bold)
    ax.set_xlabel("capacity load  DFA / H", labelpad=14)
    ax.set_ylabel("decoding (chance-corr.)", labelpad=18)
    label(ax, "C", x=-0.2)
    rects_c = [
        [0.02, 0.54, 0.45, 0.43], [0.53, 0.54, 0.45, 0.43],
        [0.02, 0.03, 0.45, 0.43], [0.53, 0.03, 0.45, 0.43],
    ]
    for idx_k, k in enumerate((1, 2, 3, 4)):
        axc = ax.inset_axes(rects_c[idx_k])
        yp = np.array([max((s.get(f"k{k}", np.nan) for s in r.get("snaps", [])), default=np.nan) for r in runs], float)
        yf = np.array([F(r, f"k{k}") for r in runs], float)
        xp, mp, _ = binned(A["ratio"][s_], yp[s_], EDGES)
        xf, mf, _ = binned(A["ratio"][s_], yf[s_], EDGES)
        axc.plot(xp, mp, "--", color=K_COLS[k], lw=1.7, label="peak")
        axc.plot(xf, mf, "-",  color=K_COLS[k], lw=2.0, label="final")
        axc.fill_between(xp, mf, mp, color=K_COLS[k], alpha=0.22, lw=0)
        if orc:
            o = np.array([orc[str(r["vid"])][f"k{k}"] for r in runs], float)
            xo, mo, _ = binned(A["ratio"][s_], o[s_], EDGES)
            axc.plot(xo, mo, ":", color="#666666", lw=1.1)
        axc.axvline(1.0, color=DIAG, ls="--", lw=0.9, alpha=0.75)
        axc.set_xscale("log")
        axc.set_xlim(0.07, 6.0); axc.set_ylim(0.0, 1.05)
        axc.set_xticks([0.2, 1, 5])
        axc.set_xticklabels(["0.2", "1", "5"] if idx_k >= 2 else [], fontsize=7.8)
        axc.set_yticks([0.0, 0.5, 1.0])
        axc.set_yticklabels(["0", ".5", "1"] if idx_k % 2 == 0 else [], fontsize=7.8)
        axc.grid(True, alpha=0.20)
        axc.text(0.06, 0.10, f"{k} back", transform=axc.transAxes, fontsize=8.2,
                 fontweight="bold", color=K_COLS[k], va="bottom", ha="left")
        if idx_k == 0:
            axc.legend(frameon=False, loc="lower right", fontsize=7.2, handlelength=1.4, borderpad=0.1)

    ax = r0[1]
    for k in (1, 2, 3, 4):
        y = np.array([F(r, f"k{k}") for r in runs])
        x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
        ax.errorbar(x, m, se, fmt="-o", color=K_COLS[k], ms=4, lw=2, capsize=2)
        if orc:
            o = np.array([orc[str(r["vid"])][f"k{k}"] for r in runs], float)
            x, m, _ = binned(A["ratio"][s_], o[s_], EDGES)
            ax.plot(x, m, ":", color=K_COLS[k], lw=1.5)
    ratio_axis(ax); ax.set_ylim(0, 1.05); ax.set_ylabel("final letter decoding (chance-corr.)")
    ax.set_title("k-back decoding (all letters)", **bold)
    label(ax, "D", x=-0.2)

    for ax, sfx, ttl, lb, mk_k in [
        (r0[2], "in",  "Same-word k-back & prefix", "E", "o"),
        (r0[3], "out", "Previous-word k-back", "F", "^"),
    ]:
        for k in (1, 2, 3, 4):
            key = f"k{k}_{sfx}"
            y = np.array([F(r, key) for r in runs])
            x, m, se = binned(A["ratio"][s_], y[s_], EDGES)
            ax.errorbar(x, m, se, fmt=f"-{mk_k}", color=K_COLS[k], ms=4, lw=2, capsize=2, label=f"{k} back")
            if orc:
                o = np.array([orc[str(r["vid"])].get(key) for r in runs], float)
                x, m, _ = binned(A["ratio"][s_], o[s_], EDGES)
                ax.plot(x, m, ":", color=K_COLS[k], lw=1.5)
        if sfx == "in":
            yt = np.array([F(r, "trie") for r in runs])
            xt, mt, set_ = binned(A["ratio"][s_], yt[s_], EDGES)
            ax.errorbar(xt, mt, set_, fmt="-D", color="#7B3294", ms=4.3, lw=2.2, capsize=2, zorder=5)
            if orc:
                ot = np.array([orc[str(r["vid"])]["trie"] for r in runs], float)
                xo, mo, _ = binned(A["ratio"][s_], ot[s_], EDGES)
                ax.plot(xo, mo, ":", color="#7B3294", lw=1.6)
        ratio_axis(ax); ax.set_ylim(0, 1.05)
        ax.set_ylabel("final decoding (chance-corr.)"); ax.set_title(ttl, **bold)
        label(ax, lb, x=-0.2)

    h_row2 = [Line2D([0], [0], color=K_COLS[k], lw=2.0, marker="o", ms=4.3, label=f"{k} back") for k in (1, 2, 3, 4)] + [
        Line2D([0], [0], color="#7B3294", lw=2.2, marker="D", ms=4.3, label="prefix (trie)"),
        Line2D([0], [0], color="#444", lw=2.0, marker="^", ms=4.3, label="prev-word (F)"),
        Line2D([0], [0], color="#444", lw=1.5, ls=":", label="DFA-only oracle"),
    ]
    sf[1].legend(handles=h_row2, loc="outside lower center", ncol=7, frameon=False,
                 fontsize=9.2, handlelength=1.4, columnspacing=0.9, borderaxespad=0.2)

    # G & H: History readout vs top-k PCs (Tight H=16 vs Ample H=100 at DFA=48; mirrors A & B)
    hp_path = RICH / "history_vs_pcs.json"
    hp_data = json.loads(hp_path.read_text(encoding="utf-8")) if hp_path.exists() else {}
    pc_series = [
        ("dfa",    "#111111", "s", "DFA"),
        ("prefix", "#7B3294", "D", "prefix"),
        ("k1_in",  "#2171B5", "o", "cur 1-back"),
        ("k2_in",  "#6BAED6", "o", "cur 2-back"),
        ("k1_out", "#CB181D", "^", "prev 1-back"),
        ("k2_out", "#FB6A4A", "^", "prev 2-back"),
    ]
    gh_specs = [
        (G_[2, 0], "16",  "Top-k PCs: tight (H = 16)",  "G", 14, 15.3, 16.6, [1, 4, 8, 12, 14]),
        (G_[2, 1], "100", "Top-k PCs: ample (H = 100)", "H", 36, 39.2, 42.5, [1, 8, 16, 24, 36]),
    ]
    for ax_p, H_key, ttl_p, lb_p, k_cut, x_brk, x_full, xticks_k in gh_specs:
        entry = hp_data.get(H_key)
        if entry:
            ks_arr = np.array(entry["ks"], float)
            m_pre = ks_arr <= k_cut
            i_full = int(np.argmax(ks_arr))
            rlist = entry["runs"]
            orcs_p = entry["oracles"]
            for name, col, mk, lbl in pc_series:
                Y = np.array([r[name] for r in rlist], float)
                m_p, se_p = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(len(rlist))
                ax_p.plot(ks_arr[m_pre], m_p[m_pre], f"-{mk}", color=col, lw=2.0, ms=4.3, label=lbl, zorder=4)
                ax_p.fill_between(ks_arr[m_pre], m_p[m_pre] - se_p[m_pre], m_p[m_pre] + se_p[m_pre],
                                  color=col, alpha=0.14, lw=0, zorder=2)
                ax_p.plot([ks_arr[m_pre][-1], x_full], [m_p[m_pre][-1], m_p[i_full]],
                          color=col, ls=":", lw=1.1, alpha=0.65, zorder=3)
                ax_p.scatter([x_full], [m_p[i_full]], marker="*", s=115, color=col,
                             edgecolors="white", linewidths=0.4, zorder=6)
                if name in orcs_p:
                    ax_p.axhline(orcs_p[name], color=col, ls=":", lw=1.2, alpha=0.8)
            ax_p.axvline(x_brk, color="#DDDDDD", lw=3.8, zorder=1)
            ax_p.text(x_brk, -0.02, "//", ha="center", va="center", fontsize=9.0,
                      fontweight="bold", color="#555555", clip_on=False)
            ax_p.set_xticks(xticks_k + [x_full])
            ax_p.set_xticklabels([str(v) for v in xticks_k] + [H_key])
            ax_p.set_xlim(0.5, x_full + (1.1 if H_key == "16" else 2.6))
        ax_p.set_ylim(-0.02, 1.05); ax_p.grid(True, alpha=0.22)
        ax_p.set_xlabel(f"top-k PCs  |  ★ = full ({H_key})"); ax_p.set_ylabel("linear decoding (chance-corr.)")
        ax_p.set_title(ttl_p, fontsize=11.0, fontweight="bold", pad=8)
        label(ax_p, lb_p, x=-0.2)

    # I: Scale-free PC depth summary (k_80 / d_90) across all (DFA, H) — mirrors C
    ax = G_[2, 2]
    pdp = RICH / "pc_depth_sweep.json"
    pd_rows = json.loads(pdp.read_text(encoding="utf-8")) if pdp.exists() else []
    solved_keys = {r["_key"] for r in d["runs"] if is_solved(r)}
    pd_rows = [r for r in pd_rows if r.get("key") in solved_keys]
    if pd_rows:
        pr_ = np.array([r["ratio"] for r in pd_rows], float)
        for name, col, mk, lbl in pc_series:
            y = np.array([r[f"norm_{name}"] for r in pd_rows], float)
            x, m, se = binned(pr_, y, EDGES)
            ax.errorbar(x, m, se, fmt=f"-{mk}", color=col, ms=4.3, lw=2.0, capsize=2, label=lbl)
    ratio_axis(ax)
    ax.set_ylim(0, 1.85); ax.set_ylabel(r"PCs needed / $d_{90}$  ($k_{80} / d_{90}$)")
    ax.set_title("Depth in PC spectrum (all DFA, H)", fontsize=11.0, fontweight="bold", pad=8)
    label(ax, "I", x=-0.2)
    h_pc = [Line2D([0], [0], color=col, lw=2.0, marker=mk, ms=4.8, label=lbl) for _, col, mk, lbl in pc_series]
    h_pc.append(Line2D([0], [0], color="#444", lw=1.4, ls=":", label="DFA-only oracle"))
    sf[2].legend(handles=h_pc, loc="outside lower center", ncol=7, frameon=False,
                 fontsize=9.2, handlelength=1.4, columnspacing=0.9, borderaxespad=0.2)

    sn = np.maximum(np.array(d["snap_steps"]), 30)

    def traj_panel(ax, H, lb):
        rr = [r for r in d["runs"] if r["dfa_n"] == dfa_row and r["H"] == H and is_solved(r)]
        if not rr:
            ax.text(0.5, 0.5, f"H = {H}: not run yet", transform=ax.transAxes, ha="center", va="center", color="#999")
            label(ax, lb, x=-0.2)
            return
        series = [("dfa", "#111111", "minimal DFA"), ("trie", "#7B3294", "prefix (trie)")] + \
                 [(f"k{k}", K_COLS[k], f"{k} back") for k in (1, 2, 3, 4)]
        for key, col, lbl in series:
            n_s = len(d["snap_steps"])
            Y = np.array([[s[key] for s in r["snaps"]] + [np.nan] * (n_s - len(r["snaps"])) for r in rr], float)
            m = np.nanmean(Y, 0); se = np.nanstd(Y, 0) / np.sqrt(len(rr))
            ax.plot(sn, m, "-." if key in ("dfa", "trie") else "-", color=col, lw=2.1, label=lbl)
            ax.fill_between(sn, m - se, m + se, color=col, alpha=0.15, lw=0)
            if key.startswith("k") and orc:
                ax.axhline(np.nanmean([orc[str(r["vid"])][key] for r in rr]), color=col, ls="--", lw=1.2)
        acc = 1 - np.array([r["err_curve"] for r in rr], float)
        ev = np.maximum(np.arange(acc.shape[1]) * d["eval_every"], 30)
        ax.plot(ev, np.nanmean(acc, 0), color="#666666", ls="--", lw=1.6, label="word accuracy")
        ce = np.array([r["ce_curve"] for r in rr], float)
        axc = ax.twinx(); axc.spines["right"].set_visible(True)
        axc.plot(ev, np.nanmean(ce, 0), color="#E07B00", ls=":", lw=2.0)
        ce_top = 0.85 if len(d["vocabs"][0]["chars"]) == 2 else 3.1
        axc.set_ylim(ce_top, 0.0); axc.set_ylabel("val CE / char (inverted)", color="#E07B00")
        axc.tick_params(axis="y", colors="#E07B00")
        ax.set_xscale("log"); ax.set_ylim(-0.03, 1.05); ax.set_xlim(30, d["total_steps"])
        ax.set_xlabel("training iteration"); ax.set_ylabel("decoding (chance-corr.) / accuracy")
        ax.set_title(f"{'Tight' if H < dfa_row else 'Ample'}: H = {H}, DFA = {dfa_row} "
                     f"(DFA/H = {dfa_row / H:.2g})", fontweight="bold", fontsize=11.5, pad=8)
        ax.grid(True, alpha=0.22); label(ax, lb, x=-0.2)

    traj_panel(r1[0], h_tight, "A")
    traj_panel(r1[1], h_ample, "B")
    h1, l1 = r1[0].get_legend_handles_labels()
    if not h1:
        h1, l1 = r1[1].get_legend_handles_labels()
    h1 = h1 + [Line2D([0], [0], color="#E07B00", ls=":", lw=2), Line2D([0], [0], color="#777", ls="--", lw=1.2)]
    l1 = l1 + ["val CE (right axis, inv.)", "DFA-only oracle (same colour)"]
    # 5 columns x 2 rows (column-major fill): row 1 = [minimal DFA, prefix, word acc, val CE, oracle], row 2 = [1, 2, 3, 4 back]
    # h1 indices: 0=DFA, 1=trie, 2=1b, 3=2b, 4=3b, 5=4b, 6=word_acc, 7=val_CE, 8=oracle
    if len(h1) == 9:
        order = [0, 2, 1, 3, 6, 4, 7, 5, 8]
        sf[0].legend([h1[i] for i in order], [l1[i] for i in order], loc="outside upper center",
                     ncol=5, frameon=False, fontsize=9.3, handlelength=1.6, columnspacing=1.1, borderaxespad=0.25)
    else:
        sf[0].legend(h1, l1, loc="outside upper center",
                     ncol=5, frameon=False, fontsize=9.3, handlelength=1.6, columnspacing=1.1, borderaxespad=0.25)

    if d.get("live_note"):
        fig.text(0.995, -0.004, d["live_note"], ha="right", va="top", fontsize=8, color="#C00")
    report_overlaps(fig)
    fig.savefig(OUT4, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig); print("Saved", OUT4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", nargs="*", type=int, default=[3, 4, 5])
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    data = load()
    print(f"{len(data['runs'])} runs loaded")
    if not data["runs"]:
        sys.exit(0)
    if 3 in a.fig: fig3_capacity(data)
    if 4 in a.fig: fig4_lookback(data)
    if 5 in a.fig: fig5_training(data)
