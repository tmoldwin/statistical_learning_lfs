"""Supplementary figure: the sequence of training events, in activity and in the weights.

  fig_training_sequence_dfa_h.jpg
  A  one example (DFA 48, median over H >= 16): every quantity min-max normalized on one time axis
  B  event time vs DFA size, one line per event
  C-D  per-run output- and input-hub jump time vs DFA-discovery time
  E-K  quantities against training time rescaled by each run's DFA-discovery time t_DFA
       (first crossing of 50% DFA-state decoding), one line per DFA size: curves that collapse at
       t / t_DFA = 1 are locked to DFA discovery

Needs weight_spectra.json and weight_motifs.json in experiments/sgd_2d_100x100_rich.
Usage: python scripts/h_sweep/plot_training_sequence.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).parent))
from plot_100x100_rich import FIG_DIR, RC, RICH, dfa_cbar, dfa_col, label, load, report_overlaps  # noqa: E402

OUT = FIG_DIR / "fig_training_sequence_dfa_h.jpg"
MIN_H, MIN_DFA = 16, 12
X_GRID = np.geomspace(0.1, 30, 60)          # t / t_DFA


def nan(a):
    return np.array([np.nan if v is None else v for v in a], float)


def crossing(t, y, frac=0.5, down=False):
    """First time y crosses frac of the way from its initial value to its extreme; log-interpolated."""
    y = np.asarray(y, float)
    if down:
        y = -y
    thr = y[0] + frac * (np.nanmax(y) - y[0])
    k = int(np.argmax(y >= thr))
    if k == 0:
        return t[0]
    a, b = y[k - 1], y[k]
    w = 0.0 if b == a else (thr - a) / (b - a)
    return float(10 ** (np.log10(t[k - 1]) + w * (np.log10(t[k]) - np.log10(t[k - 1]))))


def prep(d):
    mo = json.loads((RICH / "weight_motifs.json").read_text(encoding="utf-8"))
    sp = json.loads((RICH / "weight_spectra.json").read_text(encoding="utf-8"))
    S = np.maximum(np.array(d["snap_steps"], float), 30.0)
    ev_t = np.maximum(np.arange(len(d["runs"][0]["err_curve"])) * d["eval_every"], 30.0)
    runs = []
    for r in d["runs"]:
        if r["iters_to_solve"] is None or r["H"] < MIN_H or r["dfa_n"] < MIN_DFA or r["_key"] not in mo:
            continue
        q = {"dfa": [s["dfa"] for s in r["snaps"]], "d90": [s["d90"] for s in r["snaps"]],
             "k2": [s["k2"] for s in r["snaps"]], "rank": sp[r["_key"]]["sv_pr"],
             "slow": sp[r["_key"]]["n_slow"], "hub_out": nan(mo[r["_key"]]["hub_out"]),
             "hub_in": nan(mo[r["_key"]]["hub_in"]), "ff": nan(mo[r["_key"]]["ff"]),
             "recip": nan(mo[r["_key"]]["recip"])}
        q = {k: np.asarray(v, float) for k, v in q.items()}
        if len(q["dfa"]) != len(S):
            continue
        t_dfa = crossing(S, q["dfa"])
        acc = 1 - np.asarray(r["err_curve"], float)
        runs.append({"r": r, "q": q, "t_dfa": t_dfa,
                     "events": {
                         "DFA-state decoding (50%)": t_dfa,
                         "d90 collapse (minimum)": S[np.nanargmin(q["d90"])],
                         r"$W_{hh}$ rank collapse (minimum)": S[np.nanargmin(q["rank"])],
                         "output-hub jump (50%)": crossing(S, q["hub_out"]),
                         "feedforward-triad peak": S[1 + np.nanargmax(q["ff"][1:])],
                         "slow-mode peak": S[np.nanargmax(q["slow"])],
                         "2-back decoding peak": S[np.nanargmax(q["k2"])],
                         "word accuracy 50%": crossing(ev_t, acc),
                         "input-hub jump (50%)": crossing(S, q["hub_in"])}})
    return S, runs


EV_COL = ["#1F77B4", "#17BECF", "#9467BD", "#D62728", "#FF7F0E", "#2CA02C", "#8C564B", "#333333", "#E377C2"]


def rescaled(ax, S, runs, key, ylab, title, lb, ref=None):
    """Median curve per DFA size against t / t_DFA (log-interpolated onto a common grid)."""
    for dv in sorted({u["r"]["dfa_n"] for u in runs}):
        rows = []
        for u in (u for u in runs if u["r"]["dfa_n"] == dv):
            x = np.log10(S[1:] / u["t_dfa"]); y = u["q"][key][1:]
            m = np.isfinite(y)
            g = np.interp(np.log10(X_GRID), x[m], y[m], left=np.nan, right=np.nan)
            rows.append(g)
        if len(rows) < 3:
            continue
        Rw = np.array(rows)
        med = np.nanmedian(Rw, 0)
        med[np.isfinite(Rw).sum(0) < 0.5 * len(rows)] = np.nan   # only where most runs have data
        ax.plot(X_GRID, med, color=dfa_col(dv), lw=1.4, alpha=0.95)
    ax.axvline(1, color="#D62728", ls="--", lw=1.4)
    if ref is not None:
        ax.axhline(ref, color="#666", ls=":", lw=1.2)
    ax.set_xscale("log"); ax.set_xlim(X_GRID[0], X_GRID[-1])
    ax.set_xlabel(r"training time / DFA-discovery time  $t / t_{\mathrm{DFA}}$")
    ax.set_ylabel(ylab); ax.grid(True, alpha=0.22)
    ax.set_title(title, fontsize=10.6, fontweight="bold"); label(ax, lb, x=-0.2)


def main():
    d = load()
    S, runs = prep(d)
    print(f"{len(runs)} runs (solved, H >= {MIN_H}, DFA >= {MIN_DFA})")
    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(22, 17), facecolor="white", layout="constrained")
    sf = fig.subfigures(3, 1, hspace=0.03)
    A, B, C, Cin = sf[0].subplots(1, 4)

    # A: one example, everything normalized on one axis
    ex = [u for u in runs if u["r"]["dfa_n"] == 48]
    series = [("dfa", "DFA-state decoding", EV_COL[0], False), ("d90", "d90 (inverted)", EV_COL[1], True),
              ("rank", r"$W_{hh}$ rank (inverted)", EV_COL[2], True), ("hub_out", "output hubs", EV_COL[3], False),
              ("ff", "feedforward triads", EV_COL[4], False), ("slow", "slow modes", EV_COL[5], False),
              ("k2", "2-back decoding", EV_COL[6], False)]
    for key, lbl, col, inv in series:
        Y = np.nanmedian(np.array([u["q"][key] for u in ex]), 0)
        Y = -Y if inv else Y
        Y = (Y - np.nanmin(Y)) / max(np.nanmax(Y) - np.nanmin(Y), 1e-12)
        A.plot(S, Y, color=col, lw=2.0, label=lbl)
    acc = np.nanmedian(np.array([1 - np.asarray(u["r"]["err_curve"], float) for u in ex]), 0)
    A.plot(np.maximum(np.arange(len(acc)) * d["eval_every"], 30), acc, color=EV_COL[7], lw=1.6, ls="--",
           label="word accuracy")
    A.axvline(np.median([u["t_dfa"] for u in ex]), color="#D62728", ls="--", lw=1.2)
    A.set_xscale("log"); A.set_xlim(30, d["total_steps"]); A.set_ylim(-0.03, 1.42)
    A.set_xlabel("training iteration"); A.set_ylabel("min–max normalized (median over runs)")
    A.set_title(f"One vocabulary size: DFA = 48 ({len(ex)} runs, H ≥ {MIN_H})", fontsize=10.6, fontweight="bold")
    A.legend(fontsize=8.4, loc="upper left", ncol=2, frameon=False, handlelength=1.6)
    A.grid(True, alpha=0.22); label(A, "A", x=-0.2)

    # B: event times vs DFA size
    dv_all = np.array([u["r"]["dfa_n"] for u in runs])
    names = list(runs[0]["events"])
    for name, col in zip(names, EV_COL):
        t = np.array([u["events"][name] for u in runs])
        xs = sorted(set(dv_all))
        ys = [np.median(t[dv_all == v]) for v in xs]
        B.plot(xs, ys, "-", color=col, lw=2.0 if "DFA-state" in name or "hub" in name else 1.5,
               ls="--" if "word" in name else "-", label=name)
    B.set_yscale("log"); B.set_xlabel("minimal DFA states"); B.set_ylabel("training iteration of event (median)")
    B.set_title("Order of events", fontsize=10.6, fontweight="bold")
    B.legend(fontsize=8.2, frameon=False, loc="lower right"); B.grid(True, alpha=0.22); label(B, "B", x=-0.2)

    # C-D: per-run hub jump vs DFA discovery (output and input hubs)
    hc = None
    for ax, ev, nm, lb in ((C, "output-hub jump (50%)", "Output", "C"), (Cin, "input-hub jump (50%)", "Input", "D")):
        x = np.array([u["t_dfa"] for u in runs]); y = np.array([u["events"][ev] for u in runs])
        m = np.isfinite(x) & np.isfinite(y)
        bins = np.geomspace(30, 5000, 40)
        hc = ax.hist2d(x[m], y[m], bins=[bins, bins], cmap="Greys", norm=LogNorm(1, 150), cmin=1)
        ax.plot([30, 5000], [30, 5000], color="#D62728", ls="--", lw=1.4)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_aspect("equal")
        r = np.corrcoef(np.log10(x[m]), np.log10(y[m]))[0, 1]
        ax.text(0.04, 0.96, f"r (log–log) = {r:.2f}\nn = {m.sum()} runs", transform=ax.transAxes, va="top",
                fontsize=9.5)
        ax.set_xlabel(r"DFA discovery $t_{\mathrm{DFA}}$ (iteration)"); ax.set_ylabel(f"{nm.lower()}-hub jump (iteration)")
        ax.set_title(f"{nm} hubs form when the DFA is found", fontsize=10.6, fontweight="bold")
        label(ax, lb, x=-0.2)
    cb = sf[0].colorbar(hc[3], ax=Cin, fraction=0.046, pad=0.03); cb.set_label("runs", fontsize=9)

    r2 = sf[1].subplots(1, 4); r3 = sf[2].subplots(1, 3)
    rescaled(r2[0], S, runs, "d90", "d90 (PCs for 90% variance)", "Activity collapses at discovery", "E")
    rescaled(r2[1], S, runs, "rank", r"effective rank of $W_{hh}$", r"$W_{hh}$ collapses to low rank", "F")
    rescaled(r2[2], S, runs, "hub_out", r"CV of out-strength $\sum_i |W_{ij}|$", "Output hubs form", "G")
    rescaled(r2[3], S, runs, "hub_in", r"CV of in-strength $\sum_j |W_{ij}|$", "Input hubs form", "H")
    rescaled(r3[0], S, runs, "ff", "feedforward triads / degree-matched null", "Feedforward triads spike", "I",
             ref=1.0)
    rescaled(r3[1], S, runs, "recip", r"reciprocity corr$(W_{ij}, W_{ji})$", "Reciprocity flips sign", "J", ref=0.0)
    rescaled(r3[2], S, runs, "slow", r"# Lyapunov exponents $> \ln\frac{1}{2}$", "Slow modes peak later", "K")
    dfa_cbar(sf[1], r2[3]); dfa_cbar(sf[2], r3[2])

    report_overlaps(fig)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig); print("Saved", OUT)


if __name__ == "__main__":
    main()
