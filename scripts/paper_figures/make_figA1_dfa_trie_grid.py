"""Figure 3: what scales with minimal DFA size vs. trie size (full DFA x trie grid, H = 50).

Row 1: heatmaps over (trie, DFA) for learning time, dimensionality (d90), unit correlation, delta cosine.
Row 2: each metric vs. minimal DFA size, one line per trie level (overlapping lines = no trie effect).
Row 3: each metric vs. trie size, one line per DFA level (flat lines = no trie effect).
Panels in rows 2-3 report standardized regression weights  metric ~ b_DFA * DFA + b_trie * trie.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent / "lib"), str(REPO)]
from rnn.variant import EXP, FIGS  # noqa: E402
from fig_overlap_check import report_overlaps  # noqa: E402

IN_JSON = EXP / "dfa_trie_grid_h50" / "summary.json"
OUT_FIG = FIGS / "figA1_dfa_trie_grid.jpg"

RC = {"font.family": "DejaVu Sans", "font.size": 11.0, "axes.spines.top": False, "axes.spines.right": False}


def metrics(r):
    it = r["iters_to_solve"]
    return {
        "it": np.log10(it) if it else np.nan,
        "d90": float(r["final"]["d90"]),
        "uc": float(r["final"].get("si_dfa", np.nan)),
        "dcos": float(r["final"]["cos_delta"]),
    }


SPEC = [  # key, title, cmap, ylabel
    ("it", "Learning time", "plasma_r", "log₁₀ steps to ≤3% error"),
    ("d90", "Dimensionality", "cividis", "d90 (PCs for 90% variance)"),
    ("uc", "Single-unit selectivity", "viridis", "mean single-unit SI (DFA state)"),
    ("dcos", "DFA-state alignment", "YlGnBu", "Δcos (within − between state)"),
]


def std_betas(dfa, trie, y):
    m = np.isfinite(y)
    X = np.column_stack([(dfa[m] - dfa[m].mean()) / dfa[m].std(), (trie[m] - trie[m].mean()) / trie[m].std(),
                         np.ones(m.sum())])
    b, *_ = np.linalg.lstsq(X, (y[m] - y[m].mean()) / y[m].std(), rcond=None)
    pred = X @ b
    r2 = 1 - np.sum(((y[m] - y[m].mean()) / y[m].std() - pred) ** 2) / m.sum()
    return b[0], b[1], r2


def main():
    src = IN_JSON if IN_JSON.exists() else IN_JSON.with_name("partial.json")
    d = json.loads(src.read_text(encoding="utf-8"))
    live = None if src == IN_JSON else f"LIVE: step {d['runs'][0]['partial_step']} / {d['total_steps']}"
    runs = d["runs"]
    sip = IN_JSON.with_name("unit_si.json")
    si = json.loads(sip.read_text(encoding="utf-8")) if sip.exists() else {}
    for i, r in enumerate(runs):
        r["final"].update(si.get(str(i), {}))
    dfa = np.array([r["dfa_n"] for r in runs], float)
    trie = np.array([r["trie_n"] for r in runs], float)
    M = {k: np.array([metrics(r)[k] for r in runs]) for k, *_ in SPEC}
    DF, TR = sorted(set(dfa.astype(int))), sorted(set(trie.astype(int)))

    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(15.2, 11.4), facecolor="white", layout="constrained")
    sf = fig.subfigures(2, 1, height_ratios=[1, 2], hspace=0.04)
    axs = sf[0].subplots(1, 4)
    dax = sf[1].subplots(2, 4)
    from matplotlib.colors import Normalize
    tnorm, dnorm = Normalize(min(TR) - 10, max(TR)), Normalize(min(DF) - 6, max(DF))
    tcm, dcm = plt.get_cmap("Oranges"), plt.get_cmap("Blues")
    trie_lv = [(tv, tcm(tnorm(tv))) for tv in TR]
    dfa_lv = [(dv, dcm(dnorm(dv))) for dv in DF]
    letters = iter("ABCD"); letters2 = iter("EFGHIJKL")
    for c, (key, title, cmap, ylab) in enumerate(SPEC):
        y = M[key]
        bd, bt, r2 = std_betas(dfa, trie, y)
        # ---- vs trie, lines per DFA level
        ax = axs[c]
        for dv, col in dfa_lv:
            xs, ms_, ses = [], [], []
            for tv in TR:
                s = (dfa == dv) & (trie == tv) & np.isfinite(y)
                if s.sum() >= 1:
                    xs.append(tv); ms_.append(y[s].mean()); ses.append(y[s].std() / np.sqrt(s.sum()))
            ax.errorbar(xs, ms_, ses, fmt="-s", color=col, lw=1.6, ms=3.5, capsize=1.5, elinewidth=0.8)
        ax.set_xlabel("trie size"); ax.set_ylabel(ylab); ax.grid(True, alpha=0.22)
        ax.set_title(f"{title}{chr(10)}β_DFA={bd:+.2f}, β_trie={bt:+.2f}, R²={r2:.2f}", fontsize=9.6)
        if c == 3:
            c2 = fig.colorbar(plt.cm.ScalarMappable(norm=dnorm, cmap=dcm), ax=ax, fraction=0.046, pad=0.03)
            c2.set_label("minimal DFA states", fontsize=10.0); c2.ax.tick_params(labelsize=9.0)
        ax.text(-0.25, 1.03, next(letters), transform=ax.transAxes, fontsize=16, fontweight="bold")
        print(f"{key:5s} beta_DFA={bd:+.3f} beta_trie={bt:+.3f} R2={r2:.2f}")

    # ---- rows 4-5: training dynamics, spectra and DFA-vs-trie decoding;
    #      row 4 coloured by DFA (averaged over trie), row 5 by trie (averaged over DFA)
    ev = np.maximum(np.array(d["eval_steps"], float), 100)
    sn = np.maximum(np.array(d["snap_steps"], float), 30)
    topk = d["topk"]; kx = np.arange(len(topk))
    FIX_TRIE, FIX_DFA = max(TR), 25
    for ri, (levels, key, other, other_v, cmap_, norm_, cbl) in enumerate(
            [(DF, dfa, trie, FIX_TRIE, dcm, dnorm, "minimal DFA states"),
             (TR, trie, dfa, FIX_DFA, tcm, tnorm, "trie size")]):
        row = dax[ri]
        for lv in levels:
            rr = [r for r, kv, ov in zip(runs, key, other) if kv == lv and ov == other_v]
            if not rr:
                continue
            col = cmap_(norm_(lv))
            acc = np.array([r["acc_curve"] for r in rr], float)
            row[0].plot(ev[:acc.shape[1]], np.nanmean(acc, 0), color=col, lw=1.4)
            n_s = min(len(r["snaps"]) for r in rr)
            prs = np.array([[s_["pr"] for s_ in r["snaps"][:n_s]] for r in rr], float)
            row[1].plot(sn[:n_s], np.nanmean(prs, 0), color=col, lw=1.4)
            if all("cum_var" in r["final"] for r in rr):
                n_c = min(len(r["final"]["cum_var"]) for r in rr)
                cv = np.array([r["final"]["cum_var"][:n_c] for r in rr], float)
                row[2].plot(np.arange(1, n_c + 1), cv.mean(0), color=col, lw=1.4)
            if all("topk_dfa" in r["final"] for r in rr):
                row[3].plot(kx, np.mean([r["final"]["topk_dfa"] for r in rr], 0), "-", color=col, lw=1.4)
                row[3].plot(kx, np.mean([r["final"]["topk_trie"] for r in rr], 0), "--", color=col, lw=1.2)
        row[0].set_xscale("log"); row[0].set_xlim(100, d["total_steps"]); row[0].set_ylim(-0.02, 1.03)
        row[0].axhline(0.97, color="#777", ls=":", lw=1); row[0].set_ylabel("word accuracy (free gen.)")
        row[1].set_xscale("log"); row[1].set_xlim(30, d["total_steps"]); row[1].set_ylabel("effective dimensionality (PR)")
        row[2].axhline(0.9, color="#777", ls=":", lw=1); row[2].set_xlim(1, 25); row[2].set_ylim(0, 1.02)
        row[2].set_ylabel("cumulative PC variance")
        row[3].set_xticks(kx); row[3].set_xticklabels([str(k) if k != topk[-1] else f"all{chr(10)}({k})" for k in topk], fontsize=8.5)
        row[3].set_ylim(0, 1.05); row[3].set_ylabel("linear decoding (chance-corr.)")
        for ax in row:
            ax.grid(True, alpha=0.22)
        row[0].set_xlabel("training iteration"); row[1].set_xlabel("training iteration")
        row[2].set_xlabel("number of top PCs"); row[3].set_xlabel("top-k PCs")
        c_ = fig.colorbar(plt.cm.ScalarMappable(norm=norm_, cmap=cmap_), ax=row[3], fraction=0.046, pad=0.03)
        c_.set_label(cbl, fontsize=10.0); c_.ax.tick_params(labelsize=9.0)
        for ax in row:
            ax.text(-0.25, 1.03, next(letters2), transform=ax.transAxes, fontsize=16, fontweight="bold")
    from matplotlib.lines import Line2D
    dax[0, 3].legend(handles=[Line2D([0], [0], color="#444", lw=1.6, label="minimal DFA state"),
                              Line2D([0], [0], color="#444", lw=1.4, ls="--", label="trie (prefix) state")],
                     loc="lower right", fontsize=8.8, frameon=True, framealpha=0.95, edgecolor="#DDD")
    dax[0, 0].set_title(f"vary DFA, trie = {FIX_TRIE}", loc="left", fontsize=10.5, fontweight="bold")
    dax[1, 0].set_title(f"vary trie, DFA = {FIX_DFA}", loc="left", fontsize=10.5, fontweight="bold")

    if live:
        fig.text(0.995, -0.004, live, ha="right", va="top", fontsize=8, color="#C00")
    report_overlaps(fig)
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    print("Saved", OUT_FIG)


if __name__ == "__main__":
    main()
