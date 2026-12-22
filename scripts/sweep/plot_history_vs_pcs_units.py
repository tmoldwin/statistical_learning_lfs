"""Standalone figure: history readout (minimal DFA, current-word prefix, current-word 1- & 2-back,
previous-word 1- & 2-back) as a function of top-k PCs (solid) vs. DFA-only oracles (dotted),
comparing Tight (DFA=48, H=16) vs. Ample (DFA=48, H=100) capacity (matching Fig. 5A-B).

Output: paper/figures/compare/fig_history_vs_pcs_units.jpg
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
sys.path[:0] = [
    str(REPO),
    str(REPO / "scripts" / "sweep"),
    str(REPO / "scripts" / "paper_figures" / "lib"),
]
from rnn.variant import act, DALE, EXP, FIGS, RELU  # noqa: E402
from probe_utils import BURN, N_PROBE, build_stream_with_word_meta, cv_cc_logreg  # noqa: E402

RICH = EXP / "sgd_2d_100x100_rich"
OUT = FIGS / "compare" / "fig_history_vs_pcs_units.jpg"


def build_stream(v):
    lab, _, pos_in_w, _, _, _ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + v["vid"])
    c2i = {c: i for i, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    T = np.arange(BURN, L)
    _, y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)
    _, y_pref = np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)
    pos = np.array([pos_in_w[t] for t in T], dtype=np.int64)
    y_k1 = seq[T - 1]
    y_k2 = seq[T - 2]
    return {
        "seq": seq, "L": L,
        "y_dfa": y_dfa, "y_pref": y_pref,
        "y_k1": y_k1, "y_k2": y_k2,
        "m_k1_in": pos >= 1, "m_k2_in": pos >= 2,
        "m_k1_out": pos == 0, "m_k2_out": pos <= 1,
    }


def eval_run(args):
    H, Wxh, Whh, bh, st, ks = args
    seq, L = st["seq"], st["L"]
    h = np.zeros(H)
    X = np.empty((L - BURN, H), dtype=np.float64)
    for t in range(L):
        h = act(Wxh[:, seq[t]] + Whh @ h + bh)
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
    res = {name: [] for name, _, _ in targets}
    for k in ks:
        for name, y, mask in targets:
            Zp = Z[:, :k] if mask is None else Z[mask, :k]
            ym = y if mask is None else y[mask]
            res[name].append(cv_cc_logreg(Zp, ym))
    return res


def main():
    t0 = time.perf_counter()
    ph = json.loads((EXP / "sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    orc = json.loads((RICH / "oracles.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in ph["vocabs"]}

    dfa_target = 36 if (RELU and not DALE) else 48
    configs = [
        (16,  [1, 2, 3, 4, 6, 8, 10, 12, 14, 16]),
        (100, [1, 2, 4, 6, 8, 12, 16, 24, 36, 50, 75, 100]),
    ]

    all_res = {}
    all_orc = {}
    for H_tgt, ks in configs:
        jobs = []
        vids_used = []
        for bi in range(4):
            rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
            w = np.load(RICH / f"weights_bucket_{bi}.npz")
            for i, r in enumerate(rr):
                if r["dfa_n"] == dfa_target and r["H"] == H_tgt and r["iters_to_solve"] is not None and r.get("err_curve") and r["err_curve"][-1] <= 0.03:
                    v = vocabs[r["vid"]]
                    V = len(v["chars"])
                    st = build_stream(v)
                    jobs.append((
                        H_tgt,
                        w["Wxh"][-1, i, :H_tgt, :V].astype(float),
                        w["Whh"][-1, i, :H_tgt, :H_tgt].astype(float),
                        w["bh"][-1, i, :H_tgt].astype(float),
                        st, ks,
                    ))
                    vids_used.append(str(r["vid"]))
        print(f"H={H_tgt}: evaluating {len(jobs)} runs across {len(ks)} k-values...", flush=True)
        with ProcessPoolExecutor(max_workers=min(8, len(jobs))) as ex:
            all_res[H_tgt] = (ks, list(ex.map(eval_run, jobs)))
        all_orc[H_tgt] = {
            "prefix": float(np.mean([orc[vid]["trie"] for vid in vids_used])),
            "k1_in":  float(np.mean([orc[vid]["k1_in"] for vid in vids_used])),
            "k2_in":  float(np.mean([orc[vid]["k2_in"] for vid in vids_used])),
            "k1_out": float(np.mean([orc[vid]["k1_out"] for vid in vids_used])),
            "k2_out": float(np.mean([orc[vid]["k2_out"] for vid in vids_used])),
        }

    # Cache for plot_100x100_rich.py Fig 5 H-I
    h_tight, h_ample = configs[0][0], configs[1][0]
    cache_payload = {
        str(H_tgt): {"ks": all_res[H_tgt][0], "runs": all_res[H_tgt][1], "oracles": all_orc[H_tgt]}
        for H_tgt in (h_tight, h_ample)
    }
    (RICH / "history_vs_pcs.json").write_text(json.dumps(cache_payload), encoding="utf-8")
    print("Cached", RICH / "history_vs_pcs.json", flush=True)

    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True, sharey=True)
    series = [
        ("dfa",    "#111111", "minimal DFA"),
        ("prefix", "#7B3294", "current-word prefix"),
        ("k1_in",  "#2171B5", "current word (1-back)"),
        ("k2_in",  "#6BAED6", "current word (2-back)"),
        ("k1_out", "#CB181D", "previous word (1-back)"),
        ("k2_out", "#FB6A4A", "previous word (2-back)"),
    ]

    for ax, (H_tgt, title_lbl, panel_lbl) in zip(axs, [
        (h_tight, f"Tight capacity: H = {h_tight}, DFA = {dfa_target} (DFA/H = {dfa_target / h_tight:.2g})", "A"),
        (h_ample, f"Ample capacity: H = {h_ample}, DFA = {dfa_target} (DFA/H = {dfa_target / h_ample:.2g})", "B"),
    ]):
        ks, rlist = all_res[H_tgt]
        ks_arr = np.array(ks, float)
        for name, col, lbl in series:
            Y = np.array([r[name] for r in rlist], float)
            m, se = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(len(rlist))
            ax.plot(ks_arr, m, "-o", color=col, lw=2.2, ms=4.3, label=lbl)
            ax.fill_between(ks_arr, m - se, m + se, color=col, alpha=0.14, lw=0)
            if name in all_orc[H_tgt]:
                ax.axhline(all_orc[H_tgt][name], color=col, ls=":", lw=1.2, alpha=0.8)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(0.5, H_tgt + (0.8 if H_tgt == 16 else 3))
        ax.set_xlabel("top-k PCs")
        ax.set_title(title_lbl, fontweight="bold", pad=10)
        ax.grid(True, alpha=0.22)
        ax.text(-0.10, 1.04, panel_lbl, transform=ax.transAxes, fontsize=14, fontweight="bold")

    axs[0].set_ylabel("linear decoding (chance-corr.)")
    handles = [Line2D([0], [0], color=col, lw=2.2, marker="o", ms=4.5, label=lbl) for _, col, lbl in series]
    handles.append(Line2D([0], [0], color="#444", lw=1.4, ls=":", label="DFA-only oracle"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.11),
               ncol=4, frameon=False, fontsize=9.2, columnspacing=1.2)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
