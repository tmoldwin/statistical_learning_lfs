"""Generate symmetric 2x4 Figure 6: Row 1 = Raw chance-corrected accuracy; Row 2 = Paired excess over the trie (prefix) oracle.

All oracles are trie oracles (best readout knowing only the within-word prefix; scripts/trie_oracle.py).

Left 2x2 (A): Final PCA readout vs # PCs (1..20 // 100 star = all 100 PCs) for DFA 4-29 (n=25) & DFA 29-49 (n=25).
              Top = Raw chance-corr. acc. (no oracle lines); Bottom = Paired excess (Acc_cc - trie oracle).
Right 2x2 (B): Early learning dynamics (15 PCs, progress 0.00-0.21) for DFA 4-29 & DFA 29-49,
               with dotted black word accuracy (1 - word err) and dotted indigo uniformity similarity (1 - TV(P, U)).
               Top = Raw chance-corr. acc. (no oracle lines); Bottom = Paired excess (Acc_cc - trie oracle).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(r"c:\Code\statistical_learning")
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
CKPT_DIR = SCRATCH / "checkpoints"
# Panel B x-axis: "progress" (iteration / stop_iter) or "iter" (raw training iteration)
X_MODE = "iter" if "--iter" in sys.argv else "progress"
# In "iter" mode Panel B comes from learning_all6_raw_iters.json (compute_fig6b_raw_iters_all6.py):
# all 6 features incl. prefix decoded on the SAME hidden states at each raw-iteration checkpoint.
OUT_PATH = REPO / "paper" / "figures" / "compare" / "fig_mixed_decoding_raw_and_paired_v13.jpg"

sys.path.insert(0, str(SCRATCH))
sys.path.insert(0, str(REPO))

import vocab_mixed_dfa as vmd
sys.path.insert(0, str(REPO / "scripts"))
from trie_oracle import trie_oracles, sample_labels, empirical_oracle_cc
from vocab_diagrams import build_minimized_vocabulary_automaton

FEATURES = ("char", "dfa", "position", "position_from_end", "word")
FEATURE_LABELS = {
    "char": "current char",
    "dfa": "DFA state",
    "position": "position from beginning",
    "position_from_end": "position from end",
    "word": "word identity",
}
FEATURE_COLORS = {
    "char": "#E69F00",
    "dfa": "#0072B2",
    "position": "#009E73",
    "position_from_end": "#CC79A7",
    "word": "#D55E00",
}


def chance_corr(acc: float, chance: float) -> float:
    if not np.isfinite(acc) or not np.isfinite(chance) or chance >= 0.9999:
        return np.nan
    return (acc - chance) / (1.0 - chance)


def tv_similarity_to_uniform(stream: str, words: list[str]) -> float:
    K = len(words)
    if K < 2:
        return np.nan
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
        return 0.0
    probs = np.array([counts[w] / total for w in words], dtype=float)
    return 1.0 - 0.5 * float(np.sum(np.abs(probs - 1.0 / K)))


def mean_sem(arr: np.ndarray):
    n = np.maximum(np.sum(np.isfinite(arr), axis=0), 1)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(n)


def compute_uniformity_curves(prog_grid: np.ndarray):
    runs = list(vmd.iter_runs())
    out = {}
    for bname, pred in [("low", lambda d: d < 29), ("high", lambda d: d >= 29)]:
        curves = []
        for r in runs:
            if len(r["words"]) < 2:
                continue
            rid = f"r{int(r['run_id']):02d}"
            npz = np.load(CKPT_DIR / f"{rid}_seed1.npz", allow_pickle=True)
            n_dfa = len(build_minimized_vocabulary_automaton(list(r["words"])).dfa.states)
            if not pred(n_dfa):
                continue
            iters = np.asarray(npz["metric_iterations"], dtype=float)
            samples = [str(s) for s in npz["metric_rollout_samples"]]
            prog = iters / max(iters[-1], 1.0)
            vals = np.array([tv_similarity_to_uniform(s, r["words"]) for s in samples], dtype=float)
            curves.append(np.interp(prog_grid, prog, vals))
        out[bname] = mean_sem(np.asarray(curves, dtype=float))
    return out


def main():
    mp = json.loads((SCRATCH / "mixed_dfa_panels.json").read_text(encoding="utf-8"))
    ld = json.loads((SCRATCH / "learning_decode_by_dfa.json").read_text(encoding="utf-8"))
    pref_50 = json.loads((SCRATCH / "prefix_decoding_50.json").read_text(encoding="utf-8"))
    pref_final = pref_50["final"]
    pref_early = pref_50["early"]
    raw6 = json.loads((SCRATCH / "learning_all6_raw_iters.json").read_text(encoding="utf-8")) if X_MODE == "iter" else None
    COL_PREFIX = "#332288"  # indigo (prefix / unminimized trie state)

    panels = sorted(mp["panels"], key=lambda p: p["n_dfa_states"])
    bin_low_panels = panels[:25]
    bin_high_panels = panels[25:]

    # Trie (prefix) oracles per vocabulary, computed exactly from the word list
    rid_words = {f"r{int(r['run_id']):02d}": list(r["words"]) for r in vmd.iter_runs()}
    rid_trie = {rid: trie_oracles(w) for rid, w in rid_words.items()}
    # Panel B (iter mode): trie oracle on the decoder's own sample (compute_fig6b_raw_iters_all6.eval_snapshot:
    # rng seed 42, burn 120, 650 steps), i.e. truly paired with the decoders
    rid_trie_b = {}
    if X_MODE == "iter":
        for rid, w in rid_words.items():
            lab = sample_labels(w, n_steps=650, burn=120, seed=42, dfa_obj=build_minimized_vocabulary_automaton(w))
            rid_trie_b[rid] = {f: (1.0 if f == "dfa" else empirical_oracle_cc(lab["prefix"], lab[f])) for f in lab}
    task_oracles: dict[str, dict[str, float]] = {}
    for p in panels:
        rid = "r" + p["task"].split("_r")[1][:2]
        task_oracles[p["task"]] = {f: rid_trie[rid][f] for f in FEATURES}

    prog_grid = np.linspace(0.0, 0.21, 15)
    unif_curves = compute_uniformity_curves(prog_grid)

    low_tasks = {p["task"] for p in bin_low_panels}
    high_tasks = {p["task"] for p in bin_high_panels}

    def agg_learning(task_set, pc_key: str, subtract_oracle: bool, x_key: str = "progress", grid=None):
        grid = prog_grid if grid is None else grid
        feat_curves = {f: [] for f in FEATURES}
        we_curves = []
        n_curves = 0
        for run in ld["runs"]:
            t = run["task"]
            if t not in task_set:
                continue
            snaps = sorted(run["snaps"], key=lambda s: float(s[x_key]))
            ps = np.array([float(s[x_key]) for s in snaps], dtype=float)
            if len(ps) < 2:
                continue
            n_curves += 1
            wes = np.array([float(s["word_err"]) for s in snaps], dtype=float)
            we_curves.append(np.interp(grid, ps, wes))
            for f in FEATURES:
                oc = task_oracles.get(t, {}).get(f, np.nan) if subtract_oracle else 0.0
                if subtract_oracle and not np.isfinite(oc):
                    continue
                ys = np.array([
                    chance_corr(float(s["features"][f][pc_key]), float(s["features"][f]["chance"])) - oc
                    if (f in s["features"] and pc_key in s["features"][f]) else np.nan
                    for s in snaps
                ], dtype=float)
                m = np.isfinite(ys)
                if np.count_nonzero(m) >= 2:
                    feat_curves[f].append(np.interp(grid, ps[m], ys[m]))
        stats = {}
        for f in FEATURES:
            if feat_curves[f]:
                stats[f] = mean_sem(np.asarray(feat_curves[f], dtype=float))
        return stats, mean_sem(np.asarray(we_curves, dtype=float)), n_curves

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.labelsize": 9.8,
        "axes.titlesize": 10.2,
    })

    fig = plt.figure(figsize=(16.2, 10.8), facecolor="white")
    gs_L = gridspec.GridSpec(2, 2, left=0.060, right=0.460, top=0.935, bottom=0.460, wspace=0.22, hspace=0.30)
    gs_R = gridspec.GridSpec(2, 2, left=0.530, right=0.920, top=0.935, bottom=0.460, wspace=0.24, hspace=0.30)
    gs_C = gridspec.GridSpec(1, 4, left=0.060, right=0.920, top=0.280, bottom=0.095, wspace=0.28)

    fig.text(0.015, 0.968, "A", fontsize=15.5, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(0.490, 0.968, "B", fontsize=15.5, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(0.015, 0.300, "C", fontsize=15.5, fontweight="bold", ha="left", va="center", color="#111111")
    fig.text(0.708, 0.300, "D", fontsize=15.5, fontweight="bold", ha="left", va="center", color="#111111")

    ks = np.arange(1, 21)
    x_full = 23.8

    # ================= LEFT 2x2 (A): Top = Raw PCA; Bottom = Paired excess (both with broken-axis full H=100) =================
    for col, (bname, plist, title) in enumerate([
        ("low", bin_low_panels, "DFA 4–29  (n=25)"),
        ("high", bin_high_panels, "DFA 29–49  (n=25)"),
    ]):
        for row, (subtract_oracle, ylab, ylim, yticks) in enumerate([
            (False, "raw PCA\nchance-corr. acc.", (-0.04, 1.05), [0.0, 0.25, 0.50, 0.75, 1.00]),
            (True, "paired PCA\nAcc − trie oracle", (-1.06, 0.12), [-1.00, -0.75, -0.50, -0.25, 0.00]),
        ]):
            ax = fig.add_subplot(gs_L[row, col])
            if subtract_oracle:
                ax.axhline(0.0, color="#333333", ls="--", lw=1.25, alpha=0.85, zorder=2)

            for f in FEATURES:
                col_c = FEATURE_COLORS[f]
                curves, fulls = [], []
                for p in plist:
                    oc = task_oracles[p["task"]][f] if subtract_oracle else 0.0
                    fd = p["features"].get(f)
                    if not fd or "by_k" not in fd or (subtract_oracle and not np.isfinite(oc)):
                        continue
                    ch = float(fd["chance"])
                    raw_arr = np.asarray(fd["by_k"], dtype=float)[:20]
                    vals = np.array([chance_corr(v, ch) - oc for v in raw_arr], dtype=float)
                    if len(vals) == 20:
                        curves.append(vals)
                    fv = fd.get("full_hidden_cc", np.nan)
                    if fv is not None and np.isfinite(fv):
                        fulls.append(float(fv) - oc)

                if curves:
                    ym, yse = mean_sem(np.asarray(curves, dtype=float))
                    lo = np.clip(ym - yse, 0, 1) if not subtract_oracle else ym - yse
                    hi = np.clip(ym + yse, 0, 1) if not subtract_oracle else ym + yse
                    ax.fill_between(ks, lo, hi, color=col_c, alpha=0.18, zorder=3)
                    ax.plot(ks, ym, color=col_c, lw=2.1, zorder=4)
                    if fulls:
                        fm, fse = float(np.mean(fulls)), float(np.std(fulls) / np.sqrt(len(fulls)))
                        ax.plot([20, x_full], [ym[-1], fm], color=col_c, ls=":", lw=1.0, alpha=0.55, zorder=3)
                        ax.errorbar(
                            [x_full], [fm], yerr=[fse],
                            fmt="*", markersize=8.5, color=col_c, ecolor=col_c,
                            elinewidth=1.2, capsize=2.2, markeredgecolor="white", markeredgewidth=0.35,
                            zorder=6,
                        )

            # Overlay prefix (unminimized trie state) decoding across the same DFA bin
            p_bin = [d for d in pref_final if (d["n_dfa"] < 29 if bname == "low" else d["n_dfa"] >= 29)]
            if p_bin:
                p_curves = np.array([
                    [v - (rid_trie[d["rid"]]["prefix"] if subtract_oracle else 0.0) for v in d["by_k_cc"]]
                    for d in p_bin
                ], dtype=float)
                p_fulls = np.array([
                    d["full_cc"] - (rid_trie[d["rid"]]["prefix"] if subtract_oracle else 0.0)
                    for d in p_bin
                ], dtype=float)
                ym, yse = mean_sem(p_curves)
                lo = np.clip(ym - yse, 0, 1) if not subtract_oracle else ym - yse
                hi = np.clip(ym + yse, 0, 1) if not subtract_oracle else ym + yse
                ax.fill_between(ks, lo, hi, color=COL_PREFIX, alpha=0.16, zorder=3)
                ax.plot(ks, ym, color=COL_PREFIX, lw=2.1, zorder=4)
                fm, fse = float(np.nanmean(p_fulls)), float(np.nanstd(p_fulls) / np.sqrt(len(p_fulls)))
                ax.plot([20, x_full], [ym[-1], fm], color=COL_PREFIX, ls=":", lw=1.0, alpha=0.55, zorder=3)
                ax.errorbar(
                    [x_full], [fm], yerr=[fse],
                    fmt="*", markersize=8.5, color=COL_PREFIX, ecolor=COL_PREFIX,
                    elinewidth=1.2, capsize=2.2, markeredgecolor="white", markeredgewidth=0.35,
                    zorder=6,
                )

            ax.axvline(21.9, color="#DDDDDD", ls="-", lw=4.5, zorder=1)
            ax.text(21.9, ylim[0], "//", ha="center", va="center", fontsize=9.5,
                    fontweight="bold", color="#555555", clip_on=False, zorder=8)

            ax.set_xlim(1, 25.2)
            ax.set_xticks([5, 10, 15, 20, x_full])
            if row == 0:
                ax.set_title(title, pad=6)
                ax.set_xticklabels([])
            else:
                ax.set_xticklabels(["5", "10", "15", "20", "100"])
                ax.set_xlabel("# PCs (k)")
            if col == 0:
                ax.set_ylabel(ylab)
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.grid(True, alpha=0.22)

    # ================= RIGHT 2x2 (B): Early learning (all 100 PCs / full H) — Top = Raw; Bottom = Paired excess =================
    for col, (bname, tset, title_prefix) in enumerate([
        ("low", low_tasks, "DFA 4–29"),
        ("high", high_tasks, "DFA 29–49"),
    ]):
        unif_mean, unif_se = unif_curves[bname]
        for row, (subtract_oracle, ylab, ylim, yticks) in enumerate([
            (False, "raw (all PCs)\nchance-corr. acc.", (-0.04, 1.05), [0.0, 0.25, 0.50, 0.75, 1.00]),
            (True, "paired (all PCs)\nAcc − trie oracle", (-1.06, 0.12), [-1.00, -0.75, -0.50, -0.25, 0.00]),
        ]):
            ax = fig.add_subplot(gs_R[row, col])
            if subtract_oracle:
                ax.axhline(0.0, color="#333333", ls="--", lw=1.25, alpha=0.85, zorder=2)

            if X_MODE == "iter":
                xg = np.asarray(raw6["iters"], dtype=float)
                rbin = [r for r in raw6["runs"] if (r["n_dfa"] < 29 if bname == "low" else r["n_dfa"] >= 29)]
                n_curves = len(rbin)
                stats = {}
                for f in FEATURES + ("prefix",):
                    arr = np.array([
                        np.asarray(r["curves_cc"][f], dtype=float)
                        - (rid_trie_b[r["rid"]][f] if subtract_oracle else 0.0)
                        for r in rbin
                    ], dtype=float)
                    stats[f] = mean_sem(arr)
                we_m, we_se = mean_sem(np.array([r["word_err"] for r in rbin], dtype=float))
            else:
                xg = prog_grid
                stats, (we_m, we_se), n_curves = agg_learning(tset, "full", subtract_oracle=subtract_oracle)
            for f in FEATURES:
                col_c = FEATURE_COLORS[f]
                if f in stats:
                    ym, yse = stats[f]
                    lo = np.clip(ym - yse, 0, 1) if not subtract_oracle else ym - yse
                    hi = np.clip(ym + yse, 0, 1) if not subtract_oracle else ym + yse
                    ax.fill_between(xg, lo, hi, color=col_c, alpha=0.18, zorder=3)
                    ax.plot(xg, ym, color=col_c, lw=2.1, zorder=4)
            if "prefix" in stats:
                ym, yse = stats["prefix"]
                lo = np.clip(ym - yse, 0, 1) if not subtract_oracle else ym - yse
                hi = np.clip(ym + yse, 0, 1) if not subtract_oracle else ym + yse
                ax.fill_between(xg, lo, hi, color=COL_PREFIX, alpha=0.16, zorder=3)
                ax.plot(xg, ym, color=COL_PREFIX, lw=2.1, zorder=4)

            ax2 = ax.twinx()
            wa_m = 1.0 - we_m
            ax2.fill_between(xg, np.clip(wa_m - we_se, 0, 1), np.clip(wa_m + we_se, 0, 1),
                             color="#222222", alpha=0.10, zorder=1)
            ax2.plot(xg, wa_m, color="#111111", ls=":", lw=2.2, zorder=5)

            ax2.set_ylim(-0.04, 1.05)
            ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
            if col == 0:
                ax2.set_yticklabels([])
                ax2.tick_params(axis="y", length=0)
            else:
                ax2.tick_params(axis="y", colors="#333333", labelsize=8.8)
                ax2.set_ylabel("word accuracy", color="#333333", fontsize=9.0, labelpad=4)

            if row == 0:
                ax.set_title(f"{title_prefix}  (n=25 vocabs, {n_curves} curves)", pad=6)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("training iteration" if X_MODE == "iter" else "progress")
            if col == 0:
                ax.set_ylabel(ylab)
            if X_MODE == "iter":
                ax.set_xlim(0.0, 700.0)
                ax.set_xticks([0, 175, 350, 525, 700])
            else:
                ax.set_xlim(0.0, 0.21)
                ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.grid(True, alpha=0.22)

    # Shared two-row legend for Panels A & B
    feat_handles = [
        Line2D([0], [0], color=FEATURE_COLORS[f], lw=2.2, label=FEATURE_LABELS[f])
        for f in FEATURES
    ] + [Line2D([0], [0], color=COL_PREFIX, lw=2.2, label="prefix (trie state)")]
    ref_handles = [
        Line2D([0], [0], color="#333333", lw=1.3, ls="--", label="trie oracle (0.0)"),
        Line2D([0], [0], color="#444444", marker="*", markersize=8.5, ls="None", label="all 100 PCs (full H)"),
        Line2D([0], [0], color="#111111", lw=2.2, ls=":", label="word accuracy (1 − word err)"),
    ]
    fig.legend(
        handles=feat_handles,
        loc="center",
        bbox_to_anchor=(0.49, 0.378),
        ncol=6,
        frameon=False,
        fontsize=9.4,
        handlelength=1.9,
        columnspacing=1.5,
        handletextpad=0.5,
    )
    fig.legend(
        handles=ref_handles,
        loc="center",
        bbox_to_anchor=(0.49, 0.348),
        ncol=3,
        frameon=False,
        fontsize=9.5,
        handlelength=2.0,
        columnspacing=2.2,
        handletextpad=0.5,
    )

    # ================= ROW 3 (C): Everything about word-identity readout (1x4 aligned row) =================
    sys.path.insert(0, str(REPO / "scripts"))
    from plot_word_readout_by_position import rollout_model, eval_word_by_pos

    runs = list(vmd.iter_runs())
    m_end_raw = {"full": [], "pca10": [], "pca5": [], "orac": [], "pref": []}
    m_end_pair = {"full": [], "pca10": [], "pca5": []}
    dfa_list, last_full, last_pca10, last_pca5, last_orac = [], [], [], [], []
    for r in runs:
        words = list(r["words"])
        if len(words) < 3:
            continue
        rid = f"r{int(r['run_id']):02d}"
        npz = np.load(CKPT_DIR / f"{rid}_seed1.npz", allow_pickle=True)
        n_dfa = len(build_minimized_vocabulary_automaton(words).dfa.states)
        hs, w_t, pb, pe, ds, pf = rollout_model(npz, words, n_steps=1800, seed=42)
        re = eval_word_by_pos(hs, w_t, pe, ds, pf, max_pos=6)
        if re is None:
            continue
        f_e, p10_e, p5_e, o_e, pf_e = re
        m_end_raw["full"].append(f_e)
        m_end_raw["pca10"].append(p10_e)
        m_end_raw["pca5"].append(p5_e)
        m_end_raw["orac"].append(o_e)
        m_end_raw["pref"].append(pf_e)
        m_end_pair["full"].append(f_e - pf_e)
        m_end_pair["pca10"].append(p10_e - pf_e)
        m_end_pair["pca5"].append(p5_e - pf_e)
        if np.isfinite(f_e[0]):
            dfa_list.append(n_dfa)
            last_full.append(float(f_e[0]))
            last_pca10.append(float(p10_e[0]))
            last_pca5.append(float(p5_e[0]))
            last_orac.append(float(o_e[0]))

    COL_FULL = "#D55E00"   # vermilion (full 100 units)
    COL_PCA10 = "#009E73"  # emerald (top 10 PCs)
    COL_PCA5 = "#0072B2"   # blue (top 5 PCs)
    COL_PREF = "#111111"   # black dash-dot (prefix oracle = causal ceiling)
    COL_ORAC = "#666666"   # grey dashed (DFA-state oracle)
    xs_pos = np.arange(6)

    # C1 (Col 0): Raw word readout vs letters remaining until word end (with trie oracle)
    # C2 (Col 1): Paired word readout excess (Acc - trie oracle) vs letters remaining (trie oracle = 0.0)
    for col, (data_dict, paired, ylab, ylim, yticks) in enumerate([
        (m_end_raw, False, "raw word\nchance-corr. acc.", (-0.04, 1.06), [0.0, 0.25, 0.50, 0.75, 1.00]),
        (m_end_pair, True, "paired word\nAcc − trie oracle", (-1.06, 0.12), [-1.00, -0.75, -0.50, -0.25, 0.00]),
    ]):
        axC = fig.add_subplot(gs_C[0, col])
        if paired:
            axC.axhline(0.0, color=COL_PREF, ls="-.", lw=1.6, alpha=0.90, zorder=2)
            oracle_specs = []
        else:
            oracle_specs = [("pref", COL_PREF, "-.", 1.8)]

        for key, col_c, ls, lw in oracle_specs:
            arr = np.asarray(data_dict[key], dtype=float)
            ym, yse = mean_sem(arr)
            ym, yse = ym[::-1], yse[::-1]
            mask = np.isfinite(ym)
            axC.fill_between(xs_pos[mask], ym[mask] - yse[mask], ym[mask] + yse[mask], color=col_c, alpha=0.10, zorder=2)
            axC.plot(xs_pos[mask], ym[mask], color=col_c, ls=ls, lw=lw, zorder=3)

        for key, col_c, mk in [("full", COL_FULL, "o"), ("pca10", COL_PCA10, "D"), ("pca5", COL_PCA5, "s")]:
            arr = np.asarray(data_dict[key], dtype=float)
            ym, yse = mean_sem(arr)
            ym, yse = ym[::-1], yse[::-1]
            mask = np.isfinite(ym)
            axC.fill_between(xs_pos[mask], ym[mask] - yse[mask], ym[mask] + yse[mask], color=col_c, alpha=0.16, zorder=2)
            axC.plot(xs_pos[mask], ym[mask], color=col_c, lw=2.1, marker=mk, markersize=5.0,
                     markeredgecolor="white", markeredgewidth=0.45, zorder=4)
        axC.set_xticks(xs_pos)
        axC.set_xticklabels([f"{int(v)}" + ("\n(end)" if v == 0 else "") for v in xs_pos[::-1]])
        axC.set_xlabel("letters remaining")
        axC.set_ylabel(ylab)
        axC.set_ylim(*ylim)
        axC.set_yticks(yticks)
        axC.grid(True, alpha=0.22)
        axC.spines["top"].set_visible(False)
        axC.spines["right"].set_visible(False)

    # C3 (Col 2): Final last-letter (end) word readout vs minimal DFA size (n=46)
    axC3 = fig.add_subplot(gs_C[0, 2])
    dfa_arr = np.asarray(dfa_list, dtype=float)
    lf_arr = np.asarray(last_full, dtype=float)
    l10_arr = np.asarray(last_pca10, dtype=float)
    lp_arr = np.asarray(last_pca5, dtype=float)
    axC3.axhline(0.0, color="#333333", ls="--", lw=1.1, alpha=0.75, zorder=1)
    axC3.scatter(dfa_arr, lf_arr, s=26, color=COL_FULL, alpha=0.82, edgecolors="white", linewidths=0.35, zorder=4)
    axC3.scatter(dfa_arr, l10_arr, s=24, marker="D", color=COL_PCA10, alpha=0.80, edgecolors="white", linewidths=0.35, zorder=4)
    axC3.scatter(dfa_arr, lp_arr, s=24, marker="s", color=COL_PCA5, alpha=0.78, edgecolors="white", linewidths=0.35, zorder=3)
    xs_fit = np.linspace(dfa_arr.min(), dfa_arr.max(), 100)
    for y_arr, col_c in [(lf_arr, COL_FULL), (l10_arr, COL_PCA10), (lp_arr, COL_PCA5)]:
        c_lin = np.polyfit(dfa_arr, y_arr, 1)
        axC3.plot(xs_fit, np.polyval(c_lin, xs_fit), color=col_c, lw=2.0, zorder=5)
    axC3.set_xlabel("DFA states")
    axC3.set_ylabel("word-end readout\n(chance-corr.)")
    axC3.set_xlim(5, 52)
    axC3.set_ylim(-0.06, 1.06)
    axC3.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axC3.grid(True, alpha=0.22)
    axC3.spines["top"].set_visible(False)
    axC3.spines["right"].set_visible(False)

    # Panel D (Col 3): Last-letter (end) word readout over training, colored by DFA size (viridis)
    axC4 = fig.add_subplot(gs_C[0, 3])
    traj_path = SCRATCH / "last_letter_over_training.json"
    traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=4, vmax=49)
    for rec in traj_data:
        col_d = cmap(norm(rec["n_dfa"]))
        axC4.plot(rec["iters"], rec["last_letter_cc"], color=col_d, lw=1.25, alpha=0.80, zorder=3)
    axC4.axhline(0.0, color="#333333", ls="--", lw=1.1, alpha=0.75, zorder=1)
    axC4.set_xlabel("iteration")
    axC4.set_ylabel("word-end readout\n(chance-corr.)")
    axC4.set_ylim(-0.06, 1.06)
    axC4.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    axC4.grid(True, alpha=0.22)
    axC4.spines["top"].set_visible(False)
    axC4.spines["right"].set_visible(False)

    # Dedicated viridis colorbar in right gutter aligned to D
    posC4 = axC4.get_position()
    cax = fig.add_axes([0.935, posC4.y0 + 0.008, 0.011, posC4.height - 0.016])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("DFA", fontsize=9.5, labelpad=4)
    cb.ax.tick_params(labelsize=8.5)

    # Bottom legend for Row C (Cols 1-3)
    c_handles = [
        Line2D([0], [0], color=COL_FULL, lw=2.2, marker="o", markersize=5.6, label="full hidden state (100 units)"),
        Line2D([0], [0], color=COL_PCA10, lw=2.2, marker="D", markersize=5.2, label="top 10 PCs"),
        Line2D([0], [0], color=COL_PCA5, lw=2.2, marker="s", markersize=5.4, label="top 5 PCs"),
        Line2D([0], [0], color=COL_PREF, lw=1.8, ls="-.", label="trie oracle (causal ceiling)"),
    ]
    fig.legend(
        handles=c_handles,
        loc="lower center",
        bbox_to_anchor=(0.49, 0.008),
        ncol=4,
        frameon=False,
        fontsize=9.2,
        handlelength=2.0,
        columnspacing=1.5,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
