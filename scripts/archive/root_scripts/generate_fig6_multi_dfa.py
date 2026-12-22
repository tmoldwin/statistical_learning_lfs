"""Generate clean 2x2 Figure 6: pure hidden-size sweep (H = 8..128) on ONE mixed real-English
vocabulary (dfa25_trie60: 12 five-letter words, DFA = 25, Trie = 60, 6 vanilla SGD seeds).

Consistent 1, 2, 3, 4 letters back across A, B, and C (no skipped lookbacks):
  A: Tight capacity (H = 12)   -- 1, 2, 3, 4 back + exact DFA oracles, DFA, trie, word acc, val CE (inv.)
  B: Ample capacity (H = 128)  -- exact same lines
  C: Post-peak memory decay (peak - final) vs. H for the exact same 1, 2, 3, 4 back
  D: Word-identity readout vs. H: full trajectory [h_1..h_5] vs. single-step via-trie, direct, via-DFA
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "h_sweep"))

from scripts.dfa_vs_trie_cross.vocabs import VOCABS
from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
from scripts.h_sweep.run_multi_dfa_decay_sweep import BURN, N_STEPS, cv_cc_fast

DATA_DECAY = REPO / "experiments" / "sgd_multi_dfa_decay" / "multi_dfa_decay.json"
DATA_WORD = REPO / "experiments" / "sgd_multi_dfa_decay" / "word_vs_trie_readout.json"
DATA_TRAJ = REPO / "experiments" / "sgd_multi_dfa_decay" / "full_traj_word_readout.json"
OUT_FIG6 = REPO / "paper" / "figures" / "compare" / "fig06_capacity_forgetting_and_word_readout.jpg"

VNAME = "dfa25_trie60"
DFA_N = 25
HS = (8, 12, 16, 24, 32, 48, 64, 96, 128)
KS = ("1", "2", "3", "4")
K_COLORS = {"1": "#74c476", "2": "#2ca02c", "3": "#17becf", "4": "#1f77b4"}
K_LABELS = {"1": "1 back", "2": "2 back", "3": "3 back", "4": "4 back"}
K_MARKERS = {"1": "o", "2": "s", "3": "D", "4": "^"}

COL_DFA, COL_TRIE, COL_CE = "#D62728", "#CC79A7", "#E66100"
STEPS = 16000


def compute_dfa_oracles() -> dict[str, float]:
    words = list(VOCABS[VNAME])
    lab, _, _, _, _, _ = build_stream_with_word_meta(words, N_STEPS, BURN, seed=42)
    seq = lab["char"]
    T = np.arange(BURN, len(seq))
    q = np.array([str(v) for v in lab["dfa"][BURN:]])
    qs = sorted(set(q))
    X_dfa = np.eye(len(qs))[np.searchsorted(qs, q)]
    return {str(k): cv_cc_fast(X_dfa, np.array([seq[t - k] for t in T])) for k in (1, 2, 3, 4)}


def mean_se_rows(runs, fn):
    arr = np.array([[fn(q) for q in r["rows"]] for r in runs], dtype=float)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(arr.shape[0])


def plot_learning_panel(ax, runs, xs, ce_ylim, oracles, title, panel_lbl, *, show_ylabel=False, show_ce_label=False):
    for k in KS:
        ax.axhline(oracles[k], color=K_COLORS[k], ls=(0, (3, 2.5)), lw=1.2, alpha=0.72, zorder=1)
    for k in KS:
        m, se = mean_se_rows(runs, lambda q, k=k: q["k"][k])
        ax.plot(xs, m, color=K_COLORS[k], lw=2.0, zorder=3)
        ax.fill_between(xs, m - se, m + se, color=K_COLORS[k], alpha=0.13, lw=0, zorder=2)

    ax.plot(xs, mean_se_rows(runs, lambda q: q["dfa"])[0], color=COL_DFA, lw=2.5, zorder=4)
    ax.plot(xs, mean_se_rows(runs, lambda q: q["trie"])[0], color=COL_TRIE, lw=2.3, zorder=4)

    m_it = np.array(runs[0]["metric_iters"], dtype=float)
    ax.plot(m_it, np.nanmean([r["word_acc"] for r in runs], axis=0), color="black", ls="--", lw=1.5, zorder=5)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(m_it, np.nanmean([r["val_ce"] for r in runs], axis=0), color=COL_CE, ls=":", lw=2.1, alpha=0.92, zorder=5)
    ax2.set_ylim(ce_ylim)
    if show_ce_label:
        ax2.set_ylabel("val CE / char (inverted)", color=COL_CE, fontsize=9.0)
        ax2.tick_params(axis="y", colors=COL_CE, labelsize=8.3)
    else:
        ax2.set_yticklabels([])
        ax2.tick_params(axis="y", length=0)
        ax2.spines["right"].set_visible(False)

    ax.set_xscale("symlog", linthresh=10)
    ax.set_xticks([0, 10, 100, 1000, 10000])
    ax.set_xticklabels(["0", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    ax.set_xlim(0, STEPS); ax.set_ylim(-0.02, 1.04); ax.grid(True, alpha=0.20)
    ax.set_xlabel("training iteration")
    if show_ylabel:
        ax.set_ylabel("decoding / word accuracy")
    ax.set_title(title, fontsize=10.2, fontweight="bold")
    ax.text(-0.13, 1.06, panel_lbl, transform=ax.transAxes, fontsize=14.0, fontweight="bold")


def main() -> None:
    res = [r for r in json.loads(DATA_DECAY.read_text(encoding="utf-8")) if r["vname"] == VNAME]
    word_runs = [r for r in json.loads(DATA_WORD.read_text(encoding="utf-8")) if r["vname"] == VNAME]
    traj_runs = [r for r in json.loads(DATA_TRAJ.read_text(encoding="utf-8"))["runs"] if r["vname"] == VNAME]
    oracles = compute_dfa_oracles()
    print("DFA 25 oracles (1..4 back):", {k: round(v, 3) for k, v in oracles.items()})

    xs = np.array([q["iter"] for q in res[0]["rows"]], dtype=float)
    hs_arr = np.array(HS, dtype=float)
    ce_all = [v for r in res if r["H"] in (12, 128) for v in r["val_ce"] if np.isfinite(v)]
    ce_ylim = (max(ce_all) + 0.12, max(0.0, min(ce_all) - 0.08))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3, "axes.spines.top": False})
    fig = plt.figure(figsize=(12.2, 8.4), facecolor="white")
    gs = gridspec.GridSpec(2, 2, left=0.075, right=0.925, top=0.885, bottom=0.085, wspace=0.28, hspace=0.38)

    # Row 1 (A, B): Learning curves with consistent 1, 2, 3, 4 back + DFA oracles
    plot_learning_panel(fig.add_subplot(gs[0, 0]), [r for r in res if r["H"] == 12], xs, ce_ylim, oracles,
                        "Tight capacity (H = 12)", "A", show_ylabel=True)
    plot_learning_panel(fig.add_subplot(gs[0, 1]), [r for r in res if r["H"] == 128], xs, ce_ylim, oracles,
                        "Ample capacity (H = 128)", "B", show_ce_label=True)

    top_handles = [
        Line2D([0], [0], color=COL_DFA, lw=2.5, label="DFA state"),
        Line2D([0], [0], color=COL_TRIE, lw=2.3, label="trie state"),
        Line2D([0], [0], color=K_COLORS["1"], lw=2.1, label="1 back"),
        Line2D([0], [0], color=K_COLORS["2"], lw=2.1, label="2 back"),
        Line2D([0], [0], color=K_COLORS["3"], lw=2.1, label="3 back"),
        Line2D([0], [0], color=K_COLORS["4"], lw=2.1, label="4 back"),
        Line2D([0], [0], color="#555", ls=(0, (3, 2.5)), lw=1.35, label="DFA oracle"),
        Line2D([0], [0], color="black", ls="--", lw=1.5, label="word acc."),
        Line2D([0], [0], color=COL_CE, ls=":", lw=2.1, label="val CE (inv.)"),
    ]
    fig.legend(handles=top_handles, loc="upper center", ncol=9, fontsize=7.9,
               frameon=True, facecolor="white", edgecolor="#DDD", bbox_to_anchor=(0.50, 0.985),
               columnspacing=0.95, handlelength=1.8)

    # Panel C: Post-peak decay vs H for the exact same 1, 2, 3, 4 back
    ax = fig.add_subplot(gs[1, 0])
    ax.spines["right"].set_visible(False)
    for k in KS:
        means, ses = [], []
        for H in HS:
            rr = [r for r in res if r["H"] == H]
            drops = [max(0.0, max(q["k"][k] for q in r["rows"]) - r["rows"][-1]["k"][k]) for r in rr]
            means.append(np.mean(drops)); ses.append(np.std(drops) / np.sqrt(len(drops)))
        ax.errorbar(hs_arr, means, yerr=ses, color=K_COLORS[k], marker=K_MARKERS[k],
                    ms=5.6, lw=2.15, capsize=2.8, label=K_LABELS[k])
    ax.axvline(DFA_N, color=COL_DFA, ls=":", lw=1.4, alpha=0.8)
    ax.text(DFA_N * 1.08, 0.35, f"DFA = {DFA_N}", color=COL_DFA, fontsize=8.5, fontweight="bold", ha="left")
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(-0.01, 0.40); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("post-peak memory decay\n(peak − final accuracy)")
    ax.set_title("Past-letter decay drops above DFA size", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.1, frameon=True, facecolor="white", edgecolor="#DDD", loc="upper right", ncol=2)
    ax.text(-0.13, 1.06, "C", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # Panel D: Word-identity readout vs H (full trajectory vs single-step via trie, direct, via DFA)
    ax = fig.add_subplot(gs[1, 1])
    ax.spines["right"].set_visible(False)

    def h_stats(run_list, key):
        means, ses = [], []
        for H in HS:
            vals = [r[key] for r in run_list if r["H"] == H]
            means.append(np.mean(vals)); ses.append(np.std(vals) / np.sqrt(len(vals)))
        return np.array(means), np.array(ses)

    m_traj, se_traj = h_stats(traj_runs, "traj_concat")
    m_tri, se_tri = h_stats(word_runs, "trie_all")
    m_dir, se_dir = h_stats(word_runs, "direct_all")
    m_dfa, se_dfa = h_stats(word_runs, "dfa_all")

    ax.errorbar(hs_arr, m_traj, yerr=se_traj, color="#111111", ls="-", marker="D", ms=5.6, lw=2.3, capsize=2.8,
                label="full trajectory [h₁…h₅]", zorder=5)
    ax.errorbar(hs_arr, m_tri, yerr=se_tri, color=COL_TRIE, ls="--", marker="s", ms=5.8, lw=2.3, capsize=2.8,
                label="single step via trie", zorder=4)
    ax.errorbar(hs_arr, m_dir, yerr=se_dir, color="#2171b5", ls="-", marker="o", ms=6.0, lw=2.4, capsize=2.8,
                label="single step direct", zorder=5)
    ax.errorbar(hs_arr, m_dfa, yerr=se_dfa, color=COL_DFA, ls=":", marker="+", ms=7.0, lw=2.3, capsize=2.4,
                label="single step via DFA", zorder=3)
    ax.fill_between(hs_arr, m_dir, m_tri, color=COL_TRIE, alpha=0.12, lw=0)
    ax.axvline(DFA_N, color=COL_DFA, ls=":", lw=1.4, alpha=0.8)
    ax.text(DFA_N * 0.92, 0.31, f"DFA = {DFA_N}", color=COL_DFA, fontsize=8.5, fontweight="bold", ha="right")

    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS])
    ax.set_ylim(0.28, 1.05); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("word-identity decoding\n(chance-corrected)")
    ax.set_title("Words live as trajectories, not single-step clusters", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")
    ax.text(-0.13, 1.06, "D", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    fig.savefig(OUT_FIG6, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG6)


if __name__ == "__main__":
    main()
