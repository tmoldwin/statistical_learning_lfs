"""Analyze current-word identity linear decoding as a function of position within the word
(pos = 1, 2, 3, 4, 5, plus +1 = first letter of the NEXT word, i.e., previous word ID)
across all 162 trained vanilla SGD models (DFA 13, 25, 49 x H = 8..128 x 6 seeds),
benchmarked directly against the exact Trie oracle and Minimal DFA oracle.

Outputs:
  experiments/sgd_multi_dfa_decay/word_id_by_pos.json
  paper/figures/compare/fig_word_id_by_pos.jpg
"""
from __future__ import annotations

import json
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "h_sweep"))

from scripts.dfa_vs_trie_cross.vocabs import META, VOCABS
from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta, unpack_all

DATA_ROOT = REPO / "experiments" / "sgd_multi_dfa_decay"
OUT_JSON = DATA_ROOT / "word_id_by_pos.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_word_id_by_pos.jpg"

VNAMES = ("dfa13_trie60", "dfa25_trie60", "dfa49_trie60")
HS = (8, 12, 16, 24, 32, 48, 64, 96, 128)
SEEDS = (1, 2, 3, 4, 5, 6)
N_STEPS, BURN = 4000, 100  # 4000 chars = 800 5-letter words -> ~67 examples per word per position!
POS_KEYS = ("1", "2", "3", "4", "5", "+1")
SNAP_GRID = [0, 20, 60, 100, 200, 360, 600, 810, 1050, 1600, 2200, 3000, 4200, 6000, 8500, 12000, 16000]


def cv_cc(X: np.ndarray, y) -> float:
    y = np.asarray(y, dtype=str)
    classes = sorted(set(y))
    if len(classes) < 2:
        return float("nan")
    yi = np.searchsorted(classes, y)
    n_sp = min(5, min(Counter(yi).values()))
    if n_sp < 2:
        return float("nan")
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=200, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def decode_word_by_pos(X: np.ndarray, pos_T: np.ndarray, cur_w_T: np.ndarray, prev_w_T: np.ndarray) -> dict[str, float]:
    out = {}
    for p in range(5):
        m = (pos_T == p)
        out[str(p + 1)] = cv_cc(X[m], cur_w_T[m])
    # +1: at pos 0 of the NEXT word, decode the PREVIOUS word!
    m0 = (pos_T == 0)
    out["+1"] = cv_cc(X[m0], prev_w_T[m0])
    # Also overall (all positions 1..5 pooled)
    out["all"] = cv_cc(X, cur_w_T)
    return out


def compute_oracles() -> dict[str, dict]:
    out = {}
    for vname in VNAMES:
        words = list(VOCABS[vname])
        lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(words, N_STEPS, BURN, seed=42)
        T = np.arange(BURN, len(lab["char"]))
        pos_T, cur_w_T, prev_w_T = pos_in_w[T], cur_w[T], prev_w[T]

        # DFA one-hot
        q = np.array([str(v) for v in lab["dfa"][BURN:]])
        qs = sorted(set(q))
        X_dfa = np.eye(len(qs))[np.searchsorted(qs, q)]

        # Trie one-hot
        p = np.array([str(v) for v in lab["prefix"][BURN:]])
        ps = sorted(set(p))
        X_trie = np.eye(len(ps))[np.searchsorted(ps, p)]

        out[vname] = {
            "dfa": decode_word_by_pos(X_dfa, pos_T, cur_w_T, prev_w_T),
            "trie": decode_word_by_pos(X_trie, pos_T, cur_w_T, prev_w_T),
        }
    return out


def analyze_final(job: tuple[str, int, int]) -> dict:
    vname, H, seed = job
    words = list(VOCABS[vname])
    mp = DATA_ROOT / vname / f"h{H}" / f"model_seed{seed}.npz"
    z = np.load(mp, allow_pickle=True)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}

    lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(words, N_STEPS, BURN, seed=42)
    xi = np.array([c2i[c] for c in lab["char"]], dtype=np.int32)
    T = np.arange(BURN, len(xi))
    pos_T, cur_w_T, prev_w_T = pos_in_w[T], cur_w[T], prev_w[T]

    Wxh = z["weights_input_to_hidden"].astype(np.float64)
    Whh = z["weights_hidden_to_hidden"].astype(np.float64)
    bh = z["bias_hidden"].reshape(-1).astype(np.float64)

    h = np.zeros(H)
    hs = np.empty((len(xi), H))
    for t, c in enumerate(xi):
        h = np.tanh(Wxh[:, c] + Whh @ h + bh)
        hs[t] = h
    X = hs[T]
    by_pos = decode_word_by_pos(X, pos_T, cur_w_T, prev_w_T)

    # For showcase training curves (DFA 25 and DFA 49 at H=12 and H=128), also decode over snapshots
    traj = None
    if vname in ("dfa13_trie60", "dfa25_trie60", "dfa49_trie60") and H in (12, 16, 128):
        it_all = np.asarray(z["weight_snap_iterations"], dtype=int)
        w_all = z["weight_snap_outgoing"]
        bh_all = z["weight_snap_bias_hidden"]
        V = len(chars)
        pick = [int(np.argmin(np.abs(it_all - t))) for t in SNAP_GRID]
        traj = []
        for j in pick:
            Wxh_s, Whh_s, _ = unpack_all(w_all[j], H, V)
            bh_s = np.asarray(bh_all[j], dtype=np.float64).ravel()
            h = np.zeros(H)
            for t, c in enumerate(xi):
                h = np.tanh(Wxh_s[:, c] + Whh_s @ h + bh_s)
                hs[t] = h
            Xs = hs[T]
            # Decode pos=3 (mid-word) and pos=5 (word end)
            m3 = (pos_T == 2)
            m5 = (pos_T == 4)
            traj.append({
                "iter": int(it_all[j]),
                "pos3": cv_cc(Xs[m3], cur_w_T[m3]),
                "pos5": cv_cc(Xs[m5], cur_w_T[m5]),
            })

    return {"vname": vname, "dfa_states": META[vname]["dfa"], "H": H, "seed": seed, "by_pos": by_pos, "traj": traj}


def plot_figure(data: dict) -> None:
    oracles = data["oracles"]
    runs = data["runs"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.1,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(14.2, 8.4), facecolor="white")
    gs = gridspec.GridSpec(2, 3, left=0.06, right=0.98, top=0.90, bottom=0.085, wspace=0.25, hspace=0.38)

    # ---------- ROW 1: Word ID decoding vs position in word (1..5, +1) for DFA 13, 25, 49 ----------
    show_hs = [(8, "#c6dbef", "o"), (16, "#6baed6", "s"), (32, "#2171b5", "^"), (128, "#08306b", "D")]
    xpos = np.arange(len(POS_KEYS))
    xlabels = ["1", "2", "3", "4", "5\n(end)", "+1\n(next)"]

    for col, (vname, lbl, title) in enumerate([
        ("dfa13_trie60", "A", "DFA 13 (3 rhyming families × 4)"),
        ("dfa25_trie60", "B", "DFA 25 (6 rhyming pairs)"),
        ("dfa49_trie60", "C", "DFA 49 (12 unmerged words)"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        # Oracles
        y_trie = [oracles[vname]["trie"][k] for k in POS_KEYS]
        y_dfa = [oracles[vname]["dfa"][k] for k in POS_KEYS]
        ax.plot(xpos, y_trie, color="#CC79A7", ls="--", lw=2.3, marker="x", ms=6, label="Trie oracle", zorder=5)
        ax.plot(xpos, y_dfa, color="#D62728", ls=":", lw=2.5, marker="+", ms=7, label="DFA oracle", zorder=5)

        for H, col_h, mk in show_hs:
            rr = [r for r in runs if r["vname"] == vname and r["H"] == H]
            arr = np.array([[r["by_pos"][k] for k in POS_KEYS] for r in rr], dtype=float)
            m, se = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(len(arr))
            ax.errorbar(xpos, m, yerr=se, color=col_h, marker=mk, ms=5.5, lw=2.1, capsize=2.5,
                        label=f"H = {H}", zorder=3)

        ax.axvline(4.5, color="#888", ls="-.", lw=1.0, alpha=0.6)
        ax.set_xticks(xpos); ax.set_xticklabels(xlabels)
        ax.set_ylim(-0.04, 1.07); ax.grid(True, alpha=0.22)
        ax.set_xlabel("position in 5-letter word")
        if col == 0:
            ax.set_ylabel("word-identity decoding\n(chance-corrected)")
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.text(-0.13, 1.06, lbl, transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    handles_r1, labels_r1 = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles_r1, labels_r1, loc="upper center", ncol=6, fontsize=8.6,
               frameon=True, facecolor="white", edgecolor="#DDD", bbox_to_anchor=(0.52, 0.985))

    # ---------- ROW 2: Capacity sweeps & learning dynamics of word-identity ----------
    hs_arr = np.array(HS, dtype=float)
    vspecs = [
        ("dfa13_trie60", "DFA 13", "#6baed6", "o"),
        ("dfa25_trie60", "DFA 25", "#2171b5", "s"),
        ("dfa49_trie60", "DFA 49", "#08306b", "D"),
    ]

    # Panel D: Mid-word (pos = 3) word ID vs capacity H (DFA oracle differs across 13, 25, 49!)
    ax = fig.add_subplot(gs[1, 0])
    for vname, lbl, col, mk in vspecs:
        ax.axhline(oracles[vname]["dfa"]["3"], color=col, ls=":", lw=1.35, alpha=0.75)
        means, ses = [], []
        for H in HS:
            rr = [r for r in runs if r["vname"] == vname and r["H"] == H]
            vals = [r["by_pos"]["3"] for r in rr]
            means.append(np.mean(vals)); ses.append(np.std(vals) / np.sqrt(len(vals)))
        ax.errorbar(hs_arr, means, yerr=ses, color=col, marker=mk, ms=5.8, lw=2.2, capsize=2.8, label=lbl)
    ax.axhline(1.0, color="#CC79A7", ls="--", lw=1.5, alpha=0.8, label="Trie oracle (1.0)")
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS], fontsize=8.0)
    ax.set_ylim(-0.04, 1.07); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("word-identity decoding")
    ax.set_title("Mid-word (pos 3) vs. capacity H", fontsize=10.0, fontweight="bold")
    h_d, l_d = ax.get_legend_handles_labels()
    h_d.append(Line2D([0], [0], color="#555", ls=":", lw=1.4)); l_d.append("DFA oracle")
    ax.legend(h_d, l_d, fontsize=7.8, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")
    ax.text(-0.13, 1.06, "D", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # Panel E: Word-end (pos = 5) word ID vs capacity H (Trie oracle = 1.0, DFA oracle = 0.0 for ALL 3!)
    ax = fig.add_subplot(gs[1, 1])
    ax.axhline(1.0, color="#CC79A7", ls="--", lw=1.6, alpha=0.85, label="Trie oracle (1.0)")
    ax.axhline(0.0, color="#D62728", ls=":", lw=1.8, alpha=0.85, label="DFA oracle (0.0)")
    for vname, lbl, col, mk in vspecs:
        means, ses = [], []
        for H in HS:
            rr = [r for r in runs if r["vname"] == vname and r["H"] == H]
            vals = [r["by_pos"]["5"] for r in rr]
            means.append(np.mean(vals)); ses.append(np.std(vals) / np.sqrt(len(vals)))
        ax.errorbar(hs_arr, means, yerr=ses, color=col, marker=mk, ms=5.8, lw=2.2, capsize=2.8, label=lbl)
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS], fontsize=8.0)
    ax.set_ylim(-0.04, 1.07); ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_title("Word completion (pos 5): Trie=1 vs. DFA=0", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")
    ax.text(-0.13, 1.06, "E", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # Panel F: Word-end (pos 5) word ID over training at H=12 vs H=128 on DFA 49 (peaks then collapses!)
    ax = fig.add_subplot(gs[1, 2])
    ax.axhline(0.0, color="#D62728", ls=":", lw=1.6, alpha=0.8)
    ax.axhline(1.0, color="#CC79A7", ls="--", lw=1.4, alpha=0.8)
    t_specs = [
        ("dfa49_trie60", 12, "pos5", "#08306b", "-", "DFA 49, H=12 (pos 5 end)"),
        ("dfa49_trie60", 128, "pos5", "#08306b", "--", "DFA 49, H=128 (pos 5 end)"),
        ("dfa13_trie60", 12, "pos3", "#6baed6", "-", "DFA 13, H=12 (pos 3 mid)"),
        ("dfa13_trie60", 128, "pos3", "#6baed6", "--", "DFA 13, H=128 (pos 3 mid)"),
    ]
    for vname, H, pkey, col, ls, lbl in t_specs:
        rr = [r for r in runs if r["vname"] == vname and r["H"] == H and r["traj"]]
        xs = np.array([q["iter"] for q in rr[0]["traj"]], dtype=float)
        arr = np.array([[q[pkey] for q in r["traj"]] for r in rr], dtype=float)
        m, se = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(len(arr))
        ax.plot(xs, m, color=col, ls=ls, lw=2.2, label=lbl)
        ax.fill_between(xs, m - se, m + se, color=col, alpha=0.14, lw=0)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xticks([0, 10, 100, 1000, 10000])
    ax.set_xticklabels(["0", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
    ax.set_xlim(0, 16000); ax.set_ylim(-0.04, 1.07); ax.grid(True, alpha=0.22)
    ax.set_xlabel("training iteration")
    ax.set_title("Word-ID peaks, then fades under tight H", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, facecolor="white", edgecolor="#DDD", loc="center left")
    ax.text(-0.13, 1.06, "F", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG)


if __name__ == "__main__":
    if "--plot-only" in sys.argv and OUT_JSON.exists():
        plot_figure(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    else:
        print("Computing exact Trie & DFA oracles...", flush=True)
        oracles = compute_oracles()
        for vn in VNAMES:
            print(f"  {vn} DFA :", {k: round(oracles[vn]["dfa"][k], 3) for k in POS_KEYS})
            print(f"  {vn} Trie:", {k: round(oracles[vn]["trie"][k], 3) for k in POS_KEYS})

        jobs = [(v, H, s) for v in VNAMES for H in HS for s in SEEDS]
        print(f"Decoding word ID by position across {len(jobs)} trained models...", flush=True)
        with ProcessPoolExecutor(max_workers=12) as ex:
            runs = list(ex.map(analyze_final, jobs))

        payload = {"oracles": oracles, "runs": runs}
        OUT_JSON.write_text(json.dumps(payload), encoding="utf-8")
        print("Saved", OUT_JSON, flush=True)
        plot_figure(payload)
