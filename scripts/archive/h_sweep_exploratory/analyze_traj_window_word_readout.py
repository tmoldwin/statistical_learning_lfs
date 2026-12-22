"""How many previous steps of the hidden-state trajectory are needed to decode the completed word?

At word completion (pos = L), decodes the completed word identity from the last m steps
of the word's hidden-state trajectory [h_{L-m+1}, ..., h_L] for m = 1, 2, ..., L:
  - On DFA 13, DFA 25, DFA 49 (5-letter words, L = 5) across H in {8, 12, 16, 24, 32, 48, 64, 96, 128} x 6 seeds
  - On 7-letter rise-fall English vocab (L = 7, DFA 29) across H in {8, 12, 16, 32, 128} x 6 seeds

Saves:
  experiments/sgd_multi_dfa_decay/traj_window_word_readout.json
  paper/figures/compare/fig_traj_steps_needed.jpg
"""
from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "h_sweep"))

from scripts.dfa_vs_trie_cross.vocabs import META, VOCABS
from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
from scripts.h_sweep.run_rise_fall_word_id import WORDS as RF_WORDS

MULTI_ROOT = REPO / "experiments" / "sgd_multi_dfa_decay"
RF_ROOT = REPO / "experiments" / "sgd_rise_fall_7let"
OUT_JSON = MULTI_ROOT / "traj_window_word_readout.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_traj_steps_needed.jpg"

VNAMES = ("dfa13_trie60", "dfa25_trie60", "dfa49_trie60")
HS = (8, 12, 16, 24, 32, 48, 64, 96, 128)
RF_HS = (8, 12, 16, 32, 128)
SEEDS = (1, 2, 3, 4, 5, 6)


def cv_cc(X: np.ndarray, y) -> float:
    y = np.asarray(y, dtype=str)
    classes = sorted(set(y))
    yi = np.searchsorted(classes, y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=200, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def analyze_job(job: tuple[str, int, int]) -> dict:
    vname, H, seed = job
    if vname == "rise_fall_7let":
        words = list(RF_WORDS)
        mp = RF_ROOT / f"h{H}" / f"model_seed{seed}.npz"
        L, n_steps, burn = 7, 5600, 140
    else:
        words = list(VOCABS[vname])
        mp = MULTI_ROOT / vname / f"h{H}" / f"model_seed{seed}.npz"
        L, n_steps, burn = 5, 4000, 100

    z = np.load(mp, allow_pickle=True)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}

    lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(words, n_steps, burn, seed=42)
    xi = np.array([c2i[c] for c in lab["char"]], dtype=np.int32)
    T = np.arange(burn, len(xi))

    Wxh = z["weights_input_to_hidden"].astype(np.float64)
    Whh = z["weights_hidden_to_hidden"].astype(np.float64)
    bh = z["bias_hidden"].reshape(-1).astype(np.float64)

    h = np.zeros(H)
    hs = np.empty((len(xi), H))
    for t, c in enumerate(xi):
        h = np.tanh(Wxh[:, c] + Whh @ h + bh)
        hs[t] = h

    X = hs[T]
    w_T, p_T, cw_T = w_id[T], pos_in_w[T], cur_w[T]

    # Collect complete word trajectories: shape (N_words, L, H)
    segs, yw = [], []
    for i in range(len(w_T) - L + 1):
        if p_T[i] == 0 and w_T[i + L - 1] == w_T[i]:
            segs.append(X[i : i + L])
            yw.append(cw_T[i])
    segs = np.asarray(segs)  # (N_words, L, H)
    yw = np.asarray(yw)

    by_m = {}
    for m in range(1, L + 1):
        # Last m steps ending at word completion: segs[:, L-m : L, :]
        Xm = segs[:, L - m : L, :].reshape(len(segs), -1)
        by_m[str(m)] = cv_cc(Xm, yw)

    return {"vname": vname, "H": H, "seed": seed, "L": L, "by_m": by_m}


def steps_needed_interp(ms: np.ndarray, accs: np.ndarray, thresh: float = 0.85) -> float:
    """Continuous number of steps needed to cross `thresh` (returns L+0.5 if never reached)."""
    if accs[0] >= thresh:
        return 1.0
    for i in range(1, len(ms)):
        if accs[i] >= thresh:
            # Linear interpolation between ms[i-1] and ms[i]
            frac = (thresh - accs[i - 1]) / max(accs[i] - accs[i - 1], 1e-9)
            return float(ms[i - 1] + frac * (ms[i] - ms[i - 1]))
    return float(ms[-1] + 0.5)


def plot_figure(runs: list[dict]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(14.4, 4.4), facecolor="white")

    # ---------- Panel A: 5-letter vocabs (DFA 13, 25, 49) — accuracy vs last m steps at tight H=16 & ample H=128 ----------
    ax = axs[0]
    ms5 = np.arange(1, 6)
    vspecs = [
        ("dfa13_trie60", "DFA 13 (shared endings)", "#6baed6", "o"),
        ("dfa25_trie60", "DFA 25 (mixed)", "#2171b5", "s"),
        ("dfa49_trie60", "DFA 49 (unique endings)", "#08306b", "D"),
    ]
    for vn, lbl, col, mk in vspecs:
        for H, ls, alpha, suf in [(16, "-", 1.0, "H=16"), (128, "--", 0.78, "H=128")]:
            rr = [r for r in runs if r["vname"] == vn and r["H"] == H]
            arr = np.array([[r["by_m"][str(m)] for m in ms5] for r in rr], dtype=float)
            m_v, se_v = np.mean(arr, axis=0), np.std(arr, axis=0) / np.sqrt(len(arr))
            ax.errorbar(ms5, m_v, yerr=se_v, color=col, ls=ls, alpha=alpha,
                        marker=mk, ms=5.5, lw=2.1, capsize=2.5,
                        label=f"{lbl.split(' (')[0]}, {suf}")
    ax.axhline(0.90, color="#666", ls=":", lw=1.1, alpha=0.75)
    ax.text(2.0, 0.915, "90%", fontsize=8.0, color="#555", ha="center")
    ax.set_xticks(ms5); ax.set_xticklabels([f"{m}" for m in ms5])
    ax.set_ylim(0.15, 1.05); ax.grid(True, alpha=0.22)
    ax.set_xlabel("trajectory steps from word end (m)")
    ax.set_ylabel("word-identity decoding\n(chance-corrected)")
    ax.set_title("5-letter words: last m steps needed", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right", ncol=2)
    ax.text(-0.14, 1.06, "A", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # ---------- Panel B: Steps needed to reach 90% word decoding vs capacity H (DFA 13, 25, 49) ----------
    ax = axs[1]
    hs_arr = np.array(HS, dtype=float)
    for vn, lbl, col, mk in vspecs:
        means, ses = [], []
        for H in HS:
            rr = [r for r in runs if r["vname"] == vn and r["H"] == H]
            vals = [steps_needed_interp(ms5, np.array([r["by_m"][str(m)] for m in ms5]), thresh=0.90) for r in rr]
            means.append(np.mean(vals)); ses.append(np.std(vals) / np.sqrt(len(vals)))
        ax.errorbar(hs_arr, means, yerr=ses, color=col, marker=mk, ms=6.0, lw=2.3, capsize=2.8,
                    label=lbl)
    ax.axhline(5.0, color="#888", ls="--", lw=1.0, alpha=0.6)
    ax.text(8.5, 5.10, "full 5-letter word", fontsize=7.8, color="#666")
    ax.set_xscale("log"); ax.set_xticks(HS); ax.set_xticklabels([str(h) for h in HS], fontsize=8.0)
    ax.set_ylim(0.7, 5.8); ax.set_yticks([1, 2, 3, 4, 5, 5.5]); ax.set_yticklabels(["1", "2", "3", "4", "5", ">5"])
    ax.grid(True, alpha=0.22)
    ax.set_xlabel("hidden size H (capacity)")
    ax.set_ylabel("trajectory steps needed\nfor 90% word decoding")
    ax.set_title("Tighter capacity & more merging → longer window", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDD",
              loc="lower left", bbox_to_anchor=(0.02, 0.22))
    ax.text(-0.14, 1.06, "B", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    # ---------- Panel C: 7-letter shared-ending vocab (curable/comment/caption...) across H = 8..128 ----------
    ax = axs[2]
    ms7 = np.arange(1, 8)
    for H, col, mk in [(8, "#bdd7e7", "o"), (12, "#6baed6", "s"), (16, "#3182bd", "^"),
                       (32, "#08519c", "v"), (128, "#08306b", "D")]:
        rr = [r for r in runs if r["vname"] == "rise_fall_7let" and r["H"] == H]
        arr = np.array([[r["by_m"][str(m)] for m in ms7] for r in rr], dtype=float)
        m_v, se_v = np.mean(arr, axis=0), np.std(arr, axis=0) / np.sqrt(len(arr))
        ax.errorbar(ms7, m_v, yerr=se_v, color=col, marker=mk, ms=5.6, lw=2.1, capsize=2.5,
                    label=f"H = {H}")
    ax.axhline(0.90, color="#666", ls=":", lw=1.1, alpha=0.75)
    ax.set_xticks(ms7); ax.set_xticklabels([f"{m}" for m in ms7])
    ax.set_ylim(0.15, 1.05); ax.grid(True, alpha=0.22)
    ax.set_xlabel("trajectory steps from word end (m)")
    ax.set_ylabel("word-identity decoding")
    ax.set_title("7-letter shared endings (-able/-ment/-tion)", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")
    ax.text(-0.14, 1.06, "C", transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG)


if __name__ == "__main__":
    if "--plot-only" in sys.argv and OUT_JSON.exists():
        plot_figure(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    else:
        jobs = [(v, H, s) for v in VNAMES for H in HS for s in SEEDS]
        jobs += [("rise_fall_7let", H, s) for H in RF_HS for s in SEEDS]
        print(f"Computing trajectory-window word decoding across {len(jobs)} models...", flush=True)
        with ProcessPoolExecutor(max_workers=12) as ex:
            runs = list(ex.map(analyze_job, jobs))
        OUT_JSON.write_text(json.dumps(runs), encoding="utf-8")
        print("Saved", OUT_JSON, flush=True)

        for vn in (*VNAMES, "rise_fall_7let"):
            L = 7 if vn == "rise_fall_7let" else 5
            print(f"\n=== {vn} (L={L}) ===", flush=True)
            for H in (8, 16, 32, 128):
                rr = [r for r in runs if r["vname"] == vn and r["H"] == H]
                vals = [round(float(np.mean([r["by_m"][str(m)] for r in rr])), 2) for m in range(1, L + 1)]
                print(f"  H={H:3d}: m=1..{L} -> {vals}", flush=True)
        plot_figure(runs)
