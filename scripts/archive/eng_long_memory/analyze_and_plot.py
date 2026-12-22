"""Analyze and plot the real-English long-memory H-sweep (eng_ight_press).

Produces two clean, non-circular figures:
  1. fig_eng_long_memory_what_is_encoded.jpg:
     Across each position in the shared middle (pre -> i,g,h,t -> suf; pre -> p,r,e,s,s,i -> suf),
     decodes 3 statistically independent quantities for solved networks:
       - DFA track (needed to predict the ending)
       - Merged prefix within the same track (trie-only, not needed)
       - Previous word (past history, not needed)
  2. fig_eng_long_memory_learning_curves.jpg:
     Over training iterations (from saved weight snapshots), tracks those exact same 3 quantities
     at the decision bottleneck (the last shared middle letter: 't' in -ight-, 'i' in -pressi-)
     alongside free-generation word accuracy.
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
from matplotlib.lines import Line2D
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "experiments" / "eng_long_memory_snap_ns"
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent)]
from vocabs import VOCABS  # noqa: E402

VOCAB = "eng_ight_press"
HS_ALL = (8, 12, 16, 24, 32, 50, 100)
HS_SHOW = (16, 32, 50, 100)
N_WORDS_FINAL = 2000
N_WORDS_LC = 1200
BURN_WORDS = 20
N_CKPT = 18

# Shared-middle alignment: (family_label, shared_middle, {word: (track, prefix)})
FAMILY_SPECS = [
    (
        "-ight- family (6-8 letters)",
        "ight",
        {
            "fights": ("-s", "f"), "nights": ("-s", "n"), "sights": ("-s", "s"),
            "lightly": ("-ly", "l"), "rightly": ("-ly", "r"), "tightly": ("-ly", "t"),
            "brighten": ("-en", "br"), "frighten": ("-en", "fr"),
        },
    ),
    (
        "-pressi- family (10 letters)",
        "pressi",
        {
            "expression": ("-on", "ex"), "impression": ("-on", "im"), "oppression": ("-on", "op"),
            "depressive": ("-ve", "de"), "repressive": ("-ve", "re"), "suppressive": ("-ve", "sup"),
        },
    ),
]


def unpack(vec, H, V):
    Wxh = vec[: H * V].reshape(H, V)
    rest = vec[H * V:].reshape(H, H + V)
    Whh = rest[:, :H].T
    return Wxh.astype(np.float64), Whh.astype(np.float64)


def cv_cc(X: np.ndarray, y: np.ndarray) -> float:
    classes = sorted(set(y))
    if len(classes) < 2:
        return float("nan")
    cnt = Counter(y)
    if min(cnt.values()) < 5:
        return float("nan")
    yi = np.searchsorted(classes, y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=300, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def build_eval_stream(n_words: int, seed: int = 42):
    words = VOCABS[VOCAB]
    rng = np.random.default_rng(seed)
    w_seq = [words[int(i)] for i in rng.integers(0, len(words), size=n_words + BURN_WORDS)]
    stream = "".join(w_seq)
    # Record char offsets for every post-burn-in word
    offsets = []
    pos = 0
    for idx, w in enumerate(w_seq):
        if idx >= BURN_WORDS:
            offsets.append((pos, w, w_seq[idx - 1]))
        pos += len(w)
    return stream, offsets


def decode_family_positions(hs: np.ndarray, offsets: list, middle: str, word_meta: dict, positions: list[int] | None = None):
    """For all occurrences of words in `word_meta`, extract hidden states at offsets relative to `middle`.
    rel = -1 (last prefix char), 0..len(middle)-1 (middle chars), len(middle) (first diverging suffix char).
    """
    L_mid = len(middle)
    if positions is None:
        positions = list(range(-1, L_mid + 1))

    # Filter occurrences belonging to this family
    occ = [(pos, w, prev_w, pos + w.index(middle)) for pos, w, prev_w in offsets if w in word_meta]
    tracks = np.array([word_meta[w][0] for _, w, _, _ in occ])
    prefixes = np.array([word_meta[w][1] for _, w, _, _ in occ])
    prev_ws = np.array([prev_w for _, _, prev_w, _ in occ])
    uniq_tracks = sorted(set(tracks))

    dfa_list, pre_list, hist_list = [], [], []
    for rel in positions:
        idxs = np.array([mid_pos + rel for _, _, _, mid_pos in occ])
        Xp = hs[idxs]
        dfa_list.append(cv_cc(Xp, tracks))
        mp = [cv_cc(Xp[tracks == tr], prefixes[tracks == tr]) for tr in uniq_tracks]
        pre_list.append(float(np.nanmean(mp)))
        hist_list.append(cv_cc(Xp, prev_ws))
    return dfa_list, pre_list, hist_list


def rollout(Wxh, Whh, bh, xi):
    H = len(bh)
    h = np.zeros(H)
    hs = np.empty((len(xi), H))
    for t, c in enumerate(xi):
        h = np.tanh(Wxh[:, c] + Whh @ h + bh)
        hs[t] = h
    return hs


def analyze_one(path: Path) -> dict:
    H = int(path.parent.name.rsplit("_h", 1)[1])
    seed = int(path.stem.removeprefix("model_seed"))
    z = np.load(path, allow_pickle=True)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    word_acc = float(1.0 - z["metric_word_error_frac"][-1])

    # 1. Final within-word profile across all positions
    stream_f, offsets_f = build_eval_stream(N_WORDS_FINAL, seed=42)
    xi_f = np.array([c2i[c] for c in stream_f])
    hs_f = rollout(z["weights_input_to_hidden"], z["weights_hidden_to_hidden"], z["bias_hidden"].reshape(-1), xi_f)

    final_prof = {}
    for fam_name, middle, wmeta in FAMILY_SPECS:
        d, p, h_prev = decode_family_positions(hs_f, offsets_f, middle, wmeta)
        final_prof[fam_name] = {"dfa_track": d, "merged_prefix": p, "prev_history": h_prev}

    # 2. Learning curves at the bottleneck position (last letter of shared middle) for HS_SHOW
    ckpts = []
    if H in HS_SHOW:
        stream_lc, offsets_lc = build_eval_stream(N_WORDS_LC, seed=43)
        xi_lc = np.array([c2i[c] for c in stream_lc])
        it_all = np.asarray(z["weight_snap_iterations"])
        targets = np.unique(np.round(np.geomspace(1, max(int(it_all[-1]), 2), N_CKPT)).astype(int))
        pick = sorted({0} | {int(np.argmin(np.abs(it_all - t))) for t in targets})
        for j in pick:
            Wxh, Whh = unpack(z["weight_snap_outgoing"][j], H, len(chars))
            bh = z["weight_snap_bias_hidden"][j].reshape(-1).astype(np.float64)
            hs_c = rollout(Wxh, Whh, bh, xi_lc)
            row = {"iter": int(it_all[j])}
            for fam_name, middle, wmeta in FAMILY_SPECS:
                # Bottleneck = last letter of shared middle (rel = len(middle) - 1)
                d, p, h_prev = decode_family_positions(hs_c, offsets_lc, middle, wmeta, positions=[len(middle) - 1])
                row[fam_name] = {"dfa_track": d[0], "merged_prefix": p[0], "prev_history": h_prev[0]}
            ckpts.append(row)

    return {
        "H": H,
        "seed": seed,
        "word_acc": word_acc,
        "metric_iters": [int(v) for v in z["metric_iterations"]],
        "metric_word_acc": [float(1.0 - v) for v in z["metric_word_error_frac"]],
        "final_prof": final_prof,
        "ckpts": ckpts,
    }


def plot_within_word(res: list[dict]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    hs_plot = [h for h in HS_SHOW if any(d["H"] == h for d in res)]
    fig, axs = plt.subplots(len(FAMILY_SPECS), len(hs_plot),
                            figsize=(3.3 * len(hs_plot) + 1.0, 2.7 * len(FAMILY_SPECS) + 0.6),
                            facecolor="white", squeeze=False)
    COL_DFA, COL_TRIE, COL_HIST = "#D62728", "#CC79A7", "#1F77B4"

    for r, (fam_name, middle, _) in enumerate(FAMILY_SPECS):
        xlabels = ["pre"] + list(middle) + ["suf"]
        x = np.arange(len(xlabels))
        for c, h in enumerate(hs_plot):
            ax = axs[r, c]
            sub = [d for d in res if d["H"] == h and d["word_acc"] >= 0.90]
            if not sub:
                ax.text(0.5, 0.5, "unsolved", transform=ax.transAxes, ha="center", va="center", color="#888888")
            else:
                for key, col, mk, lw in (
                    ("dfa_track", COL_DFA, "o", 2.4),
                    ("merged_prefix", COL_TRIE, "s", 2.2),
                    ("prev_history", COL_HIST, "^", 1.8),
                ):
                    arr = np.array([d["final_prof"][fam_name][key] for d in sub], dtype=float)
                    mean = np.nanmean(arr, axis=0)
                    ax.plot(x, mean, color=col, lw=lw, marker=mk, ms=4.5)
                    if len(sub) > 1:
                        ax.fill_between(x, np.nanmin(arr, axis=0), np.nanmax(arr, axis=0), color=col, alpha=0.14, lw=0)
                ax.text(0.98, 0.32, f"{len(sub)}/3 solved", transform=ax.transAxes,
                        ha="right", va="center", fontsize=7.8, color="#555555")
            ax.set_xticks(x)
            ax.set_xticklabels(xlabels, fontsize=8.8)
            ax.set_ylim(-0.05, 1.06)
            ax.axhline(0, color="#888888", lw=0.7, ls=":")
            ax.grid(True, alpha=0.22)
            if r == 0:
                ax.set_title(f"H = {h}", fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel("decoding\n(0 = chance, 1 = perfect)", fontsize=8.8)
                ax.text(-0.34, 0.5, fam_name.replace(" (", "\n("), transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=8.8, fontweight="bold")
            if r == len(FAMILY_SPECS) - 1:
                ax.set_xlabel("letter position in word")

    fig.legend(
        handles=[
            Line2D([0], [0], color=COL_DFA, lw=2.4, marker="o", ms=5, label="DFA track (needed for suffix)"),
            Line2D([0], [0], color=COL_TRIE, lw=2.2, marker="s", ms=5, label="merged prefix within track (trie-only, not needed)"),
            Line2D([0], [0], color=COL_HIST, lw=1.8, marker="^", ms=5, label="previous word (past history, not needed)"),
        ],
        loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.52, -0.04), fontsize=9.0,
    )
    fig.subplots_adjust(left=0.11, right=0.99, top=0.92, bottom=0.14, wspace=0.22, hspace=0.34)
    out = REPO / "paper/figures/compare/fig_eng_long_memory_what_is_encoded.jpg"
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    print("Saved", out)


def plot_learning_curves(res: list[dict]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2,
                         "axes.spines.top": False, "axes.spines.right": False})
    hs_plot = [h for h in HS_SHOW if any(d["H"] == h and d["ckpts"] for d in res)]
    ncol = 1 + len(hs_plot)
    fig, axs = plt.subplots(len(FAMILY_SPECS), ncol,
                            figsize=(3.1 * ncol + 0.8, 2.7 * len(FAMILY_SPECS) + 0.6),
                            facecolor="white", squeeze=False)
    COL_DFA, COL_TRIE, COL_HIST = "#D62728", "#CC79A7", "#1F77B4"
    H_CMAP = plt.get_cmap("Greys")

    tmax = max(max(d["metric_iters"]) for d in res)
    grid = np.unique(np.concatenate([[0.0], np.geomspace(1, tmax, 150)]))

    def mean_curve(runs, x_fn, y_fn):
        cs = [np.interp(grid, x_fn(r), y_fn(r), right=y_fn(r)[-1]) for r in runs if len(x_fn(r)) >= 2]
        return np.nanmean(cs, axis=0) if cs else None

    for r, (fam_name, middle, _) in enumerate(FAMILY_SPECS):
        # Col 0: overall word accuracy for all H
        ax0 = axs[r, 0]
        if r == 0:
            for j, h in enumerate(HS_ALL):
                m = mean_curve([d for d in res if d["H"] == h],
                               lambda d: np.array(d["metric_iters"], float),
                               lambda d: np.array(d["metric_word_acc"], float))
                if m is not None:
                    ax0.plot(grid, m, color=H_CMAP(0.28 + 0.72 * j / (len(HS_ALL) - 1)), lw=1.6, label=f"H={h}")
            ax0.set_title("word accuracy (all H)", fontsize=9.8)
            ax0.legend(fontsize=6.8, frameon=False, ncol=2, loc="upper left", handlelength=1.4)
            ax0.set_ylabel("word accuracy")
        else:
            ax0.axis("off")

        for c, h in enumerate(hs_plot, start=1):
            ax = axs[r, c]
            rr = [d for d in res if d["H"] == h and d["ckpts"]]
            ck_x = lambda d: np.array([q["iter"] for q in d["ckpts"]], float)
            for key, col, lw in (("dfa_track", COL_DFA, 2.3), ("merged_prefix", COL_TRIE, 2.1), ("prev_history", COL_HIST, 1.7)):
                m = mean_curve(rr, ck_x, lambda d, key=key: np.array([q[fam_name][key] for q in d["ckpts"]], float))
                if m is not None:
                    ax.plot(grid, m, color=col, lw=lw)
            mw = mean_curve(rr, lambda d: np.array(d["metric_iters"], float),
                            lambda d: np.array(d["metric_word_acc"], float))
            if mw is not None:
                ax.plot(grid, mw, color="black", ls="--", lw=1.2)
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xlim(0, tmax)
            ax.set_ylim(-0.05, 1.05)
            ax.axhline(0, color="#888888", lw=0.7, ls=":")
            ax.grid(True, alpha=0.22)
            if r == 0:
                ax.set_title(f"H = {h}", fontsize=10.2, fontweight="bold")
            if c == 1:
                ax.set_ylabel(f"{fam_name.split(' ')[0]} bottleneck ('{middle[-1]}')\ndecoding (0=chance)", fontsize=8.5)
            if r == len(FAMILY_SPECS) - 1:
                ax.set_xlabel("training iteration")

        if r == 0:
            ax0.set_xscale("symlog", linthresh=10)
            ax0.set_xlim(0, tmax)
            ax0.set_ylim(-0.05, 1.05)
            ax0.grid(True, alpha=0.22)
            ax0.set_xlabel("training iteration")

    fig.legend(
        handles=[
            Line2D([0], [0], color=COL_DFA, lw=2.3, label="DFA track at bottleneck (needed)"),
            Line2D([0], [0], color=COL_TRIE, lw=2.1, label="merged prefix at bottleneck (trie-only)"),
            Line2D([0], [0], color=COL_HIST, lw=1.7, label="previous word at bottleneck (past history)"),
            Line2D([0], [0], color="black", ls="--", lw=1.2, label="word accuracy"),
        ],
        loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.52, -0.05), fontsize=8.8,
    )
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.14, wspace=0.26, hspace=0.34)
    out = REPO / "paper/figures/compare/fig_eng_long_memory_learning_curves.jpg"
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    print("Saved", out)


if __name__ == "__main__":
    paths = sorted(ROOT.glob(f"{VOCAB}_h*/model_seed*.npz"))
    with ProcessPoolExecutor(max_workers=10) as ex:
        res = list(ex.map(analyze_one, paths))
    (ROOT / "analysis.json").write_text(json.dumps(res), encoding="utf-8")
    plot_within_word(res)
    plot_learning_curves(res)
