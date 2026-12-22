"""Decompose what solved long-memory RNNs actually hold at each position inside a word.

At each word position p = 0..L-1 (start letter, shared middle 1..5/6, end letter), we decode three
statistically independent quantities from the hidden state (all chance-corrected: 0 = chance, 1 = perfect):
  1. DFA track (needed):         which track / ending the current word belongs to.
  2. Merged prefix (trie-only):  which specific start letter began the word, *within* the same DFA track.
  3. Past history (prev. word):  which word immediately preceded the current word.

Only solved networks (word accuracy >= 0.90) are averaged, so failed seeds don't distort the curves.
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
ROOT = REPO / "experiments" / "long_memory_snap_ns"
OUT_JSON = ROOT / "within_word_profile.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_long_memory_what_is_encoded.jpg"
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent)]

from vocabs import VOCABS, VOCAB_LABELS  # noqa: E402

N_WORDS_EVAL = 1200  # ~8400-9600 chars
BURN_WORDS = 20
H_SHOW = (16, 32, 100)
VOCAB_ORDER = ("lm_6w_distinct", "lm_6w_repeat", "lm_8w_repeat6", "lm_12w_repeat")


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
        clf = LogisticRegression(max_iter=400, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def analyze_one(path: Path) -> dict | None:
    vocab, h_s = path.parent.name.rsplit("_h", 1)
    H = int(h_s)
    if H not in H_SHOW:
        return None
    z = np.load(path, allow_pickle=True)
    word_acc = float(1.0 - z["metric_word_error_frac"][-1])
    words = VOCABS[vocab]
    L = len(words[0])
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}

    rng = np.random.default_rng(42)
    w_seq = [words[int(i)] for i in rng.integers(0, len(words), size=N_WORDS_EVAL + BURN_WORDS)]
    stream = "".join(w_seq)

    Wxh = z["weights_input_to_hidden"]
    Whh = z["weights_hidden_to_hidden"]
    bh = z["bias_hidden"].reshape(-1)
    h = np.zeros(H)
    hs = np.empty((len(stream), H))
    for t, c in enumerate(stream):
        h = np.tanh(Wxh[:, c2i[c]] + Whh @ h + bh)
        hs[t] = h

    # Reshape into (N_WORDS_EVAL, L, H) after burn-in
    hs_w = hs[BURN_WORDS * L:].reshape(N_WORDS_EVAL, L, H)
    cur_words = w_seq[BURN_WORDS:]
    prev_words = w_seq[BURN_WORDS - 1: -1]
    tracks = np.array([w[-1] for w in cur_words])       # ending letter = DFA track
    starts = np.array([w[0] for w in cur_words])        # start letter = trie prefix
    prev_w = np.array(prev_words)
    uniq_tracks = sorted(set(tracks))

    dfa_track, merged_prefix, prev_history = [], [], []
    for p in range(L):
        Xp = hs_w[:, p, :]
        dfa_track.append(cv_cc(Xp, tracks))
        # Within-track prefix decoding (average across tracks -> pure trie-only info!)
        mp = [cv_cc(Xp[tracks == tr], starts[tracks == tr]) for tr in uniq_tracks]
        merged_prefix.append(float(np.nanmean(mp)))
        prev_history.append(cv_cc(Xp, prev_w))

    return {
        "vocab": vocab,
        "H": H,
        "seed": int(path.stem.removeprefix("model_seed")),
        "word_acc": word_acc,
        "L": L,
        "dfa_track": dfa_track,
        "merged_prefix": merged_prefix,
        "prev_history": prev_history,
    }


def plot_results(res: list[dict]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(
        len(VOCAB_ORDER), len(H_SHOW),
        figsize=(3.6 * len(H_SHOW) + 1.0, 2.35 * len(VOCAB_ORDER) + 0.6),
        facecolor="white", squeeze=False,
    )
    COL_DFA = "#D62728"
    COL_TRIE = "#CC79A7"
    COL_HIST = "#1F77B4"

    for r, vocab in enumerate(VOCAB_ORDER):
        L = len(VOCABS[vocab][0])
        x = np.arange(L)
        xlabels = ["start"] + [f"m{i}" for i in range(1, L - 1)] + ["end"]
        for c, h in enumerate(H_SHOW):
            ax = axs[r, c]
            sub = [d for d in res if d["vocab"] == vocab and d["H"] == h and d["word_acc"] >= 0.90]
            if not sub:
                ax.text(0.5, 0.5, "unsolved", transform=ax.transAxes, ha="center", va="center", color="#888888")
            else:
                for key, col, mk, lw in (
                    ("dfa_track", COL_DFA, "o", 2.4),
                    ("merged_prefix", COL_TRIE, "s", 2.2),
                    ("prev_history", COL_HIST, "^", 1.8),
                ):
                    arr = np.array([d[key] for d in sub], dtype=float)
                    mean = np.nanmean(arr, axis=0)
                    ax.plot(x, mean, color=col, lw=lw, marker=mk, ms=4.5)
                    if len(sub) > 1:
                        lo, hi = np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)
                        ax.fill_between(x, lo, hi, color=col, alpha=0.14, lw=0)
                ax.text(0.98, 0.88, f"{len(sub)}/3 solved", transform=ax.transAxes,
                        ha="right", va="top", fontsize=7.8, color="#555555")

            ax.set_xticks(x)
            ax.set_xticklabels(xlabels, fontsize=8.3)
            ax.set_ylim(-0.05, 1.06)
            ax.axhline(0, color="#888888", lw=0.7, ls=":")
            ax.grid(True, alpha=0.22)
            if r == 0:
                ax.set_title(f"H = {h}", fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel("decoding\n(0 = chance, 1 = perfect)", fontsize=8.8)
                short_lbl = VOCAB_LABELS[vocab].replace(" (", "\n(")
                ax.text(-0.36, 0.5, short_lbl, transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=8.8, fontweight="bold")
            if r == len(VOCAB_ORDER) - 1:
                ax.set_xlabel("position in word")

    fig.legend(
        handles=[
            Line2D([0], [0], color=COL_DFA, lw=2.4, marker="o", ms=5, label="DFA track (needed for ending)"),
            Line2D([0], [0], color=COL_TRIE, lw=2.2, marker="s", ms=5, label="merged prefix within track (trie-only, not needed)"),
            Line2D([0], [0], color=COL_HIST, lw=1.8, marker="^", ms=5, label="previous word (past history, not needed)"),
        ],
        loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.52, -0.02), fontsize=9.2,
    )
    fig.subplots_adjust(left=0.11, right=0.99, top=0.94, bottom=0.09, wspace=0.22, hspace=0.32)
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    print("Saved", OUT_FIG)


if __name__ == "__main__":
    paths = sorted(ROOT.glob("lm_*_h*/model_seed*.npz"))
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = [r for r in ex.map(analyze_one, paths) if r is not None]
    OUT_JSON.write_text(json.dumps(res), encoding="utf-8")
    plot_results(res)
