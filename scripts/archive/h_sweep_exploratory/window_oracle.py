"""How many letters of memory does each network's DFA / trie readout correspond to?

Window oracle: best readout of DFA state / trie state (prefix) from the current letter plus the last n letters
(n = 0..N_MAX), as a cross-validated lookup table (majority label per window; unseen windows back off to the
longest seen suffix). Chance-corrected with 1/K like the decoders. Compared against each trained network's
final full-hidden-state readout (experiments/h_sweep_snap_ns/learning_curves.json, last checkpoint).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
ROOT = REPO / "experiments" / "h_sweep_snap_ns"
OUT = REPO / "paper" / "figures" / "compare" / "fig_h_sweep_window_oracle.jpg"
sys.path[:0] = [str(REPO), str(SCRATCH), str(REPO / "scripts")]
import vocab_mixed_dfa as vmd  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from trie_oracle import sample_labels  # noqa: E402

N_MAX, N_SAMPLES, FOLDS = 8, 40000, 5


def window_oracle_cc(chars, y, n):
    """CV accuracy of predicting y[t] from chars[t-n..t] by lookup with suffix back-off; chance-corrected."""
    T = len(chars)
    idx = np.arange(N_MAX, T)
    fold = np.arange(len(idx)) % FOLDS
    k = len(set(y))
    hits = 0
    for f in range(FOLDS):
        tables = [defaultdict(Counter) for _ in range(n + 1)]
        for t in idx[fold != f]:
            for m in range(n + 1):
                tables[m][tuple(chars[t - m: t + 1])][y[t]] += 1
        maj = [{w: c.most_common(1)[0][0] for w, c in tab.items()} for tab in tables]
        for t in idx[fold == f]:
            for m in range(n, -1, -1):
                pred = maj[m].get(tuple(chars[t - m: t + 1]))
                if pred is not None:
                    break
            hits += pred == y[t]
    return (hits / len(idx) - 1.0 / k) / (1.0 - 1.0 / k)


def main():
    lc = json.loads((ROOT / "learning_curves.json").read_text(encoding="utf-8"))
    rids = sorted({d["rid"] for d in lc})
    Hs = sorted({d["H"] for d in lc})
    res = {}
    for rid in rids:
        words = vmd.words_for_run(rid)
        lab = sample_labels(words, N_SAMPLES, 0, 7, build_minimized_vocabulary_automaton(words))
        chars = lab["char"]
        res[rid] = {
            "n_dfa": len(build_minimized_vocabulary_automaton(words).dfa.states), "n_words": len(words),
            "oracle": {f: [window_oracle_cc(chars, [str(v) for v in lab[f]], n) for n in range(N_MAX + 1)]
                       for f in ("dfa", "prefix")},
            "actual": {f: {h: [r["ckpts"][-1][f] for r in lc if r["rid"] == rid and r["H"] == h] for h in Hs}
                       for f in ("dfa", "prefix")},
        }
        print(rid, {f: np.round(res[rid]["oracle"][f], 2).tolist() for f in ("dfa", "prefix")}, flush=True)
    (ROOT / "window_oracle.json").write_text(json.dumps(res), encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(2, len(rids), figsize=(3.3 * len(rids) + 1.4, 6.0), facecolor="white", squeeze=False)
    hcm = plt.get_cmap("Greys")
    hcol = {h: hcm(0.3 + 0.7 * i / (len(Hs) - 1)) for i, h in enumerate(Hs)}
    ns = np.arange(N_MAX + 1)
    for c, rid in enumerate(rids):
        R = res[rid]
        for r, (f, name, col) in enumerate((("dfa", "DFA state", "#D62728"), ("prefix", "trie state", "#CC79A7"))):
            ax = axs[r, c]
            for h in Hs:
                v = R["actual"][f][h]
                ax.axhline(np.mean(v), color=hcol[h], lw=1.4, ls="--")
            ax.plot(ns, R["oracle"][f], color=col, lw=2.6, marker="o", ms=4, zorder=5)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks(ns)
            ax.grid(True, alpha=0.22, lw=0.5)
            if r == 0:
                ax.set_title(f"{R['n_words']} words, DFA {R['n_dfa']}")
            if r == 1:
                ax.set_xlabel("letters of memory (current + n back)")
            if c == 0:
                ax.set_ylabel(f"{name} readout\n(chance-corr.)")
    fig.subplots_adjust(left=0.07, right=0.86, top=0.92, bottom=0.1, wspace=0.28, hspace=0.3)
    handles = [Line2D([0], [0], color="#D62728", lw=2.6, marker="o", label="best possible from\nn letters (DFA)"),
               Line2D([0], [0], color="#CC79A7", lw=2.6, marker="o", label="best possible from\nn letters (trie)")]
    handles += [Line2D([0], [0], color=hcol[h], lw=1.4, ls="--", label=f"network H={h}") for h in Hs]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.865, 0.5), frameon=False, fontsize=8.5)
    fig.savefig(OUT, dpi=180, bbox_inches="tight", pad_inches=0.15, pil_kwargs={"quality": 95})
    print("Saved", OUT)


if __name__ == "__main__":
    main()
