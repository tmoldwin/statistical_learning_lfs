"""Generate compact 1x2 Corollary figure: on short 3-6 letter words (H=100), derived lexical features
(current char, start/end position, word identity) converge straight to the causal trie oracle (0.0)
once the fading trie echo reaches ceiling in full hidden space.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
OUT = REPO / "paper" / "figures" / "compare" / "fig_corollary_trie_readouts.jpg"
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(SCRATCH)]

import vocab_mixed_dfa as vmd  # noqa: E402
from trie_oracle import trie_oracles  # noqa: E402

FEATURES = ("dfa", "prefix", "char", "position", "position_from_end", "word")
LABELS = {
    "dfa": "minimal DFA state",
    "prefix": "prefix (trie state)",
    "char": "current char",
    "position": "position from beginning",
    "position_from_end": "position from end",
    "word": "word identity",
}
COLORS = {
    "dfa": "#0072B2",
    "prefix": "#332288",
    "char": "#E69F00",
    "position": "#009E73",
    "position_from_end": "#CC79A7",
    "word": "#D55E00",
}


def chance_corr(acc, ch):
    if not np.isfinite(acc) or not np.isfinite(ch) or ch >= 0.9999:
        return np.nan
    return (acc - ch) / (1.0 - ch)


def mean_sem(arr):
    n = np.maximum(np.sum(np.isfinite(arr), axis=0), 1)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(n)


def main() -> None:
    mp = json.loads((SCRATCH / "mixed_dfa_panels.json").read_text(encoding="utf-8"))
    pref_final = {d["rid"]: d for d in json.loads((SCRATCH / "prefix_decoding_50.json").read_text(encoding="utf-8"))["final"]}
    panels = sorted(mp["panels"], key=lambda p: p["n_dfa_states"])
    rid_words = {f"r{int(r['run_id']):02d}": list(r["words"]) for r in vmd.iter_runs()}
    rid_trie = {rid: trie_oracles(w) for rid, w in rid_words.items()}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.1), facecolor="white")
    ks = np.arange(1, 21)
    x_full = 23.6

    for ax, title, plist in [
        (axs[0], "DFA 4–29  (n = 25 vocabularies)", panels[:25]),
        (axs[1], "DFA 29–49  (n = 25 vocabularies)", panels[25:]),
    ]:
        ax.axhline(0.0, color="#333333", ls="--", lw=1.2, alpha=0.85, zorder=2)
        for f in FEATURES:
            col = COLORS[f]
            curves, fulls = [], []
            for p in plist:
                rid = "r" + p["task"].split("_r")[1][:2]
                if f == "prefix":
                    pf = pref_final.get(rid)
                    if not pf:
                        continue
                    vals = np.asarray(pf["by_k_cc"], dtype=float)[:20] - 1.0
                    if len(vals) == 20:
                        curves.append(vals)
                    fulls.append(float(pf["full_cc"]) - 1.0)
                else:
                    oc = rid_trie[rid][f]
                    fd = p["features"].get(f)
                    if not fd or "by_k" not in fd or not np.isfinite(oc):
                        continue
                    ch = float(fd["chance"])
                    vals = np.array([chance_corr(v, ch) - oc for v in np.asarray(fd["by_k"], float)[:20]])
                    if len(vals) == 20:
                        curves.append(vals)
                    fv = fd.get("full_hidden_cc", np.nan)
                    if fv is not None and np.isfinite(fv):
                        fulls.append(float(fv) - oc)
            if curves:
                ym, yse = mean_sem(np.asarray(curves, float))
                ax.fill_between(ks, ym - yse, ym + yse, color=col, alpha=0.16, zorder=3)
                ax.plot(ks, ym, color=col, lw=2.2, zorder=4)
                if fulls:
                    fm, fse = float(np.mean(fulls)), float(np.std(fulls) / np.sqrt(len(fulls)))
                    ax.plot([20, x_full], [ym[-1], fm], color=col, ls=":", lw=1.1, alpha=0.6, zorder=3)
                    ax.errorbar([x_full], [fm], yerr=[fse], fmt="*", markersize=9.5, color=col,
                                ecolor=col, elinewidth=1.0, capsize=2, markeredgecolor="white",
                                markeredgewidth=0.35, zorder=6)

        ax.axvline(21.8, color="#DDDDDD", lw=3.8, zorder=1)
        ax.text(21.8, -1.04, "//", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#555555", clip_on=False)
        ax.set_xticks([1, 5, 10, 15, 20, x_full])
        ax.set_xticklabels(["1", "5", "10", "15", "20", "100"])
        ax.set_xlim(1, 25.0); ax.set_ylim(-1.02, 0.10); ax.grid(True, alpha=0.24)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.set_xlabel("# top PCs  |  ★ = full hidden state (H = 100)")
    axs[0].set_ylabel("linear decoding − trie oracle\n(0.0 = causal trie ceiling)")

    handles = [Line2D([0], [0], color=COLORS[f], lw=2.2, label=LABELS[f]) for f in FEATURES] + [
        Line2D([0], [0], color="#333333", lw=1.2, ls="--", label="trie oracle (0.0)")
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.10), fontsize=8.8)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.90, bottom=0.22, wspace=0.22)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    print("Saved", OUT)


if __name__ == "__main__":
    main()
