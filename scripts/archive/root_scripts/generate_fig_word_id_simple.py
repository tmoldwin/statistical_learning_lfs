"""Dead-simple 1x2 figure telling the word-identity story in 3 seconds:
  A: Shared endings (DFA 13: fight/light/night/right, ...) -- word ID decays across the shared ending
  B: Unique endings (DFA 49: apple, brick, cloud, ...)     -- word ID stays 1.0 until word end, then drops
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "experiments" / "sgd_multi_dfa_decay" / "word_id_by_pos.json"
OUT = REPO / "paper" / "figures" / "compare" / "fig_word_id_simple_1x2.jpg"

POS_KEYS = ("1", "2", "3", "4", "5", "+1")
XLABELS = ["1", "2", "3", "4", "5\n(end)", "next\nword"]


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    oracles = data["oracles"]
    runs = data["runs"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.4,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.35), facecolor="white", sharey=True)
    xpos = np.arange(len(POS_KEYS))

    panels = [
        ("A", "dfa13_trie60", "Shared endings (e.g., fight / light / night / right)\nMinimal DFA = 13"),
        ("B", "dfa49_trie60", "Unique endings (e.g., apple, brick, cloud, ...)\nMinimal DFA = 49"),
    ]

    for col, (lbl, vname, title) in enumerate(panels):
        ax = axs[col]
        y_trie = [oracles[vname]["trie"][k] for k in POS_KEYS]
        y_dfa = [oracles[vname]["dfa"][k] for k in POS_KEYS]
        ax.plot(xpos, y_trie, color="#CC79A7", ls="--", lw=2.3, marker="x", ms=6.2,
                label="Trie / lexical oracle", zorder=5)
        ax.plot(xpos, y_dfa, color="#D62728", ls=":", lw=2.5, marker="+", ms=7.2,
                label="Minimal DFA oracle", zorder=5)

        for H, col_h, mk, name in [
            (128, "#08306b", "D", "Ample RNN (H = 128)"),
            (16, "#2171b5", "s", "Tight RNN (H = 16)"),
            (8, "#6baed6", "o", "Very tight RNN (H = 8)"),
        ]:
            rr = [r for r in runs if r["vname"] == vname and r["H"] == H]
            arr = np.array([[r["by_pos"][k] for k in POS_KEYS] for r in rr], dtype=float)
            m, se = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(len(arr))
            ax.errorbar(xpos, m, yerr=se, color=col_h, marker=mk, ms=5.8, lw=2.2, capsize=2.8,
                        label=name, zorder=3)

        ax.axvline(4.5, color="#888", ls="-.", lw=1.0, alpha=0.55)
        ax.set_xticks(xpos); ax.set_xticklabels(XLABELS)
        ax.set_ylim(-0.04, 1.07); ax.grid(True, alpha=0.22)
        ax.set_xlabel("position in 5-letter word")
        if col == 0:
            ax.set_ylabel("word-identity decoding\n(chance-corrected)")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.text(-0.12, 1.07, lbl, transform=ax.transAxes, fontsize=14.5, fontweight="bold")

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.5,
               frameon=True, facecolor="white", edgecolor="#DDD", bbox_to_anchor=(0.52, 1.02))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.79, bottom=0.17, wspace=0.14)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
