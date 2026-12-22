"""Test figure: are DFA-state centroids orthogonal (evenly spread)? Top: final value vs DFA size, one line
per H. Bottom: over training, one median line per DFA size."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1]), str(HERE.parents[2])]
import plot_100x100_rich as P  # noqa: E402
from fig_overlap_check import report_overlaps  # noqa: E402

OUT = P.FIG_DIR / "fig_centroid_orthogonality.jpg"
SPEC = [("cos_sd", "Spread of state-centroid cosines", "SD of pairwise centroid cosines\n(0 = evenly spread)"),
        ("pr_norm", "Directions used by state centroids", "centroid PR / min(K−1, H)\n(1 = one direction per state)")]


def main():
    d = P.load(); A = P.arrays(d); runs = A["runs"]
    cg = json.loads((P.RICH / "centroid_geom.json").read_text(encoding="utf-8"))
    plt.rcParams.update(P.RC)
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), facecolor="white", layout="constrained")
    sn = lambda n: np.maximum(np.array(d["snap_steps"][:n]), 30)
    for c, (key, title, ylab) in enumerate(SPEC):
        y = np.array([cg[r["_key"]][key][-1] if r["_key"] in cg else np.nan for r in runs])
        ax = axs[0, c]; P.h_curves(ax, A, y, fig=fig, cbar=False)
        ax.set_ylabel(ylab); ax.set_title(title, fontsize=10.6, fontweight="bold"); P.label(ax, "AB"[c], x=-0.2)
        ax = axs[1, c]
        P.dfa_lines(ax, A, lambda r, k=key: cg.get(r["_key"], {}).get(k, []), sn)
        ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.set_xlabel("training iteration")
        ax.set_ylabel(ylab); ax.grid(True, alpha=0.22); P.label(ax, "CD"[c], x=-0.2)
    axs[0, 0].text(0.98, 0.98, "red dashed: DFA = H", transform=axs[0, 0].transAxes, ha="right", va="top",
                   fontsize=10.5, fontweight="bold", color=P.DIAG)
    from matplotlib.colors import LinearSegmentedColormap as LSC
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=P.H_NORM, cmap=LSC.from_list("g", [P.h_col(v) for v in np.linspace(0, 100, 64)])),
                      ax=list(axs[0]), fraction=0.03, pad=0.01); cb.set_label("hidden size H")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=P.DFA_NORM, cmap=LSC.from_list("b", [P.dfa_col(v) for v in np.linspace(0, 100, 64)])),
                      ax=list(axs[1]), fraction=0.03, pad=0.01); cb.set_label("minimal DFA states")
    report_overlaps(fig)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    print("Saved", OUT)


if __name__ == "__main__":
    main()
