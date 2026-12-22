"""DFA-state geometry over the 100x100 (DFA x H) sweep: mean-centred within-state cosine (prefixes of the
same state merging) and directions used by the state centroids (states collapsing, then spreading out).
Top: final value vs DFA size, one line per H (red dashed: DFA = H). Bottom: over training, median per DFA size.
Between-state cosine is not shown: after mean-centring it is fixed at about -1/(K-1)."""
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

OUT = P.FIG_DIR / "fig_cosine_within_between.jpg"


def main():
    d = P.load(); A = P.arrays(d); runs = A["runs"]
    cg = json.loads((P.RICH / "centroid_geom.json").read_text(encoding="utf-8"))
    get = {"cos_within": lambda r: [s_["cos_within"] for s_ in r["snaps"]],
           "pr_norm": lambda r: cg.get(r["_key"], {}).get("pr_norm", [])}
    SPEC = [("cos_within", "Prefixes merge within each DFA state",
             "mean-centred cosine, same DFA state" + chr(10) + "(different prefixes)", (0, 1.05)),
            ("pr_norm", "DFA states collapse, then spread out",
             "directions used by state centroids" + chr(10) + "(PR / min(K−1, H); 1 = one per state)", (0, 1.0))]
    plt.rcParams.update(P.RC)
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), facecolor="white", layout="constrained")
    sn = lambda n: np.maximum(np.array(d["snap_steps"][:n]), 30)
    for c, (key, title, ylab, yl) in enumerate(SPEC):
        y = np.array([(get[key](r) or [np.nan])[-1] for r in runs], float)
        ax = axs[0, c]; P.h_curves(ax, A, y, fig=fig, cbar=False)
        ax.set_ylim(*yl); ax.set_ylabel(ylab); ax.set_title(title, fontsize=10.6, fontweight="bold")
        P.label(ax, "AB"[c], x=-0.2)
        ax = axs[1, c]; P.dfa_lines(ax, A, get[key], sn)
        ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"]); ax.set_ylim(*yl); ax.set_xlabel("training iteration")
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
