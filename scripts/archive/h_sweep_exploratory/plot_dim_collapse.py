"""Standalone check: dimensionality is capped by min(H, DFA).
A d90 heatmap over (H, DFA) | d90 vs H, one line per DFA | collapse d90/DFA vs H/DFA | same collapse for PR."""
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

OUT = P.FIG_DIR / "fig_dim_collapse.jpg"


def lines(ax, A, y, xf, yf, fig, cbar):
    for dv in sorted(set(A["dfa"].astype(int))):
        m = A["solved"] & (A["dfa"] == dv) & np.isfinite(y)
        hs = np.array(sorted(set(A["H"][m])))
        if len(hs) < 2:
            continue
        mu = np.array([np.median(y[m & (A["H"] == h)]) for h in hs])
        ax.plot(xf(hs, dv), yf(mu, dv), color=P.dfa_col(dv), lw=1.4, alpha=0.9)
    if cbar:
        sm = plt.cm.ScalarMappable(norm=P.DFA_NORM, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "b", [P.dfa_col(v) for v in np.linspace(0, 100, 64)]))
        cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("minimal DFA states", fontsize=9); cb.ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.22)


def main():
    d = P.load(); A = P.arrays(d); runs = A["runs"]
    d90 = np.array([P.F(r, "d90") for r in runs]); pr = np.array([P.F(r, "pr") for r in runs])
    plt.rcParams.update(P.RC)
    fig, axs = plt.subplots(2, 3, figsize=(18, 10.5), facecolor="white", layout="constrained")
    for row, (y, key, name, lbs) in enumerate(((d90, "d90", "d90 (PCs for 90% variance)", "ABC"),
                                               (pr, "pr", "participation ratio (PR)", "DEF"))):
        P.heat(fig, axs[row, 0], d, P.make_grid(d, lambda r, k=key: P.F(r, k)), "cividis", None, None, name, lbs[0])
        ax = axs[row, 1]
        lines(ax, A, y, lambda h, dv: h, lambda v, dv: v, fig, True)
        for dv in sorted(set(A["dfa"].astype(int))):
            m = A["solved"] & (A["dfa"] == dv) & (A["H"] == dv)
            if m.any():
                ax.plot([dv], [np.median(y[m])], "o", color=P.DIAG, ms=3.4, mec="none", zorder=5)
        ax.set_xlabel("hidden size H"); ax.set_ylabel(key if key == "d90" else "PR")
        ax.set_title("raw (red dot: H = DFA)", fontsize=10); P.label(ax, lbs[1], x=-0.2)
        ax = axs[row, 2]
        lines(ax, A, y, lambda h, dv: h / dv, lambda v, dv: v / dv, fig, True)
        ax.set_xscale("log"); ax.axvline(1, color=P.DIAG, ls="--", lw=1.5)
        ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "5", "10"])
        ax.set_xlabel("H / DFA  (spare capacity)"); ax.set_ylabel(("d90" if key == "d90" else "PR") + " / DFA")
        ax.set_title("rescaled by DFA size", fontsize=10); P.label(ax, lbs[2], x=-0.2)
    report_overlaps(fig)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    print("Saved", OUT)


if __name__ == "__main__":
    main()
