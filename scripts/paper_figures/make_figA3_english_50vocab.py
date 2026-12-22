"""Generate clean Figure 5 (v9) for the 50 mixed-length English vocabularies focused solely on Minimal DFA & dimensionality.

Row 1 (A-D): Learning steps vs DFA, val CE curves, word error curves, closed-loop PC variance spectra.
Row 2 (E):   Representative 100-step hidden-unit activity rasters from DFA 4 to DFA 49.
Row 3 (F-G): Minimal-DFA population cosine geometry (within, between -> near-orthogonal, delta cos)
             plus mean absolute unit correlation <|r|> vs DFA states across all 50 vocabularies.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
import generate_fig5_clean as g5  # noqa: E402

OUT_PATH = REPO / "paper" / "figures" / "figA3_english_50vocab.jpg"
COL_DFA = "#0072B2"


def main() -> None:
    runs = list(g5.vmd.iter_runs())
    g5.ensure_checkpoints(runs)

    records = []
    for r in runs:
        rid = f"r{int(r['run_id']):02d}"
        words = list(r["words"])
        npz = np.load(g5.CKPT_DIR / f"{rid}_seed1.npz", allow_pickle=True)
        n_dfa, hs_tf, labels = g5.teacher_forced_rollout(npz, words)
        cond_h, cond_labels = g5.condense_by_prefix(hs_tf, labels)
        within_cos, between_cos = g5.within_between_cosine(cond_h, cond_labels)

        hs_cl = g5.closed_loop_rollout(npz, n_steps=600, burn=100, seed=7)
        Xc = hs_cl - hs_cl.mean(axis=0, keepdims=True)
        _, sv, _ = np.linalg.svd(Xc, full_matrices=False)
        ev = sv ** 2
        evr = 100.0 * ev / np.sum(ev) if np.sum(ev) > 0 else np.zeros_like(ev)

        m_it = np.asarray(npz["metric_iterations"], dtype=float)
        m_val = np.asarray(npz["metric_val_ce"], dtype=float)
        m_err = np.asarray(npz["metric_word_error_frac"], dtype=float)
        hits = np.where(m_err <= 0.03)[0]
        stop_it = float(m_it[hits[0]]) if len(hits) else float(m_it[-1])

        records.append({
            "rid": rid, "dfa": n_dfa, "stop_it": stop_it,
            "m_it": m_it, "m_val": m_val, "m_err": m_err,
            "evr": evr[:20], "raster_h": hs_cl[:100],
            "unit_corr": g5.mean_abs_unit_corr(hs_cl),
            "within_dfa": within_cos["dfa"], "between_dfa": between_cos["dfa"],
        })

    records.sort(key=lambda d: d["dfa"])
    dfas = np.array([d["dfa"] for d in records], dtype=float)
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=float(dfas.min()), vmax=float(dfas.max()))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.linewidth": 0.9,
        "xtick.labelsize": 9.2, "ytick.labelsize": 9.2,
        "axes.labelsize": 10.0, "axes.spines.top": False, "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(15.4, 10.2), facecolor="white")
    gs_top = gridspec.GridSpec(1, 4, left=0.055, right=0.925, top=0.950, bottom=0.695, wspace=0.30)
    gs_mid = gridspec.GridSpec(1, 4, left=0.055, right=0.925, top=0.605, bottom=0.415, wspace=0.14)
    gs_bot = gridspec.GridSpec(1, 4, left=0.055, right=0.925, top=0.315, bottom=0.070, wspace=0.30)

    def add_letter(ax, ch):
        ax.text(-0.17, 1.07, ch, transform=ax.transAxes, fontsize=14.5, fontweight="bold", va="bottom", ha="left")

    # A: log10 iters to 3% err vs DFA
    axA = fig.add_subplot(gs_top[0, 0])
    log_it = np.log10(np.array([d["stop_it"] for d in records], dtype=float))
    axA.scatter(dfas, log_it, s=26, color="#555555", alpha=0.82, edgecolors="white", linewidths=0.35, zorder=3)
    xs_s, ys_s, r2_it = g5.fit_smooth_curve(dfas, log_it, kind="sigmoid")
    if xs_s is not None:
        axA.plot(xs_s, ys_s, color="#111111", lw=2.0, zorder=4)
    axA.text(0.06, 0.90, f"$R^2$ = {r2_it:.2f}", transform=axA.transAxes, fontsize=10.0)
    axA.set_xlabel("DFA states"); axA.set_ylabel("log10 iters to 3% err")
    axA.set_xlim(2, 52); axA.grid(True, alpha=0.25); add_letter(axA, "A")

    # B: val CE
    max_it = max(float(d["m_it"][-1]) for d in records) * 1.04
    axB = fig.add_subplot(gs_top[0, 1])
    for d in records:
        axB.plot(d["m_it"], d["m_val"], color=cmap(norm(d["dfa"])), lw=1.25, alpha=0.85)
    axB.set_xlabel("iteration"); axB.set_ylabel("val CE / char")
    axB.set_xlim(0, max_it); axB.set_ylim(0, 3.6); axB.grid(True, alpha=0.25); add_letter(axB, "B")

    # C: word error
    axC = fig.add_subplot(gs_top[0, 2])
    for d in records:
        axC.plot(d["m_it"], d["m_err"], color=cmap(norm(d["dfa"])), lw=1.25, alpha=0.85)
    axC.axhline(0.03, color="#333333", ls="--", lw=1.0, alpha=0.8)
    axC.set_xlabel("iteration"); axC.set_ylabel("word error")
    axC.set_xlim(0, max_it); axC.set_ylim(-0.02, 1.04); axC.grid(True, alpha=0.25); add_letter(axC, "C")

    # D: PC variance spectra
    axD = fig.add_subplot(gs_top[0, 3])
    pcs = np.arange(1, 21)
    for d in records:
        axD.plot(pcs, d["evr"], color=cmap(norm(d["dfa"])), lw=1.35, alpha=0.85)
    axD.set_xlabel("PC index"); axD.set_ylabel("% PC variance")
    axD.set_xlim(1, 20); axD.set_ylim(0, 54); axD.grid(True, alpha=0.25); add_letter(axD, "D")

    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([0.940, 0.695, 0.011, 0.255]))
    cb.set_label("DFA states", fontsize=9.8)

    # E: Representative rasters
    targets = [4, 15, 27, 49]
    raster_recs = [min(records, key=lambda d: abs(d["dfa"] - t)) for t in targets]
    posA = axA.get_position()
    fig.text(posA.x0 - 0.17 * posA.width, 0.618, "E", fontsize=14.5, fontweight="bold", va="bottom", ha="left")
    for col, d in enumerate(raster_recs):
        axE = fig.add_subplot(gs_mid[0, col])
        h = d["raster_h"]
        order = leaves_list(linkage(h.T, method="average", metric="euclidean"))
        axE.imshow(h[:, order].T, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        axE.set_xticks([]); axE.set_yticks([])
        for sp in axE.spines.values():
            sp.set_visible(False)
        axE.set_xlabel(f"DFA={d['dfa']}   $\\langle |r| \\rangle$={d['unit_corr']:.2f}", fontsize=10.2, labelpad=6)

    # Row 3 (F-G): Minimal DFA cosine geometry + unit decorrelation <|r|> (all linear fits)
    bot_specs = [
        ("F", "within-DFA cosine", np.array([d["within_dfa"] for d in records]), (0.50, 1.02)),
        (None, "between-DFA cosine", np.array([d["between_dfa"] for d in records]), (-0.42, 0.12)),
        (None, "Δ cosine (within − between)", np.array([d["within_dfa"] - d["between_dfa"] for d in records]), (0.50, 1.30)),
        ("G", "mean unit correlation $\\langle |r| \\rangle$", np.array([d["unit_corr"] for d in records]), (0.15, 0.67)),
    ]
    for col, (lbl, ylab, y, ylim) in enumerate(bot_specs):
        ax = fig.add_subplot(gs_bot[0, col])
        mask = np.isfinite(y)
        color = COL_DFA if col < 3 else "#333333"
        xm, ym = dfas[mask], y[mask]
        ax.scatter(xm, ym, s=28, color=color, alpha=0.82, edgecolors="white", linewidths=0.35, zorder=3)
        p1 = np.polyfit(xm, ym, 1)
        xg = np.linspace(float(xm.min()), float(xm.max()), 100)
        yhat = np.polyval(p1, xm)
        r2_lin = 1.0 - np.sum((ym - yhat) ** 2) / max(np.sum((ym - np.mean(ym)) ** 2), 1e-12)
        ax.plot(xg, np.polyval(p1, xg), color=color, lw=2.2, zorder=4)
        ty = 0.08 if col == 1 else 0.88
        tx = 0.56 if col == 1 else 0.56
        ax.text(tx, ty, f"$R^2$ = {r2_lin:.2f}", transform=ax.transAxes, fontsize=9.4,
                bbox=dict(facecolor="white", edgecolor="#DDD", alpha=0.85, boxstyle="round,pad=0.2"))
        if col == 1:
            ax.axhline(0.0, color="#666666", ls=":", lw=1.0)
        ax.set_xlabel("DFA states"); ax.set_ylabel(ylab)
        ax.set_xlim(2, 52); ax.set_ylim(ylim); ax.grid(True, alpha=0.25)
        if lbl:
            add_letter(ax, lbl)

    fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    print("Saved", OUT_PATH)


if __name__ == "__main__":
    main()
