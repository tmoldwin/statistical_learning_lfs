"""Supplementary weight-matrix / spectral figures from the rich 100x100 (DFA x H) sweep.

  fig_weights_dfa_h.jpg           final weights: metric curves vs DFA (coloured by H, DFA = H in red,
                                  DFA x H heatmap insets), spectra, example W_hh and eigenvalue clouds
  fig_weights_training_dfa_h.jpg  the same metrics over training (coloured by DFA size)

Needs experiments/sgd_2d_100x100_rich/weight_spectra.{json,npz} (compute_weight_spectra.py).
Usage: python scripts/h_sweep/plot_weight_spectra.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from plot_100x100_rich import (DIAG, FIG_DIR, RC, RICH, arrays, dfa_cbar, dfa_col, dfa_lines, h_curves,  # noqa: E402
                               heat_inset, label, load, make_grid, report_overlaps)

OUT_F = FIG_DIR / "fig_weights_dfa_h.jpg"
OUT_T = FIG_DIR / "fig_weights_training_dfa_h.jpg"

# (key, title, y label, heat cmap, log-y)
METRICS = [
    ("n_xh", "Input weight norm", r"$\|W_{xh}\|_F$", "cividis", False),
    ("n_hh", "Recurrent weight norm", r"$\|W_{hh}\|_F$", "cividis", False),
    ("rho", r"Spectral radius of $W_{hh}$", r"$\rho(W_{hh}) = \max_i |\lambda_i|$", "cividis", False),
    ("sv_pr", r"Effective rank of $W_{hh}$", r"singular-value PR  $(\sum\sigma^2)^2/\sum\sigma^4$", "cividis", False),
    ("tau", "Memory timescale of the dynamics", r"$\tau = -1/\lambda_1$ (characters; top Lyapunov exp.)", "cividis", False),
    ("n_slow", "Slow modes of the dynamics", r"# Lyapunov exponents $> \ln\frac{1}{2}$", "cividis", False),
]


# headroom so the DFA x H inset sits above the curves
YLIM_F = {"n_xh": (0, 52), "n_hh": (0, 27), "rho": (0.5, 5.6), "sv_pr": (0, 36), "tau": (0.5, 6.5),
          "n_slow": (-0.5, 19)}


def attach(d):
    wj = json.loads((RICH / "weight_spectra.json").read_text(encoding="utf-8"))
    for r in d["runs"]:
        r["W"] = wj.get(r["_key"])
    d["runs"] = [r for r in d["runs"] if r["W"] is not None]
    z = np.load(RICH / "weight_spectra.npz")
    d["spec"] = {k: i for i, k in enumerate(z["keys"].tolist())}
    d["eig"], d["sv"], d["lyap"] = z["eig"], z["sv"], z["lyap"]
    return d


def fin(r, k):
    v = r["W"][k][-1]
    return np.nan if v is None else float(v)


def find(d, dfa, H, rep=0):
    for r in d["runs"]:
        if r["dfa_n"] == dfa and r["H"] == H and r["rep"] == rep:
            return r
    return None


def spectra_panel(ax, d, A, which, H, ylab, title, lb):
    """Final spectrum (median over reps) per DFA size at one H, coloured by DFA."""
    arr = d[which]
    for dv in sorted(set(A["dfa"].astype(int))):
        rs = [r for r in A["runs"] if r["dfa_n"] == dv and r["H"] == H and r["iters_to_solve"] is not None]
        if len(rs) < 2:
            continue
        Y = np.array([np.abs(arr[d["spec"][r["_key"]], -1, :H]) if which != "lyap"
                      else arr[d["spec"][r["_key"]], -1, :H] for r in rs], float)
        ax.plot(np.arange(1, H + 1), np.nanmedian(Y, 0), color=dfa_col(dv), lw=1.3)
    ax.set_xlabel("index (sorted)"); ax.set_ylabel(ylab); ax.grid(True, alpha=0.22)
    ax.set_title(title, fontsize=10.6, fontweight="bold"); label(ax, lb, x=-0.2)


def fig_final(d, H_ex=48, dfa_ex=(8, 48, 96), H_spec=100):
    A = arrays(d)
    plt.rcParams.update(RC)
    fig = plt.figure(figsize=(17, 22), facecolor="white", layout="constrained")
    sf = fig.subfigures(4, 1, height_ratios=[1, 1, 1, 0.95], hspace=0.03)
    axs = list(sf[0].subplots(1, 3)) + list(sf[1].subplots(1, 3))
    for n, (ax, (k, title, ylab, cmap, logy)) in enumerate(zip(axs, METRICS)):
        y = np.array([fin(r, k) for r in A["runs"]])
        h_curves(ax, A, y, fig=sf[n // 3], cbar=(n % 3 == 2))
        if logy:
            ax.set_yscale("log")
        if k in YLIM_F:
            ax.set_ylim(*YLIM_F[k])
        ax.set_ylabel(ylab); ax.set_title(title, fontsize=10.6, fontweight="bold")
        G = make_grid(d, lambda r, k=k: fin(r, k))
        Gp = np.log10(G) if logy else G
        heat_inset(fig, ax, d, Gp, cmap, [0.06, 0.56, 0.36, 0.36],
                   fmt=("10^{:.1f}" if logy else ("{:.0f}" if np.nanmax(G) > 10 else "{:.2f}")))
        label(ax, "ABCDEF"[n], x=-0.2)
    axs[0].text(0.98, 0.04, "red dashed: DFA = H", transform=axs[0].transAxes, ha="right",
                color=DIAG, fontweight="bold", fontsize=10)

    # row 3: spectra at fixed H, coloured by DFA
    r3 = list(sf[2].subplots(1, 3))
    spectra_panel(r3[0], d, A, "sv", H_spec, r"singular value $\sigma_i(W_{hh})$",
                  f"Singular-value spectra of $W_{{hh}}$ (H = {H_spec})", "G")
    r3[0].set_xlim(1, 40)
    spectra_panel(r3[1], d, A, "eig", H_spec, r"$|\lambda_i(W_{hh})|$",
                  f"Eigenvalue moduli of $W_{{hh}}$ (H = {H_spec})", "H")
    r3[1].set_xlim(1, 40); r3[1].axhline(1, color="#888", ls=":", lw=1)
    spectra_panel(r3[2], d, A, "lyap", H_spec, r"Lyapunov exponent $\lambda_i$ (per character)",
                  f"Lyapunov spectra of the dynamics (H = {H_spec})", "I")
    r3[2].set_xlim(1, 40); r3[2].set_ylim(-3.3, 0.2); r3[2].axhline(np.log(0.5), color="#888", ls=":", lw=1)
    r3[2].text(39, np.log(0.5), r"$\ln\frac{1}{2}$", ha="right", va="bottom", color="#666", fontsize=9)
    dfa_cbar(sf[2], r3[2])

    # row 4: example W_hh (init + 3 DFA sizes at H_ex) with their eigenvalue clouds
    r4 = sf[3].subfigures(1, 4, wspace=0.02)
    exs = [("init", find(d, dfa_ex[1], H_ex), 0)] + [(f"DFA = {v}", find(d, v, H_ex), -1) for v in dfa_ex]
    wcache = {}
    for c, (name, r, si) in enumerate(exs):
        a_m, a_e = r4[c].subplots(2, 1, height_ratios=[1, 0.8])
        if r is None:
            a_m.axis("off"); a_e.axis("off"); continue
        bi, i = map(int, r["_key"].split(":"))
        if bi not in wcache:
            wcache[bi] = np.load(RICH / f"weights_bucket_{bi}.npz")["Whh"]
        W = wcache[bi][si, i, :H_ex, :H_ex].astype(float)
        u, s, vt = np.linalg.svd(W)
        o = np.argsort(u[:, 0])
        Wo = W[np.ix_(o, o)]; lim = np.percentile(np.abs(Wo), 99)
        a_m.imshow(Wo, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        a_m.set_xticks([]); a_m.set_yticks([])
        ttl = "Random init" if si == 0 else f"{name},  H = {H_ex}"
        a_m.set_title(ttl + f"\n(scale ±{lim:.2g})", fontsize=10.2, fontweight="bold")
        if c == 0:
            a_m.set_ylabel(r"$W_{hh}$ (units sorted by top singular vector)", fontsize=9)
            label(a_m, "J", x=-0.12, y=1.12)
        ev = d["eig"][d["spec"][r["_key"]], si, :H_ex]
        th = np.linspace(0, 2 * np.pi, 200)
        a_e.plot(np.cos(th), np.sin(th), color="#999", lw=0.9, ls=":")
        a_e.scatter(ev.real, ev.imag, s=12, color=dfa_col(r["dfa_n"]) if si else "#888", ec="none")
        R = max(1.15, np.nanmax(np.abs(ev)) * 1.1)
        a_e.set_xlim(-R, R); a_e.set_ylim(-R, R); a_e.set_aspect("equal")
        a_e.axhline(0, color="#ccc", lw=0.6); a_e.axvline(0, color="#ccc", lw=0.6)
        a_e.set_xlabel(r"Re $\lambda$", fontsize=9); a_e.set_ylabel(r"Im $\lambda$", fontsize=9)
        a_e.set_title(f"eigenvalues:  ρ = {np.nanmax(np.abs(ev)):.2f},  τ = {r['W']['tau'][si]:.1f} chars",
                      fontsize=9.2)
        if c == 0:
            label(a_e, "K", x=-0.42, y=1.12)

    report_overlaps(fig)
    fig.savefig(OUT_F, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig); print("Saved", OUT_F)


def fig_training(d):
    A = arrays(d)
    sn = np.maximum(np.array(d["snap_steps"], float), 30)
    plt.rcParams.update(RC)
    fig, axs = plt.subplots(2, 3, figsize=(17, 11), facecolor="white", layout="constrained")
    for n, (ax, (k, title, ylab, _, logy)) in enumerate(zip(axs.flat, METRICS)):
        dfa_lines(ax, A, lambda r, k=k: [np.nan if v is None else v for v in r["W"][k]], lambda m: sn[:m])
        ax.set_xscale("log"); ax.set_xlim(30, d["total_steps"])
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("training iteration"); ax.set_ylabel(ylab); ax.grid(True, alpha=0.22)
        ax.set_title(title, fontsize=10.6, fontweight="bold"); label(ax, "ABCDEF"[n], x=-0.2)
        if n % 3 == 2:
            dfa_cbar(fig, ax)
    report_overlaps(fig)
    fig.savefig(OUT_T, dpi=200, bbox_inches="tight", pad_inches=0.12, pil_kwargs={"quality": 95})
    plt.close(fig); print("Saved", OUT_T)


if __name__ == "__main__":
    data = attach(load())
    print(f"{len(data['runs'])} runs with weight spectra")
    fig_final(data)
    fig_training(data)
