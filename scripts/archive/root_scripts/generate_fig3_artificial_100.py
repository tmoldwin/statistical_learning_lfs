"""Generate multi-seed Figure 3 based on the 100 artificial prefix-free vocabularies
(4 distinct vocabularies per minimal DFA size 4..100, step 4; H = 100, vanilla SGD).

Trains all 100 models simultaneously in one GPU batch (~45s on RTX 5060), saves
all curves and geometry metrics to experiments/sgd_artificial_100_h100/summary.json,
and renders paper/figures/compare/fig_artificial_scaling_100.jpg:
  A: log10 iterations to <=3% word error vs. minimal DFA size (mean +- s.e.m., linear/log fit)
  B: Validation cross-entropy learning curves colored by DFA size
  C: Free-generation word-error learning curves colored by DFA size
  D: Closed-loop PCA variance spectra colored by DFA size
  E: Representative 100-step hidden-unit rasters (DFA = 8, 28, 60, 100)
  F: Single-timestep cosine alignment (within-DFA, between-DFA, Delta cos) vs. DFA size (linear fits)
  G: Mean absolute pairwise unit correlation <|r|> vs. DFA size (linear fit)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]

from run_2d_dfa_h_linear_gpu import (  # noqa: E402
    BURN,
    LR,
    T_BPTT,
    compute_word_accuracy,
    forward_hidden_jit,
    free_generate_gpu,
    train_chunk_jit,
)
from run_2d_100x100_linear_gpu import (  # noqa: E402
    OUT_JSON as PHASE_JSON,
    prepare_probe_meta_12,
)

OUT_ROOT = REPO / "experiments" / "sgd_artificial_100_h100"
OUT_JSON = OUT_ROOT / "summary.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_artificial_scaling_100.jpg"

H = 100
TOTAL_STEPS = 25000
EVAL_EVERY = 250
TARGET_ACC = 0.97
GEN_LEN = 800


def within_between_dfa_cosine(X: np.ndarray, y_dfa: np.ndarray, y_trie: np.ndarray, n_sub: int = 600) -> tuple[float, float, float]:
    """Single-timestep cosine similarity matching Figure 2E:
    within-DFA (distinct prefixes if available, else all same-DFA) vs. between-DFA.
    """
    X = X[:n_sub]
    qd = y_dfa[:n_sub]
    pt = y_trie[:n_sub]
    u = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    C = u @ u.T
    iu, ju = np.triu_indices(len(X), k=1)
    same_d = (qd[iu] == qd[ju])
    same_p = (pt[iu] == pt[ju])
    w_mask = same_d & (~same_p)
    if w_mask.sum() < 10:
        w_mask = same_d
    b_mask = ~same_d
    w_val = float(C[iu[w_mask], ju[w_mask]].mean()) if w_mask.sum() > 0 else float("nan")
    b_val = float(C[iu[b_mask], ju[b_mask]].mean()) if b_mask.sum() > 0 else float("nan")
    return w_val, b_val, float(w_val - b_val)


def mean_abs_unit_corr(X: np.ndarray) -> float:
    sd = X.std(axis=0)
    keep = sd > 1e-6
    if keep.sum() < 2:
        return float("nan")
    C = np.corrcoef(X[:, keep].T)
    iu, ju = np.triu_indices(C.shape[0], k=1)
    return float(np.mean(np.abs(C[iu, ju])))


def run_all() -> dict:
    phase = json.loads(PHASE_JSON.read_text(encoding="utf-8"))
    vocabs = phase["vocabs"]
    B = len(vocabs)
    meta_list, _ = prepare_probe_meta_12(vocabs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running {B} artificial vocabularies at H={H} on {device}...", flush=True)
    t0 = time.perf_counter()

    V_pad = max(len(v["chars"]) for v in vocabs)
    stream_len = TOTAL_STEPS * T_BPTT + 1
    streams_np = np.zeros((B, stream_len), dtype=np.int64)
    probe_max_len = max(len(m["seq_idx"]) for m in meta_list)
    probe_np = np.zeros((B, probe_max_len), dtype=np.int64)
    h_mask_np = np.ones((B, H), dtype=np.float32)
    v_mask_np = np.full((B, V_pad), -1e9, dtype=np.float32)

    for b, v in enumerate(vocabs):
        c2i = meta_list[b]["c2i"]
        rng_s = np.random.default_rng(40000 + b * 1000 + H)
        words_v = v["words"]
        min_len = min(len(w) for w in words_v)
        n_draw = (stream_len // max(min_len, 1)) + 32
        txt = "".join(words_v[i] for i in rng_s.integers(0, len(words_v), size=n_draw))
        streams_np[b] = [c2i[c] for c in txt[:stream_len]]
        seq_p = meta_list[b]["seq_idx"]
        probe_np[b, : len(seq_p)] = seq_p
        v_mask_np[b, : len(v["chars"])] = 0.0

    gen = torch.Generator(device="cpu").manual_seed(2026)
    Wxh_cpu = torch.randn((B, H, V_pad), generator=gen) * 0.01
    Whh_cpu = torch.randn((B, H, H), generator=gen) * 0.01
    Why_cpu = torch.randn((B, V_pad, H), generator=gen) * 0.01
    for b, v in enumerate(vocabs):
        V_b = len(v["chars"])
        Wxh_cpu[b, :, V_b:] = 0.0
        Why_cpu[b, V_b:, :] = 0.0

    eval_steps = list(range(0, TOTAL_STEPS + 1, EVAL_EVERY))
    ce_curves = np.zeros((B, len(eval_steps)), dtype=np.float32)
    err_curves = np.zeros((B, len(eval_steps)), dtype=np.float32)
    solved_at = np.full(B, np.nan, dtype=np.float32)
    seed_x = torch.tensor([meta_list[b]["c2i"][v["words"][0][0]] for b, v in enumerate(vocabs)],
                          device=device, dtype=torch.long)

    with torch.no_grad():
        Wxh = Wxh_cpu.to(device); Whh = Whh_cpu.to(device); Why = Why_cpu.to(device)
        bh = torch.zeros((B, H), device=device); by = torch.zeros((B, V_pad), device=device)
        h = torch.zeros((B, H), device=device)
        h_mask = torch.from_numpy(h_mask_np).to(device)
        v_mask = torch.from_numpy(v_mask_np).to(device)
        stream = torch.from_numpy(streams_np).to(device)
        probe_seq = torch.from_numpy(probe_np).to(device)

        for si, step in enumerate(eval_steps):
            if si > 0:
                h = train_chunk_jit(Wxh, Whh, Why, bh, by, h, h_mask, v_mask, stream, LR, step - EVAL_EVERY, EVAL_EVERY, T_BPTT)
            _, val_ce = forward_hidden_jit(Wxh, Whh, Why, bh, by, h_mask, v_mask, probe_seq, BURN)
            ce_curves[:, si] = val_ce.cpu().numpy()
            gen_ids = free_generate_gpu(Wxh, Whh, Why, bh, by, h_mask, v_mask, seed_x, GEN_LEN)
            for b, v in enumerate(vocabs):
                s_gen = "".join(v["chars"][idx] for idx in gen_ids[b])
                acc = compute_word_accuracy(s_gen, v["words"])
                err_curves[b, si] = 1.0 - acc
                if np.isnan(solved_at[b]) and acc >= TARGET_ACC:
                    solved_at[b] = float(step)
            if step % 5000 == 0:
                print(f"  step {step:5d}/{TOTAL_STEPS} solved={int(np.sum(~np.isnan(solved_at)))}/{B} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # Final hidden states for geometry, PCA, and rasters
        H_probe, _ = forward_hidden_jit(Wxh, Whh, Why, bh, by, h_mask, v_mask, probe_seq, BURN)
        H_probe_np = H_probe.cpu().numpy()

    runs = []
    rasters = {}
    raster_targets = {8, 28, 60, 100}
    for b, v in enumerate(vocabs):
        m = meta_list[b]
        L_out = len(m["y_dfa"])
        X = H_probe_np[b, :L_out, :]
        # PCA variance spectrum (top 25 PCs)
        Xc = X - X.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
        ev = np.clip(np.linalg.eigvalsh(cov)[::-1], 0.0, None)
        ev_pct = (100.0 * ev / max(float(ev.sum()), 1e-12))[:25]
        w_cos, b_cos, d_cos = within_between_dfa_cosine(X, m["y_dfa"], m["y_trie"])
        u_corr = mean_abs_unit_corr(X)
        runs.append({
            "vid": v["vid"],
            "dfa_n": v["dfa_n"],
            "trie_n": v["trie_n"],
            "n_words": v["n_words"],
            "rep": v["rep"],
            "iters_to_solve": None if np.isnan(solved_at[b]) else float(solved_at[b]),
            "ce_curve": ce_curves[b].tolist(),
            "err_curve": err_curves[b].tolist(),
            "ev_pct": ev_pct.tolist(),
            "within_dfa_cos": w_cos,
            "between_dfa_cos": b_cos,
            "delta_cos": d_cos,
            "mean_unit_corr": u_corr,
        })
        if v["dfa_n"] in raster_targets and v["rep"] == 0:
            # Order units by first PC loading for clean raster bands
            _, _, vt = np.linalg.svd(Xc[:300], full_matrices=False)
            order = np.argsort(vt[0])
            rasters[str(v["dfa_n"])] = {
                "mat": X[:100, order].T.tolist(),
                "corr": u_corr,
            }

    out = {"eval_steps": eval_steps, "runs": runs, "rasters": rasters}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out), encoding="utf-8")
    print(f"Saved {OUT_JSON} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out


def linear_fit_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    m = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[m], y[m]
    slope, intercept = np.polyfit(x, y, 1)
    yhat = slope * x + intercept
    r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)
    return float(slope), float(intercept), float(r2)


def plot_fig3(data: dict) -> None:
    runs = data["runs"]
    steps = np.array(data["eval_steps"], dtype=float)
    dfas = sorted(set(r["dfa_n"] for r in runs))
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=4, vmax=100)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.linewidth": 0.95,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(13.6, 8.8), facecolor="white")
    gs = gridspec.GridSpec(3, 4, height_ratios=[1.0, 0.72, 1.0], hspace=0.46, wspace=0.36,
                           left=0.06, right=0.94, top=0.94, bottom=0.07)

    # ---- A: log10 iters to solve vs DFA (mean +- sem across 4 vocabs) ----
    axA = fig.add_subplot(gs[0, 0])
    xs_d, ms_it, ses_it = [], [], []
    all_x_it, all_y_it = [], []
    for d in dfas:
        vals = [np.log10(r["iters_to_solve"]) for r in runs if r["dfa_n"] == d and r["iters_to_solve"]]
        if vals:
            xs_d.append(d); ms_it.append(np.mean(vals)); ses_it.append(np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
            all_x_it.extend([d] * len(vals)); all_y_it.extend(vals)
    all_x_it = np.array(all_x_it, float); all_y_it = np.array(all_y_it, float)
    # Log-linear fit: y = a * log10(x) + b
    lx = np.log10(all_x_it)
    a, b = np.polyfit(lx, all_y_it, 1)
    yhat = a * lx + b
    r2_it = 1.0 - float(np.sum((all_y_it - yhat) ** 2)) / float(np.sum((all_y_it - all_y_it.mean()) ** 2))
    xx = np.linspace(4, 100, 200)
    axA.plot(xx, a * np.log10(xx) + b, color="#222222", lw=1.8, zorder=3)
    axA.errorbar(xs_d, ms_it, yerr=ses_it, fmt="o", color="#2B5C8F", ms=4.2, elinewidth=1.1, capsize=2.0, zorder=4)
    axA.text(0.95, 0.08, f"$R^2$ = {r2_it:.2f}", transform=axA.transAxes, ha="right", va="bottom",
             fontsize=9.2, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#DDD", alpha=0.92))
    axA.set_xlabel("minimal DFA states", fontsize=10.0)
    axA.set_ylabel("$\log_{10}$ iters to $\leq$3% err", fontsize=10.0)
    axA.set_xlim(0, 105); axA.set_xticks([20, 40, 60, 80, 100]); axA.grid(True, alpha=0.22)
    axA.text(-0.20, 1.08, "A", transform=axA.transAxes, fontsize=14.5, fontweight="bold")

    # ---- B: Val CE learning curves (mean per DFA) ----
    axB = fig.add_subplot(gs[0, 1])
    for d in dfas:
        mat = np.array([r["ce_curve"] for r in runs if r["dfa_n"] == d])
        axB.plot(steps, mat.mean(axis=0), color=cmap(norm(d)), lw=1.15, alpha=0.88)
    axB.set_xlabel("iteration", fontsize=10.0)
    axB.set_ylabel("val CE / char", fontsize=10.0)
    axB.set_xlim(0, TOTAL_STEPS); axB.set_xticks([0, 10000, 20000]); axB.set_xticklabels(["0", "10k", "20k"])
    axB.set_ylim(0, 3.2); axB.grid(True, alpha=0.22)
    axB.text(-0.20, 1.08, "B", transform=axB.transAxes, fontsize=14.5, fontweight="bold")

    # ---- C: Word error learning curves (mean per DFA) ----
    axC = fig.add_subplot(gs[0, 2])
    for d in dfas:
        mat = np.array([r["err_curve"] for r in runs if r["dfa_n"] == d])
        axC.plot(steps, mat.mean(axis=0), color=cmap(norm(d)), lw=1.15, alpha=0.88)
    axC.set_xlabel("iteration", fontsize=10.0)
    axC.set_ylabel("word error", fontsize=10.0)
    axC.set_xlim(0, TOTAL_STEPS); axC.set_xticks([0, 10000, 20000]); axC.set_xticklabels(["0", "10k", "20k"])
    axC.set_ylim(-0.02, 1.05); axC.grid(True, alpha=0.22)
    axC.text(-0.20, 1.08, "C", transform=axC.transAxes, fontsize=14.5, fontweight="bold")

    # ---- D: PCA variance spectra (mean per DFA) + shared colorbar ----
    axD = fig.add_subplot(gs[0, 3])
    pcs = np.arange(1, 26)
    for d in dfas:
        mat = np.array([r["ev_pct"] for r in runs if r["dfa_n"] == d])
        axD.plot(pcs, mat.mean(axis=0), color=cmap(norm(d)), lw=1.2, alpha=0.88)
    axD.set_xlabel("PC index", fontsize=10.0)
    axD.set_ylabel("% PC variance", fontsize=10.0)
    axD.set_xlim(1, 25); axD.set_ylim(0, 55); axD.grid(True, alpha=0.22)
    posD = axD.get_position()
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, cax=fig.add_axes([posD.x1 + 0.010, posD.y0, 0.012, posD.height]))
    cb.set_label("DFA states", fontsize=9.5); cb.ax.tick_params(labelsize=8.5)
    axD.text(-0.20, 1.08, "D", transform=axD.transAxes, fontsize=14.5, fontweight="bold")

    # ---- E: 4 representative 100-step unit rasters ----
    r_dfas = [8, 28, 60, 100]
    for col, d in enumerate(r_dfas):
        axE = fig.add_subplot(gs[1, col])
        axE.spines["top"].set_visible(True); axE.spines["right"].set_visible(True)
        info = data["rasters"][str(d)]
        axE.imshow(np.array(info["mat"]), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        axE.set_xticks([]); axE.set_yticks([])
        axE.set_xlabel(f"DFA={d}  ⟨|r|⟩={info['corr']:.2f}", fontsize=9.6, fontweight="bold", labelpad=4)
        if col == 0:
            axE.set_ylabel("100 units", fontsize=9.8)
            axE.text(-0.20, 1.12, "E", transform=axE.transAxes, fontsize=14.5, fontweight="bold")

    # ---- F (3 panels) + G (1 panel): Linear fits of within-DFA, between-DFA, Delta cos, <|r|> ----
    bottom_specs = [
        (0, "F", "within_dfa_cos", "within-DFA cosine", (0.25, 1.05), "lower left"),
        (1, None, "between_dfa_cos", "between-DFA cosine", (-0.30, 0.15), "lower right"),
        (2, None, "delta_cos", "Δ cosine (within − between)", (0.25, 1.15), "lower left"),
        (3, "G", "mean_unit_corr", "mean unit correlation ⟨|r|⟩", (0.05, 0.58), "upper right"),
    ]
    for col, lbl, key, ylabel, ylim, box_loc in bottom_specs:
        ax = fig.add_subplot(gs[2, col])
        xs_m, ms, ses = [], [], []
        all_x, all_y = [], []
        for d in dfas:
            vals = [r[key] for r in runs if r["dfa_n"] == d and r[key] is not None and not np.isnan(r[key])]
            if vals:
                xs_m.append(d); ms.append(np.mean(vals)); ses.append(np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
                all_x.extend([d] * len(vals)); all_y.extend(vals)
        all_x = np.array(all_x, float); all_y = np.array(all_y, float)
        sl, ic, r2 = linear_fit_r2(all_x, all_y)
        ax.scatter(all_x, all_y, s=12, color="#6BAED6", alpha=0.45, edgecolors="none", zorder=2)
        ax.errorbar(xs_m, ms, yerr=ses, fmt="o", color="#1F5A96", ms=4.0, elinewidth=1.0, capsize=1.8, zorder=4)
        ax.plot(xx, sl * xx + ic, color="#111111", lw=1.7, zorder=5)
        tx, ty, ha, va = {
            "lower left":  (0.05, 0.08, "left", "bottom"),
            "lower right": (0.95, 0.08, "right", "bottom"),
            "upper right": (0.95, 0.92, "right", "top"),
        }[box_loc]
        ax.text(tx, ty, f"$R^2$ = {r2:.2f}", transform=ax.transAxes, ha=ha, va=va,
                fontsize=9.2, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#DDD", alpha=0.92))
        ax.set_xlabel("minimal DFA states", fontsize=10.0)
        ax.set_ylabel(ylabel, fontsize=10.0)
        ax.set_xlim(0, 105); ax.set_xticks([20, 40, 60, 80, 100]); ax.set_ylim(ylim)
        ax.grid(True, alpha=0.22)
        if lbl:
            ax.text(-0.20, 1.08, lbl, transform=ax.transAxes, fontsize=14.5, fontweight="bold")

    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        data = run_all()
    plot_fig3(data)


if __name__ == "__main__":
    main()
