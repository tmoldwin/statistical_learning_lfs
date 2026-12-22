"""Retrain all 50 mixed-length English vocabularies (H=100, seed 1) with pure vanilla SGD
(lr=0.01, dropout=0, l2=0, seq_len=20, steps=25000, early stop at <=3% word error for 3 evals),
then rebuild:
  - Figure 4: paper/figures/compare/fig_mixed_scaling_and_geom_v9.jpg
  - Supplementary S2: paper/figures/main/fig_weight_matrices_labeled.jpg
  - Supplementary S3: paper/figures/main/fig_weight_motifs_3x4.jpg
"""
from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import gaussian_kde

REPO = Path(__file__).resolve().parents[1]
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
OUT_DIR = REPO / "experiments" / "mixed_vocab_dfa_sgd"
OUT_S2 = REPO / "paper" / "figures" / "main" / "fig_weight_matrices_labeled.jpg"
OUT_S3 = REPO / "paper" / "figures" / "main" / "fig_weight_motifs_3x4.jpg"

sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(SCRATCH)]
import generate_fig5_clean as g5  # noqa: E402
from task import generate_sequence  # noqa: E402

LR = 0.01
STEPS = 25000
SEQ_LEN = 20
H = 100


def train_one(r: dict) -> str:
    rid = f"r{int(r['run_id']):02d}"
    words = list(r["words"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mp = OUT_DIR / f"{rid}_seed1.npz"
    if mp.exists():
        return f"cached {rid}"
    inp = OUT_DIR / f"{rid}_input.txt"
    inp.write_text(generate_sequence(words, 80000, seed=1), encoding="utf-8")

    code = f"""
import runpy, sys
sys.path.insert(0, {str(REPO)!r})
from experiment import TASKS
from task import REGIMES
REGIMES["mixed_{rid}"] = {words!r}
TASKS["t"] = {{
    "regime": "mixed_{rid}", "word_space": False, "chars": 80000,
    "steps": {STEPS}, "target_word_error_frac": 0.03, "early_stop_patience": 3,
    "min_checkpoint_iter": 100, "viz_length": 56, "hidden_size": {H},
    "sequence_length": {SEQ_LEN}, "eval_interval": 50, "eval_iterations": 20,
    "metric_rollout_len": 1000, "train_ratio": 0.9, "dropout": 0.0,
    "l2_lambda": 0.0, "learning_rate": {LR},
    "stall_patience_evals": 100, "stall_min_delta": 0.001, "stall_min_iter": 15000,
}}
sys.argv = [
    "min_char_rnn.py",
    "--input", {str(inp)!r},
    "--model", {str(mp)!r},
    "--hidden-size", "{H}",
    "--sequence-length", "{SEQ_LEN}",
    "--optimizer", "sgd",
    "--learning-rate", "{LR}",
    "--steps", "{STEPS}",
    "--exp", "t",
    "--seed", "1",
]
runpy.run_path({str(REPO / 'rnn' / 'min_char_rnn.py')!r}, run_name="__main__")
"""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Mixed50 {rid} failed:\n{res.stderr[-800:]}")
    z = np.load(mp, allow_pickle=True)
    err = z["metric_word_error_frac"]
    it = z["metric_iterations"]
    hits = np.where(err <= 0.03)[0]
    stop = int(it[hits[0]]) if len(hits) else int(it[-1])
    return f"trained {rid} (DFA={r.get('dfa_states','?')}, n={len(words)}): stop={stop}, err={100*err[-1]:.1f}%"


def plot_s2_s3(runs: list[dict]) -> None:
    """Rebuild Supplementary Figures S2 (weight matrices & densities) and S3 (12 weight/motif metrics)
    directly from the 50 vanilla SGD checkpoints."""
    from vocab_diagrams import build_minimized_vocabulary_automaton
    from scipy.sparse.csgraph import shortest_path

    recs = []
    for r in runs:
        rid = f"r{int(r['run_id']):02d}"
        words = list(r["words"])
        dfa_n = len(build_minimized_vocabulary_automaton(words).dfa.states)
        z = np.load(OUT_DIR / f"{rid}_seed1.npz", allow_pickle=True)
        Wxh = z["weights_input_to_hidden"].astype(float)
        Whh = z["weights_hidden_to_hidden"].astype(float)
        Why = z["weights_hidden_to_output"].astype(float)

        n_xh = float(np.linalg.norm(Wxh, "fro"))
        n_hh = float(np.linalg.norm(Whh, "fro"))
        n_hy = float(np.linalg.norm(Why, "fro"))
        ratio = n_xh / max(n_hh, 1e-12)

        axh = np.abs(Wxh).mean(axis=1)
        ahh = np.abs(Whh).mean(axis=1)
        in_drive = float(np.mean(axh / np.maximum(axh + ahh, 1e-12)))
        top1_mass = float(np.mean(np.max(np.abs(Wxh), axis=1) / np.maximum(np.sum(np.abs(Wxh), axis=1), 1e-12)))

        # Off-diagonal |Whh|
        A_abs = np.abs(Whh).copy()
        np.fill_diagonal(A_abs, 0.0)
        off = A_abs[~np.eye(H, dtype=bool)]
        # Mean threshold for edge density & shortest path
        A_mean = (A_abs >= np.mean(off)).astype(float)
        np.fill_diagonal(A_mean, 0.0)
        edge_dens = float(A_mean.sum() / (H * (H - 1)))
        A_undir = np.maximum(A_mean, A_mean.T)
        sp = shortest_path(A_undir, directed=False, unweighted=True)
        finite_sp = sp[np.isfinite(sp) & (sp > 0)]
        mean_sp = float(np.mean(finite_sp)) if len(finite_sp) else float("nan")

        # Density-matched top-25% quantile threshold (q=0.75) for dyads and triads
        thr_q = float(np.quantile(off, 0.75))
        M = (A_abs >= thr_q).astype(int)
        np.fill_diagonal(M, 0)
        # Dyads among connected pairs
        mut = int(np.sum((M == 1) & (M.T == 1)) // 2)
        asym = int(np.sum((M == 1) & (M.T == 0)))
        tot_d = max(mut + asym, 1)
        asym_frac = asym / tot_d
        mut_frac = mut / tot_d

        # 3-node motifs (asymmetric edges only or directed M):
        # Feedforward: i->j, j->k, i->k (distinct i,j,k) = trace(M @ M @ M.T)
        # 3-cycle: i->j, j->k, k->i (distinct i,j,k) = trace(M @ M @ M) / 3
        M2 = M @ M
        ff = float(np.sum(M2 * M))  # number of ordered (i,k) with i->j->k and i->k
        cyc = float(np.trace(M2 @ M)) / 3.0
        n_tri = H * (H - 1) * (H - 2) / 6.0
        ff_rate = ff / (6.0 * n_tri)
        cyc_rate = cyc / n_tri

        recs.append({
            "rid": rid, "dfa": dfa_n, "n_words": len(words),
            "Wxh": Wxh, "Whh": Whh,
            "n_xh": n_xh, "n_hh": n_hh, "n_hy": n_hy, "ratio": ratio,
            "in_drive": in_drive, "top1_mass": top1_mass,
            "edge_dens": edge_dens, "mean_sp": mean_sp,
            "asym": asym_frac, "mut": mut_frac, "ff": ff_rate, "cyc": cyc_rate,
        })
    recs.sort(key=lambda d: d["dfa"])

    # ---- Supplementary Figure S2: Clustered weight matrices + signed weight densities ----
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(13.6, 8.2), facecolor="white")
    gs = gridspec.GridSpec(3, 4, height_ratios=[1.0, 1.15, 1.05], left=0.06, right=0.92, top=0.93, bottom=0.08, wspace=0.26, hspace=0.40)

    # Pick init + 3 trained examples (DFA ~8, ~14, ~30)
    rng_init = np.random.default_rng(1)
    Wxh0 = rng_init.standard_normal((H, 10)) * 0.01
    Whh0 = rng_init.standard_normal((H, H)) * 0.01
    picks = [None]
    for target_dfa in (8, 13, 30):
        best = min(recs, key=lambda d: abs(d["dfa"] - target_dfa))
        picks.append(best)

    for col, rec in enumerate(picks):
        ax1 = fig.add_subplot(gs[0, col])
        ax2 = fig.add_subplot(gs[1, col])
        if rec is None:
            Wxh, Whh = Wxh0, Whh0
            title = "Random init"
            vm1, vm2 = 0.03, 0.03
        else:
            Wxh, Whh = rec["Wxh"], rec["Whh"]
            uo = leaves_list(linkage(Whh, method="average", metric="euclidean"))
            Wxh = Wxh[uo]
            Whh = Whh[uo][:, uo]
            title = f"DFA {rec['dfa']} ({rec['n_words']} words)"
            vm1 = float(np.percentile(np.abs(Wxh), 98))
            vm2 = float(np.percentile(np.abs(Whh), 98))
        ax1.imshow(Wxh.T, aspect="auto", cmap="RdBu_r", vmin=-vm1, vmax=vm1)
        ax1.set_title(title, fontsize=9.8, fontweight="bold")
        ax1.set_xticks([]); ax1.set_yticks([])
        if col == 0:
            ax1.set_ylabel(r"$W_{xh}^T$ (input)", fontsize=9.2)
            ax1.text(-0.22, 1.12, "A", transform=ax1.transAxes, fontsize=14.5, fontweight="bold")
        ax2.imshow(Whh, aspect="auto", cmap="RdBu_r", vmin=-vm2, vmax=vm2)
        ax2.set_xticks([]); ax2.set_yticks([])
        if col == 0:
            ax2.set_ylabel(r"$W_{hh}$ (recurrent)", fontsize=9.2)

    # Bottom row: Signed weight density curves for Wxh (left 2 cols) and Whh (right 2 cols)
    dfas = np.array([d["dfa"] for d in recs], dtype=float)
    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=float(dfas.min()), vmax=float(dfas.max()))

    axL = fig.add_subplot(gs[2, :2])
    axR = fig.add_subplot(gs[2, 2:])
    xg_xh = np.linspace(-1.2, 1.2, 160)
    xg_hh = np.linspace(-0.4, 0.4, 160)
    for rec in recs:
        c = cmap(norm(rec["dfa"]))
        kde_xh = gaussian_kde(rec["Wxh"].ravel())
        kde_hh = gaussian_kde(rec["Whh"].ravel())
        axL.plot(xg_xh, kde_xh(xg_xh), color=c, lw=1.1, alpha=0.8)
        axR.plot(xg_hh, kde_hh(xg_hh), color=c, lw=1.1, alpha=0.8)
    axL.set_xlabel(r"$W_{xh}$ weight value"); axL.set_ylabel("density"); axL.set_title(r"Signed $W_{xh}$ distributions", fontsize=9.8, fontweight="bold")
    axR.set_xlabel(r"$W_{hh}$ weight value"); axR.set_ylabel("density"); axR.set_title(r"Signed $W_{hh}$ distributions", fontsize=9.8, fontweight="bold")
    axL.grid(True, alpha=0.22); axR.grid(True, alpha=0.22)
    axL.text(-0.11, 1.08, "B", transform=axL.transAxes, fontsize=14.5, fontweight="bold")

    cax = fig.add_axes([0.935, 0.09, 0.013, 0.25])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("DFA states", fontsize=8.8)
    fig.savefig(OUT_S2, dpi=180, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_S2, flush=True)

    # ---- Supplementary Figure S3: 3x4 quantitative weight & digraph motif scaling ----
    fig, axs = plt.subplots(3, 4, figsize=(14.4, 9.6), facecolor="white")
    nws = np.array([d["n_words"] for d in recs], dtype=float)
    nw_norm = Normalize(vmin=float(nws.min()), vmax=float(nws.max()))

    specs = [
        ("n_xh", r"$\|W_{xh}\|_F$ (input norm)", "A"),
        ("n_hh", r"$\|W_{hh}\|_F$ (recurrent norm)", None),
        ("n_hy", r"$\|W_{\mathrm{out}}\|_F$ (readout norm)", None),
        ("ratio", r"$\|W_{xh}\|_F / \|W_{hh}\|_F$", None),
        ("in_drive", "mean input-drive fraction", "B"),
        ("top1_mass", r"$W_{xh}$ top-1 letter mass", None),
        ("edge_dens", "edge density (mean thr.)", None),
        ("mean_sp", "mean shortest path", None),
        ("asym", "asymmetric dyad frac. (q=0.75)", "C"),
        ("mut", "mutual dyad frac. (q=0.75)", None),
        ("ff", "feedforward triad rate", None),
        ("cyc", "3-cycle triad rate", None),
    ]
    print("\n=== Supplementary S3 SGD R^2 summary ===", flush=True)
    for idx, (key, ylabel, row_lbl) in enumerate(specs):
        ax = axs[idx // 4, idx % 4]
        ys = np.array([d[key] for d in recs], dtype=float)
        sc = ax.scatter(dfas, ys, c=nws, cmap="viridis", norm=nw_norm, s=28, alpha=0.88, edgecolors="white", lw=0.35)
        # Best simple smooth curve (linear vs log/poly2 monotonic trend)
        xs_s, ys_s, r2 = g5.fit_smooth_curve(dfas, ys, kind="sigmoid")
        # Also test linear R^2 and keep higher
        p1 = np.polyfit(dfas, ys, 1)
        yhat1 = np.polyval(p1, dfas)
        r2_lin = 1.0 - np.sum((ys - yhat1) ** 2) / max(np.sum((ys - np.mean(ys)) ** 2), 1e-12)
        if xs_s is not None and r2 > r2_lin + 0.02:
            ax.plot(xs_s, ys_s, color="#111", lw=1.9)
            r2_show = r2
        else:
            xg = np.linspace(dfas.min(), dfas.max(), 100)
            ax.plot(xg, np.polyval(p1, xg), color="#111", lw=1.9)
            r2_show = r2_lin
        print(f"  {key:10s}: {ys[0]:.3f} -> {ys[-1]:.3f} (R^2={r2_show:.2f})", flush=True)
        ax.text(0.06, 0.88, f"$R^2$ = {r2_show:.2f}", transform=ax.transAxes, fontsize=8.8,
                bbox=dict(facecolor="white", edgecolor="#DDD", alpha=0.85, boxstyle="round,pad=0.2"))
        ax.set_ylabel(ylabel, fontsize=8.8)
        if idx // 4 == 2:
            ax.set_xlabel("minimal DFA states", fontsize=9.0)
        ax.grid(True, alpha=0.22)
        if row_lbl:
            ax.text(-0.22, 1.08, row_lbl, transform=ax.transAxes, fontsize=14.0, fontweight="bold")

    fig.subplots_adjust(left=0.065, right=0.915, top=0.95, bottom=0.065, wspace=0.32, hspace=0.30)
    cax = fig.add_axes([0.93, 0.30, 0.013, 0.40])
    cb = fig.colorbar(ScalarMappable(norm=nw_norm, cmap="viridis"), cax=cax)
    cb.set_label("# words", fontsize=9.0)
    fig.savefig(OUT_S3, dpi=180, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_S3, flush=True)


if __name__ == "__main__":
    runs = list(g5.vmd.iter_runs())
    print(f"Training {len(runs)} mixed-length English vocabs with vanilla SGD (H=100, lr={LR})...", flush=True)
    with ThreadPoolExecutor(max_workers=12) as ex:
        done = 0
        for msg in ex.map(train_one, runs):
            done += 1
            if done % 10 == 0 or done == len(runs):
                print(f"  [{done}/{len(runs)}] {msg}", flush=True)

    # Point g5.CKPT_DIR to our new vanilla SGD checkpoints and rebuild Figure 4!
    import generate_fig5_clean_dfa as g5dfa
    g5.CKPT_DIR = OUT_DIR
    g5.ensure_checkpoints = lambda _runs: None
    print("Rebuilding Figure 4 (fig_mixed_scaling_and_geom_v9.jpg)...", flush=True)
    g5dfa.main()
    print("Rebuilding Supplementary Figures S2 & S3...", flush=True)
    plot_s2_s3(runs)
