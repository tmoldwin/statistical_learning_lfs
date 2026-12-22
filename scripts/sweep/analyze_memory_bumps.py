"""Mechanistic analysis of the two memory bumps (iter 1-10 and iter 50-1000) during RNN learning.

For r15 (8 words, DFA 22) and r31 (16 words, DFA 32) at H in {16, 100} across all 3 seeds,
measures at ~32 dense log-spaced weight snapshots (including exact iters 0, 1, 2, 3, 4, 5, 7, 10...):
  1. Weight & dynamical geometry: ||Wxh||_F, ||Whh||_F, ||Why||_F, rho(Whh), sigma_max(Whh),
     mean |h|, mean (1 - h^2) (non-saturation), effective Jacobian norm sigma_max(diag(1-h^2) Whh),
     empirical perturbation survival ||dh_{t+k}|| / ||dh_t|| (k = 1, 3, 5), and effective dimension (PR).
  2. Memory decomposition:
     - Standard k-back letter decoding (k = 0, 2, 4, 6, 8), DFA state, and trie state.
     - Within-word vs. across-boundary letter decoding (for k = 2, 3: same word vs. previous word!).
     - Previous-word identity decoding (decoded from positions inside the current word).
     - Word-boundary accept-hub collapse (mean cosine between distinct completed words at word end).
"""
from __future__ import annotations

import json
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
ROOT = REPO / "experiments" / "h_sweep_snap_ns"
OUT_JSON = ROOT / "memory_bumps_analysis.json"
OUT_FIG_DYN = REPO / "paper/figures/compare/fig_memory_bumps_dynamics.jpg"
OUT_FIG_RESET = REPO / "paper/figures/compare/fig_memory_bumps_boundary_reset.jpg"
sys.path[:0] = [str(REPO), str(SCRATCH), str(REPO / "scripts")]

import vocab_mixed_dfa as vmd  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from trie_oracle import sample_labels  # noqa: E402

N_STEPS, BURN = 2000, 100
RIDS = (15, 31)
HS = (16, 100)
SEEDS = (1, 2, 3)


def unpack_all(vec, H, V):
    Wxh = vec[: H * V].reshape(H, V).astype(np.float64)
    rest = vec[H * V:].reshape(H, H + V)
    Whh = rest[:, :H].T.astype(np.float64)
    Why = rest[:, H:].T.astype(np.float64)
    return Wxh, Whh, Why


def cv_cc(X: np.ndarray, y) -> float:
    y = np.asarray(y, dtype=str)
    cnt = Counter(y)
    keep = np.array([cnt[v] >= 5 for v in y])
    if keep.sum() < 20:
        return float("nan")
    X, y = X[keep], y[keep]
    classes = sorted(set(y))
    if len(classes) < 2:
        return float("nan")
    yi = np.searchsorted(classes, y)
    n_sp = min(5, min(Counter(yi).values()))
    if n_sp < 2:
        return float("nan")
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=250, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def empirical_perturbation_survival(Wxh, Whh, bh, xi, hs, lags=(1, 3, 5), n_probes=80):
    """Inject tiny random unit-norm perturbation dh0 at n_probes timesteps and measure ||dh_{t+k}|| / ||dh_0||."""
    rng = np.random.default_rng(123)
    H = len(bh)
    max_lag = max(lags)
    starts = np.linspace(BURN, len(xi) - max_lag - 2, n_probes, dtype=int)
    eps = 1e-4
    ratios = {k: [] for k in lags}
    for t0 in starts:
        d = rng.normal(size=H)
        d = d / (np.linalg.norm(d) + 1e-12) * eps
        hp = hs[t0] + d
        for k in range(1, max_lag + 1):
            hp = np.tanh(Wxh[:, xi[t0 + k]] + Whh @ hp + bh)
            if k in ratios:
                ratios[k].append(float(np.linalg.norm(hp - hs[t0 + k]) / eps))
    return {k: float(np.median(v)) for k, v in ratios.items()}


def accept_hub_cosine(X: np.ndarray, words_at_t: np.ndarray, is_end: np.ndarray) -> float:
    """Mean cosine similarity between DIFFERENT completed words at word end (measures accept-hub collapse)."""
    Xe = X[is_end]
    we = words_at_t[is_end]
    uniq = sorted(set(we))
    if len(uniq) < 2:
        return float("nan")
    means = np.array([Xe[we == w].mean(axis=0) for w in uniq])
    U = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
    sim = U @ U.T
    iu, ju = np.triu_indices(len(uniq), k=1)
    return float(np.mean(sim[iu, ju]))


def build_stream_with_word_meta(words: list[str], n_steps: int, burn: int, seed: int = 42):
    """Exact same RNG draw as sample_labels, additionally returning word_idx, pos_in_word, prev_word."""
    dfa = build_minimized_vocabulary_automaton(words)
    lab = sample_labels(words, n_steps + burn, 0, seed, dfa)
    # Reconstruct exact word boundaries using the same rng draw
    rng = np.random.default_rng(seed)
    w_id, pos_in_w, is_end, cur_w, prev_w = [], [], [], [], []
    wi = 0
    last_w = ""
    while len(w_id) < n_steps + burn:
        w = words[int(rng.integers(0, len(words)))]
        L = len(w)
        for i in range(L):
            w_id.append(wi)
            pos_in_w.append(i)
            is_end.append(i == L - 1)
            cur_w.append(w)
            prev_w.append(last_w)
        last_w = w
        wi += 1
    N = n_steps + burn
    assert "".join(lab["char"]) == "".join(cur_w[t][pos_in_w[t]] for t in range(N))
    return lab, np.array(w_id[:N]), np.array(pos_in_w[:N]), np.array(is_end[:N]), np.array(cur_w[:N]), np.array(prev_w[:N])


def pick_snapshot_indices(it_all: np.ndarray) -> list[int]:
    early = [0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30]
    tmax = int(it_all[-1])
    later = list(np.unique(np.round(np.geomspace(35, max(tmax, 36), 22)).astype(int)))
    targets = sorted(set(early + later))
    return sorted({int(np.argmin(np.abs(it_all - t))) for t in targets})


def analyze_run(job):
    rid, H, seed = job
    path = ROOT / f"r{rid:02d}_h{H}" / f"model_seed{seed}.npz"
    z = np.load(path, allow_pickle=True)
    words = vmd.words_for_run(rid)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)

    lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(words, N_STEPS, BURN, seed=42)
    seq = lab["char"]
    xi = np.array([c2i[c] for c in seq])

    T = np.arange(BURN, len(seq))
    dfa_y = np.array([str(v) for v in lab["dfa"][BURN:]])
    pre_y = np.array([str(v) for v in lab["prefix"][BURN:]])
    prev_w_T = prev_w[T]
    cur_w_T = cur_w[T]
    is_end_T = is_end[T]

    # Precompute k-back targets and same-word vs cross-boundary masks
    k_targets = {k: np.array([seq[t - k] for t in T]) for k in (0, 1, 2, 3, 4, 6, 8)}
    same_word_mask = {k: (w_id[T] == w_id[T - k]) for k in (2, 3)}
    # For cross-boundary vs within-word at k=2,3: also track previous-word identity at pos 0, 1, 2
    it_all = np.asarray(z["weight_snap_iterations"])
    pick = pick_snapshot_indices(it_all)

    rows = []
    for j in pick:
        Wxh, Whh, Why = unpack_all(z["weight_snap_outgoing"][j], H, V)
        bh = z["weight_snap_bias_hidden"][j].reshape(-1).astype(np.float64)

        h = np.zeros(H)
        hs = np.empty((len(xi), H))
        for t, c in enumerate(xi):
            h = np.tanh(Wxh[:, c] + Whh @ h + bh)
            hs[t] = h
        X = hs[T]

        # 1. Weight & spectral properties
        n_xh = float(np.linalg.norm(Wxh, "fro"))
        n_hh = float(np.linalg.norm(Whh, "fro"))
        n_hy = float(np.linalg.norm(Why, "fro"))
        rho_hh = float(np.max(np.abs(np.linalg.eigvals(Whh))))
        smax_hh = float(np.linalg.svd(Whh, compute_uv=False)[0])

        # 2. Saturation & effective Jacobian gain
        mean_abs_h = float(np.mean(np.abs(X)))
        deriv = 1.0 - X ** 2
        mean_deriv = float(np.mean(deriv))
        # Sample 100 timesteps for mean spectral norm of J_t = diag(1 - h_t^2) Whh
        j_norms = [float(np.linalg.svd(deriv[idx][:, None] * Whh, compute_uv=False)[0]) for idx in range(0, len(X), 20)]
        eff_jac = float(np.mean(j_norms))
        pert = empirical_perturbation_survival(Wxh, Whh, bh, xi, hs, lags=(1, 3, 5), n_probes=60)

        # Effective dimension (PR)
        Xc = X - X.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(Xc, compute_uv=False)
        ev = sv ** 2
        pr = float((ev.sum() ** 2) / np.maximum((ev ** 2).sum(), 1e-12))

        # 3. Decodings & boundary reset
        acc_dfa = cv_cc(X, dfa_y)
        acc_trie = cv_cc(X, pre_y)
        acc_k = {str(k): cv_cc(X, k_targets[k]) for k in (0, 2, 4, 6, 8)}
        acc_k2_in = cv_cc(X[same_word_mask[2]], k_targets[2][same_word_mask[2]])
        acc_k2_out = cv_cc(X[~same_word_mask[2]], k_targets[2][~same_word_mask[2]])
        acc_k3_in = cv_cc(X[same_word_mask[3]], k_targets[3][same_word_mask[3]])
        acc_k3_out = cv_cc(X[~same_word_mask[3]], k_targets[3][~same_word_mask[3]])
        acc_prev_word = cv_cc(X, prev_w_T)
        hub_cos = accept_hub_cosine(X, cur_w_T, is_end_T)

        rows.append({
            "iter": int(it_all[j]),
            "n_xh": n_xh, "n_hh": n_hh, "n_hy": n_hy,
            "xh_hh_ratio": n_xh / max(n_hh, 1e-12),
            "rho_hh": rho_hh, "smax_hh": smax_hh,
            "mean_abs_h": mean_abs_h, "mean_deriv": mean_deriv,
            "eff_jac": eff_jac,
            "pert_1": pert[1], "pert_3": pert[3], "pert_5": pert[5],
            "pr": pr,
            "dfa": acc_dfa, "trie": acc_trie, "k": acc_k,
            "k2_in": acc_k2_in, "k2_out": acc_k2_out,
            "k3_in": acc_k3_in, "k3_out": acc_k3_out,
            "prev_word": acc_prev_word,
            "hub_cos": hub_cos,
        })

    return {
        "rid": rid, "H": H, "seed": seed,
        "metric_iters": [int(v) for v in z["metric_iterations"]],
        "word_acc": [float(1.0 - v) for v in z["metric_word_error_frac"]],
        "val_ce": [float(v) for v in z["metric_val_ce"]],
        "rows": rows,
    }


def plot_figures(res: list[dict]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2,
                         "axes.spines.top": False, "axes.spines.right": False})

    def interp_mean(runs, key_fn, grid):
        cs = []
        for r in runs:
            xs = np.array([q["iter"] for q in r["rows"]], float)
            ys = np.array([key_fn(q) for q in r["rows"]], float)
            cs.append(np.interp(grid, xs, ys, left=ys[0], right=ys[-1]))
        arr = np.array(cs, float)
        return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0) / np.sqrt(len(arr))

    # ==================== FIGURE A: Dynamical explanation of both bumps (r15: H=16 vs H=100) ====================
    fig, axs = plt.subplots(4, 2, figsize=(12.0, 12.2), facecolor="white", sharex="col")
    r15 = [d for d in res if d["rid"] == 15]
    tmax = max(max(d["metric_iters"]) for d in r15)
    grid = np.unique(np.concatenate([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0], np.geomspace(11, tmax, 140)]))

    for col, H in enumerate((16, 100)):
        rr = [d for d in r15 if d["H"] == H]

        # Row 0: Memory bumps (k=2, 4, 6, 8 back + DFA + word acc + inverted CE)
        ax = axs[0, col]
        for k, col_k in ((2, "#2ca02c"), (4, "#1f77b4"), (6, "#5e3c99"), (8, "#332288")):
            m, _ = interp_mean(rr, lambda q, k=str(k): q["k"][k], grid)
            ax.plot(grid, m, color=col_k, lw=1.6, label=f"{k} back")
        md, _ = interp_mean(rr, lambda q: q["dfa"], grid)
        ax.plot(grid, md, color="#D62728", lw=2.3, label="DFA")
        mw = np.mean([np.interp(grid, r["metric_iters"], r["word_acc"], left=r["word_acc"][0], right=r["word_acc"][-1]) for r in rr], axis=0)
        ax.plot(grid, mw, color="black", ls="--", lw=1.4, label="word acc")
        ax.set_title(f"8-word English vocab (DFA 22), H = {H}", fontsize=10.5, fontweight="bold")
        ax.set_ylim(-0.02, 1.05); ax.grid(True, alpha=0.22)
        if col == 0:
            ax.set_ylabel("decoding / word acc.")
            ax.legend(ncol=2, fontsize=7.6, frameon=True, facecolor="white", edgecolor="#DDD", loc="upper left")

        # Row 1: Dynamical perturbation survival ||dh_{t+k}|| / ||dh_t|| (k = 1, 3, 5)
        ax = axs[1, col]
        for k, col_p, lbl in ((1, "#ff7f0e", "1 step"), (3, "#d62728", "3 steps"), (5, "#7f0000", "5 steps")):
            m, se = interp_mean(rr, lambda q, k=k: q[f"pert_{k}"], grid)
            ax.plot(grid, m, color=col_p, lw=2.1, label=lbl)
            ax.fill_between(grid, np.maximum(m - se, 1e-4), m + se, color=col_p, alpha=0.14, lw=0)
        ax.axhline(1.0, color="#666", ls=":", lw=0.9)
        ax.set_yscale("log"); ax.set_ylim(1e-3, 3.0); ax.grid(True, alpha=0.22)
        if col == 0:
            ax.set_ylabel("perturbation survival\n||δh(t+k)|| / ||δh(t)||")
            ax.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDD", loc="lower right")

        # Row 2: Weight spectral norm vs. tanh saturation & effective Jacobian gain
        ax = axs[2, col]
        m_rho, _ = interp_mean(rr, lambda q: q["rho_hh"], grid)
        m_ej, _ = interp_mean(rr, lambda q: q["eff_jac"], grid)
        m_sat, _ = interp_mean(rr, lambda q: q["mean_deriv"], grid)
        ax.plot(grid, m_rho, color="#1f77b4", lw=2.0, label=r"spectral radius $\rho(W_{hh})$")
        ax.plot(grid, m_ej, color="#d62728", lw=2.2, label=r"eff. Jacobian $\sigma_{\max}((1-h^2)W_{hh})$")
        ax.plot(grid, m_sat, color="#2ca02c", lw=2.0, ls="--", label=r"mean slope $1 - h^2$ (unsat.)")
        ax.axhline(1.0, color="#666", ls=":", lw=0.9)
        ymax_2 = max(2.2, float(np.nanmax(m_rho)) * 1.12, float(np.nanmax(m_ej)) * 1.12)
        ax.set_ylim(0.0, ymax_2); ax.grid(True, alpha=0.22)
        if col == 0:
            ax.set_ylabel("recurrent gain &\nnon-saturation")
            ax.legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#DDD", loc="upper left")

        # Row 3: Weight norms ||Wxh||, ||Whh||, input/recurrent ratio, and PR
        ax = axs[3, col]
        m_xh, _ = interp_mean(rr, lambda q: q["n_xh"], grid)
        m_hh, _ = interp_mean(rr, lambda q: q["n_hh"], grid)
        m_pr, _ = interp_mean(rr, lambda q: q["pr"], grid)
        ax.plot(grid, m_xh, color="#E66100", lw=2.1, label=r"$\|W_{xh}\|_F$ (input)")
        ax.plot(grid, m_hh, color="#5e3c99", lw=2.1, label=r"$\|W_{hh}\|_F$ (recurrent)")
        ax.plot(grid, m_pr, color="#009E73", lw=2.0, ls="--", label="effective dim (PR)")
        ax.set_ylim(0, None); ax.grid(True, alpha=0.22)
        ax.set_xlabel("training iteration")
        if col == 0:
            ax.set_ylabel("weight norm / PR")
            ax.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDD", loc="upper left")

        for r_i in range(4):
            axs[r_i, col].set_xscale("symlog", linthresh=2)
            axs[r_i, col].set_xticks([0, 1, 2, 5, 10, 100, 1000, 10000])
            axs[r_i, col].set_xticklabels(["0", "1", "2", "5", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
            axs[r_i, col].set_xlim(0, tmax)

    fig.suptitle("Mechanistic Anatomy of the Two Memory Bumps Over Training (8-word English vocab, 3 seeds)", fontsize=11.5, fontweight="bold", y=0.992)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.945, bottom=0.055, wspace=0.18, hspace=0.20)
    fig.savefig(OUT_FIG_DYN, dpi=180, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG_DYN)

    # ==================== FIGURE B: Within-word vs. Cross-boundary forgetting & Accept-hub collapse ====================
    fig, axs = plt.subplots(2, 2, figsize=(11.8, 7.8), facecolor="white", sharex="col")
    for r_i, (rid, title_v) in enumerate([(15, "8 words (DFA 22)"), (31, "16 words (DFA 32)")]):
        sub_v = [d for d in res if d["rid"] == rid]
        tmax_v = max(max(d["metric_iters"]) for d in sub_v)
        g_v = np.unique(np.concatenate([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0], np.geomspace(11, tmax_v, 140)]))
        for col, H in enumerate((16, 100)):
            ax = axs[r_i, col]
            rr = [d for d in sub_v if d["H"] == H]
            m2i, _ = interp_mean(rr, lambda q: q["k2_in"], g_v)
            m2o, _ = interp_mean(rr, lambda q: q["k2_out"], g_v)
            m3i, _ = interp_mean(rr, lambda q: q["k3_in"], g_v)
            m3o, _ = interp_mean(rr, lambda q: q["k3_out"], g_v)
            mpw, _ = interp_mean(rr, lambda q: q["prev_word"], g_v)
            mhc, _ = interp_mean(rr, lambda q: q["hub_cos"], g_v)
            mw = np.mean([np.interp(g_v, r["metric_iters"], r["word_acc"], left=r["word_acc"][0], right=r["word_acc"][-1]) for r in rr], axis=0)

            ax.plot(g_v, m2i, color="#2ca02c", lw=2.2, ls="-", label="2 back (same word)")
            ax.plot(g_v, m2o, color="#2ca02c", lw=2.0, ls="--", label="2 back (prev word)")
            ax.plot(g_v, m3i, color="#1f77b4", lw=2.2, ls="-", label="3 back (same word)")
            ax.plot(g_v, m3o, color="#1f77b4", lw=2.0, ls="--", label="3 back (prev word)")
            ax.plot(g_v, mpw, color="#9467bd", lw=2.0, ls="-.", label="previous word ID")
            ax.plot(g_v, mhc, color="#E66100", lw=2.1, ls=":", label="accept-hub cosine (diff words)")
            ax.plot(g_v, mw, color="black", lw=1.3, ls="--", alpha=0.65, label="word accuracy")

            ax.set_xscale("symlog", linthresh=2)
            ax.set_xticks([0, 1, 2, 5, 10, 100, 1000, 10000])
            ax.set_xticklabels(["0", "1", "2", "5", "10", r"$10^2$", r"$10^3$", r"$10^4$"])
            ax.set_xlim(0, tmax_v); ax.set_ylim(-0.05, 1.06); ax.grid(True, alpha=0.22)
            if r_i == 0:
                ax.set_title(f"H = {H}", fontsize=10.5, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{title_v}\ndecoding / cosine")
            if r_i == 1:
                ax.set_xlabel("training iteration")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.4,
               frameon=True, facecolor="white", edgecolor="#DDD", bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Post-Peak Forgetting Is Driven by Word-Boundary Resetting (Within-Word vs. Cross-Boundary Memory)", fontsize=11.0, fontweight="bold", y=0.982)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.145, wspace=0.18, hspace=0.22)
    fig.savefig(OUT_FIG_RESET, dpi=180, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG_RESET)


if __name__ == "__main__":
    if "--plot-only" in sys.argv and OUT_JSON.exists():
        res = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        plot_figures(res)
    else:
        jobs = [(r, h, s) for r in RIDS for h in HS for s in SEEDS]
        with ProcessPoolExecutor(max_workers=12) as ex:
            res = list(ex.map(analyze_run, jobs))
        OUT_JSON.write_text(json.dumps(res), encoding="utf-8")
        plot_figures(res)
