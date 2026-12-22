"""Comprehensive 2D (DFA size x hidden size H) vanilla SGD capacity sweep across
6 mixed-length real-English vocabularies from Figure 4's MIXED50 bank:
  rid= 4 (DFA  8, Trie  9,  3w)
  rid= 6 (DFA 15, Trie 18,  4w)
  rid=12 (DFA 22, Trie 30,  7w)
  rid=26 (DFA 30, Trie 55, 14w)
  rid=29 (DFA 38, Trie 53, 15w)
  rid=41 (DFA 49, Trie 86, 21w)

x 9 hidden capacities: H in {4, 6, 8, 12, 16, 24, 32, 64, 128}
x 3 independent-corpus vanilla SGD seeds (lr=0.01, dropout=0, l2=0, fixed 16,000 steps)
= 162 runs total.

Measures at every (DFA, H) cell:
  - Free-generation word accuracy & val CE (solvability cliff)
  - Minimal DFA decoding & Trie decoding
  - Previous-word 2-back excess above exact DFA oracle
  - Post-peak 2-back memory decay (peak - final over 11 log-spaced snapshots)
  - Single-step direct word readout vs. trie-induced word readout
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep"), str(SCRATCH)]

import vocab_mixed_dfa as vmd  # noqa: E402
from task import generate_sequence  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta, unpack_all  # noqa: E402

OUT_ROOT = REPO / "experiments" / "sgd_2d_dfa_h_sweep"
OUT_JSON = OUT_ROOT / "dfa_h_2d_analysis.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_dfa_h_capacity_phase.jpg"

RIDS = (4, 6, 12, 26, 29, 41)
HS = (4, 6, 8, 12, 16, 24, 32, 64, 128)
SEEDS = (1, 2, 3)
LR = 0.01
STEPS = 16000
SNAP_GRID = [0, 100, 300, 600, 1050, 1600, 2500, 4000, 6500, 10000, 16000]
N_STEPS, BURN = 1800, 100


def cv_cc_fast(X: np.ndarray, y) -> float:
    y = np.asarray(y, dtype=str)
    cnt = Counter(y)
    keep = np.array([cnt[v] >= 4 for v in y])
    if keep.sum() < 20:
        return float("nan")
    X, y = X[keep], y[keep]
    classes = sorted(set(y))
    if len(classes) < 2:
        return float("nan")
    yi = np.searchsorted(classes, y)
    n_sp = min(3, min(Counter(yi).values()))
    if n_sp < 2:
        return float("nan")
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=120, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def eval_word_direct_vs_trie(X: np.ndarray, words_y: np.ndarray, trie_y: np.ndarray) -> tuple[float, float]:
    w_classes = sorted(set(words_y))
    t_classes = sorted(set(trie_y))
    wi = np.searchsorted(w_classes, words_y)
    ti = np.searchsorted(t_classes, trie_y)
    nw, nt = len(w_classes), len(t_classes)
    ch = 1.0 / nw

    P_wt = np.zeros((nt, nw), dtype=np.float64)
    for t_id, w_id in zip(ti, wi):
        P_wt[t_id, w_id] += 1.0
    P_wt /= np.maximum(P_wt.sum(axis=1, keepdims=True), 1.0)

    # Filter rare trie states for 3-fold CV
    cnt = Counter(ti)
    keep = np.array([cnt[v] >= 3 for v in ti])
    X, wi, ti = X[keep], wi[keep], ti[keep]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    pred_d = np.empty_like(wi)
    pred_t = np.empty_like(wi)
    for tr, te in skf.split(X, ti):
        cw = LogisticRegression(max_iter=120, C=1.0).fit(X[tr], wi[tr])
        pred_d[te] = cw.predict(X[te])
        ct = LogisticRegression(max_iter=120, C=1.0).fit(X[tr], ti[tr])
        pt = ct.predict_proba(X[te])
        pred_t[te] = np.argmax(pt @ P_wt[ct.classes_], axis=1)
    acc_d = (float(np.mean(pred_d == wi)) - ch) / (1.0 - ch)
    acc_t = (float(np.mean(pred_t == wi)) - ch) / (1.0 - ch)
    return acc_d, acc_t


def train_one(job: tuple[int, int, int]) -> str:
    rid, H, seed = job
    words = list(vmd.words_for_run(rid))
    out_dir = OUT_ROOT / f"r{rid:02d}_h{H}"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / f"model_seed{seed}.npz"
    if mp.exists():
        return f"cached r{rid:02d} H={H} s={seed}"
    inp = OUT_ROOT / "corpora" / f"r{rid:02d}_seed{seed}.txt"

    code = f"""
import runpy, sys
sys.path.insert(0, {str(REPO)!r})
from experiment import TASKS
from task import REGIMES
REGIMES["m2d_r{rid:02d}"] = {words!r}
TASKS["t"] = {{
    "regime": "m2d_r{rid:02d}", "word_space": False, "chars": 45000,
    "steps": {STEPS}, "target_word_error_frac": -1.0, "early_stop_patience": 999,
    "min_checkpoint_iter": 99999, "viz_length": 56, "hidden_size": {H},
    "sequence_length": 16, "eval_interval": 200, "eval_iterations": 20,
    "metric_rollout_len": 500, "train_ratio": 0.9, "dropout": 0.0,
    "l2_lambda": 0.0, "learning_rate": {LR},
    "stall_patience_evals": 0, "stall_min_delta": 0.0, "stall_min_iter": 99999,
}}
sys.argv = [
    "min_char_rnn.py",
    "--input", {str(inp)!r},
    "--model", {str(mp)!r},
    "--hidden-size", "{H}",
    "--sequence-length", "16",
    "--optimizer", "sgd",
    "--learning-rate", "{LR}",
    "--steps", "{STEPS}",
    "--exp", "t",
    "--seed", "{seed}",
    "--save-snapshots",
]
runpy.run_path({str(REPO / 'rnn' / 'min_char_rnn.py')!r}, run_name="__main__")
"""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"Failed r{rid:02d} H={H} s={seed}:\n{r.stderr[-800:]}")
    return f"trained r{rid:02d} H={H} s={seed}"


def analyze_one(job: tuple[int, int, int]) -> dict:
    rid, H, seed = job
    words = list(vmd.words_for_run(rid))
    dfa_n = len(build_minimized_vocabulary_automaton(words).dfa.states)
    trie_n = len(set(w[:i] for w in words for i in range(1, len(w) + 1)))

    mp = OUT_ROOT / f"r{rid:02d}_h{H}" / f"model_seed{seed}.npz"
    z = np.load(mp, allow_pickle=True)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)

    lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(words, N_STEPS, BURN, seed=42)
    seq = lab["char"]
    xi = np.array([c2i[c] for c in seq], dtype=np.int32)
    T = np.arange(BURN, len(seq))
    dfa_y = np.array([str(v) for v in lab["dfa"][BURN:]])
    pre_y = np.array([str(v) for v in lab["prefix"][BURN:]])
    k2_y = np.array([seq[t - 2] for t in T])
    m_same2 = (w_id[T] == w_id[T - 2])

    # Snapshot trajectory for 2-back decay (11 coarse snapshots -> fast!)
    it_all = np.asarray(z["weight_snap_iterations"], dtype=int)
    w_all = z["weight_snap_outgoing"]
    bh_all = z["weight_snap_bias_hidden"]
    pick = [int(np.argmin(np.abs(it_all - t))) for t in SNAP_GRID]

    k2_curve = []
    X_final = None
    for idx_j, j in enumerate(pick):
        Wxh, Whh, _ = unpack_all(w_all[j], H, V)
        bh = np.asarray(bh_all[j], dtype=np.float64).ravel()
        h = np.zeros(H)
        hs = np.empty((len(xi), H))
        for t, c in enumerate(xi):
            h = np.tanh(Wxh[:, c] + Whh @ h + bh)
            hs[t] = h
        X = hs[T]
        k2_curve.append(cv_cc_fast(X, k2_y))
        if idx_j == len(pick) - 1:
            X_final = X

    # Final metrics
    dfa_acc = cv_cc_fast(X_final, dfa_y)
    trie_acc = cv_cc_fast(X_final, pre_y)
    k2_in = cv_cc_fast(X_final[m_same2], k2_y[m_same2])
    k2_out = cv_cc_fast(X_final[~m_same2], k2_y[~m_same2])
    w_dir, w_tri = eval_word_direct_vs_trie(X_final, cur_w[T], pre_y)

    # Effective dimension (PR)
    Xc = X_final - X_final.mean(axis=0, keepdims=True)
    ev = np.linalg.svd(Xc, compute_uv=False) ** 2
    pr = float((ev.sum() ** 2) / max(float((ev ** 2).sum()), 1e-12))

    # Mean of last 3 evals for stable word acc & val CE
    word_acc = float(1.0 - np.mean(z["metric_word_error_frac"][-3:]))
    val_ce = float(np.mean(z["metric_val_ce"][-3:]))
    k2_decay = float(max(0.0, np.nanmax(k2_curve) - k2_curve[-1]))

    return {
        "rid": rid, "dfa_n": dfa_n, "trie_n": trie_n, "n_words": len(words),
        "H": H, "seed": seed,
        "word_acc": word_acc, "val_ce": val_ce, "pr": pr,
        "dfa_acc": dfa_acc, "trie_acc": trie_acc,
        "k2_in": k2_in, "k2_out": k2_out, "k2_decay": k2_decay,
        "word_direct": w_dir, "word_via_trie": w_tri,
    }


def compute_oracles() -> dict[int, dict]:
    out = {}
    for rid in RIDS:
        words = list(vmd.words_for_run(rid))
        lab, w_id, _, _, _, _ = build_stream_with_word_meta(words, N_STEPS, BURN, seed=42)
        seq = lab["char"]
        T = np.arange(BURN, len(seq))
        q = np.array([str(v) for v in lab["dfa"][BURN:]])
        qs = sorted(set(q))
        Xd = np.eye(len(qs))[np.searchsorted(qs, q)]
        k2_y = np.array([seq[t - 2] for t in T])
        m_same2 = (w_id[T] == w_id[T - 2])
        pre_y = np.array([str(v) for v in lab["prefix"][BURN:]])
        out[rid] = {
            "dfa_n": len(qs),
            "trie_oracle": cv_cc_fast(Xd, pre_y),
            "k2_out_oracle": cv_cc_fast(Xd[~m_same2], k2_y[~m_same2]),
        }
    return out


def plot_phase_diagram(data: dict) -> None:
    runs = data["runs"]
    oracles = {int(k): v for k, v in data["oracles"].items()}
    # Exact formal minimal DFA state count (matching Fig 4)
    dfa_vals = [len(build_minimized_vocabulary_automaton(list(vmd.words_for_run(r))).dfa.states) for r in RIDS]

    def build_grid(fn):
        G = np.zeros((len(RIDS), len(HS)), dtype=float)
        for i, rid in enumerate(RIDS):
            for j, H in enumerate(HS):
                rr = [r for r in runs if r["rid"] == rid and r["H"] == H]
                G[i, j] = float(np.nanmean([fn(r, oracles[rid]) for r in rr]))
        return G

    G_wacc = build_grid(lambda r, o: r["word_acc"])
    G_k2ex = build_grid(lambda r, o: max(0.0, r["k2_out"] - o["k2_out_oracle"]))
    G_dec = build_grid(lambda r, o: r["k2_decay"])
    G_tri_ex = build_grid(lambda r, o: max(0.0, r["trie_acc"] - o["trie_oracle"]))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3})
    fig, axs = plt.subplots(1, 4, figsize=(15.6, 4.15), facecolor="white", sharey=True)

    panels = [
        ("A", "Free-gen word accuracy", G_wacc, "viridis", 0.0, 1.0),
        ("B", "2-back decay (peak − final)", G_dec, "magma", 0.0, 0.28),
        ("C", "Prev-word 2-back\n(excess over DFA oracle)", G_k2ex, "YlGnBu", 0.0, 0.82),
        ("D", "Trie decoding\n(excess over DFA oracle)", G_tri_ex, "PuRd", 0.0, 0.45),
    ]

    log_hs = np.log(np.array(HS, dtype=float))
    diag_x = [float(np.interp(np.log(d), log_hs, np.arange(len(HS)))) for d in dfa_vals]
    diag_y = np.arange(len(RIDS))

    for col, (lbl, title, G, cmap, vmin, vmax) in enumerate(panels):
        ax = axs[col]
        im = ax.imshow(G, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        for i in range(G.shape[0]):
            for j in range(G.shape[1]):
                val = G[i, j]
                norm_v = (val - vmin) / max(vmax - vmin, 1e-9)
                txt_col = "white" if (norm_v < 0.48 if cmap in ("viridis", "magma") else norm_v > 0.55) else "#111"
                ax.text(j, i, f"{val:.2f}".lstrip("0") if val < 0.995 else "1.0",
                        ha="center", va="center", fontsize=6.9, color=txt_col, fontweight="medium")
        ax.plot(diag_x, diag_y, color="#FF3B30", ls="--", lw=2.1)
        ax.set_xticks(np.arange(len(HS))); ax.set_xticklabels([str(h) for h in HS], fontsize=8.0)
        ax.set_yticks(np.arange(len(RIDS)))
        ax.set_yticklabels([f"{d}" for d in dfa_vals], fontsize=8.8)
        ax.set_xlabel("hidden size H (capacity)", fontsize=9.2)
        if col == 0:
            ax.set_ylabel("minimal DFA states\n(6 mixed English vocabs)", fontsize=9.2)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.text(-0.14, 1.07, lbl, transform=ax.transAxes, fontsize=14.0, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7.8)

    fig.suptitle("Comprehensive 2D Capacity Phase Diagram Across Minimal DFA Size × Hidden Size H  (red dashed = H = DFA, vanilla SGD, 3 seeds)",
                 fontsize=10.6, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=200, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG, flush=True)


if __name__ == "__main__":
    if "--plot-only" in sys.argv and OUT_JSON.exists():
        plot_phase_diagram(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    else:
        cdir = OUT_ROOT / "corpora"
        cdir.mkdir(parents=True, exist_ok=True)
        for rid in RIDS:
            words = list(vmd.words_for_run(rid))
            for s in SEEDS:
                inp = cdir / f"r{rid:02d}_seed{s}.txt"
                if not inp.exists():
                    inp.write_text(generate_sequence(words, 45000, seed=2000 + rid * 10 + s), encoding="utf-8")

        jobs = [(r, H, s) for r in RIDS for H in HS for s in SEEDS]
        print(f"Training {len(jobs)} 2D capacity sweep runs (6 mixed DFAs x 9 H x 3 seeds)...", flush=True)
        with ThreadPoolExecutor(max_workers=12) as ex:
            done = 0
            for msg in ex.map(train_one, jobs):
                done += 1
                if done % 18 == 0 or done == len(jobs):
                    print(f"  [{done}/{len(jobs)}] {msg}", flush=True)

        print("Computing exact DFA oracles...", flush=True)
        oracles = compute_oracles()
        print(f"Analyzing {len(jobs)} runs...", flush=True)
        with ProcessPoolExecutor(max_workers=12) as ex:
            runs = list(ex.map(analyze_one, jobs))

        payload = {"rids": list(RIDS), "hs": list(HS), "oracles": oracles, "runs": runs}
        OUT_JSON.write_text(json.dumps(payload), encoding="utf-8")
        print("Saved", OUT_JSON, flush=True)
        plot_phase_diagram(payload)
