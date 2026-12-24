"""Binary-alphabet (V = 2, {0, 1}) 50-DFA comparison: Dale (80/20) vs unconstrained ReLU vs tanh.

With V = 2 and 50 DFA states, each bit appears in ~25 DFA states, eliminating the k0 inflation
of raw DFA-state SI at initialization (max k0 SI = 0.34).

Outputs:
  experiments/binary_50dfa/results.json
  paper/figures/dale/fig_binary_50dfa_paired.jpg
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO),
    str(REPO / "scripts" / "sweep"),
    str(REPO / "scripts" / "paper_figures" / "lib"),
]

from cpu_rnn import forward, generate, train  # noqa: E402
from make_fig_dale_dfa_beyond_k0 import r2_decomposition, within_char_dfa_si  # noqa: E402
from probe_utils import BURN, N_PROBE, build_stream_with_word_meta  # noqa: E402
from rnn.rnn_dyn import init_dale_weights, make_dale_signs  # noqa: E402
from run_dale_ei_50dfa import char_stream, word_accuracy  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402

OUT_DIR = REPO / "experiments" / "binary_50dfa"
OUT_JSON = OUT_DIR / "results.json"
OUT_FIG = REPO / "paper" / "figures" / "dale" / "fig_binary_50dfa_paired.jpg"

N_VOCABS = 10
DFA_TARGET = 16
H_SIZE = 80
LR = 0.01
T_BPTT = 16
TOTAL_STEPS = 40_000
EVAL_EVERY = 500
GEN_LEN = 800
TARGET_ACC = 0.97


def build_binary_50dfa_vocabs(n_vocabs: int = N_VOCABS, target: int = DFA_TARGET, seed: int = 202602) -> list[dict]:
    rng = random.Random(seed)
    found: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    attempts = 0
    while len(found) < n_vocabs:
        attempts += 1
        if attempts > 30_000:
            raise RuntimeError(f"Could not find {n_vocabs} binary vocabs with DFA={target}")
        nw = rng.randint(5, 11)
        words: list[str] = []
        tries = 0
        while len(words) < nw and tries < 300:
            tries += 1
            w = "".join(rng.choices("01", k=rng.choice((4, 5, 6))))
            if any(w.startswith(u) or u.startswith(w) for u in words):
                continue
            words.append(w)
        if len(words) < 4:
            continue
        wt = tuple(sorted(words))
        if wt in seen:
            continue
        d = len(build_minimized_vocabulary_automaton(list(wt)).dfa.states)
        if d == target:
            seen.add(wt)
            found.append(list(wt))
    vocabs = []
    for vid, words in enumerate(found):
        trie_n = len(set(w[:i] for w in words for i in range(1, len(w) + 1)))
        vocabs.append({
            "vid": vid, "dfa_n": target, "trie_n": trie_n,
            "n_words": len(words), "words": words, "chars": ["0", "1"],
        })
    return vocabs


def unit_si_signed(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Paper's peak_selectivity_index: shift each unit's class means by min so rates >= 0."""
    states = np.unique(y)
    K = len(states)
    if K < 2:
        return np.full(X.shape[1], np.nan)
    means = np.vstack([X[y == s].mean(axis=0) for s in states])
    rates = means - means.min(axis=0, keepdims=True)
    rmax = rates.max(axis=0)
    rrest = (rates.sum(axis=0) - rmax) / (K - 1)
    denom = rmax + rrest
    out = np.full(X.shape[1], np.nan)
    ok = denom > 1e-8
    out[ok] = (rmax[ok] - rrest[ok]) / denom[ok]
    return out


def run_one(job: tuple[dict, str, int]) -> dict:
    v, cond, H = job
    vid, words, chars = v["vid"], v["words"], v["chars"]
    V = len(chars)
    c2i = {c: i for i, c in enumerate(chars)}
    dale = (cond == "dale")
    use_relu = cond in ("dale", "relu")

    lab, *_ = build_stream_with_word_meta(words, N_PROBE, BURN, seed=100 + vid)
    probe_seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(probe_seq) - 1
    y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)[1]
    y_k0 = probe_seq[BURN:L]

    seed = 800_000 + vid * 1000 + H
    rng = np.random.default_rng(seed)
    if dale:
        signs = make_dale_signs(H, 0.8)
        Wxh, Whh, Why = init_dale_weights(H, V, signs, rng=rng)
        n_exc = int((signs > 0).sum())
        exc, inh = signs > 0, signs < 0
    else:
        Wxh = rng.standard_normal((H, V)) * 0.01
        Whh = rng.standard_normal((H, H)) * 0.01
        Why = rng.standard_normal((V, H)) * 0.01
        n_exc = 0
        exc, inh = np.ones(H, dtype=bool), np.zeros(H, dtype=bool)

    Wxh = np.ascontiguousarray(Wxh, np.float32)
    Whh = np.ascontiguousarray(Whh, np.float32)
    Why = np.ascontiguousarray(Why, np.float32)
    bh, by, h = np.zeros(H, np.float32), np.zeros(V, np.float32), np.zeros(H, np.float32)

    stream = char_stream(words, c2i, 50_000 + vid * 1000 + H, TOTAL_STEPS * T_BPTT + 1)
    rng_gen = np.random.default_rng(seed + 1)
    x0 = chars.index(words[0][0])

    X0, _ = forward(Wxh, Whh, Why, bh, by, probe_seq, BURN, use_relu)
    X0 = X0.astype(np.float64)

    err_curve = []
    iters_to_solve = None
    for step in range(EVAL_EVERY, TOTAL_STEPS + 1, EVAL_EVERY):
        train(Wxh, Whh, Why, bh, by, h, stream, LR, step - EVAL_EVERY, EVAL_EVERY, T_BPTT, n_exc, use_relu, dale)
        ids = generate(Wxh, Whh, Why, bh, by, x0, rng_gen.random(GEN_LEN), use_relu)
        acc = word_accuracy("".join(chars[i] for i in ids), words)
        err_curve.append(1.0 - acc)
        if iters_to_solve is None and acc >= TARGET_ACC:
            iters_to_solve = int(step)

    X1, ce1 = forward(Wxh, Whh, Why, bh, by, probe_seq, BURN, use_relu)
    X1 = X1.astype(np.float64)

    row: dict = {
        "vid": vid, "cond": cond, "H": H,
        "solved": iters_to_solve is not None,
        "tight_solved": (iters_to_solve is not None) and (err_curve[-1] <= 0.03),
        "iters_to_solve": iters_to_solve,
        "final_word_err": float(err_curve[-1]),
        "final_val_ce": float(ce1),
    }

    for tag, X in [("0", X0), ("1", X1)]:
        si_raw = unit_si_signed(X, y_dfa)
        si_wc = within_char_dfa_si(X, y_dfa, y_k0) if use_relu else np.full(H, np.nan)
        r2_k0, r2_dfa, dr2 = r2_decomposition(X, y_dfa, y_k0)
        row[f"zero_frac_{tag}"] = float(np.mean(X <= 1e-8)) if use_relu else float("nan")
        row[f"hi80_all_{tag}"] = float(np.nanmean(si_raw > 0.8))
        row[f"hi80_e_{tag}"] = float(np.nanmean(si_raw[exc] > 0.8)) if exc.any() else float("nan")
        row[f"hi80_i_{tag}"] = float(np.nanmean(si_raw[inh] > 0.8)) if inh.any() else float("nan")
        for name, vec in [("si_raw", si_raw), ("si_wc", si_wc), ("r2_k0", r2_k0), ("r2_dfa", r2_dfa), ("dr2", dr2)]:
            row[f"{name}_all_{tag}"] = float(np.nanmean(vec))
            row[f"{name}_e_{tag}"] = float(np.nanmean(vec[exc])) if exc.any() else float("nan")
            row[f"{name}_i_{tag}"] = float(np.nanmean(vec[inh])) if inh.any() else float("nan")

    Xc = X1 - X1.mean(axis=0, keepdims=True)
    ev = np.linalg.svd(Xc, compute_uv=False) ** 2
    row["d90"] = int(np.searchsorted(np.cumsum(ev) / max(ev.sum(), 1e-12), 0.90) + 1)
    return row


def plot_paired(rows: list[dict]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.0,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axs = plt.subplots(2, 4, figsize=(12.8, 6.8), sharey="row", facecolor="white", layout="constrained")
    rng = np.random.default_rng(0)

    cols_spec = [
        ("dale", "e",   "Dale E (80%)",        "#D62728"),
        ("dale", "i",   "Dale I (20%)",        "#2B8CBE"),
        ("relu", "all", "Unconstrained ReLU",  "#222222"),
        ("tanh", "all", "Unconstrained tanh",  "#238443"),
    ]
    rows_spec = [
        (0, "si_raw", "raw DFA-state SI",                     (-0.02, 1.02), ["A.", "B.", "C.", "D."]),
        (1, "dr2",    "extra DFA variance  (R²_DFA − R²_k0)", (-0.02, 1.02), ["E.", "F.", "G.", "H."]),
    ]

    for ri, metric, ylabel, ylim, letters in rows_spec:
        for ci, (cond, kind, label, col) in enumerate(cols_spec):
            ax = axs[ri, ci]
            sub = [r for r in rows if r["cond"] == cond and r["solved"]]
            pairs = [(r[f"{metric}_{kind}_0"], r[f"{metric}_{kind}_1"]) for r in sub]
            pairs = [(a, b) for a, b in pairs if np.isfinite(a) and np.isfinite(b)]
            for a, b in pairs:
                jit = rng.uniform(-0.04, 0.04)
                ax.plot([0 + jit, 1 + jit], [a, b], color=col, alpha=0.35, lw=1.3, marker="o", ms=3.5)
            if pairs:
                m0 = float(np.mean([p[0] for p in pairs]))
                m1 = float(np.mean([p[1] for p in pairs]))
                ax.plot([0, 1], [m0, m1], color=col, lw=2.8, marker="o", ms=6.5,
                        markeredgecolor="white", markeredgewidth=0.6, zorder=5)
                ax.text(0.5, 0.94, f"{m0:.2f} → {m1:.2f}  (Δ = {m1 - m0:+.2f})",
                        transform=ax.transAxes, ha="center", va="top", fontsize=8.5,
                        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#DDDDDD", alpha=0.92))
            ax.set_title(f"{letters[ci]} {label} (n={len(pairs)})", fontweight="bold", loc="left", fontsize=10.0)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["init", "trained"])
            ax.set_xlim(-0.22, 1.22); ax.set_ylim(*ylim); ax.grid(True, axis="y", alpha=0.22)
        axs[ri, 0].set_ylabel(ylabel)

    fig.suptitle(f"Binary alphabet (V = 2, {{0, 1}}), {DFA_TARGET}-DFA vocabularies (H = 80, n = 10): init → trained DFA selectivity",
                 fontsize=11.4, fontweight="bold")
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print(f"Saved {OUT_FIG}")


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vocabs = build_binary_50dfa_vocabs()
    print(f"Built {len(vocabs)} exact 50-DFA binary vocabs (n_words={[v['n_words'] for v in vocabs]}, "
          f"trie_n={[v['trie_n'] for v in vocabs]}) in {time.time()-t0:.1f}s", flush=True)
    jobs = [(v, c, H_SIZE) for c in ("dale", "relu", "tanh") for v in vocabs]
    rows = []
    with ProcessPoolExecutor(max_workers=22) as ex:
        for fut in as_completed([ex.submit(run_one, j) for j in jobs]):
            rows.append(fut.result())
    rows.sort(key=lambda r: (r["cond"], r["vid"]))
    OUT_JSON.write_text(json.dumps({"vocabs": vocabs, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Finished {len(rows)} runs in {time.time()-t0:.1f}s\n")

    print(f"{'Group':<12} {'Solv':>5} {'Tigh':>5} {'Iter':>6} {'SI_raw 0->1':>14} {'HI80%':>6} {'R2_k0 0->1':>14} {'dR2 0->1':>14} {'Zero1':>6} {'d90':>5}")
    print("-" * 100)
    for lbl, cond, k in [
        ("Dale E (80%)", "dale", "e"),
        ("Dale I (20%)", "dale", "i"),
        ("Uncon. ReLU",  "relu", "all"),
        ("Uncon. tanh",  "tanh", "all"),
    ]:
        sub_all = [r for r in rows if r["cond"] == cond]
        sub = [r for r in sub_all if r["solved"]] or sub_all
        it = np.mean([r["iters_to_solve"] for r in sub if r["iters_to_solve"]]) if any(r["solved"] for r in sub_all) else float("nan")
        print(
            f"{lbl:<12} {sum(r['solved'] for r in sub_all):>2}/10 {sum(r['tight_solved'] for r in sub_all):>2}/10 "
            f"{it:>6.0f} "
            f"{np.mean([r[f'si_raw_{k}_0'] for r in sub]):>6.3f}->{np.mean([r[f'si_raw_{k}_1'] for r in sub]):<6.3f} "
            f"{np.mean([r[f'hi80_{k}_1'] for r in sub])*100:>5.1f}% "
            f"{np.mean([r[f'r2_k0_{k}_0'] for r in sub]):>6.3f}->{np.mean([r[f'r2_k0_{k}_1'] for r in sub]):<6.3f} "
            f"{np.mean([r[f'dr2_{k}_0'] for r in sub]):>6.3f}->{np.mean([r[f'dr2_{k}_1'] for r in sub]):<6.3f} "
            f"{np.nanmean([r['zero_frac_1'] for r in sub])*100 if cond != 'tanh' else float('nan'):>5.1f}% "
            f"{np.mean([r['d90'] for r in sub]):>5.1f}"
        )
    plot_paired(rows)


if __name__ == "__main__":
    main()
