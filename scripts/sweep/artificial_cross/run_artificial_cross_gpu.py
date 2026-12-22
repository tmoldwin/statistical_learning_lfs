"""Controlled artificial DFA-vs-Trie cross at fixed hidden size H = 50.

Vocabularies use the same generator family as the 100x100 sweep (20-letter alphabet,
prefix-free) but with every word exactly 5 letters, built from shared-suffix families so
that minimal DFA size and trie size can be set independently:

  Horizontal arm (fixed Trie = 60, 12 words):  DFA 13 / 25 / 49
  Vertical arm   (fixed DFA = 25):             Trie 30 / 60 / 120   (6 / 12 / 26-27 words)

4 distinct vocabularies per cell x 3 seeds = 60 vanilla SGD runs (lr 0.01, clip 5, T = 16,
20,000 steps), trained in one GPU batch. Saves learning curves (every 250 steps),
weight snapshots, per-snapshot PR / unit corr / DFA cosine / DFA + trie decoding, and final
PCA spectra and top-k PC decoding.

Output: experiments/artificial_cross_h50/{summary.json, weights.npz}
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]

from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta  # noqa: E402
from run_2d_dfa_h_linear_gpu import (  # noqa: E402
    BURN, LR, T_BPTT, compute_word_accuracy, cv_cc_logreg, forward_hidden_jit,
    free_generate_gpu, train_chunk_jit,
)
from probe_utils import geometry  # noqa: E402

OUT_ROOT = REPO / "experiments" / "artificial_cross_h50"
OUT_JSON = OUT_ROOT / "summary.json"

H = 50
TOTAL_STEPS = 20000
EVAL_EVERY = 250
TARGET_ACC = 0.97
GEN_LEN = 800
N_PROBE = 2000
N_VOCABS = 4
SEEDS = (1, 2, 3)
SNAP_STEPS = sorted(set([0] + np.unique(np.round(np.geomspace(25, TOTAL_STEPS, 24))).astype(int).tolist()))
TOPK = [1, 2, 3, 5, 8, 12, 16, 24, 32, H]
ALPHABET = list("abcdefghiklmnoprstuv")

CELLS = [  # (name, dfa, trie, arm)
    ("dfa13_trie60", 13, 60, "dfa"),
    ("dfa25_trie60", 25, 60, "both"),
    ("dfa49_trie60", 49, 60, "dfa"),
    ("dfa25_trie30", 25, 30, "trie"),
    ("dfa25_trie120", 25, 120, "trie"),
]


def _stats(ws):
    trie = len(set(w[:i] for w in ws for i in range(1, len(w) + 1)))
    return len(build_minimized_vocabulary_automaton(ws).dfa.states), trie


def _family_vocab(rng, sizes, distinct_firsts):
    suf, ws, used = set(), [], set()
    for s in sizes:
        while True:
            x = "".join(rng.choices(ALPHABET, k=4))
            if x not in suf:
                suf.add(x)
                break
        pool = [c for c in ALPHABET if c not in used] if distinct_firsts else ALPHABET
        fl = rng.sample(pool, s)
        used |= set(fl)
        ws += [c + x for c in fl]
    return sorted(set(ws))


def build_cross_vocabs() -> list[dict]:
    rng = random.Random(2027)
    out, seen = [], set()
    for name, d_t, t_t, arm in CELLS:
        found = []
        while len(found) < N_VOCABS:
            if name == "dfa13_trie60":
                ws = _family_vocab(rng, [4, 4, 4], True)
            elif name == "dfa25_trie60":
                ws = _family_vocab(rng, [2] * 6, True)
            elif name in ("dfa49_trie60", "dfa25_trie30"):
                ws = _family_vocab(rng, [1] * (12 if name == "dfa49_trie60" else 6), True)
            else:
                ws = _family_vocab(rng, [rng.randint(4, 9) for _ in range(4)], False)
            if tuple(ws) in seen or _stats(ws) != (d_t, t_t):
                continue
            seen.add(tuple(ws))
            found.append(ws)
        for rep, ws in enumerate(found):
            out.append({"vid": len(out), "cell": name, "arm": arm, "dfa_n": d_t, "trie_n": t_t,
                        "rep": rep, "words": ws, "chars": sorted(set("".join(ws))), "n_words": len(ws)})
    return out


_META = None


def _init(meta):
    global _META
    _META = meta


def build_meta(vocabs):
    meta = []
    for v in vocabs:
        c2i = {c: i for i, c in enumerate(v["chars"])}
        lab, *_ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=500 + v["vid"])
        seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
        L = len(seq) - 1
        _, y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)
        _, y_trie = np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)
        meta.append({"seq": seq, "y_dfa": y_dfa, "y_trie": y_trie, "c2i": c2i})
    return meta


def probe(args):
    vid, X, final = args
    m = _META[vid]
    X = X[: len(m["y_dfa"])].astype(np.float64)
    g = geometry(X, m["y_dfa"], m["y_trie"])
    out = {k: g[k] for k in ("pr", "d90", "cos_within", "cos_between", "cos_delta", "unit_corr")}
    out["dfa"] = cv_cc_logreg(X, m["y_dfa"])
    out["trie"] = cv_cc_logreg(X, m["y_trie"])
    if final:
        Xc = X - X.mean(0, keepdims=True)
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        ev = S ** 2
        out["cum_var"] = (np.cumsum(ev) / ev.sum())[:25].tolist()
        Z = Xc @ Vt.T
        out["topk_dfa"] = [cv_cc_logreg(Z[:, :k], m["y_dfa"]) for k in TOPK]
        out["topk_trie"] = [cv_cc_logreg(Z[:, :k], m["y_trie"]) for k in TOPK]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabs = build_cross_vocabs()
    for v in vocabs:
        print(v["cell"], v["n_words"], len(v["chars"]), v["words"][:4], flush=True)
    meta = build_meta(vocabs)
    jobs = [(v, s) for v in vocabs for s in SEEDS]
    B = len(jobs)
    V_pad = max(len(v["chars"]) for v in vocabs)
    stream_len = TOTAL_STEPS * T_BPTT + 1
    streams = np.zeros((B, stream_len), np.int64)
    probe_np = np.zeros((B, max(len(m["seq"]) for m in meta)), np.int64)
    v_mask_np = np.full((B, V_pad), -1e9, np.float32)
    for b, (v, s) in enumerate(jobs):
        rng = np.random.default_rng(70000 + v["vid"] * 100 + s)
        txt = "".join(v["words"][i] for i in rng.integers(0, len(v["words"]), size=stream_len // 5 + 32))
        streams[b] = [meta[v["vid"]]["c2i"][c] for c in txt[:stream_len]]
        probe_np[b, : len(meta[v["vid"]]["seq"])] = meta[v["vid"]]["seq"]
        v_mask_np[b, : len(v["chars"])] = 0.0
    gen = torch.Generator().manual_seed(2027)
    Wxh = torch.randn((B, H, V_pad), generator=gen) * 0.01
    Whh = torch.randn((B, H, H), generator=gen) * 0.01
    Why = torch.randn((B, V_pad, H), generator=gen) * 0.01
    for b, (v, _) in enumerate(jobs):
        Wxh[b, :, len(v["chars"]):] = 0.0
        Why[b, len(v["chars"]):, :] = 0.0

    eval_steps = list(range(0, TOTAL_STEPS + 1, EVAL_EVERY))
    milestones = sorted(set(eval_steps) | set(SNAP_STEPS))
    ce = np.full((B, len(eval_steps)), np.nan, np.float32)
    acc_c = np.full((B, len(eval_steps)), np.nan, np.float32)
    solved = np.full(B, np.nan)
    snaps = [[] for _ in range(B)]
    final = [None] * B
    W_snap = {k: [] for k in ("Wxh", "Whh", "Why", "bh", "by")}
    t0 = time.perf_counter()
    with torch.no_grad(), ProcessPoolExecutor(max_workers=min(20, (os.cpu_count() or 8) - 4),
                                              initializer=_init, initargs=(meta,)) as pool:
        Wxh, Whh, Why = Wxh.to(device), Whh.to(device), Why.to(device)
        bh = torch.zeros((B, H), device=device); by = torch.zeros((B, V_pad), device=device)
        h = torch.zeros((B, H), device=device)
        h_mask = torch.ones((B, H), device=device)
        v_mask = torch.from_numpy(v_mask_np).to(device)
        stream = torch.from_numpy(streams).to(device)
        pseq = torch.from_numpy(probe_np).to(device)
        seed_x = torch.tensor([meta[v["vid"]]["c2i"][v["words"][0][0]] for v, _ in jobs], device=device)
        prev = 0
        for step in milestones:
            if step > prev:
                h = train_chunk_jit(Wxh, Whh, Why, bh, by, h, h_mask, v_mask, stream, LR, prev, step - prev, T_BPTT)
                prev = step
            Hp, vce = forward_hidden_jit(Wxh, Whh, Why, bh, by, h_mask, v_mask, pseq, BURN)
            if step in eval_steps:
                ei = eval_steps.index(step)
                ce[:, ei] = vce.cpu().numpy()
                g = free_generate_gpu(Wxh, Whh, Why, bh, by, h_mask, v_mask, seed_x, GEN_LEN)
                for b, (v, _) in enumerate(jobs):
                    a = compute_word_accuracy("".join(v["chars"][i] for i in g[b]), v["words"])
                    acc_c[b, ei] = a
                    if step > 0 and np.isnan(solved[b]) and a >= TARGET_ACC:
                        solved[b] = step
            if step in SNAP_STEPS:
                for k, t in (("Wxh", Wxh), ("Whh", Whh), ("Why", Why), ("bh", bh), ("by", by)):
                    W_snap[k].append(t.cpu().numpy().astype(np.float16))
                Hn = Hp.cpu().numpy()
                is_final = step == SNAP_STEPS[-1]
                res = list(pool.map(probe, [(v["vid"], Hn[b], is_final) for b, (v, _) in enumerate(jobs)]))
                for b, r in enumerate(res):
                    snaps[b].append({k: r[k] for k in ("pr", "d90", "cos_within", "cos_between", "cos_delta",
                                                       "unit_corr", "dfa", "trie")})
                    if is_final:
                        final[b] = r
                print(f"snap {step:5d} solved={int(np.sum(~np.isnan(solved)))}/{B} ({time.perf_counter()-t0:.0f}s)",
                      flush=True)
    np.savez_compressed(OUT_ROOT / "weights.npz", snap_steps=np.array(SNAP_STEPS),
                        **{k: np.stack(v) for k, v in W_snap.items()})
    runs = []
    for b, (v, s) in enumerate(jobs):
        runs.append({**{k: v[k] for k in ("vid", "cell", "arm", "dfa_n", "trie_n", "rep", "n_words")},
                     "n_chars": len(v["chars"]), "seed": s,
                     "iters_to_solve": None if np.isnan(solved[b]) else float(solved[b]),
                     "ce_curve": ce[b].tolist(), "acc_curve": acc_c[b].tolist(),
                     "snaps": snaps[b], "final": final[b]})
    OUT_JSON.write_text(json.dumps({"H": H, "total_steps": TOTAL_STEPS, "eval_steps": eval_steps,
                                    "snap_steps": SNAP_STEPS, "topk": TOPK, "vocabs": vocabs, "runs": runs}),
                        encoding="utf-8")
    print("saved", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
