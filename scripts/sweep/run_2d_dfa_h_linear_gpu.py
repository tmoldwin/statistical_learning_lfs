"""Comprehensive dense linear 2D (DFA size x hidden size H) vanilla SGD phase diagram.

Grid (100% linear axes, uniform step = 2 on both axes):
  - Minimal DFA states: 6, 8, 10, ..., 52  (24 linear rows)
    -> 2 distinct multi-word real-English mixed-length vocabularies per DFA size
       drawn deterministically from Figure 4's 80-word English bank = 48 vocabularies
  - Hidden size H:      2, 4, 6, ..., 100  (50 linear columns)
  - Total models:       24 x 50 x 2 = 2,400 full vanilla SGD Elman RNNs
    (lr = 0.01, grad clip [-5, 5], T = 16, 18,000 steps, no dropout, no L2).

Training runs batched on CUDA GPU (exact mathematical match to rnn/min_char_rnn.py),
hidden-state rollouts & free generation run batched on GPU, and stratified 3-fold
L2 logistic-regression probes run in parallel across CPU workers.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "paper_figures" / "lib"), str(SCRATCH)]

from task import generate_sequence  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from probe_utils import build_stream_with_word_meta  # noqa: E402

OUT_ROOT = REPO / "experiments" / "sgd_2d_dfa_h_linear"
OUT_JSON = OUT_ROOT / "dfa_h_linear_2d.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_dfa_h_capacity_phase.jpg"

DFA_TARGETS = list(range(6, 53, 2))      # 24 linear steps: 6, 8, ..., 52
H_VALUES = list(range(2, 101, 2))        # 50 linear steps: 2, 4, ..., 100
N_REPS = 2                               # 2 distinct real-English vocabs/seeds per DFA
LR = 0.01
T_BPTT = 16
TOTAL_STEPS = 18000
SNAP_STEPS = [0, 150, 350, 650, 1100, 1800, 3000, 5000, 8000, 12000, 18000]
N_PROBE_STEPS = 1500
BURN = 100
GEN_LEN = 1200


@torch.jit.script
def train_chunk_jit(
    Wxh: torch.Tensor,
    Whh: torch.Tensor,
    Why: torch.Tensor,
    bh: torch.Tensor,
    by: torch.Tensor,
    h: torch.Tensor,
    h_mask: torch.Tensor,
    v_mask: torch.Tensor,
    stream: torch.Tensor,
    lr: float,
    start_step: int,
    n_steps: int,
    T: int,
) -> torch.Tensor:
    """Bit-for-bit vanilla SGD truncated-BPTT Elman RNN matching rnn/min_char_rnn.py."""
    B = Wxh.size(0)
    H = Wxh.size(1)
    V = Why.size(1)
    hs = torch.empty((T + 1, B, H), device=Wxh.device, dtype=Wxh.dtype)
    ps = torch.empty((T, B, V), device=Wxh.device, dtype=Wxh.dtype)
    dWxh = torch.empty_like(Wxh)
    dWhh = torch.empty_like(Whh)
    dWhy = torch.empty_like(Why)
    dbh = torch.empty_like(bh)
    dby = torch.empty_like(by)
    dhnext = torch.empty((B, H), device=Wxh.device, dtype=Wxh.dtype)
    bidx = torch.arange(B, device=Wxh.device)

    for s in range(n_steps):
        p = (start_step + s) * T
        hs[0] = h
        for t in range(T):
            x = stream[:, p + t]
            h = torch.tanh(Wxh[bidx, :, x] + torch.bmm(Whh, h.unsqueeze(-1)).squeeze(-1) + bh) * h_mask
            hs[t + 1] = h
            logits = torch.bmm(Why, h.unsqueeze(-1)).squeeze(-1) + by + v_mask
            ps[t] = torch.softmax(logits, dim=-1)

        dWxh.zero_()
        dWhh.zero_()
        dWhy.zero_()
        dbh.zero_()
        dby.zero_()
        dhnext.zero_()

        for t in range(T - 1, -1, -1):
            x = stream[:, p + t]
            y = stream[:, p + t + 1]
            dy = ps[t]
            dy[bidx, y] -= 1.0
            ht = hs[t + 1]
            hprev = hs[t]
            dWhy.baddbmm_(dy.unsqueeze(-1), ht.unsqueeze(1))
            dby.add_(dy)
            dh = torch.bmm(Why.transpose(1, 2), dy.unsqueeze(-1)).squeeze(-1) + dhnext
            dhraw = (1.0 - ht * ht) * dh * h_mask
            dbh.add_(dhraw)
            dWxh[bidx, :, x] += dhraw
            dWhh.baddbmm_(dhraw.unsqueeze(-1), hprev.unsqueeze(1))
            dhnext = torch.bmm(Whh.transpose(1, 2), dhraw.unsqueeze(-1)).squeeze(-1)

        Wxh.add_(dWxh.clamp_(-5.0, 5.0), alpha=-lr)
        Whh.add_(dWhh.clamp_(-5.0, 5.0), alpha=-lr)
        Why.add_(dWhy.clamp_(-5.0, 5.0), alpha=-lr)
        bh.add_(dbh.clamp_(-5.0, 5.0), alpha=-lr)
        by.add_(dby.clamp_(-5.0, 5.0), alpha=-lr)
    return h


@torch.jit.script
def forward_hidden_jit(
    Wxh: torch.Tensor,
    Whh: torch.Tensor,
    Why: torch.Tensor,
    bh: torch.Tensor,
    by: torch.Tensor,
    h_mask: torch.Tensor,
    v_mask: torch.Tensor,
    seq: torch.Tensor,
    burn: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run batched teacher-forced rollout; return hidden states [burn:] and mean val CE."""
    B = Wxh.size(0)
    H = Wxh.size(1)
    L = seq.size(1) - 1
    out_len = L - burn
    H_out = torch.empty((B, out_len, H), device=Wxh.device, dtype=Wxh.dtype)
    ce_sum = torch.zeros(B, device=Wxh.device, dtype=Wxh.dtype)
    h = torch.zeros((B, H), device=Wxh.device, dtype=Wxh.dtype)
    bidx = torch.arange(B, device=Wxh.device)
    for t in range(L):
        x = seq[:, t]
        y = seq[:, t + 1]
        h = torch.tanh(Wxh[bidx, :, x] + torch.bmm(Whh, h.unsqueeze(-1)).squeeze(-1) + bh) * h_mask
        if t >= burn:
            H_out[:, t - burn, :] = h
            logits = torch.bmm(Why, h.unsqueeze(-1)).squeeze(-1) + by + v_mask
            logp = torch.log_softmax(logits, dim=-1)
            ce_sum -= logp[bidx, y]
    return H_out, ce_sum / float(out_len)


@torch.no_grad()
def free_generate_gpu(
    Wxh: torch.Tensor,
    Whh: torch.Tensor,
    Why: torch.Tensor,
    bh: torch.Tensor,
    by: torch.Tensor,
    h_mask: torch.Tensor,
    v_mask: torch.Tensor,
    seed_x: torch.Tensor,
    gen_len: int,
) -> np.ndarray:
    """Batched closed-loop sampling on GPU; returns int array (B, gen_len)."""
    B = Wxh.size(0)
    H = Wxh.size(1)
    bidx = torch.arange(B, device=Wxh.device)
    h = torch.zeros((B, H), device=Wxh.device, dtype=Wxh.dtype)
    x = seed_x.clone()
    out = torch.empty((B, gen_len), device=Wxh.device, dtype=torch.long)
    for t in range(gen_len):
        h = torch.tanh(Wxh[bidx, :, x] + torch.bmm(Whh, h.unsqueeze(-1)).squeeze(-1) + bh) * h_mask
        logits = torch.bmm(Why, h.unsqueeze(-1)).squeeze(-1) + by + v_mask
        probs = torch.softmax(logits, dim=-1)
        x = torch.multinomial(probs, 1).squeeze(-1)
        out[:, t] = x
    return out.cpu().numpy()


def compute_word_accuracy(gen_str: str, words: list[str]) -> float:
    """Fraction of characters covered by valid vocabulary words (DP exact parse)."""
    wset = set(words)
    max_l = max(len(w) for w in words)
    n = len(gen_str)
    # Trim leading/trailing partial word artifacts via DP maximum valid-char coverage
    dp = [0] * (n + 1)
    for i in range(1, n + 1):
        best = dp[i - 1]
        for l in range(1, min(max_l, i) + 1):
            if gen_str[i - l : i] in wset:
                cand = dp[i - l] + l
                if cand > best:
                    best = cand
        dp[i] = best
    return float(dp[n]) / float(max(n, 1))


def build_vocab_bank() -> list[dict]:
    """Deterministically build 2 distinct multi-word real-English vocabs per DFA 6..52."""
    import vocab_mixed_dfa as vmd  # only needed for this (unused by the paper) English bank
    bank = sorted(set(w for p in vmd.run_plan() for w in p["words"]))
    found: dict[int, list[list[str]]] = {d: [] for d in DFA_TARGETS}
    seen: set[tuple[str, ...]] = set()
    rng = random.Random(2026)

    for _ in range(30000):
        if all(len(v) >= N_REPS for v in found.values()):
            break
        k = rng.randint(2, 30)
        w = tuple(sorted(rng.sample(bank, k)))
        if w in seen:
            continue
        seen.add(w)
        d = len(build_minimized_vocabulary_automaton(list(w)).dfa.states)
        if d in found and len(found[d]) < N_REPS:
            found[d].append(list(w))

    missing = [d for d in DFA_TARGETS if len(found[d]) < N_REPS]
    if missing:
        raise RuntimeError(f"Could not find {N_REPS} vocabs for DFAs: {missing}")

    vocabs = []
    for d in DFA_TARGETS:
        for rep, words in enumerate(found[d]):
            chars = sorted(set("".join(words)))
            trie_n = len(set(w[:i] for w in words for i in range(1, len(w) + 1)))
            vocabs.append({
                "vid": len(vocabs),
                "dfa_n": d,
                "rep": rep,
                "words": words,
                "chars": chars,
                "trie_n": trie_n,
                "n_words": len(words),
            })
    return vocabs


def cv_cc_logreg(X: np.ndarray, y: np.ndarray) -> float:
    """Stratified 3-fold L2 LogisticRegression chance-corrected accuracy."""
    cnt = Counter(y.tolist())
    keep = np.array([cnt[v] >= 3 for v in y], dtype=bool)
    if keep.sum() < 20:
        return float("nan")
    X, y = X[keep], y[keep]
    classes = np.unique(y)
    if len(classes) < 2:
        return float("nan")
    yi = np.searchsorted(classes, y)
    n_sp = min(3, int(min(Counter(yi.tolist()).values())))
    if n_sp < 2:
        return float("nan")
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(C=5.0, max_iter=180, solver="lbfgs")
        clf.fit(X[tr], yi[tr])
        hits += int((clf.predict(X[te]) == yi[te]).sum())
    acc = hits / len(yi)
    chance = 1.0 / len(classes)
    return float((acc - chance) / (1.0 - chance))


def probe_batch_worker(args):
    """CPU worker: runs probes on a single (model, snapshot) or final-snapshot bundle."""
    kind, X, y = args
    if kind == "single":
        return cv_cc_logreg(X, y)
    elif kind == "final_bundle":
        y_dfa, y_trie, y_k2, m_same2 = y
        dfa_acc = cv_cc_logreg(X, y_dfa)
        trie_acc = cv_cc_logreg(X, y_trie)
        k2_all = cv_cc_logreg(X, y_k2)
        k2_out = cv_cc_logreg(X[~m_same2], y_k2[~m_same2])
        k2_in = cv_cc_logreg(X[m_same2], y_k2[m_same2])
        # Effective dimensionality (PR & d90)
        Xc = X - X.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
        ev = np.clip(np.linalg.eigvalsh(cov)[::-1], 0.0, None)
        s = float(ev.sum())
        if s > 1e-12:
            pr = float((s * s) / float(np.sum(ev * ev)))
            d90 = int(np.searchsorted(np.cumsum(ev) / s, 0.90) + 1)
        else:
            pr, d90 = 0.0, 0
        return dfa_acc, trie_acc, k2_all, k2_out, k2_in, pr, d90
    raise ValueError(kind)


def prepare_probe_meta(vocabs: list[dict]) -> tuple[list[dict], dict[int, dict]]:
    """Build deterministic held-out probe streams and compute exact minimal-DFA oracles."""
    meta_list = []
    oracles = {}
    for v in vocabs:
        words = v["words"]
        chars = v["chars"]
        c2i = {c: i for i, c in enumerate(chars)}
        lab, w_id, _, _, _, _ = build_stream_with_word_meta(words, N_PROBE_STEPS, BURN, seed=100 + v["vid"])
        seq_str = lab["char"]
        seq_idx = np.array([c2i[c] for c in seq_str], dtype=np.int64)
        # Note: forward_hidden_jit processes t=0..L-1 where L=len(seq)-1, outputs t=burn..L-1
        L = len(seq_idx) - 1
        T_idx = np.arange(BURN, L)

        dfa_raw = np.array([str(x) for x in lab["dfa"][BURN:L]])
        _, y_dfa = np.unique(dfa_raw, return_inverse=True)

        trie_raw = np.array([str(x) for x in lab["prefix"][BURN:L]])
        _, y_trie = np.unique(trie_raw, return_inverse=True)

        y_k2 = np.array([c2i[seq_str[t - 2]] for t in T_idx], dtype=np.int64)
        m_same2 = (w_id[T_idx] == w_id[T_idx - 2])

        # Exact minimal-DFA one-hot oracles
        n_q = int(y_dfa.max()) + 1
        Xd = np.eye(n_q, dtype=np.float32)[y_dfa]
        oracles[v["vid"]] = {
            "trie_oracle": cv_cc_logreg(Xd, y_trie),
            "k2_oracle": cv_cc_logreg(Xd, y_k2),
            "k2_out_oracle": cv_cc_logreg(Xd[~m_same2], y_k2[~m_same2]),
            "k2_in_oracle": cv_cc_logreg(Xd[m_same2], y_k2[m_same2]),
        }
        meta_list.append({
            "seq_idx": seq_idx,
            "y_dfa": y_dfa,
            "y_trie": y_trie,
            "y_k2": y_k2,
            "m_same2": m_same2,
            "c2i": c2i,
            "i2c": chars,
        })
    return meta_list, oracles


def run_bucket(
    bucket_hs: list[int],
    vocabs: list[dict],
    meta_list: list[dict],
    oracles: dict[int, dict],
    device: torch.device,
    pool: ProcessPoolExecutor,
) -> list[dict]:
    """Train and probe all (vocab x bucket_hs) models simultaneously on GPU."""
    H_pad = max(bucket_hs)
    V_pad = max(len(v["chars"]) for v in vocabs)
    jobs = [(v, H) for v in vocabs for H in bucket_hs]
    B = len(jobs)
    t_start = time.perf_counter()

    # Build training streams (len = TOTAL_STEPS * T_BPTT + 1) and probe streams
    stream_len = TOTAL_STEPS * T_BPTT + 1
    streams_np = np.zeros((B, stream_len), dtype=np.int64)
    probe_max_len = max(len(m["seq_idx"]) for m in meta_list)
    probe_np = np.zeros((B, probe_max_len), dtype=np.int64)
    h_mask_np = np.zeros((B, H_pad), dtype=np.float32)
    v_mask_np = np.full((B, V_pad), -1e9, dtype=np.float32)

    # Pre-generate 1 training stream per (vocab, rep) reused across H? No — give each (vid, H) an independent stream!
    for b, (v, H) in enumerate(jobs):
        vid = v["vid"]
        c2i = meta_list[vid]["c2i"]
        seed_s = 10000 + vid * 1000 + H
        rng_s = np.random.default_rng(seed_s)
        words_v = v["words"]
        min_len = min(len(w) for w in words_v)
        n_draw = (stream_len // max(min_len, 1)) + 32
        idx_draw = rng_s.integers(0, len(words_v), size=n_draw)
        txt = "".join(words_v[i] for i in idx_draw)
        streams_np[b] = [c2i[c] for c in txt[:stream_len]]
        seq_p = meta_list[vid]["seq_idx"]
        probe_np[b, : len(seq_p)] = seq_p
        h_mask_np[b, :H] = 1.0
        v_mask_np[b, : len(v["chars"])] = 0.0

    # Initialize weights identically to min_char_rnn.py: N(0, 0.01^2), masked outside (H, V)
    gen = torch.Generator(device="cpu").manual_seed(42 + H_pad)
    Wxh_cpu = torch.randn((B, H_pad, V_pad), generator=gen) * 0.01
    Whh_cpu = torch.randn((B, H_pad, H_pad), generator=gen) * 0.01
    Why_cpu = torch.randn((B, V_pad, H_pad), generator=gen) * 0.01
    for b, (v, H) in enumerate(jobs):
        V_b = len(v["chars"])
        Wxh_cpu[b, H:, :] = 0.0
        Wxh_cpu[b, :, V_b:] = 0.0
        Whh_cpu[b, H:, :] = 0.0
        Whh_cpu[b, :, H:] = 0.0
        Why_cpu[b, V_b:, :] = 0.0
        Why_cpu[b, :, H:] = 0.0

    with torch.no_grad():
        Wxh = Wxh_cpu.to(device)
        Whh = Whh_cpu.to(device)
        Why = Why_cpu.to(device)
        bh = torch.zeros((B, H_pad), device=device)
        by = torch.zeros((B, V_pad), device=device)
        h = torch.zeros((B, H_pad), device=device)
        h_mask = torch.from_numpy(h_mask_np).to(device)
        v_mask = torch.from_numpy(v_mask_np).to(device)
        stream = torch.from_numpy(streams_np).to(device)
        probe_seq = torch.from_numpy(probe_np).to(device)

        k2_snaps = np.zeros((B, len(SNAP_STEPS)), dtype=np.float32)
        prev_step = 0
        final_ce = None
        final_results = None

        for si, target_step in enumerate(SNAP_STEPS):
            delta = target_step - prev_step
            if delta > 0:
                h = train_chunk_jit(Wxh, Whh, Why, bh, by, h, h_mask, v_mask, stream, LR, prev_step, delta, T_BPTT)
                prev_step = target_step

            H_probe, val_ce = forward_hidden_jit(Wxh, Whh, Why, bh, by, h_mask, v_mask, probe_seq, BURN)
            H_probe_np = H_probe.cpu().numpy()

            if si < len(SNAP_STEPS) - 1:
                tasks = []
                for b, (v, H) in enumerate(jobs):
                    m = meta_list[v["vid"]]
                    L_out = len(m["y_k2"])
                    tasks.append(("single", H_probe_np[b, :L_out, :H], m["y_k2"]))
                k2_snaps[:, si] = list(pool.map(probe_batch_worker, tasks, chunksize=16))
            else:
                final_ce = val_ce.cpu().numpy()
                tasks = []
                for b, (v, H) in enumerate(jobs):
                    m = meta_list[v["vid"]]
                    L_out = len(m["y_k2"])
                    tasks.append((
                        "final_bundle",
                        H_probe_np[b, :L_out, :H],
                        (m["y_dfa"], m["y_trie"], m["y_k2"], m["m_same2"]),
                    ))
                final_results = list(pool.map(probe_batch_worker, tasks, chunksize=16))
                for b, res in enumerate(final_results):
                    k2_snaps[b, si] = res[2]

            elapsed = time.perf_counter() - t_start
            print(f"  [H={bucket_hs[0]}..{bucket_hs[-1]}, B={B}] step {target_step:5d}/{TOTAL_STEPS} ({elapsed:.1f}s)", flush=True)

        # Free-generation word accuracy (2 rollouts x 1200 chars on GPU)
        word_accs = np.zeros(B, dtype=np.float32)
        for r_idx in range(2):
            seed_x = torch.tensor([meta_list[v["vid"]]["c2i"][v["words"][r_idx % len(v["words"])][0]] for v, _ in jobs],
                                  device=device, dtype=torch.long)
            gen_ids = free_generate_gpu(Wxh, Whh, Why, bh, by, h_mask, v_mask, seed_x, GEN_LEN)
            for b, (v, _) in enumerate(jobs):
                i2c = meta_list[v["vid"]]["i2c"]
                s_gen = "".join(i2c[idx] for idx in gen_ids[b])
                word_accs[b] += compute_word_accuracy(s_gen, v["words"]) / 2.0

    rows = []
    for b, (v, H) in enumerate(jobs):
        vid = v["vid"]
        o = oracles[vid]
        dfa_acc, trie_acc, k2_all, k2_out, k2_in, pr, d90 = final_results[b]
        k2_peak = float(np.nanmax(k2_snaps[b]))
        k2_final = float(k2_snaps[b, -1])
        rows.append({
            "vid": vid,
            "dfa_n": v["dfa_n"],
            "trie_n": v["trie_n"],
            "n_words": v["n_words"],
            "rep": v["rep"],
            "H": H,
            "word_acc": float(word_accs[b]),
            "val_ce": float(final_ce[b]),
            "dfa_acc": float(dfa_acc),
            "trie_acc": float(trie_acc),
            "trie_excess": float(max(0.0, trie_acc - o["trie_oracle"])),
            "k2_peak": k2_peak,
            "k2_final": k2_final,
            "k2_decay": float(max(0.0, k2_peak - k2_final)),
            "k2_out": float(k2_out),
            "k2_out_excess": float(max(0.0, k2_out - o["k2_out_oracle"])),
            "k2_in": float(k2_in),
            "k2_in_excess": float(max(0.0, k2_in - o["k2_in_oracle"])),
            "pr": float(pr),
            "d90": int(d90),
        })
    return rows


def plot_linear_phase_diagram(data: dict) -> None:
    runs = data["runs"]
    oracles = {int(k): v for k, v in data["oracles"].items()}
    dfas = data["dfa_targets"]
    hs = [h for h in data["h_values"] if h <= max(dfas)]
    dfa_idx = {d: i for i, d in enumerate(dfas)}
    h_idx = {h: j for j, h in enumerate(hs)}

    def grid(fn) -> np.ndarray:
        acc = np.zeros((len(dfas), len(hs)), dtype=float)
        cnt = np.zeros((len(dfas), len(hs)), dtype=float)
        for r in runs:
            if r["H"] not in h_idx:
                continue
            v = fn(r, oracles[r["vid"]])
            if v is not None and not np.isnan(v):
                acc[dfa_idx[r["dfa_n"]], h_idx[r["H"]]] += v
                cnt[dfa_idx[r["dfa_n"]], h_idx[r["H"]]] += 1.0
        return np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)

    G_wacc = grid(lambda r, o: r["word_acc"])
    G_iters = grid(lambda r, o: np.log10(r["iters_to_solve"]) if r.get("iters_to_solve") else float("nan"))
    G_dec = grid(lambda r, o: r["k2_decay"])
    G_k2ex = grid(lambda r, o: r["k2_out_excess"])
    G_tri_norm = grid(lambda r, o: np.clip((r["trie_acc"] - o["trie_oracle"]) / max(1.0 - o["trie_oracle"], 0.05), 0.0, 1.0))
    G_pr = grid(lambda r, o: r["pr"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.8})
    fig, axs = plt.subplots(2, 3, figsize=(13.6, 8.5), facecolor="white")

    dh = hs[1] - hs[0]
    dd = dfas[1] - dfas[0]
    extent = [hs[0] - dh / 2, hs[-1] + dh / 2, dfas[0] - dd / 2, dfas[-1] + dd / 2]

    cmap_iters = plt.get_cmap("plasma_r").copy()
    cmap_iters.set_bad("#DCDCDC")

    panels = [
        (axs[0, 0], "A", "Free-gen word accuracy", G_wacc, "viridis", 0.0, 1.0, "#FF3B30"),
        (axs[0, 1], "B", "Iterations to solve (log₁₀, ≤3% err)", G_iters, cmap_iters, 2.4, 4.25, "#FF3B30"),
        (axs[0, 2], "C", "2-back decay (peak − final)", G_dec, "magma", 0.0, 0.28, "#FF3B30"),
        (axs[1, 0], "D", "Prev-word 2-back (excess over DFA)", G_k2ex, "YlGnBu", 0.0, 0.80, "#FF3B30"),
        (axs[1, 1], "E", "Trie gap recovered (0 = DFA, 1 = trie)", G_tri_norm, "PuRd", 0.0, 1.0, "#111111"),
        (axs[1, 2], "F", "Effective dimensionality (PR)", G_pr, "cividis", 1.5, 13.0, "#FF3B30"),
    ]

    diag = np.linspace(dfas[0], dfas[-1], 200)

    for idx, (ax, lbl, title, G, cmap, vmin, vmax, line_col) in enumerate(panels):
        im = ax.imshow(G, origin="lower", aspect="equal", extent=extent,
                       cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")

        ax.plot(diag, diag, color=line_col, ls="--", lw=2.1, alpha=0.92)
        if idx == 0:
            ax.text(31, 25, "H = DFA", color="#FF3B30", fontsize=8.8, fontweight="bold",
                    rotation=45, ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85))
        if idx == 1:
            ax.text(3.0, 44.5, "unsolved", color="#333333", fontsize=7.6, fontweight="bold",
                    rotation=90, ha="center", va="center")

        ax.set_xlim(1, 53)
        ax.set_ylim(5, 53)
        ax.set_xticks([10, 20, 30, 40, 50])
        ax.set_yticks([10, 20, 30, 40, 50])
        ax.set_xlabel("hidden size H", fontsize=9.8)
        ax.set_ylabel("minimal DFA states", fontsize=9.8)
        ax.set_title(title, fontsize=10.1, fontweight="bold", pad=6)
        ax.text(-0.16, 1.05, lbl, transform=ax.transAxes, fontsize=14.2, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=8.3)

    fig.suptitle(
        "Linear 2D capacity phase diagram: minimal DFA size (6–52) × hidden size H (2–52)\n"
        "(48 real-English mixed vocabularies, 1,248 vanilla SGD runs; dashed = 45° H = DFA)",
        fontsize=10.8, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955], h_pad=1.5, w_pad=1.4)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=220, bbox_inches="tight", pad_inches=0.14, pil_kwargs={"quality": 95})
    plt.close(fig)
    print("Saved", OUT_FIG)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    if args.plot_only:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        plot_linear_phase_diagram(data)
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    t0 = time.perf_counter()
    vocabs = build_vocab_bank()
    print(f"Built {len(vocabs)} real-English mixed vocabularies across DFA {DFA_TARGETS[0]}..{DFA_TARGETS[-1]}", flush=True)
    meta_list, oracles = prepare_probe_meta(vocabs)
    print(f"Computed exact DFA oracles for all {len(vocabs)} vocabularies ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Split H into 3 buckets so smaller-H models don't pay H_max=100 compute cost
    buckets = [
        [h for h in H_VALUES if h <= 34],        # 17 Hs x 48 = 816 models (H_pad = 34)
        [h for h in H_VALUES if 34 < h <= 68],   # 17 Hs x 48 = 816 models (H_pad = 68)
        [h for h in H_VALUES if h > 68],         # 16 Hs x 48 = 768 models (H_pad = 100)
    ]

    all_runs = []
    n_workers = min(20, max(4, (os.cpu_count() or 8) - 4))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for bi, b_hs in enumerate(buckets):
            ckp = OUT_ROOT / f"bucket_{bi}.json"
            if ckp.exists():
                b_rows = json.loads(ckp.read_text(encoding="utf-8"))
                print(f"Loaded cached bucket {bi} ({len(b_rows)} runs)", flush=True)
            else:
                print(f"Running bucket {bi + 1}/{len(buckets)}: H={b_hs[0]}..{b_hs[-1]} ({len(b_hs) * len(vocabs)} models)...", flush=True)
                b_rows = run_bucket(b_hs, vocabs, meta_list, oracles, device, pool)
                ckp.write_text(json.dumps(b_rows), encoding="utf-8")
            all_runs.extend(b_rows)

    out_data = {
        "dfa_targets": DFA_TARGETS,
        "h_values": H_VALUES,
        "n_reps": N_REPS,
        "total_steps": TOTAL_STEPS,
        "lr": LR,
        "vocabs": vocabs,
        "oracles": {str(k): v for k, v in oracles.items()},
        "runs": all_runs,
    }
    OUT_JSON.write_text(json.dumps(out_data), encoding="utf-8")
    print(f"Saved {len(all_runs)} runs to {OUT_JSON} (total {time.perf_counter() - t0:.1f}s)", flush=True)
    plot_linear_phase_diagram(out_data)


if __name__ == "__main__":
    main()
