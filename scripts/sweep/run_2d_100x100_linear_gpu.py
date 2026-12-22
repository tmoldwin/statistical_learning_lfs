"""Comprehensive 4-replicate square 100x100 linear 2D (DFA x H) vanilla SGD sweep
with BOTH 1-back and 2-back probes.

Grid (100% linear, uniform step = 4 on both axes):
  - Minimal DFA states: 4, 8, 12, ..., 100  (25 linear rows)
    -> 4 distinct artificial prefix-free mixed-length (4-6 char) vocabularies per DFA = 100 vocabs
  - Hidden size H:      4, 8, 12, ..., 100  (25 linear columns)
  - Total models:       25 x 25 x 4 = 2,500 full vanilla SGD Elman RNNs
    (lr = 0.01, grad clip [-5, 5], T = 16, 25,000 steps, no dropout, no L2).

Computes in one pass:
  - Iterations to solve (word acc >= 0.97, evaluated every 500 steps; NaN = unsolved)
  - 1-back decay & 2-back decay (peak - final across 12 log-spaced snapshots)
  - Prev-word 1-back excess & prev-word 2-back excess over exact minimal-DFA oracles
  - Normalized trie gap recovered (0 = DFA oracle, 1 = full trie)
  - Effective dimensionality (PR)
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "paper_figures" / "lib")]

from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from probe_utils import build_stream_with_word_meta  # noqa: E402
from run_2d_dfa_h_linear_gpu import (  # noqa: E402
    BURN,
    LR,
    N_PROBE_STEPS,
    T_BPTT,
    compute_word_accuracy,
    cv_cc_logreg,
    forward_hidden_jit,
    free_generate_gpu,
    train_chunk_jit,
)

OUT_ROOT = REPO / "experiments" / "sgd_2d_100x100_4rep"
OUT_JSON = OUT_ROOT / "dfa_h_100x100_4rep.json"
OUT_FIG = REPO / "paper" / "figures" / "compare" / "fig_dfa_h_capacity_phase.jpg"

DFA_TARGETS = list(range(4, 101, 4))     # 25 linear rows: 4, 8, ..., 100
H_VALUES = list(range(4, 101, 4))        # 25 linear cols: 4, 8, ..., 100
N_REPS = 4                               # 4 distinct artificial vocabs per DFA = 100 vocabs
TOTAL_STEPS = 25000
EVAL_EVERY = 500
TARGET_ACC = 0.97
GEN_LEN = 800
SNAP_STEPS = [0, 150, 350, 650, 1100, 1800, 3000, 5000, 8000, 12000, 18000, 25000]
ALPHABET = list("abcdefghiklmnoprstuv")  # 20 letters


def build_100x100_vocab_bank() -> list[dict]:
    """Build 4 distinct artificial prefix-free mixed-length (4-6 char) vocabs per DFA 4..100."""
    rng = random.Random(2026)
    found: dict[int, list[list[str]]] = {d: [] for d in DFA_TARGETS}
    seen: set[tuple[str, ...]] = set()

    # For DFA=4, use 2-word 3-letter rhyming pairs with distinct letters (exact DFA=4)
    for _ in range(N_REPS):
        while True:
            c1, c2, s1, s2 = rng.sample(ALPHABET, 4)
            w = sorted([c1 + s1 + s2, c2 + s1 + s2])
            if tuple(w) not in seen and len(build_minimized_vocabulary_automaton(w).dfa.states) == 4:
                seen.add(tuple(w))
                found[4].append(w)
                break

    for target in DFA_TARGETS[1:]:
        attempts = 0
        while len(found[target]) < N_REPS:
            attempts += 1
            if attempts > 25000:
                raise RuntimeError(f"Could not find {N_REPS} vocabs for DFA={target}")
            nw = max(2, int(round(target / 3.8)) + rng.randint(-3, 4))
            words: list[str] = []
            while len(words) < nw:
                w = "".join(rng.choices(ALPHABET, k=rng.choice((4, 5, 6))))
                if any(w.startswith(u) or u.startswith(w) for u in words):
                    continue
                words.append(w)
            wt = tuple(sorted(words))
            if wt in seen:
                continue
            d = len(build_minimized_vocabulary_automaton(list(wt)).dfa.states)
            if d in found and len(found[d]) < N_REPS:
                seen.add(wt)
                found[d].append(list(wt))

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


def prepare_probe_meta_12(vocabs: list[dict]) -> tuple[list[dict], dict[int, dict]]:
    """Build deterministic held-out probe streams and compute exact DFA oracles for 1-back & 2-back."""
    meta_list = []
    oracles = {}
    # Use slightly longer probe stream (2000 steps) so prev-word 1-back (~20% of steps = ~400 samples) is rock-solid
    n_steps = max(N_PROBE_STEPS, 2000)
    for v in vocabs:
        words = v["words"]
        chars = v["chars"]
        c2i = {c: i for i, c in enumerate(chars)}
        lab, w_id, _, _, _, _ = build_stream_with_word_meta(words, n_steps, BURN, seed=100 + v["vid"])
        seq_str = lab["char"]
        seq_idx = np.array([c2i[c] for c in seq_str], dtype=np.int64)
        L = len(seq_idx) - 1
        T_idx = np.arange(BURN, L)

        dfa_raw = np.array([str(x) for x in lab["dfa"][BURN:L]])
        _, y_dfa = np.unique(dfa_raw, return_inverse=True)

        trie_raw = np.array([str(x) for x in lab["prefix"][BURN:L]])
        _, y_trie = np.unique(trie_raw, return_inverse=True)

        y_k1 = np.array([c2i[seq_str[t - 1]] for t in T_idx], dtype=np.int64)
        y_k2 = np.array([c2i[seq_str[t - 2]] for t in T_idx], dtype=np.int64)
        m_same1 = (w_id[T_idx] == w_id[T_idx - 1])
        m_same2 = (w_id[T_idx] == w_id[T_idx - 2])

        n_q = int(y_dfa.max()) + 1
        Xd = np.eye(n_q, dtype=np.float32)[y_dfa]
        oracles[v["vid"]] = {
            "trie_oracle": cv_cc_logreg(Xd, y_trie),
            "k1_oracle": cv_cc_logreg(Xd, y_k1),
            "k1_out_oracle": cv_cc_logreg(Xd[~m_same1], y_k1[~m_same1]),
            "k2_oracle": cv_cc_logreg(Xd, y_k2),
            "k2_out_oracle": cv_cc_logreg(Xd[~m_same2], y_k2[~m_same2]),
        }
        meta_list.append({
            "seq_idx": seq_idx,
            "y_dfa": y_dfa,
            "y_trie": y_trie,
            "y_k1": y_k1,
            "y_k2": y_k2,
            "m_same1": m_same1,
            "m_same2": m_same2,
            "c2i": c2i,
            "i2c": chars,
        })
    return meta_list, oracles


def probe_worker_12(args):
    kind, X, y = args
    if kind == "k12_snap":
        y_k1, y_k2 = y
        return cv_cc_logreg(X, y_k1), cv_cc_logreg(X, y_k2)
    elif kind == "final_12":
        y_dfa, y_trie, y_k1, m_same1, y_k2, m_same2 = y
        dfa_acc = cv_cc_logreg(X, y_dfa)
        trie_acc = cv_cc_logreg(X, y_trie)
        k1_all = cv_cc_logreg(X, y_k1)
        k1_out = cv_cc_logreg(X[~m_same1], y_k1[~m_same1])
        k2_all = cv_cc_logreg(X, y_k2)
        k2_out = cv_cc_logreg(X[~m_same2], y_k2[~m_same2])
        Xc = X - X.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
        ev = np.clip(np.linalg.eigvalsh(cov)[::-1], 0.0, None)
        s = float(ev.sum())
        if s > 1e-12:
            pr = float((s * s) / float(np.sum(ev * ev)))
            d90 = int(np.searchsorted(np.cumsum(ev) / s, 0.90) + 1)
        else:
            pr, d90 = 0.0, 0
        return dfa_acc, trie_acc, k1_all, k1_out, k2_all, k2_out, pr, d90
    raise ValueError(kind)


def run_bucket(
    bucket_hs: list[int],
    bucket_vocabs: list[dict],
    meta_list: list[dict],
    oracles: dict[int, dict],
    device: torch.device,
    pool: ProcessPoolExecutor,
    tag: str,
) -> list[dict]:
    H_pad = max(bucket_hs)
    V_pad = max(len(v["chars"]) for v in bucket_vocabs)
    jobs = [(v, H) for v in bucket_vocabs for H in bucket_hs]
    B = len(jobs)
    t0 = time.perf_counter()

    stream_len = TOTAL_STEPS * T_BPTT + 1
    streams_np = np.zeros((B, stream_len), dtype=np.int64)
    probe_max_len = max(len(meta_list[v["vid"]]["seq_idx"]) for v in bucket_vocabs)
    probe_np = np.zeros((B, probe_max_len), dtype=np.int64)
    h_mask_np = np.zeros((B, H_pad), dtype=np.float32)
    v_mask_np = np.full((B, V_pad), -1e9, dtype=np.float32)

    for b, (v, H) in enumerate(jobs):
        vid = v["vid"]
        c2i = meta_list[vid]["c2i"]
        rng_s = np.random.default_rng(30000 + vid * 1000 + H)
        words_v = v["words"]
        min_len = min(len(w) for w in words_v)
        n_draw = (stream_len // max(min_len, 1)) + 32
        txt = "".join(words_v[i] for i in rng_s.integers(0, len(words_v), size=n_draw))
        streams_np[b] = [c2i[c] for c in txt[:stream_len]]
        seq_p = meta_list[vid]["seq_idx"]
        probe_np[b, : len(seq_p)] = seq_p
        h_mask_np[b, :H] = 1.0
        v_mask_np[b, : len(v["chars"])] = 0.0

    gen = torch.Generator(device="cpu").manual_seed(100 + H_pad + bucket_vocabs[0]["rep"] * 17)
    Wxh_cpu = torch.randn((B, H_pad, V_pad), generator=gen) * 0.01
    Whh_cpu = torch.randn((B, H_pad, H_pad), generator=gen) * 0.01
    Why_cpu = torch.randn((B, V_pad, H_pad), generator=gen) * 0.01
    for b, (v, H) in enumerate(jobs):
        V_b = len(v["chars"])
        Wxh_cpu[b, H:, :] = 0.0; Wxh_cpu[b, :, V_b:] = 0.0
        Whh_cpu[b, H:, :] = 0.0; Whh_cpu[b, :, H:] = 0.0
        Why_cpu[b, V_b:, :] = 0.0; Why_cpu[b, :, H:] = 0.0

    snap_set = {s: i for i, s in enumerate(SNAP_STEPS)}
    eval_set = set(range(EVAL_EVERY, TOTAL_STEPS + 1, EVAL_EVERY))
    milestones = sorted(set(SNAP_STEPS) | eval_set)

    k1_snaps = np.zeros((B, len(SNAP_STEPS)), dtype=np.float32)
    k2_snaps = np.zeros((B, len(SNAP_STEPS)), dtype=np.float32)
    solved_at = np.full(B, np.nan, dtype=np.float32)
    seed_x = torch.tensor([meta_list[v["vid"]]["c2i"][v["words"][0][0]] for v, _ in jobs],
                          device=device, dtype=torch.long)

    with torch.no_grad():
        Wxh = Wxh_cpu.to(device); Whh = Whh_cpu.to(device); Why = Why_cpu.to(device)
        bh = torch.zeros((B, H_pad), device=device); by = torch.zeros((B, V_pad), device=device)
        h = torch.zeros((B, H_pad), device=device)
        h_mask = torch.from_numpy(h_mask_np).to(device)
        v_mask = torch.from_numpy(v_mask_np).to(device)
        stream = torch.from_numpy(streams_np).to(device)
        probe_seq = torch.from_numpy(probe_np).to(device)

        prev_step = 0
        final_ce = None
        final_results = None

        for step in milestones:
            delta = step - prev_step
            if delta > 0:
                h = train_chunk_jit(Wxh, Whh, Why, bh, by, h, h_mask, v_mask, stream, LR, prev_step, delta, T_BPTT)
                prev_step = step

            if step in eval_set:
                unsolved = np.where(np.isnan(solved_at))[0]
                if len(unsolved) > 0:
                    gen_ids = free_generate_gpu(Wxh, Whh, Why, bh, by, h_mask, v_mask, seed_x, GEN_LEN)
                    for b in unsolved:
                        v = jobs[b][0]
                        s_gen = "".join(v["chars"][idx] for idx in gen_ids[b])
                        if compute_word_accuracy(s_gen, v["words"]) >= TARGET_ACC:
                            solved_at[b] = float(step)

            if step in snap_set:
                si = snap_set[step]
                H_probe, val_ce = forward_hidden_jit(Wxh, Whh, Why, bh, by, h_mask, v_mask, probe_seq, BURN)
                H_probe_np = H_probe.cpu().numpy()
                if si < len(SNAP_STEPS) - 1:
                    tasks = [
                        ("k12_snap", H_probe_np[b, : len(meta_list[v["vid"]]["y_k2"]), :H],
                         (meta_list[v["vid"]]["y_k1"], meta_list[v["vid"]]["y_k2"]))
                        for b, (v, H) in enumerate(jobs)
                    ]
                    res_s = list(pool.map(probe_worker_12, tasks, chunksize=16))
                    for b, (v1, v2) in enumerate(res_s):
                        k1_snaps[b, si] = v1
                        k2_snaps[b, si] = v2
                else:
                    final_ce = val_ce.cpu().numpy()
                    tasks = [
                        ("final_12", H_probe_np[b, : len(meta_list[v["vid"]]["y_k2"]), :H],
                         (meta_list[v["vid"]]["y_dfa"], meta_list[v["vid"]]["y_trie"],
                          meta_list[v["vid"]]["y_k1"], meta_list[v["vid"]]["m_same1"],
                          meta_list[v["vid"]]["y_k2"], meta_list[v["vid"]]["m_same2"]))
                        for b, (v, H) in enumerate(jobs)
                    ]
                    final_results = list(pool.map(probe_worker_12, tasks, chunksize=16))
                    for b, res in enumerate(final_results):
                        k1_snaps[b, si] = res[2]
                        k2_snaps[b, si] = res[4]
                n_sol = int(np.sum(~np.isnan(solved_at)))
                print(f"  [{tag}, B={B}] step {step:5d}/{TOTAL_STEPS} solved={n_sol}/{B} ({time.perf_counter()-t0:.1f}s)", flush=True)

    rows = []
    for b, (v, H) in enumerate(jobs):
        vid = v["vid"]
        o = oracles[vid]
        dfa_acc, trie_acc, k1_all, k1_out, k2_all, k2_out, pr, d90 = final_results[b]
        k1_peak = float(np.nanmax(k1_snaps[b]))
        k1_final = float(k1_snaps[b, -1])
        k2_peak = float(np.nanmax(k2_snaps[b]))
        k2_final = float(k2_snaps[b, -1])
        rows.append({
            "vid": vid,
            "dfa_n": v["dfa_n"],
            "trie_n": v["trie_n"],
            "n_words": v["n_words"],
            "rep": v["rep"],
            "H": H,
            "iters_to_solve": None if np.isnan(solved_at[b]) else float(solved_at[b]),
            "val_ce": float(final_ce[b]),
            "dfa_acc": float(dfa_acc),
            "trie_acc": float(trie_acc),
            "trie_excess": float(max(0.0, trie_acc - o["trie_oracle"])),
            "k1_peak": k1_peak,
            "k1_final": k1_final,
            "k1_decay": float(max(0.0, k1_peak - k1_final)),
            "k1_out": float(k1_out),
            "k1_out_excess": float(max(0.0, k1_out - o["k1_out_oracle"])),
            "k2_peak": k2_peak,
            "k2_final": k2_final,
            "k2_decay": float(max(0.0, k2_peak - k2_final)),
            "k2_out": float(k2_out),
            "k2_out_excess": float(max(0.0, k2_out - o["k2_out_oracle"])),
            "pr": float(pr),
            "d90": int(d90),
        })
    return rows


def plot_100x100_phase_diagram(data: dict) -> None:
    runs = data["runs"]
    oracles = {int(k): v for k, v in data["oracles"].items()}
    dfas = data["dfa_targets"]
    hs = data["h_values"]
    dfa_idx = {d: i for i, d in enumerate(dfas)}
    h_idx = {h: j for j, h in enumerate(hs)}

    def grid(fn) -> np.ndarray:
        vals: list[list[list[float]]] = [[[] for _ in hs] for _ in dfas]
        for r in runs:
            v = fn(r, oracles[r["vid"]])
            if v is not None and not np.isnan(v):
                vals[dfa_idx[r["dfa_n"]]][h_idx[r["H"]]].append(float(v))
        G = np.full((len(dfas), len(hs)), np.nan, dtype=float)
        for i in range(len(dfas)):
            for j in range(len(hs)):
                if vals[i][j]:
                    G[i, j] = float(np.mean(vals[i][j]))
        return G

    G_iters = grid(lambda r, o: np.log10(r["iters_to_solve"]) if r.get("iters_to_solve") else float("nan"))
    G_k1dec = grid(lambda r, o: r["k1_decay"])
    G_k1in = grid(lambda r, o: np.clip(r["k1_in"], 0.0, 1.0))
    G_k1out = grid(lambda r, o: np.clip(r["k1_out"], 0.0, 1.0))
    G_trie = grid(lambda r, o: np.clip(r["trie_acc"], 0.0, 1.0))
    G_pr = grid(lambda r, o: r["pr"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.6})
    fig, axs = plt.subplots(2, 3, figsize=(13.8, 8.6), facecolor="white")

    dh = hs[1] - hs[0]
    dd = dfas[1] - dfas[0]
    extent = [hs[0] - dh / 2, hs[-1] + dh / 2, dfas[0] - dd / 2, dfas[-1] + dd / 2]

    cmap_iters = plt.get_cmap("plasma_r").copy()
    cmap_iters.set_bad("#DCDCDC")

    panels = [
        (axs[0, 0], "A", "Iterations to solve (log₁₀, ≤3% err)", G_iters, cmap_iters, 2.7, 4.4, "#FF3B30"),
        (axs[0, 1], "B", "1-back decay (peak − final)", G_k1dec, "magma", 0.0, 0.25, "#FF3B30"),
        (axs[0, 2], "C", "Effective dimensionality (PR)", G_pr, "cividis", 1.5, 22.0, "#FF3B30"),
        (axs[1, 0], "D", "Same-word 1-back decoding", G_k1in, "YlGnBu", 0.0, 1.0, "#FF3B30"),
        (axs[1, 1], "E", "Prev-word 1-back decoding", G_k1out, "YlGnBu", 0.0, 1.0, "#FF3B30"),
        (axs[1, 2], "F", "Trie state decoding", G_trie, "PuRd", 0.0, 1.0, "#111111"),
    ]

    diag = np.linspace(dfas[0], dfas[-1], 200)

    for idx, (ax, lbl, title, G, cmap, vmin, vmax, line_col) in enumerate(panels):
        im = ax.imshow(G, origin="lower", aspect="equal", extent=extent,
                       cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.plot(diag, diag, color=line_col, ls="--", lw=2.1, alpha=0.92)
        if idx == 0:
            ax.text(60, 51, "H = DFA", color="#FF3B30", fontsize=8.8, fontweight="bold",
                    rotation=45, ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.86))
            ax.text(6.5, 80, "unsolved", color="#333333", fontsize=8.0, fontweight="bold",
                    rotation=90, ha="center", va="center")

        ax.set_xlim(2, 102)
        ax.set_ylim(2, 102)
        ax.set_xticks([20, 40, 60, 80, 100])
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_xlabel("hidden size H", fontsize=9.8)
        ax.set_ylabel("minimal DFA states", fontsize=9.8)
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=6)
        ax.text(-0.16, 1.05, lbl, transform=ax.transAxes, fontsize=14.2, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=8.2)

    fig.suptitle(
        "Square 100×100 linear 2D capacity phase diagram: minimal DFA (4–100) × hidden size H (4–100)\n"
        "(100 artificial prefix-free vocabularies, 4 replicates/cell = 2,500 vanilla SGD runs; dashed = 45° H = DFA)",
        fontsize=10.6, fontweight="bold", y=0.995,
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
        plot_100x100_phase_diagram(data)
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    t0 = time.perf_counter()
    vocabs = build_100x100_vocab_bank()
    print(f"Built {len(vocabs)} artificial prefix-free vocabs across DFA {DFA_TARGETS[0]}..{DFA_TARGETS[-1]} ({N_REPS}/DFA)", flush=True)
    meta_list, oracles = prepare_probe_meta_12(vocabs)
    print(f"Computed exact 1-back & 2-back DFA oracles for all {len(vocabs)} vocabs ({time.perf_counter() - t0:.1f}s)", flush=True)

    h_buckets = [
        [h for h in H_VALUES if h <= 52],   # 13 Hs
        [h for h in H_VALUES if h > 52],    # 12 Hs
    ]
    rep_groups = [[0, 1], [2, 3]]

    all_runs = []
    n_workers = min(20, max(4, (os.cpu_count() or 8) - 4))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        bi = 0
        for rg in rep_groups:
            v_sub = [v for v in vocabs if v["rep"] in rg]
            for h_sub in h_buckets:
                ckp = OUT_ROOT / f"bucket_{bi}.json"
                tag = f"reps={rg[0]}-{rg[-1]} H={h_sub[0]}..{h_sub[-1]}"
                if ckp.exists():
                    b_rows = json.loads(ckp.read_text(encoding="utf-8"))
                    print(f"Loaded cached bucket {bi} ({tag}, {len(b_rows)} runs)", flush=True)
                else:
                    print(f"Running bucket {bi + 1}/4 ({tag}, {len(h_sub) * len(v_sub)} models)...", flush=True)
                    b_rows = run_bucket(h_sub, v_sub, meta_list, oracles, device, pool, tag)
                    ckp.write_text(json.dumps(b_rows), encoding="utf-8")
                all_runs.extend(b_rows)
                bi += 1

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
    plot_100x100_phase_diagram(out_data)


if __name__ == "__main__":
    main()
