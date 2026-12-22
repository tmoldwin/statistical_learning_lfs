"""Rich rerun of the square 100x100 (DFA x H) artificial vanilla-SGD sweep.

Same 100 artificial prefix-free vocabularies, training streams, initializations, buckets
and hyperparameters as run_2d_100x100_linear_gpu.py, but saves for EVERY run:
  - learning curves every 500 steps: val CE/char and free-generation word error
  - weight snapshots (float16) at SNAP_STEPS
  - per-snapshot probes: minimal DFA, trie, 1-4 back (all), 1-back same-word / prev-word,
    participation ratio, d90, within/between-DFA single-step cosine, mean |unit corr|
  - final: 2-4 back same/prev-word, PCA spectrum, word-identity readouts
    (single-step direct, trie-induced, DFA-induced, first-4-step trajectory)
  - exact one-hot minimal-DFA oracles for every probe

Output: experiments/sgd_2d_100x100_rich/{bucket_i.json, weights_bucket_i.npz, rich.json}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "paper_figures" / "lib")]

# NOTE: torch is imported lazily so that spawned probe workers (which re-import this module)
# never load CUDA DLLs -- loading them in 20+ workers exhausts the Windows commit limit.
from probe_utils import _init_worker, build_meta, probe_worker  # noqa: E402

DFA_TARGETS = list(range(4, 101, 4))
H_VALUES = list(range(4, 101, 4))
N_REPS = 4
TOTAL_STEPS = 25000

OUT_ROOT = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT_JSON = OUT_ROOT / "rich.json"

EVAL_EVERY = 500
TARGET_ACC = 0.97
GEN_LEN = 800
SNAP_STEPS = [0, 50, 150, 250, 350, 500, 650, 1100, 1800, 3000, 5000, 8000, 12000, 18000, 25000]

# ---------------------------------------------------------------- training

def run_bucket(bucket_hs, bucket_vocabs, meta_list, device, pool, tag, w_path):
    """Identical setup to run_2d_100x100_linear_gpu.run_bucket (streams, init, order)."""
    import torch
    from run_2d_dfa_h_linear_gpu import (BURN, LR, T_BPTT, compute_word_accuracy, forward_hidden_jit,
                                         free_generate_gpu, train_chunk_jit)
    H_pad = max(bucket_hs)
    V_pad = max(len(v["chars"]) for v in bucket_vocabs)
    jobs = [(v, H) for v in bucket_vocabs for H in bucket_hs]
    B = len(jobs)
    t0 = time.perf_counter()
    stream_len = TOTAL_STEPS * T_BPTT + 1
    streams_np = np.zeros((B, stream_len), dtype=np.int64)
    probe_max = max(len(meta_list[v["vid"]]["seq_idx"]) for v in bucket_vocabs)
    probe_np = np.zeros((B, probe_max), dtype=np.int64)
    h_mask_np = np.zeros((B, H_pad), dtype=np.float32)
    v_mask_np = np.full((B, V_pad), -1e9, dtype=np.float32)
    for b, (v, H) in enumerate(jobs):
        c2i = meta_list[v["vid"]]["c2i"]
        rng_s = np.random.default_rng(30000 + v["vid"] * 1000 + H)
        wv = v["words"]
        n_draw = (stream_len // max(min(len(w) for w in wv), 1)) + 32
        txt = "".join(wv[i] for i in rng_s.integers(0, len(wv), size=n_draw))
        streams_np[b] = [c2i[c] for c in txt[:stream_len]]
        sp = meta_list[v["vid"]]["seq_idx"]
        probe_np[b, : len(sp)] = sp
        h_mask_np[b, :H] = 1.0
        v_mask_np[b, : len(v["chars"])] = 0.0

    gen = torch.Generator(device="cpu").manual_seed(100 + H_pad + bucket_vocabs[0]["rep"] * 17)
    Wxh_c = torch.randn((B, H_pad, V_pad), generator=gen) * 0.01
    Whh_c = torch.randn((B, H_pad, H_pad), generator=gen) * 0.01
    Why_c = torch.randn((B, V_pad, H_pad), generator=gen) * 0.01
    for b, (v, H) in enumerate(jobs):
        Vb = len(v["chars"])
        Wxh_c[b, H:, :] = 0.0; Wxh_c[b, :, Vb:] = 0.0
        Whh_c[b, H:, :] = 0.0; Whh_c[b, :, H:] = 0.0
        Why_c[b, Vb:, :] = 0.0; Why_c[b, :, H:] = 0.0

    eval_steps = list(range(0, TOTAL_STEPS + 1, EVAL_EVERY))
    milestones = sorted(set(SNAP_STEPS) | set(eval_steps))
    ce_curve = np.full((B, len(eval_steps)), np.nan, np.float32)
    err_curve = np.full((B, len(eval_steps)), np.nan, np.float32)
    snaps: list[list[dict]] = [[] for _ in range(B)]
    final_probe: list[dict] = [None] * B
    W_snap = {k: np.zeros((len(SNAP_STEPS),) + s, np.float16) for k, s in
              [("Wxh", (B, H_pad, V_pad)), ("Whh", (B, H_pad, H_pad)), ("Why", (B, V_pad, H_pad)),
               ("bh", (B, H_pad)), ("by", (B, V_pad))]}
    solved_at = np.full(B, np.nan, np.float32)
    seed_x = torch.tensor([meta_list[v["vid"]]["c2i"][v["words"][0][0]] for v, _ in jobs],
                          device=device, dtype=torch.long)

    with torch.no_grad():
        Wxh = Wxh_c.to(device); Whh = Whh_c.to(device); Why = Why_c.to(device)
        bh = torch.zeros((B, H_pad), device=device); by = torch.zeros((B, V_pad), device=device)
        h = torch.zeros((B, H_pad), device=device)
        h_mask = torch.from_numpy(h_mask_np).to(device)
        v_mask = torch.from_numpy(v_mask_np).to(device)
        stream = torch.from_numpy(streams_np).to(device)
        probe_seq = torch.from_numpy(probe_np).to(device)
        prev = 0
        for step in milestones:
            if step > prev:
                h = train_chunk_jit(Wxh, Whh, Why, bh, by, h, h_mask, v_mask, stream, LR, prev, step - prev, T_BPTT)
                prev = step
            need_eval = step in eval_steps
            need_snap = step in SNAP_STEPS
            if need_eval or need_snap:
                Hp, ce = forward_hidden_jit(Wxh, Whh, Why, bh, by, h_mask, v_mask, probe_seq, BURN)
            if need_eval:
                ei = eval_steps.index(step)
                ce_curve[:, ei] = ce.cpu().numpy()
                gen_ids = free_generate_gpu(Wxh, Whh, Why, bh, by, h_mask, v_mask, seed_x, GEN_LEN)
                for b, (v, _) in enumerate(jobs):
                    acc = compute_word_accuracy("".join(v["chars"][i] for i in gen_ids[b]), v["words"])
                    err_curve[b, ei] = 1.0 - acc
                    if np.isnan(solved_at[b]) and acc >= TARGET_ACC and step > 0:
                        solved_at[b] = float(step)
            if need_snap:
                si = SNAP_STEPS.index(step)
                for k, t in [("Wxh", Wxh), ("Whh", Whh), ("Why", Why), ("bh", bh), ("by", by)]:
                    W_snap[k][si] = t.cpu().numpy().astype(np.float16)
                Hn = Hp.cpu().numpy()
                final = step == SNAP_STEPS[-1]
                tasks = [(v["vid"], Hn[b, :, :H], final) for b, (v, H) in enumerate(jobs)]
                res = list(pool.map(probe_worker, tasks, chunksize=8))
                for b, r in enumerate(res):
                    if final:
                        final_probe[b] = r
                    snaps[b].append({k: r[k] for k in ("dfa", "trie", "k1", "k2", "k3", "k4", "k1_in", "k1_out",
                                                       "pr", "d90", "cos_within", "cos_between", "cos_delta",
                                                       "unit_corr")})
                print(f"  [{tag}, B={B}] snap {step:5d} solved={int(np.sum(~np.isnan(solved_at)))}/{B} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
                # live partial dump for intermediate plotting (final := latest snapshot so far)
                part = [{"vid": v["vid"], "dfa_n": v["dfa_n"], "trie_n": v["trie_n"], "n_words": v["n_words"],
                         "rep": v["rep"], "H": H, "partial_step": step,
                         "iters_to_solve": None if np.isnan(solved_at[b]) else float(solved_at[b]),
                         "ce_curve": ce_curve[b].tolist(), "err_curve": err_curve[b].tolist(),
                         "snaps": snaps[b], "final": final_probe[b] or snaps[b][-1]}
                        for b, (v, H) in enumerate(jobs)]
                pp = w_path.with_name(w_path.stem.replace("weights_", "partial_") + ".json")
                pp.with_suffix(".tmp").write_text(json.dumps(part), encoding="utf-8")
                os.replace(pp.with_suffix(".tmp"), pp)

    np.savez_compressed(w_path, snap_steps=np.array(SNAP_STEPS),
                        vid=np.array([v["vid"] for v, _ in jobs]), H=np.array([H for _, H in jobs]), **W_snap)
    rows = []
    for b, (v, H) in enumerate(jobs):
        rows.append({
            "vid": v["vid"], "dfa_n": v["dfa_n"], "trie_n": v["trie_n"], "n_words": v["n_words"],
            "rep": v["rep"], "H": H,
            "iters_to_solve": None if np.isnan(solved_at[b]) else float(solved_at[b]),
            "ce_curve": ce_curve[b].tolist(), "err_curve": err_curve[b].tolist(),
            "snaps": snaps[b], "final": final_probe[b],
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-bucket", type=int, default=None)
    args = ap.parse_args()
    import torch
    from run_2d_100x100_linear_gpu import build_100x100_vocab_bank
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    vocabs = build_100x100_vocab_bank()
    meta_list, oracles = build_meta(vocabs)
    (OUT_ROOT / "oracles.json").write_text(json.dumps({str(k): v for k, v in oracles.items()}), encoding="utf-8")
    print(f"{len(vocabs)} vocabs, oracles done ({time.perf_counter() - t0:.0f}s) on {device}", flush=True)

    h_buckets = [[h for h in H_VALUES if h <= 52], [h for h in H_VALUES if h > 52]]
    rep_groups = [[0, 1], [2, 3]]
    all_runs = []
    n_workers = 12
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(meta_list,)) as pool:
        bi = 0
        for rg in rep_groups:
            v_sub = [v for v in vocabs if v["rep"] in rg]
            for h_sub in h_buckets:
                ckp = OUT_ROOT / f"bucket_{bi}.json"
                tag = f"b{bi} reps={rg[0]}-{rg[-1]} H={h_sub[0]}..{h_sub[-1]}"
                if ckp.exists():
                    rows = json.loads(ckp.read_text(encoding="utf-8"))
                    print(f"cached {tag}", flush=True)
                elif args.only_bucket is not None and args.only_bucket != bi:
                    rows = []
                else:
                    print(f"running {tag} ({len(h_sub) * len(v_sub)} models)", flush=True)
                    rows = run_bucket(h_sub, v_sub, meta_list, device, pool, tag,
                                      OUT_ROOT / f"weights_bucket_{bi}.npz")
                    ckp.write_text(json.dumps(rows), encoding="utf-8")
                    (OUT_ROOT / f"partial_bucket_{bi}.json").unlink(missing_ok=True)
                all_runs.extend(rows)
                bi += 1

    OUT_JSON.write_text(json.dumps({
        "dfa_targets": DFA_TARGETS, "h_values": H_VALUES, "n_reps": N_REPS,
        "total_steps": TOTAL_STEPS, "eval_every": EVAL_EVERY, "snap_steps": SNAP_STEPS,
        "vocabs": vocabs, "oracles": {str(k): v for k, v in oracles.items()}, "runs": all_runs,
    }), encoding="utf-8")
    print(f"saved {len(all_runs)} runs -> {OUT_JSON} ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
