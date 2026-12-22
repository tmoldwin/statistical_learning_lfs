"""Compute exact iterations-to-solve (word accuracy >= 0.97, matching paper's <= 3%
word-error criterion) across all 1,248 (DFA 6..52 x H 2..52) vanilla SGD runs on GPU,
and merge into experiments/sgd_2d_dfa_h_linear/dfa_h_linear_2d.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]

from run_2d_dfa_h_linear_gpu import (  # noqa: E402
    LR,
    OUT_JSON,
    T_BPTT,
    TOTAL_STEPS,
    compute_word_accuracy,
    free_generate_gpu,
    train_chunk_jit,
)

EVAL_EVERY = 250
TARGET_ACC = 0.97
GEN_LEN = 800


def run_bucket_iters(bucket_hs: list[int], vocabs: list[dict], device: torch.device) -> dict[tuple[int, int], float]:
    H_pad = max(bucket_hs)
    V_pad = max(len(v["chars"]) for v in vocabs)
    jobs = [(v, H) for v in vocabs for H in bucket_hs]
    B = len(jobs)
    t0 = time.perf_counter()

    stream_len = TOTAL_STEPS * T_BPTT + 1
    streams_np = np.zeros((B, stream_len), dtype=np.int64)
    h_mask_np = np.zeros((B, H_pad), dtype=np.float32)
    v_mask_np = np.full((B, V_pad), -1e9, dtype=np.float32)
    c2is = [{c: i for i, c in enumerate(v["chars"])} for v in vocabs]

    for b, (v, H) in enumerate(jobs):
        vid = v["vid"]
        c2i = c2is[vid]
        seed_s = 10000 + vid * 1000 + H
        rng_s = np.random.default_rng(seed_s)
        words_v = v["words"]
        min_len = min(len(w) for w in words_v)
        n_draw = (stream_len // max(min_len, 1)) + 32
        idx_draw = rng_s.integers(0, len(words_v), size=n_draw)
        txt = "".join(words_v[i] for i in idx_draw)
        streams_np[b] = [c2i[c] for c in txt[:stream_len]]
        h_mask_np[b, :H] = 1.0
        v_mask_np[b, : len(v["chars"])] = 0.0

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

    solved_at = np.full(B, np.nan, dtype=np.float32)
    seed_x = torch.tensor([c2is[v["vid"]][v["words"][0][0]] for v, _ in jobs], device=device, dtype=torch.long)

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

        for step in range(EVAL_EVERY, TOTAL_STEPS + 1, EVAL_EVERY):
            h = train_chunk_jit(Wxh, Whh, Why, bh, by, h, h_mask, v_mask, stream, LR, step - EVAL_EVERY, EVAL_EVERY, T_BPTT)
            unsolved = np.where(np.isnan(solved_at))[0]
            if len(unsolved) == 0:
                break
            gen_ids = free_generate_gpu(Wxh, Whh, Why, bh, by, h_mask, v_mask, seed_x, GEN_LEN)
            for b in unsolved:
                v = jobs[b][0]
                s_gen = "".join(v["chars"][idx] for idx in gen_ids[b])
                if compute_word_accuracy(s_gen, v["words"]) >= TARGET_ACC:
                    solved_at[b] = float(step)
            if step % 3000 == 0 or step == TOTAL_STEPS:
                n_done = int(np.sum(~np.isnan(solved_at)))
                print(f"  [H={bucket_hs[0]}..{bucket_hs[-1]}, B={B}] step {step:5d}/{TOTAL_STEPS} solved={n_done}/{B} ({time.perf_counter()-t0:.1f}s)", flush=True)

    return {(v["vid"], H): float(solved_at[b]) for b, (v, H) in enumerate(jobs)}


def main() -> None:
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    vocabs = data["vocabs"]
    hs = [h for h in data["h_values"] if h <= max(data["dfa_targets"])]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    buckets = [
        [h for h in hs if h <= 34],
        [h for h in hs if h > 34],
    ]
    solved_map: dict[tuple[int, int], float] = {}
    for b_hs in buckets:
        solved_map.update(run_bucket_iters(b_hs, vocabs, device))

    for r in data["runs"]:
        key = (r["vid"], r["H"])
        if key in solved_map:
            val = solved_map[key]
            r["iters_to_solve"] = None if np.isnan(val) else float(val)

    OUT_JSON.write_text(json.dumps(data), encoding="utf-8")
    print(f"Updated {OUT_JSON} with iters_to_solve for {len(solved_map)} runs.", flush=True)


if __name__ == "__main__":
    main()
