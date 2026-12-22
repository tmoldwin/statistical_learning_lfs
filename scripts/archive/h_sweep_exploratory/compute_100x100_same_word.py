"""Fast GPU pass (no intermediate snapshots) computing pure same-word 1-back (k1_in)
and same-word 2-back (k2_in) across all 2,500 (DFA 4..100 x H 4..100 x 4 reps) runs,
using the exact same vocabularies, streams, and initializations as run_2d_100x100_linear_gpu.py,
and merging into experiments/sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json.
"""
from __future__ import annotations

import json
import os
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

from run_2d_dfa_h_linear_gpu import BURN, LR, T_BPTT, cv_cc_logreg, forward_hidden_jit, train_chunk_jit  # noqa: E402
from run_2d_100x100_linear_gpu import (  # noqa: E402
    H_VALUES,
    OUT_JSON,
    OUT_ROOT,
    TOTAL_STEPS,
    plot_100x100_phase_diagram,
    prepare_probe_meta_12,
)


def probe_same_worker(args):
    X, y_k1, m_same1, y_k2, m_same2 = args
    return cv_cc_logreg(X[m_same1], y_k1[m_same1]), cv_cc_logreg(X[m_same2], y_k2[m_same2])


def run_bucket_same(
    bucket_hs: list[int],
    bucket_vocabs: list[dict],
    meta_list: list[dict],
    device: torch.device,
    pool: ProcessPoolExecutor,
    tag: str,
) -> dict[tuple[int, int], tuple[float, float]]:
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

    with torch.no_grad():
        Wxh = Wxh_cpu.to(device); Whh = Whh_cpu.to(device); Why = Why_cpu.to(device)
        bh = torch.zeros((B, H_pad), device=device); by = torch.zeros((B, V_pad), device=device)
        h = torch.zeros((B, H_pad), device=device)
        h_mask = torch.from_numpy(h_mask_np).to(device)
        v_mask = torch.from_numpy(v_mask_np).to(device)
        stream = torch.from_numpy(streams_np).to(device)
        probe_seq = torch.from_numpy(probe_np).to(device)

        # Train straight to TOTAL_STEPS in 5000-step chunks (zero intermediate probing!)
        for start in range(0, TOTAL_STEPS, 5000):
            h = train_chunk_jit(Wxh, Whh, Why, bh, by, h, h_mask, v_mask, stream, LR, start, 5000, T_BPTT)
            print(f"  [{tag}, B={B}] step {start + 5000:5d}/{TOTAL_STEPS} ({time.perf_counter()-t0:.1f}s)", flush=True)

        H_probe, _ = forward_hidden_jit(Wxh, Whh, Why, bh, by, h_mask, v_mask, probe_seq, BURN)
        H_probe_np = H_probe.cpu().numpy()

    tasks = [
        (H_probe_np[b, : len(meta_list[v["vid"]]["y_k2"]), :H],
         meta_list[v["vid"]]["y_k1"], meta_list[v["vid"]]["m_same1"],
         meta_list[v["vid"]]["y_k2"], meta_list[v["vid"]]["m_same2"])
        for b, (v, H) in enumerate(jobs)
    ]
    res = list(pool.map(probe_same_worker, tasks, chunksize=16))
    print(f"  [{tag}] probed {B} models ({time.perf_counter()-t0:.1f}s)", flush=True)
    return {(v["vid"], H): res[b] for b, (v, H) in enumerate(jobs)}


def main() -> None:
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    vocabs = data["vocabs"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta_list, _ = prepare_probe_meta_12(vocabs)

    h_buckets = [[h for h in H_VALUES if h <= 52], [h for h in H_VALUES if h > 52]]
    rep_groups = [[0, 1], [2, 3]]

    same_map: dict[tuple[int, int], tuple[float, float]] = {}
    n_workers = min(20, max(4, (os.cpu_count() or 8) - 4))
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        bi = 0
        for rg in rep_groups:
            v_sub = [v for v in vocabs if v["rep"] in rg]
            for h_sub in h_buckets:
                ckp = OUT_ROOT / f"same_bucket_{bi}.json"
                tag = f"same reps={rg[0]}-{rg[-1]} H={h_sub[0]}..{h_sub[-1]}"
                if ckp.exists():
                    raw = json.loads(ckp.read_text(encoding="utf-8"))
                    same_map.update({(int(k.split(',')[0]), int(k.split(',')[1])): tuple(v) for k, v in raw.items()})
                    print(f"Loaded cached {tag}", flush=True)
                else:
                    part = run_bucket_same(h_sub, v_sub, meta_list, device, pool, tag)
                    ckp.write_text(json.dumps({f"{k[0]},{k[1]}": list(v) for k, v in part.items()}), encoding="utf-8")
                    same_map.update(part)
                bi += 1

    for r in data["runs"]:
        key = (r["vid"], r["H"])
        if key in same_map:
            k1_in, k2_in = same_map[key]
            r["k1_in"] = float(k1_in)
            r["k2_in"] = float(k2_in)

    OUT_JSON.write_text(json.dumps(data), encoding="utf-8")
    print(f"Merged k1_in & k2_in into {OUT_JSON} ({len(same_map)} runs).", flush=True)


if __name__ == "__main__":
    main()
