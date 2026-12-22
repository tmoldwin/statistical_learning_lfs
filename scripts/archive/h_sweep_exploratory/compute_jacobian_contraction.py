"""Compute local Jacobian contraction ||J_t||_2 at word boundaries vs within-word steps
for every solved run in the 100x100 rich sweep (final weights).

At step t, J_t = diag(1 - h_t^2) W_hh governs how perturbations delta_{t-1} propagate:
delta_t ~= J_t delta_{t-1}. We measure mean ||J_t||_2 (spectral norm, up to 60 sampled steps
per category), RMS gain ||J_t||_F / sqrt(H), and mean |h_t| saturation separately for:
  - mid   : within-word steps (pos_in_w > 0 and not word-end)
  - end   : word-end steps entering the boundary hub q_acc (pos_in_w[t+1] == 0)
  - start : word-start steps leaving the boundary hub (pos_in_w[t] == 0)

Writes: experiments/sgd_2d_100x100_rich/jacobian_contraction.json  {"bi:i": {...}}
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]
from probe_utils import BURN, N_PROBE  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT = RICH / "jacobian_contraction.json"


def build_stream(v):
    from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
    lab, _, pos_in_w, _, _, _ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + v["vid"])
    c2i = {c: i for i, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    T = np.arange(BURN, L)
    pos = np.array([pos_in_w[t] for t in T], dtype=np.int64)
    is_end = np.array([pos_in_w[t + 1] == 0 for t in T], dtype=bool)
    is_start = (pos == 0)
    is_mid = (~is_start) & (~is_end)
    return seq, L, is_start, is_end, is_mid


def eval_one(job):
    key, H, Wxh, Whh, bh, seq, L, is_start, is_end, is_mid = job
    h = np.zeros(H)
    X = np.empty((L - BURN, H), dtype=np.float64)
    for t in range(L):
        h = np.tanh(Wxh[:, seq[t]] + Whh @ h + bh)
        if t >= BURN:
            X[t - BURN] = h

    row_norms2 = (Whh ** 2).sum(axis=1)
    g2 = (1.0 - X ** 2) ** 2
    rms_all = np.sqrt((g2 * row_norms2[None, :]).sum(axis=1) / H)
    sat_all = np.abs(X).mean(axis=1)

    def spec_mean(mask, max_n=60):
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return float("nan")
        if len(idx) > max_n:
            idx = idx[np.linspace(0, len(idx) - 1, max_n, dtype=int)]
        vals = [float(np.linalg.norm((1.0 - X[ii] ** 2)[:, None] * Whh, 2)) for ii in idx]
        return float(np.mean(vals))

    return key, {
        "j_spec_mid": spec_mean(is_mid),
        "j_spec_end": spec_mean(is_end),
        "j_spec_start": spec_mean(is_start),
        "j_rms_mid": float(rms_all[is_mid].mean()) if is_mid.any() else float("nan"),
        "j_rms_end": float(rms_all[is_end].mean()) if is_end.any() else float("nan"),
        "j_rms_start": float(rms_all[is_start].mean()) if is_start.any() else float("nan"),
        "sat_mid": float(sat_all[is_mid].mean()) if is_mid.any() else float("nan"),
        "sat_end": float(sat_all[is_end].mean()) if is_end.any() else float("nan"),
        "sat_start": float(sat_all[is_start].mean()) if is_start.any() else float("nan"),
    }


def main():
    t0 = time.perf_counter()
    ph = json.loads((REPO / "experiments/sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in ph["vocabs"]}
    print(f"Building streams for {len(vocabs)} vocabularies...", flush=True)
    streams = {vid: build_stream(v) for vid, v in vocabs.items()}

    jobs = []
    for bi in range(4):
        runs = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        Wxh_all, Whh_all, bh_all = w["Wxh"][-1], w["Whh"][-1], w["bh"][-1]
        for i, r in enumerate(runs):
            if r["iters_to_solve"] is None:
                continue
            H = r["H"]
            V = len(vocabs[r["vid"]]["chars"])
            seq, L, is_start, is_end, is_mid = streams[r["vid"]]
            jobs.append((
                f"{bi}:{i}", H,
                Wxh_all[i, :H, :V].astype(float),
                Whh_all[i, :H, :H].astype(float),
                bh_all[i, :H].astype(float),
                seq, L, is_start, is_end, is_mid,
            ))
    print(f"Computing Jacobian contraction for {len(jobs)} solved runs...", flush=True)
    out = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for idx, (key, res) in enumerate(ex.map(eval_one, jobs, chunksize=8), 1):
            out[key] = res
            if idx % 500 == 0 or idx == len(jobs):
                print(f"  {idx}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    print(f"Saved {len(out)} runs -> {OUT.name} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
