"""Precompute minimal-DFA linear decoding vs. top-k PCs and k90 across solved runs
in the 100x100 (DFA x H) sweep for Figure 3E.

Caches to: experiments/sgd_2d_100x100_rich/topk_dfa.json
Format:    {"ks": [1, 2, ...], "runs": {"bi:i": {"acc": [...], "k90": int | None}}}

Usage: python scripts/sweep/compute_topk_dfa.py [--force]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO),
    str(REPO / "scripts" / "paper_figures" / "lib"),
]
from rnn.variant import act, EXP  # noqa: E402
from probe_utils import BURN, N_PROBE, build_stream_with_word_meta, cv_cc_logreg  # noqa: E402

RICH = EXP / "sgd_2d_100x100_rich"
CACHE = RICH / "topk_dfa.json"
KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20]
THRESH = 0.90


def build_stream(v: dict) -> dict:
    lab, *_ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + v["vid"])
    c2i = {c: i for i, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    _, y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)
    return {"seq": seq, "L": L, "y_dfa": y_dfa}


def eval_job(job: tuple) -> tuple[str, dict]:
    key, H, Wxh, Whh, bh, st = job
    seq, L, y_dfa = st["seq"], st["L"], st["y_dfa"]
    h = np.zeros(H, dtype=np.float64)
    X = np.empty((L - BURN, H), dtype=np.float64)
    for t in range(L):
        h = act(Wxh[:, seq[t]] + Whh @ h + bh)
        if t >= BURN:
            X[t - BURN] = h

    Xc = X - X.mean(0, keepdims=True)
    if not np.isfinite(Xc).all():
        return key, {"acc": [float("nan")] * len(KS), "k90": None}
    try:
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    except np.linalg.LinAlgError:
        return key, {"acc": [float("nan")] * len(KS), "k90": None}
    Z = Xc @ Vt.T

    memo: dict[int, float] = {}

    def score(k_eff: int) -> float:
        if k_eff not in memo:
            memo[k_eff] = cv_cc_logreg(Z[:, :k_eff], y_dfa)
        return memo[k_eff]

    acc = [score(min(k, H)) for k in KS]

    # Bracket k90 = smallest k in 1..H with score(k) >= THRESH
    k90: int | None = None
    lo, hi = 1, None
    for k in KS:
        k_eff = min(k, H)
        sc = score(k_eff)
        if np.isfinite(sc) and sc >= THRESH:
            hi = k_eff
            break
        lo = k_eff + 1
        if k_eff == H:
            break

    if hi is None and H > KS[-1]:
        sc_full = score(H)
        if np.isfinite(sc_full) and sc_full >= THRESH:
            hi = H

    if hi is not None:
        while lo < hi:
            mid = (lo + hi) // 2
            sc = score(mid)
            if np.isfinite(sc) and sc >= THRESH:
                hi = mid
            else:
                lo = mid + 1
        k90 = int(lo)

    return key, {"acc": acc, "k90": k90}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if CACHE.exists() and not args.force:
        print("Using cached", CACHE)
        return

    t0 = time.perf_counter()
    ph = json.loads((EXP / "sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in ph["vocabs"]}
    print(f"Building probe streams for {len(vocabs)} vocabularies...", flush=True)
    streams = {vid: build_stream(v) for vid, v in vocabs.items()}

    jobs = []
    for bi in range(4):
        bj = RICH / f"bucket_{bi}.json"
        if not bj.exists():
            continue
        rr = json.loads(bj.read_text(encoding="utf-8"))
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        Wxh_all, Whh_all, bh_all = w["Wxh"][-1], w["Whh"][-1], w["bh"][-1]
        for i, r in enumerate(rr):
            ec = r.get("err_curve") or []
            if r["iters_to_solve"] is None or not ec or float(ec[-1]) > 0.03:
                continue
            H = r["H"]
            V = len(vocabs[r["vid"]]["chars"])
            jobs.append((
                f"{bi}:{i}",
                H,
                Wxh_all[i, :H, :V].astype(np.float64),
                Whh_all[i, :H, :H].astype(np.float64),
                bh_all[i, :H].astype(np.float64),
                streams[r["vid"]],
            ))

    print(f"Computing top-k DFA decoding on {len(jobs)} solved runs across 12 workers...", flush=True)
    runs_out: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for idx, (key, val) in enumerate(ex.map(eval_job, jobs, chunksize=4), 1):
            runs_out[key] = val
            if idx % 100 == 0 or idx == len(jobs):
                print(f"  {idx}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    CACHE.write_text(json.dumps({"ks": KS, "runs": runs_out}), encoding="utf-8")
    print(f"Saved {len(runs_out)} runs -> {CACHE} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
