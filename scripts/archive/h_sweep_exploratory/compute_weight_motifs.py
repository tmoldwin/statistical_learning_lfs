"""Recurrent-connectivity motif analysis for every run x snapshot of the rich 100x100 (DFA x H) sweep.

W_hh is turned into a directed graph j -> i (W_ij = weight from unit j to unit i) by keeping the top
25% of off-diagonal |W_ij| (fixed density p = 0.25, so every H is compared at the same density).
Counts are reported as enrichment over a degree-matched random digraph (Chung-Lu: same expected in- and
out-degree for every unit), so hub units alone do not create enrichment:
  mutual    fraction of connected pairs that are mutual (i <-> j), observed / expected
  ff        feedforward triads (i->j, j->k, i->k), observed / expected
  cycle     directed 3-cycles, observed / expected
Plus threshold-free measures on the weighted matrix:
  recip     reciprocity corr(W_ij, W_ji) over i != j (signed, scale-free)
  hub_out   coefficient of variation of out-strength sum_i |W_ij| (presynaptic hubs)
  hub_in    coefficient of variation of in-strength  sum_j |W_ij|

Output: experiments/sgd_2d_100x100_rich/weight_motifs.json  {"bi:i": {metric: [per snapshot]}}
Usage:  python scripts/h_sweep/compute_weight_motifs.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT = RICH / "weight_motifs.json"
Q = 0.75
P = 1 - Q
MIN_H = 8          # triad statistics need a few nodes


def motifs(W):
    H = W.shape[0]
    off = ~np.eye(H, dtype=bool)
    A = np.abs(W)
    out = {"recip": float(np.corrcoef(W[off], W.T[off])[0, 1]),
           "hub_out": float(np.std(A.sum(0) - np.diag(A)) / max(np.mean(A.sum(0) - np.diag(A)), 1e-30)),
           "hub_in": float(np.std(A.sum(1) - np.diag(A)) / max(np.mean(A.sum(1) - np.diag(A)), 1e-30))}
    if H < MIN_H:
        return out | {"mutual": np.nan, "ff": np.nan, "cycle": np.nan}
    thr = np.quantile(A[off], Q)
    M = ((A >= thr) & off).astype(np.float64).T          # M[j, i] = 1 for edge j -> i
    obs = counts(M)
    # degree-matched null (Chung-Lu): P(j -> i) = k_out(j) k_in(i) / m, keeps every unit's in/out degree
    kout, kin, m = M.sum(1), M.sum(0), M.sum()
    Pn = np.clip(np.outer(kout, kin) / m, 0, 1); np.fill_diagonal(Pn, 0)
    exp = counts(Pn)
    return out | {k: float(obs[k] / max(exp[k], 1e-12)) for k in ("mutual", "ff", "cycle")}


def counts(M):
    """Expected (or observed, for 0/1 M) motif counts; M[j, i] = P(edge j -> i)."""
    mut = np.sum(M * M.T) / 2; conn = np.sum(M * (1 - M.T)) + mut
    M2 = M @ M
    return {"mutual": mut / max(conn, 1e-12),          # fraction of connected pairs that are mutual
            "ff": np.sum(M2 * M),                       # i->j->k with i->k
            "cycle": np.trace(M2 @ M) / 3.0}            # directed 3-cycles


def main():
    t0 = time.perf_counter()
    res = {}
    for bi in range(4):
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        Whh, Hs = w["Whh"].astype(np.float64), w["H"]
        for i in range(Whh.shape[1]):
            H = int(Hs[i]); rec = {}
            for si in range(Whh.shape[0]):
                for k, v in motifs(Whh[si, i, :H, :H]).items():
                    rec.setdefault(k, []).append(None if not np.isfinite(v) else v)
            res[f"{bi}:{i}"] = rec
        print(f"bucket {bi} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    OUT.write_text(json.dumps(res), encoding="utf-8")
    print(f"saved {len(res)} runs -> {OUT.name}")


if __name__ == "__main__":
    main()
