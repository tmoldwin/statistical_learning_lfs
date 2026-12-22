"""Why do weights grow with DFA size? Check whether weight size tracks how close DFA states are.

For every solved run at the final snapshot, run the trained network on the probe stream and measure:
  nn_dist    median over DFA states of the distance from a state's centroid to the nearest other centroid
  spread     RMS distance of hidden states to their own state's centroid
  margin     nn_dist / spread
  sat        mean |h| (how saturated the tanh units are)
together with ||W_xh||_F and ||W_hh||_F.

Output: experiments/sgd_2d_100x100_rich/weight_margin.json
Usage:  python scripts/h_sweep/compute_weight_growth_margin.py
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
from probe_utils import BURN, build_meta  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT = RICH / "weight_margin.json"
SI = -1


def one(job):
    key, dfa, H, Wxh, Whh, bh, seq, y = job
    h = np.zeros(H); Hs = []
    for t in range(len(seq) - 1):
        h = np.tanh(Wxh[:, seq[t]] + Whh @ h + bh)
        if t >= BURN:
            Hs.append(h.copy())
    X = np.array(Hs); y = np.asarray(y)[:len(X)]
    labs = np.unique(y)
    C = np.array([X[y == s].mean(0) for s in labs])
    D = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
    nn = float(np.median(D.min(1)))
    spread = float(np.sqrt(np.mean(((X - C[np.searchsorted(labs, y)]) ** 2).sum(1))))
    return {"key": key, "dfa": dfa, "H": H, "n_xh": float(np.linalg.norm(Wxh)), "n_hh": float(np.linalg.norm(Whh)),
            "nn_dist": nn, "spread": spread, "margin": nn / max(spread, 1e-9), "sat": float(np.abs(X).mean())}


def main():
    t0 = time.perf_counter()
    d = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    meta, _ = build_meta(d["vocabs"])
    vsz = {v["vid"]: len(v["chars"]) for v in d["vocabs"]}
    jobs = []
    for bi in range(4):
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        Wxh_all, Whh_all, bh_all = w["Wxh"][SI], w["Whh"][SI], w["bh"][SI]
        for i, r in enumerate(rr):
            if r["iters_to_solve"] is None:
                continue
            H, V, mm = r["H"], vsz[r["vid"]], meta[r["vid"]]
            jobs.append((f"{bi}:{i}", r["dfa_n"], H, Wxh_all[i, :H, :V].astype(float), Whh_all[i, :H, :H].astype(float),
                         bh_all[i, :H].astype(float), mm["seq_idx"], mm["y_dfa"]))
    print(f"{len(jobs)} runs", flush=True)
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(one, jobs, chunksize=8))
    OUT.write_text(json.dumps(res), encoding="utf-8")
    print(f"saved {len(res)} -> {OUT.name} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
