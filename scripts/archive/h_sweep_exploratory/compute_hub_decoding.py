"""Hubs vs non-hubs: decoding from hub units only, and ablating hubs.

Hubs = top 20% of units by out-strength sum_i |W_ij| (output hubs) or in-strength sum_j |W_ij|
(input hubs) of W_hh at that snapshot. Controls = the same number of randomly chosen non-hub units.
  decoding  chance-corrected DFA / trie / 2-back decoding from the chosen units' activity only
  ablation  run the network with the chosen units silenced (h_i = 0 at every step) and measure
            next-character cross-entropy on the probe stream and DFA decoding from the remaining units

Output: experiments/sgd_2d_100x100_rich/hub_decoding.json
Usage:  python scripts/h_sweep/compute_hub_decoding.py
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
from probe_utils import BURN, build_meta, cv_cc_logreg  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT = RICH / "hub_decoding.json"
DFAS, HS, REPS = (24, 48, 72, 96), (32, 64, 100), (0, 1)
SNAPS = list(range(6, 15))
FRAC = 0.2


def run(Wxh, Whh, Why, bh, by, seq, mask):
    H = Whh.shape[0]; h = np.zeros(H); Hs = []; ce = 0.0
    L = len(seq) - 1
    for t in range(L):
        h = np.tanh(Wxh[:, seq[t]] + Whh @ h + bh) * mask
        if t >= BURN:
            Hs.append(h.copy())
            z = Why @ h + by; z = z - z.max()
            ce -= z[seq[t + 1]] - np.log(np.exp(z).sum())
    return np.array(Hs), ce / (L - BURN)


def one(job):
    key, si, Wxh, Whh, Why, bh, by, seq, ydfa, ytrie, yk2 = job
    H = Whh.shape[0]; n = max(2, int(round(FRAC * H)))
    A = np.abs(Whh); np.fill_diagonal(A, 0)
    rng = np.random.default_rng(si)
    out = {"key": key, "si": si, "H": H, "n": n}
    X, ce0 = run(Wxh, Whh, Why, bh, by, seq, np.ones(H))
    out["ce_intact"] = ce0
    out["dfa_all"] = cv_cc_logreg(X, ydfa)
    for kind, strength in (("out", A.sum(0)), ("in", A.sum(1))):
        hubs = np.argsort(-strength)[:n]
        rest = np.setdiff1d(np.arange(H), hubs)
        ctrl = rng.choice(rest, n, replace=False)
        for grp, idx in (("hub", hubs), ("ctrl", ctrl)):
            Z = X[:, idx]
            out[f"{kind}_{grp}_dfa"] = cv_cc_logreg(Z, ydfa)
            out[f"{kind}_{grp}_trie"] = cv_cc_logreg(Z, ytrie)
            out[f"{kind}_{grp}_k2"] = cv_cc_logreg(Z, yk2)
            mask = np.ones(H); mask[idx] = 0
            Xa, ce = run(Wxh, Whh, Why, bh, by, seq, mask)
            keep = np.setdiff1d(np.arange(H), idx)
            out[f"{kind}_{grp}_abl_ce"] = ce - ce0
            out[f"{kind}_{grp}_abl_dfa"] = cv_cc_logreg(Xa[:, keep], ydfa)
    return out


def main():
    t0 = time.perf_counter()
    d = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    meta, _ = build_meta(d["vocabs"])
    vsz = {v["vid"]: len(v["chars"]) for v in d["vocabs"]}
    jobs = []
    for bi in range(4):
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = None
        for i, r in enumerate(rr):
            if r["dfa_n"] in DFAS and r["H"] in HS and r["rep"] in REPS and r["iters_to_solve"] is not None:
                w = w if w is not None else np.load(RICH / f"weights_bucket_{bi}.npz")
                H, V, mm = r["H"], vsz[r["vid"]], meta[r["vid"]]
                for si in SNAPS:
                    g = lambda k, s=si: w[k][s, i].astype(float)  # noqa: E731
                    jobs.append((f"{bi}:{i}", si, g("Wxh")[:H, :V], g("Whh")[:H, :H], g("Why")[:V, :H],
                                 g("bh")[:H], g("by")[:V], mm["seq_idx"], mm["y_dfa"], mm["y_trie"], mm["y_k"][2]))
    print(f"{len(jobs)} run-snapshots", flush=True)
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(one, jobs, chunksize=2))
    OUT.write_text(json.dumps(res), encoding="utf-8")
    print(f"saved {len(res)} -> {OUT.name} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
