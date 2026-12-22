"""Are DFA-state representations orthogonal? Geometry of the K DFA-state centroids, for every run and
snapshot of the 100x100 rich sweep (from saved weights, same probe stream as the sweep).

Per run/snapshot: hidden states over 2000 probe steps -> centroid per DFA state (states seen >= 3 times)
-> centroids centred on their unweighted mean (a regular simplex = maximally spread, "orthogonal" states).
  cos_sd : std of pairwise centroid cosines (0 for a regular simplex; large = some states clumped)
  pr_norm: participation ratio of the centroid spectrum / min(K-1, H)  (1 = all states equally spread
           over separate directions)
Writes experiments/sgd_2d_100x100_rich/centroid_geom.json {"bi:i": {"cos_sd": [...], "pr_norm": [...]}}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "h_sweep")]
from probe_utils import BURN, N_PROBE  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
CHUNK = 96


def stream(v):
    from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
    lab, *_ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + v["vid"])
    c2i = {c: k for k, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]])
    L = len(seq) - 1
    yd = np.unique([str(x) for x in lab["dfa"][BURN:L]], return_inverse=True)[1]
    return seq[:L], yd


def geom(X, yd):
    cnt = np.bincount(yd)
    ks = np.where(cnt >= 3)[0]
    C = np.stack([X[yd == k].mean(0) for k in ks])
    C = C - C.mean(0, keepdims=True)
    K, H = C.shape
    U = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)
    G = U @ U.T
    iu = np.triu_indices(K, 1)
    ev = np.clip(np.linalg.eigvalsh(C.T @ C if H < K else C @ C.T), 0, None)
    pr = ev.sum() ** 2 / max((ev ** 2).sum(), 1e-24)
    return float(G[iu].std()), float(pr / min(K - 1, H))


def main():
    ph = json.loads((REPO / "experiments/sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    vocab = {v["vid"]: v for v in ph["vocabs"]}
    S = {vid: stream(v) for vid, v in vocab.items()}
    out = {}
    for bi in range(4):
        runs = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        n_snap = w["Wxh"].shape[0]
        for i in range(len(runs)):
            out[f"{bi}:{i}"] = {"cos_sd": [], "pr_norm": []}
        for si in range(n_snap):
            Wxh_all = w["Wxh"][si]; Whh_all = w["Whh"][si]; bh_all = w["bh"][si]
            for c0 in range(0, len(runs), CHUNK):
                idx = np.arange(c0, min(c0 + CHUNK, len(runs)))
                seq = np.stack([S[runs[i]["vid"]][0] for i in idx])
                Wxh = Wxh_all[idx].astype(np.float32); Whh = Whh_all[idx].astype(np.float32)
                bh = bh_all[idx].astype(np.float32)
                h = np.zeros(bh.shape, np.float32); Xs = []
                b_ = np.arange(len(idx))
                for t in range(seq.shape[1]):
                    h = np.tanh(Wxh[b_, :, seq[:, t]] + np.einsum("bij,bj->bi", Whh, h) + bh)
                    if t >= BURN:
                        Xs.append(h)
                X = np.stack(Xs, 1)
                for j, i in enumerate(idx):
                    r = runs[i]
                    sd, pn = geom(X[j, :, :r["H"]].astype(np.float64), S[r["vid"]][1])
                    o = out[f"{bi}:{i}"]; o["cos_sd"].append(sd); o["pr_norm"].append(pn)
            print(f"bucket {bi} snap {si} done", flush=True)
        (RICH / "centroid_geom.json").write_text(json.dumps(out), encoding="utf-8")
    print("saved", RICH / "centroid_geom.json")


if __name__ == "__main__":
    main()
