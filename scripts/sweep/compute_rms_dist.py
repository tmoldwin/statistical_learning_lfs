"""Per-unit RMS Euclidean distance (within vs. between DFA states) for every run and snapshot
of the 100x100 rich sweep, recomputed from saved weights.

For any two hidden states h_i, h_j in R^H, their per-unit RMS distance is:
    d(h_i, h_j) = ||h_i - h_j||_2 / sqrt(H)  in [0, 2].
Translation-invariant (no mean-centering needed), H-scale-invariant, and free of the
-1/(K-1) algebraic pinning of mean-centred cosine.

Computes on the same 600-step post-burn-in probe window as compute_centered_cos.py:
  - d_within : mean per-unit RMS distance between distinct prefixes sharing a minimal DFA state
  - d_between: mean per-unit RMS distance between steps in different minimal DFA states
  - ratio    : d_within / d_between

Writes: experiments/sgd_2d_100x100_rich/rms_dist.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "paper_figures" / "lib")]
from rnn.variant import act, EXP  # noqa: E402
from probe_utils import BURN  # noqa: E402

RICH = EXP / "sgd_2d_100x100_rich"
OUT = RICH / "rms_dist.json"
N_SUB = 600


def stream(v):
    from probe_utils import build_stream_with_word_meta
    lab, *_ = build_stream_with_word_meta(v["words"], 2000, BURN, seed=100 + v["vid"])
    c2i = {c: k for k, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"][:BURN + N_SUB]])
    yd = np.unique([str(x) for x in lab["dfa"][BURN:BURN + N_SUB]], return_inverse=True)[1]
    yt = np.unique([str(x) for x in lab["prefix"][BURN:BURN + N_SUB]], return_inverse=True)[1]
    return seq, yd, yt


def rms_dist_stats(X: np.ndarray, yd: np.ndarray, yt: np.ndarray):
    H = X.shape[1]
    sq = np.sum(X * X, axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0)
    D = np.sqrt(D2 / H)
    iu, ju = np.triu_indices(len(X), k=1)
    sd, sp = (yd[iu] == yd[ju]), (yt[iu] == yt[ju])
    wm = sd & ~sp
    if wm.sum() < 10:
        wm = sd
    dw = float(D[iu[wm], ju[wm]].mean()) if wm.any() else float("nan")
    db = float(D[iu[~sd], ju[~sd]].mean()) if (~sd).any() else float("nan")
    return dw, db


def main():
    t0 = time.perf_counter()
    ph = json.loads((EXP / "sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    vocab = {v["vid"]: v for v in ph["vocabs"]}
    streams = {vid: stream(v) for vid, v in vocab.items()}
    out = {}
    for bi in range(4):
        runs = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        B = len(runs)
        seq = np.stack([streams[r["vid"]][0] for r in runs])
        for i in range(B):
            out[f"{bi}:{i}"] = {"within": [], "between": [], "ratio": []}
        for si in range(w["Wxh"].shape[0]):
            Wxh = w["Wxh"][si].astype(np.float32)
            Whh = w["Whh"][si].astype(np.float32)
            bh = w["bh"][si].astype(np.float32)
            h = np.zeros(bh.shape, np.float32)
            Xs = []
            bidx = np.arange(B)
            for t in range(seq.shape[1]):
                h = act(Wxh[bidx, :, seq[:, t]] + np.einsum("bij,bj->bi", Whh, h) + bh)
                if t >= BURN:
                    Xs.append(h)
            X = np.stack(Xs, 1)
            for i, r in enumerate(runs):
                _, yd, yt = streams[r["vid"]]
                dw, db = rms_dist_stats(X[i, :, :r["H"]].astype(np.float64), yd, yt)
                o = out[f"{bi}:{i}"]
                o["within"].append(dw)
                o["between"].append(db)
                o["ratio"].append(dw / db if (np.isfinite(dw) and np.isfinite(db) and db > 1e-12) else float("nan"))
        print(f"bucket {bi} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    print(f"Saved {OUT} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Quick summary of final values by DFA size
    vals = {}
    for bi in range(4):
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        for i, r in enumerate(rr):
            if r["iters_to_solve"] is None:
                continue
            o = out[f"{bi}:{i}"]
            vals.setdefault(r["dfa_n"], []).append((o["within"][-1], o["between"][-1], o["ratio"][-1]))
    for dfa in (8, 24, 48, 72, 100):
        arr = np.array(vals.get(dfa, []))
        if len(arr):
            print(f"DFA={dfa:3d}: d_within={np.nanmean(arr[:,0]):.3f}, d_between={np.nanmean(arr[:,1]):.3f}, ratio={np.nanmean(arr[:,2]):.3f}")


if __name__ == "__main__":
    main()
