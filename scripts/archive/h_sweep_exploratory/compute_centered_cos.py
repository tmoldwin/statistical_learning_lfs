"""Mean-centred single-step cosine (within / between DFA state) for every run and snapshot of the
100x100 rich sweep, recomputed from saved weights. Raw (uncentred) cosine is inflated in runs whose
hidden states share a large constant offset; centring removes that.

Batched numpy forward per bucket and snapshot on the same probe stream as the sweep (first 600 steps
after burn-in, as in probe_utils.geometry). Writes experiments/sgd_2d_100x100_rich/centered_cos.json:
{"<bucket>:<index>": {"within": [...per snap], "between": [...], "delta": [...]}}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "h_sweep")]
from probe_utils import BURN  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
N_SUB = 600


def stream(v):
    from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
    lab, *_ = build_stream_with_word_meta(v["words"], 2000, BURN, seed=100 + v["vid"])
    c2i = {c: k for k, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"][:BURN + N_SUB]])
    yd = np.unique([str(x) for x in lab["dfa"][BURN:BURN + N_SUB]], return_inverse=True)[1]
    yt = np.unique([str(x) for x in lab["prefix"][BURN:BURN + N_SUB]], return_inverse=True)[1]
    return seq, yd, yt


def cos_stats(X, yd, yt):
    Xc = X - X.mean(0, keepdims=True)
    u = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12)
    C = u @ u.T
    iu, ju = np.triu_indices(len(X), k=1)
    sd, sp = yd[iu] == yd[ju], yt[iu] == yt[ju]
    wm = sd & ~sp
    if wm.sum() < 10:
        wm = sd
    w = float(C[iu[wm], ju[wm]].mean()) if wm.any() else float("nan")
    b = float(C[iu[~sd], ju[~sd]].mean()) if (~sd).any() else float("nan")
    return w, b


def main():
    ph = json.loads((REPO / "experiments/sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    vocab = {v["vid"]: v for v in ph["vocabs"]}
    streams = {vid: stream(v) for vid, v in vocab.items()}
    out = {}
    for bi in range(4):
        runs = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        B = len(runs)
        seq = np.stack([streams[r["vid"]][0] for r in runs])          # B x T
        for i in range(B):
            out[f"{bi}:{i}"] = {"within": [], "between": [], "delta": []}
        for si in range(w["Wxh"].shape[0]):
            Wxh = w["Wxh"][si].astype(np.float32); Whh = w["Whh"][si].astype(np.float32)
            bh = w["bh"][si].astype(np.float32)
            h = np.zeros(bh.shape, np.float32); Xs = []
            bidx = np.arange(B)
            for t in range(seq.shape[1]):
                h = np.tanh(Wxh[bidx, :, seq[:, t]] + np.einsum("bij,bj->bi", Whh, h) + bh)
                if t >= BURN:
                    Xs.append(h)
            X = np.stack(Xs, 1)                                       # B x N_SUB x H_pad
            for i, r in enumerate(runs):
                _, yd, yt = streams[r["vid"]]
                wv, bv = cos_stats(X[i, :, :r["H"]].astype(np.float64), yd, yt)
                o = out[f"{bi}:{i}"]
                o["within"].append(wv); o["between"].append(bv); o["delta"].append(wv - bv)
            print(f"bucket {bi} snap {si} done", flush=True)
    (RICH / "centered_cos.json").write_text(json.dumps(out), encoding="utf-8")
    print("saved", RICH / "centered_cos.json")


if __name__ == "__main__":
    main()
