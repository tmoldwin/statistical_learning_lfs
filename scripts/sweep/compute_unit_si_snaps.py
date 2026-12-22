"""Single-unit selectivity (SI for DFA state, as in compute_unit_si.py) at every weight snapshot of the
100x100 rich sweep. Batched numpy forward per bucket and snapshot, same probe stream as compute_unit_si.
Writes experiments/sgd_2d_100x100_rich/unit_si_snaps.json {"bi:i": [si_dfa per snapshot]} (0.25 activity-range
cutoff, as in compute_unit_si) and unit_si_snaps_raw.json (no cutoff: the index is scale-free, so early
low-amplitude units are scored on their tuning shape instead of being set to 0).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "paper_figures" / "lib")]
from rnn.variant import act, EXP  # noqa: E402

N_STEPS, BURN = 2000, 100
RICH = EXP / "sgd_2d_100x100_rich"
CHUNK = 96


def stream(v):
    from probe_utils import build_stream_with_word_meta
    lab, *_ = build_stream_with_word_meta(v["words"], N_STEPS, BURN, seed=100 + v["vid"])
    c2i = {c: k for k, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]][:N_STEPS + BURN])
    pref = [str(p) for p in lab["prefix"][BURN:N_STEPS + BURN]]
    dfa = [str(p) for p in lab["dfa"][BURN:N_STEPS + BURN]]
    up, pi = np.unique(pref, return_inverse=True)
    first = {}
    for t, p in enumerate(pi):
        first.setdefault(p, t)
    cl = np.unique([dfa[first[p]] for p in range(len(up))], return_inverse=True)[1]
    Pm = np.zeros((len(up), len(pi))); Pm[pi, np.arange(len(pi))] = 1; Pm /= Pm.sum(1, keepdims=True)
    Cm = np.zeros((cl.max() + 1, len(up))); Cm[cl, np.arange(len(up))] = 1; Cm /= Cm.sum(1, keepdims=True)
    return seq, Cm @ Pm                                        # categories x time averaging matrix


def si_mean(M, min_range=0.25):
    """Vectorised unit_selectivity.peak_selectivity_index over units (columns of M), then mean."""
    if M.shape[0] < 2:
        return 0.0
    rates = M - M.min(0); rmax = rates.max(0)
    mask = rates < rmax - 1e-15; cnt = mask.sum(0)
    rest = (rates * mask).sum(0) / np.maximum(cnt, 1)
    si = (rmax - rest) / (rmax + rest + 1e-12)
    si[((rmax < min_range) if min_range > 0 else False) | (rmax <= 1e-12) | (cnt == 0)] = 0.0
    return float(si.mean())


def main():
    ph = json.loads((EXP / "sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    vocab = {v["vid"]: v for v in ph["vocabs"]}
    S = {vid: stream(v) for vid, v in vocab.items()}
    out, raw = {}, {}
    for bi in range(4):
        runs = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        for i in range(len(runs)):
            out[f"{bi}:{i}"] = []; raw[f"{bi}:{i}"] = []
        for si_ in range(w["Wxh"].shape[0]):
            Wxh_all = w["Wxh"][si_]; Whh_all = w["Whh"][si_]; bh_all = w["bh"][si_]
            for c0 in range(0, len(runs), CHUNK):
                idx = np.arange(c0, min(c0 + CHUNK, len(runs)))
                seq = np.stack([S[runs[i]["vid"]][0] for i in idx])
                Wxh = Wxh_all[idx].astype(np.float32); Whh = Whh_all[idx].astype(np.float32)
                bh = bh_all[idx].astype(np.float32)
                h = np.zeros(bh.shape, np.float32); Xs = []; b_ = np.arange(len(idx))
                for t in range(seq.shape[1]):
                    h = act(Wxh[b_, :, seq[:, t]] + np.einsum("bij,bj->bi", Whh, h) + bh)
                    if t >= BURN:
                        Xs.append(h)
                X = np.stack(Xs, 1)
                for j, i in enumerate(idx):
                    r = runs[i]
                    M = S[r["vid"]][1] @ X[j, :, :r["H"]].astype(np.float64)
                    out[f"{bi}:{i}"].append(si_mean(M)); raw[f"{bi}:{i}"].append(si_mean(M, min_range=0.0))
            print(f"bucket {bi} snap {si_} done", flush=True)
        (RICH / "unit_si_snaps.json").write_text(json.dumps(out), encoding="utf-8")
        (RICH / "unit_si_snaps_raw.json").write_text(json.dumps(raw), encoding="utf-8")
    print("saved", RICH / "unit_si_snaps.json")


if __name__ == "__main__":
    main()
