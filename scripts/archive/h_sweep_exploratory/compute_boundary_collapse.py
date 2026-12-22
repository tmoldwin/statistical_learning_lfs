"""Compute direct geometric collapse at the word-end boundary state q_acc vs non-boundary DFA states
for all solved runs of the 100x100 rich sweep (final weights).

For each run on its probe stream:
  - spread_end   : RMS distance of word-end hidden states h_t from the boundary-hub centroid c_acc
  - spread_mid   : mean over non-boundary DFA states of RMS distance from each state's centroid
  - nn_dist      : median nearest-neighbor distance between distinct DFA-state centroids
  - rel_end      : spread_end / nn_dist  (dimensionless tightness of the boundary hub)
  - rel_mid      : spread_mid / nn_dist  (dimensionless tightness of non-boundary DFA states)
  - cos_end      : mean-centred cosine similarity between distinct words at the boundary hub q_acc
  - cos_mid      : mean-centred cosine similarity between distinct prefixes sharing a non-boundary DFA state

Writes: experiments/sgd_2d_100x100_rich/boundary_collapse.json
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
OUT = RICH / "boundary_collapse.json"


def build_stream(v):
    from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
    lab, _, pos_in_w, _, cur_w, _ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + v["vid"])
    c2i = {c: i for i, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    T = np.arange(BURN, L)
    _, y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)
    _, y_pref = np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)
    is_end = np.array([pos_in_w[t + 1] == 0 for t in T], dtype=bool)
    # Identify the unique DFA state ID corresponding to word-end (q_acc)
    acc_dfa = int(np.bincount(y_dfa[is_end]).argmax())
    return seq, L, y_dfa, y_pref, acc_dfa


def eval_one(job):
    key, H, Wxh, Whh, bh, seq, L, y_dfa, y_pref, acc_dfa = job
    h = np.zeros(H)
    X = np.empty((L - BURN, H), dtype=np.float64)
    for t in range(L):
        h = np.tanh(Wxh[:, seq[t]] + Whh @ h + bh)
        if t >= BURN:
            X[t - BURN] = h

    labs = np.unique(y_dfa)
    C = np.array([X[y_dfa == s].mean(0) for s in labs])
    D = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    nn_dist = float(np.median(D.min(1)))

    # Within-state RMS spread: boundary hub q_acc vs non-boundary DFA states
    m_acc = (y_dfa == acc_dfa)
    c_acc = X[m_acc].mean(0)
    spread_end = float(np.sqrt(np.mean(((X[m_acc] - c_acc) ** 2).sum(1))))

    other_spreads = []
    for idx_s, s in enumerate(labs):
        if s == acc_dfa:
            continue
        ms = (y_dfa == s)
        if ms.sum() >= 2:
            other_spreads.append(float(np.sqrt(np.mean(((X[ms] - C[idx_s]) ** 2).sum(1)))))
    spread_mid = float(np.mean(other_spreads)) if other_spreads else float("nan")

    # Mean-centred cosine similarity between distinct prefixes in q_acc vs non-boundary states
    Xc = X - X.mean(0, keepdims=True)
    pref_ids = np.unique(y_pref)
    P_mean = []
    P_dfa = []
    for pid in pref_ids:
        mp = (y_pref == pid)
        if mp.sum() >= 2:
            v = Xc[mp].mean(0)
            nrm = np.linalg.norm(v)
            if nrm > 1e-12:
                P_mean.append(v / nrm)
                P_dfa.append(int(y_dfa[mp][0]))
    P_mean = np.array(P_mean) if P_mean else np.zeros((0, H))
    P_dfa = np.array(P_dfa) if P_dfa else np.zeros(0, dtype=int)

    def pair_cos(mask):
        U = P_mean[mask]
        if len(U) < 2:
            return float("nan")
        G = U @ U.T
        iu = np.triu_indices(len(U), 1)
        return float(G[iu].mean())

    cos_end = pair_cos(P_dfa == acc_dfa)
    mid_cos_list = []
    for s in labs:
        if s == acc_dfa:
            continue
        c_s = pair_cos(P_dfa == s)
        if np.isfinite(c_s):
            mid_cos_list.append(c_s)
    cos_mid = float(np.mean(mid_cos_list)) if mid_cos_list else float("nan")

    return key, {
        "spread_end": spread_end,
        "spread_mid": spread_mid,
        "nn_dist": nn_dist,
        "rel_end": spread_end / max(nn_dist, 1e-9),
        "rel_mid": spread_mid / max(nn_dist, 1e-9),
        "cos_end": cos_end,
        "cos_mid": cos_mid,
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
            seq, L, y_dfa, y_pref, acc_dfa = streams[r["vid"]]
            jobs.append((
                f"{bi}:{i}", H,
                Wxh_all[i, :H, :V].astype(float),
                Whh_all[i, :H, :H].astype(float),
                bh_all[i, :H].astype(float),
                seq, L, y_dfa, y_pref, acc_dfa,
            ))
    print(f"Computing boundary collapse for {len(jobs)} solved runs...", flush=True)
    out = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for idx, (key, res) in enumerate(ex.map(eval_one, jobs, chunksize=8), 1):
            out[key] = res
            if idx % 500 == 0 or idx == len(jobs):
                print(f"  {idx}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    print(f"Saved {len(out)} runs -> {OUT.name} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Print quick summary across DFA/H bins
    from plot_100x100_rich import load
    d = load()
    runs = [r for r in d["runs"] if r["iters_to_solve"] is not None]
    ratios = np.array([r["dfa_n"] / r["H"] for r in runs], float)
    for lo, hi in [(0.08, 0.3), (0.3, 0.7), (0.7, 1.3), (1.3, 2.5), (2.5, 6.0)]:
        m = (ratios >= lo) & (ratios < hi)
        vals = {k: np.nanmean([out[r["_key"]][k] for r, keep in zip(runs, m) if keep])
                for k in ("rel_end", "rel_mid", "cos_end", "cos_mid")}
        print(f"DFA/H [{lo:.2f},{hi:.2f}): rel_spread end={vals['rel_end']:.3f} mid={vals['rel_mid']:.3f} | cos end={vals['cos_end']:.3f} mid={vals['cos_mid']:.3f}")


if __name__ == "__main__":
    main()
