"""Compute direct previous-word carryover distance & exact 3-way variance decomposition
for every solved run in the 100x100 rich sweep (final weights).

By the Law of Total Variance (exact Pythagorean split of total hidden-state variance):
  Var(h_t) = Var(E[h_t | q_t])                         [minimal DFA state]
           + E[||E[h_t | p_t] - E[h_t | q_t]||^2]      [current-word trie detail beyond DFA]
           + E[||h_t - E[h_t | p_t]||^2]               [previous-word carryover (same prefix p_t, different prior history)]

We also measure normalized carryover RMS distance at each position inside the word
(pos = 0, 1, 2+, and word-end): RMS(||h_t - E[h_t | p_t]||) / RMS(||h_t - E[h_t]||).

Writes: experiments/sgd_2d_100x100_rich/carryover_distance.json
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
OUT = RICH / "carryover_distance.json"


def build_stream(v):
    from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
    lab, _, pos_in_w, _, _, _ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + v["vid"])
    c2i = {c: i for i, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    T = np.arange(BURN, L)
    _, y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)
    _, y_pref = np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)
    pos = np.array([pos_in_w[t] for t in T], dtype=np.int64)
    is_end = np.array([pos_in_w[t + 1] == 0 for t in T], dtype=bool)
    return seq, L, y_dfa, y_pref, pos, is_end


def eval_one(job):
    key, H, Wxh, Whh, bh, seq, L, y_dfa, y_pref, pos, is_end = job
    h = np.zeros(H)
    X = np.empty((L - BURN, H), dtype=np.float64)
    for t in range(L):
        h = np.tanh(Wxh[:, seq[t]] + Whh @ h + bh)
        if t >= BURN:
            X[t - BURN] = h

    N = len(X)
    mu = X.mean(0)
    var_tot = float(np.mean(((X - mu) ** 2).sum(1)))

    # DFA centroids
    n_dfa = int(y_dfa.max()) + 1
    C_dfa = np.zeros((n_dfa, H))
    cnt_dfa = np.bincount(y_dfa, minlength=n_dfa)
    np.add.at(C_dfa, y_dfa, X)
    C_dfa /= np.maximum(cnt_dfa[:, None], 1)

    # Prefix centroids
    n_pref = int(y_pref.max()) + 1
    C_pref = np.zeros((n_pref, H))
    cnt_pref = np.bincount(y_pref, minlength=n_pref)
    np.add.at(C_pref, y_pref, X)
    C_pref /= np.maximum(cnt_pref[:, None], 1)

    # Exact 3-way variance decomposition
    H_dfa = C_dfa[y_dfa]
    H_pref = C_pref[y_pref]
    var_dfa = float(np.mean(((H_dfa - mu) ** 2).sum(1)))
    var_trie_extra = float(np.mean(((H_pref - H_dfa) ** 2).sum(1)))
    res_prev = ((X - H_pref) ** 2).sum(1)  # squared distance from own prefix centroid
    var_prev = float(np.mean(res_prev))

    # Normalized carryover RMS distance by position in word (relative to total RMS radius)
    rms_tot = np.sqrt(max(var_tot, 1e-12))

    def norm_rms(mask):
        # Only include prefixes seen >= 3 times so sample centroid isn't trivially X itself
        m = mask & (cnt_pref[y_pref] >= 3)
        if m.sum() < 5:
            return float("nan")
        # Unbiased within-prefix variance correction: n / (n - 1)
        corr = cnt_pref[y_pref[m]] / np.maximum(cnt_pref[y_pref[m]] - 1.0, 1.0)
        return float(np.sqrt(np.mean(res_prev[m] * corr)) / rms_tot)

    return key, {
        "frac_dfa": var_dfa / max(var_tot, 1e-12),
        "frac_trie_extra": var_trie_extra / max(var_tot, 1e-12),
        "frac_prev": var_prev / max(var_tot, 1e-12),
        "carry_all": norm_rms(np.ones(N, dtype=bool)),
        "carry_pos0": norm_rms(pos == 0),
        "carry_pos1": norm_rms(pos == 1),
        "carry_pos2p": norm_rms(pos >= 2),
        "carry_end": norm_rms(is_end),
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
            seq, L, y_dfa, y_pref, pos, is_end = streams[r["vid"]]
            jobs.append((
                f"{bi}:{i}", H,
                Wxh_all[i, :H, :V].astype(float),
                Whh_all[i, :H, :H].astype(float),
                bh_all[i, :H].astype(float),
                seq, L, y_dfa, y_pref, pos, is_end,
            ))
    print(f"Computing carryover distance for {len(jobs)} solved runs...", flush=True)
    out = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for idx, (key, res) in enumerate(ex.map(eval_one, jobs, chunksize=8), 1):
            out[key] = res
            if idx % 500 == 0 or idx == len(jobs):
                print(f"  {idx}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    print(f"Saved {len(out)} runs -> {OUT.name} ({time.perf_counter() - t0:.1f}s)", flush=True)

    from plot_100x100_rich import load
    d = load()
    runs = [r for r in d["runs"] if r["iters_to_solve"] is not None]
    ratios = np.array([r["dfa_n"] / r["H"] for r in runs], float)
    for lo, hi in [(0.08, 0.3), (0.3, 0.7), (0.7, 1.3), (1.3, 2.5), (2.5, 6.0)]:
        m = (ratios >= lo) & (ratios < hi)
        vals = {k: np.nanmean([out[r["_key"]][k] for r, keep in zip(runs, m) if keep])
                for k in ("frac_dfa", "frac_trie_extra", "frac_prev", "carry_pos0", "carry_pos1", "carry_end")}
        print(
            f"DFA/H [{lo:.2f},{hi:.2f}): "
            f"var[dfa={vals['frac_dfa']:.3f}, trie={vals['frac_trie_extra']:.3f}, prev={vals['frac_prev']:.3f}] | "
            f"carry[pos0={vals['carry_pos0']:.3f}, pos1={vals['carry_pos1']:.3f}, end={vals['carry_end']:.3f}]"
        )


if __name__ == "__main__":
    main()
