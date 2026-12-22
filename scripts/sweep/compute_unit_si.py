"""Single-unit selectivity index (SI, as in the demo Fig 2 / unit_selectivity.peak_selectivity_index)
for every finished run of the 100x100 rich sweep and the DFA x trie grid, from saved final weights.

Per run: teacher-forced hidden states on the probe stream -> mean activity per trie prefix ->
per DFA state / current char category means -> SI per unit -> mean over units.
Writes experiments/<sweep>/unit_si.json keyed by "<bucket>:<index>" (sweep) or "<index>" (grid).
Cached: only runs not yet in the file are computed.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "paper_figures" / "lib")]
from rnn.variant import act, EXP  # noqa: E402
from unit_selectivity import peak_selectivity_index  # noqa: E402

N_STEPS, BURN = 2000, 100
RICH = EXP / "sgd_2d_100x100_rich"
GRID = EXP / "dfa_trie_grid_h50"


def unit_si(args):
    Wxh, Whh, bh, words, chars, vid = args
    from probe_utils import build_stream_with_word_meta
    lab, *_ = build_stream_with_word_meta(words, N_STEPS, BURN, seed=100 + vid)
    c2i = {c: k for k, c in enumerate(chars)}
    seq = [c2i[c] for c in lab["char"]][:N_STEPS + BURN]
    H = Whh.shape[0]
    h = np.zeros(H); hs = np.empty((len(seq), H))
    for t, x in enumerate(seq):
        h = act(Wxh[:, x] + Whh @ h + bh)
        hs[t] = h
    hs = hs[BURN:]
    pref = [str(p) for p in lab["prefix"][BURN:N_STEPS + BURN]]
    dfa = [str(p) for p in lab["dfa"][BURN:N_STEPS + BURN]]
    ch = list(lab["char"][BURN:N_STEPS + BURN])
    up = sorted(set(pref))
    idx = {u: [] for u in up}
    for t, p in enumerate(pref):
        idx[p].append(t)
    P = np.vstack([hs[idx[u]].mean(0) for u in up])               # prefixes x units
    first = {u: idx[u][0] for u in up}
    out = {}
    for name, lbl in (("si_dfa", dfa), ("si_char", ch)):
        cl = [lbl[first[u]] for u in up]
        cats = sorted(set(cl))
        M = np.vstack([P[[c == k for c in cl]].mean(0) for k in cats])  # categories x units
        si = np.array([peak_selectivity_index(M[:, u]) for u in range(H)])
        out[name] = float(si.mean())
    return out


def jobs_rich():
    ph = json.loads((EXP / "sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    vocab = {v["vid"]: v for v in ph["vocabs"]}
    for bi in range(4):
        bj, wf = RICH / f"bucket_{bi}.json", RICH / f"weights_bucket_{bi}.npz"
        if not (bj.exists() and wf.exists()):
            continue
        runs = json.loads(bj.read_text(encoding="utf-8")); w = np.load(wf)
        for i, r in enumerate(runs):
            if r["iters_to_solve"] is None:
                continue
            v = vocab[r["vid"]]; H, V = r["H"], len(v["chars"])
            yield f"{bi}:{i}", (w["Wxh"][-1, i, :H, :V].astype(float), w["Whh"][-1, i, :H, :H].astype(float),
                                w["bh"][-1, i, :H].astype(float), v["words"], v["chars"], r["vid"])


def jobs_grid():
    d = json.loads((GRID / "summary.json").read_text(encoding="utf-8")); w = np.load(GRID / "weights.npz")
    vocab = {v["vid"]: v for v in d["vocabs"]}
    for i, r in enumerate(d["runs"]):
        if r["iters_to_solve"] is None:
            continue
        v = vocab[r["vid"]]; H, V = d["H"], len(v["chars"])
        yield str(i), (w["Wxh"][-1, i, :H, :V].astype(float), w["Whh"][-1, i, :H, :H].astype(float),
                       w["bh"][-1, i, :H].astype(float), v["words"], v["chars"], r["vid"])


def run(name, out, jobs):
    cache = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    todo = [(k, a) for k, a in jobs if k not in cache]
    print(f"{name}: {len(cache)} cached, {len(todo)} to compute", flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for (k, _), res in zip(todo, ex.map(unit_si, [a for _, a in todo], chunksize=8)):
            cache[k] = res
    out.write_text(json.dumps(cache), encoding="utf-8")
    print(f"{name}: saved {len(cache)} -> {out}", flush=True)


if __name__ == "__main__":
    run("grid", GRID / "unit_si.json", jobs_grid())
    run("rich", RICH / "unit_si.json", jobs_rich())
