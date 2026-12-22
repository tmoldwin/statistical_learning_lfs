"""Word-identity decoding from a look-back window of hidden states, for every finished run of the
100x100 rich sweep (final weights).

At every probe step t the decoder sees [h_t, h_{t-1}, ..., h_{t-k+1}] (k = 1..4) and predicts the
word being produced at t (k = 1 is the single-step word decoder). DFA-only oracle: the same with
one-hot minimal-DFA states in place of h. Same probe stream and CV logistic regression as the sweep.
Writes experiments/sgd_2d_100x100_rich/word_window.json  {"bi:i": {"w1".."w4"}} and
word_window_oracle.json {vid: {"w1".."w4"}}. Cached.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "h_sweep")]
from probe_utils import BURN, N_PROBE, cv_cc_logreg  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
KS = (1, 2, 3, 4)


def stream(v):
    from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
    lab, w_id, pos_in_w, _, cur_w, _ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + v["vid"])
    c2i = {c: i for i, c in enumerate(v["chars"])}
    seq = np.array([c2i[c] for c in lab["char"]], dtype=np.int64)
    L = len(seq) - 1
    T = np.arange(BURN, L)
    wl = sorted(v["words"])
    y_word = np.array([wl.index(cur_w[t]) for t in T], dtype=np.int64)
    _, y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)
    return seq, L, y_word, y_dfa


def window_scores(X, y):
    out = {}
    for k in KS:
        Xw = np.concatenate([X[k - 1 - j: len(X) - j] for j in range(k)], axis=1)
        out[f"w{k}"] = cv_cc_logreg(Xw, y[k - 1:])
    return out


def run_job(args):
    Wxh, Whh, bh, seq, L, y_word = args
    h = np.zeros(Whh.shape[0]); hs = np.empty((L, Whh.shape[0]))
    for t in range(L):
        h = np.tanh(Wxh[:, seq[t]] + Whh @ h + bh)
        hs[t] = h
    return window_scores(hs[BURN:L], y_word)


def oracle_job(args):
    y_dfa, y_word = args
    return window_scores(np.eye(int(y_dfa.max()) + 1)[y_dfa], y_word)


def main():
    ph = json.loads((REPO / "experiments/sgd_2d_100x100_4rep/dfa_h_100x100_4rep.json").read_text(encoding="utf-8"))
    vocab = {v["vid"]: v for v in ph["vocabs"]}
    S = {vid: stream(v) for vid, v in vocab.items()}
    out_p, orc_p = RICH / "word_window.json", RICH / "word_window_oracle.json"
    cache = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        if not orc_p.exists():
            vids = sorted(S)
            orc = dict(zip(map(str, vids), ex.map(oracle_job, [(S[v][3], S[v][2]) for v in vids])))
            orc_p.write_text(json.dumps(orc), encoding="utf-8"); print("oracles saved", flush=True)
        for bi in range(4):
            runs = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
            w = np.load(RICH / f"weights_bucket_{bi}.npz")
            todo = []
            for i, r in enumerate(runs):
                key = f"{bi}:{i}"
                if r["iters_to_solve"] is None or key in cache:
                    continue
                seq, L, y_word, _ = S[r["vid"]]; H, V = r["H"], len(vocab[r["vid"]]["chars"])
                todo.append((key, (w["Wxh"][-1, i, :H, :V].astype(float), w["Whh"][-1, i, :H, :H].astype(float),
                                   w["bh"][-1, i, :H].astype(float), seq, L, y_word)))
            for n, ((key, _), res) in enumerate(zip(todo, ex.map(run_job, [a for _, a in todo], chunksize=4))):
                cache[key] = res
                if n % 100 == 99:
                    out_p.write_text(json.dumps(cache), encoding="utf-8")
                    print(f"bucket {bi}: {n + 1}/{len(todo)}", flush=True)
            out_p.write_text(json.dumps(cache), encoding="utf-8")
            print(f"bucket {bi} done ({len(cache)} total)", flush=True)


if __name__ == "__main__":
    main()
