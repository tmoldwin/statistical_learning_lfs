"""Direct DFA / trie state readout vs soft & hard letter-memory baselines for the long-memory H sweep."""
from __future__ import annotations

import json
import sys
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "experiments" / "long_memory_snap_ns"
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(Path(__file__).resolve().parent)]

from trie_oracle import sample_labels  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from vocabs import VOCABS  # noqa: E402

N_BACK, N_EVAL, N_TABLE, BURN = 6, 4000, 100000, 100


def cc(acc, k):
    return (acc - 1.0 / k) / (1.0 - 1.0 / k)


def cv_predict(X, y):
    y = np.asarray(y, dtype=object)
    cnt = Counter(y)
    ok = np.array([cnt[v] >= 5 for v in y])
    pred = np.empty(len(y), dtype=object)
    pred[:] = Counter(y).most_common(1)[0][0]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    Xo, yo = X[ok], y[ok]
    idx = np.where(ok)[0]
    for tr, te in skf.split(Xo, yo.astype(str)):
        clf = LogisticRegression(max_iter=400, C=1.0).fit(Xo[tr], yo[tr].astype(str))
        pred[idx[te]] = clf.predict(Xo[te])
    if (~ok).any():
        clf = LogisticRegression(max_iter=400, C=1.0).fit(Xo, yo.astype(str))
        pred[~ok] = clf.predict(X[~ok])
    return pred.astype(str)


def cv_predict_proba(X, y, chars):
    y = np.asarray(y, dtype=str)
    c2i = {c: i for i, c in enumerate(chars)}
    probs = np.zeros((len(y), len(chars)), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=400, C=1.0).fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])
        cols = [c2i[c] for c in clf.classes_]
        probs[np.ix_(te, cols)] = p
    return probs


def build_tables(words, dfa, chars):
    lab = sample_labels(words, N_TABLE, 0, 7, dfa)
    c2i = {c: i for i, c in enumerate(chars)}
    hard = {f: [defaultdict(Counter) for _ in range(N_BACK + 1)] for f in ("dfa", "prefix")}
    for t in range(N_BACK, len(lab["char"])):
        for n in range(N_BACK + 1):
            w = tuple(lab["char"][t - n: t + 1])
            for f in hard:
                hard[f][n][w][str(lab[f][t])] += 1

    hard_map = {f: [{w: c.most_common(1)[0][0] for w, c in tab.items()} for tab in hard[f]] for f in hard}
    soft = {}
    for f in ("dfa", "prefix"):
        states = sorted({str(s) for s in lab[f][N_BACK:]})
        s2i = {s: i for i, s in enumerate(states)}
        per_n = []
        for n in range(N_BACK + 1):
            wins = list(hard[f][n].keys())
            W = np.array([[c2i[w[n - k]] for k in range(n + 1)] for w in wins], dtype=np.int32)
            P_sw = np.zeros((len(wins), len(states)), dtype=np.float64)
            for m, w in enumerate(wins):
                for s, cnt in hard[f][n][w].items():
                    P_sw[m, s2i[s]] = cnt
            P_sw /= np.maximum(P_sw.sum(axis=1, keepdims=True), 1.0)
            per_n.append((W, P_sw, np.array(states)))
        soft[f] = per_n
    return hard_map, soft


def eval_soft(log_p, W, P_sw, states, y_true, K):
    n = W.shape[1] - 1
    N = log_p[0].shape[0]
    M = W.shape[0]
    preds = np.empty(N, dtype=object)
    chunk = 500
    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        log_w = np.zeros((i1 - i0, M), dtype=np.float64)
        for k in range(n + 1):
            log_w += log_p[k][i0:i1][:, W[:, k]]
        log_w -= log_w.max(axis=1, keepdims=True)
        scores = np.exp(log_w) @ P_sw
        preds[i0:i1] = states[scores.argmax(axis=1)]
    return cc(float(np.mean(preds == y_true)), K)


def analyze(path: Path):
    vocab, h_s = path.parent.name.rsplit("_h", 1)
    H = int(h_s)
    z = np.load(path, allow_pickle=True)
    words = VOCABS[vocab]
    dfa = build_minimized_vocabulary_automaton(words)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    lab = sample_labels(words, N_EVAL + BURN, 0, 42, dfa)
    seq = lab["char"]
    Wxh, Whh, bh = z["weights_input_to_hidden"], z["weights_hidden_to_hidden"], z["bias_hidden"].reshape(-1)
    h = np.zeros(H)
    hs = np.empty((len(seq), H))
    for t, c in enumerate(seq):
        h = np.tanh(Wxh[:, c2i[c]] + Whh @ h + bh)
        hs[t] = h
    T = np.arange(BURN, len(seq))
    X = hs[T]

    hard_map, soft_tabs = build_tables(words, dfa, chars)
    probs = {k: cv_predict_proba(X, [seq[t - k] for t in T], chars) for k in range(N_BACK + 1)}
    log_p = [np.log(np.maximum(probs[k], 1e-12)) for k in range(N_BACK + 1)]
    chars_arr = np.array(chars)
    dec = {k: chars_arr[probs[k].argmax(axis=1)] for k in range(N_BACK + 1)}
    letter_acc = {k: float(np.mean(dec[k] == np.array([seq[t - k] for t in T]))) for k in range(N_BACK + 1)}
    final_word_acc = float(1.0 - z["metric_word_error_frac"][-1])

    out = {
        "vocab": vocab,
        "H": H,
        "seed": int(path.stem.removeprefix("model_seed")),
        "word_acc": final_word_acc,
        "letter_acc": letter_acc,
    }
    for f in ("dfa", "prefix"):
        y = np.array([str(lab[f][t]) for t in T])
        K = len(set(y))
        direct = cc(float(np.mean(cv_predict(X, y) == y)), K)
        via_hard, via_soft = [], []
        for n in range(N_BACK + 1):
            hits = 0
            for i in range(len(T)):
                for m in range(n, -1, -1):
                    w = tuple(dec[j][i] for j in range(m, -1, -1))
                    p = hard_map[f][m].get(w)
                    if p is not None:
                        break
                hits += p == y[i]
            via_hard.append(cc(hits / len(T), K))
            W, P_sw, states = soft_tabs[f][n]
            via_soft.append(eval_soft(log_p, W, P_sw, states, y, K))
        out[f] = {
            "direct": direct,
            "via_letters": via_hard,
            "via_best": max(via_hard),
            "via_soft": via_soft,
            "via_soft_best": max(via_soft),
        }
    return out


if __name__ == "__main__":
    paths = sorted(ROOT.glob("lm_*_h*/model_seed*.npz"))
    with ProcessPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(analyze, paths))
    (ROOT / "state_vs_letters.json").write_text(json.dumps(res), encoding="utf-8")
    print(f"Saved {len(res)} runs")
