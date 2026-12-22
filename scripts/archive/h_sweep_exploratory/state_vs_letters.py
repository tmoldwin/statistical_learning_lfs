"""Is the network's DFA / trie state readout better than what its letter memory alone would give?

Per final network (experiments/h_sweep_snap_ns):
  direct           : CV linear decoding of DFA state / trie state (prefix) from the hidden state.
  via letters hard : CV-decode the current letter and letters 1..N_BACK back (hard argmax), then map
                     the decoded letter window to DFA / trie state via majority lookup (suffix back-off).
  via letters soft : CV-decode per-position letter probabilities q_k(c | h_t), score every valid window w
                     by P(s | w) * prod_k q_k(w_k | h_t), sum over w, and pick argmax s.
All chance-corrected with 1/K, taking best over window lengths n = 0..N_BACK.
"""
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
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
ROOT = REPO / "experiments" / "h_sweep_snap_ns"
sys.path[:0] = [str(REPO), str(SCRATCH), str(REPO / "scripts")]
import vocab_mixed_dfa as vmd  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from trie_oracle import sample_labels  # noqa: E402

N_BACK, N_EVAL, N_TABLE, BURN = 5, 4000, 100000, 100


def cc(acc, k):
    return (acc - 1.0 / k) / (1.0 - 1.0 / k)


def cv_predict(X, y):
    """Cross-validated predictions (classes with < 5 samples are predicted but not trained on)."""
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
    """Cross-validated probability matrix of shape (len(y), len(chars)) aligned to chars."""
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
    """Build hard lookup tables and soft (window, state) joint count matrices from an independent stream."""
    lab = sample_labels(words, N_TABLE, 0, 7, dfa)
    c2i = {c: i for i, c in enumerate(chars)}
    ch_idx = np.array([c2i[c] for c in lab["char"]], dtype=np.int32)
    counts = np.bincount(ch_idx, minlength=len(chars)).astype(np.float64)
    char_prior = counts / counts.sum()

    hard = {f: [defaultdict(Counter) for _ in range(N_BACK + 1)] for f in ("dfa", "prefix")}
    for t in range(N_BACK, len(ch_idx)):
        for n in range(N_BACK + 1):
            w = tuple(lab["char"][t - n: t + 1])
            for f in hard:
                hard[f][n][w][str(lab[f][t])] += 1

    hard_map = {f: [{w: c.most_common(1)[0][0] for w, c in tab.items()} for tab in hard[f]] for f in hard}

    # Soft tables: for each feature and window length n, unique windows as (M, n+1) int array (lag 0..n)
    # and joint count matrix C_ws of shape (M, K_states) plus state label list.
    soft = {}
    for f in ("dfa", "prefix"):
        states = sorted({str(s) for s in lab[f][N_BACK:]})
        s2i = {s: i for i, s in enumerate(states)}
        per_n = []
        for n in range(N_BACK + 1):
            wins = list(hard[f][n].keys())
            # Store window indices in lag order: col k = lag k (0 = current, n = oldest)
            W = np.array([[c2i[w[n - k]] for k in range(n + 1)] for w in wins], dtype=np.int32)
            C_ws = np.zeros((len(wins), len(states)), dtype=np.float64)
            for m, w in enumerate(wins):
                for s, cnt in hard[f][n][w].items():
                    C_ws[m, s2i[s]] = cnt
            # Normalize rows so P_sw[m, s] = P(s | w_m)
            C_ws /= np.maximum(C_ws.sum(axis=1, keepdims=True), 1.0)
            per_n.append((W, C_ws, np.array(states)))
        soft[f] = per_n
    return hard_map, soft


def eval_soft(log_lr, W, C_ws, states, y_true, K):
    """Score all valid windows via Bayes rule over independent per-lag soft decoders."""
    # log_lr: list of (N, V) arrays for lags k=0..n
    n = W.shape[1] - 1
    N = log_lr[0].shape[0]
    M = W.shape[0]
    # Process in chunks to keep memory small
    preds = np.empty(N, dtype=object)
    chunk = 500
    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        log_w = np.zeros((i1 - i0, M), dtype=np.float64)
        for k in range(n + 1):
            log_w += log_lr[k][i0:i1][:, W[:, k]]
        log_w -= log_w.max(axis=1, keepdims=True)
        wt = np.exp(log_w)
        scores = wt @ C_ws
        preds[i0:i1] = states[scores.argmax(axis=1)]
    return cc(float(np.mean(preds == y_true)), K)


def analyze(path: Path):
    rid = int(path.parent.name.split("_")[0][1:])
    H = int(path.parent.name.split("_h")[1])
    z = np.load(path, allow_pickle=True)
    words = vmd.words_for_run(rid)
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

    # Network's own letter memory: soft probabilities and hard argmax for lag k = 0..N_BACK
    hard_map, soft_tabs = build_tables(words, dfa, chars)
    probs = {k: cv_predict_proba(X, [seq[t - k] for t in T], chars) for k in range(N_BACK + 1)}
    log_p = [np.log(np.maximum(probs[k], 1e-12)) for k in range(N_BACK + 1)]
    chars_arr = np.array(chars)
    dec = {k: chars_arr[probs[k].argmax(axis=1)] for k in range(N_BACK + 1)}
    letter_acc = {k: float(np.mean(dec[k] == np.array([seq[t - k] for t in T]))) for k in range(N_BACK + 1)}

    out = {"rid": rid, "H": H, "seed": int(path.stem.removeprefix("model_seed")), "letter_acc": letter_acc}
    for f in ("dfa", "prefix"):
        y = np.array([str(lab[f][t]) for t in T])
        K = len(set(y))
        direct = cc(float(np.mean(cv_predict(X, y) == y)), K)
        via_hard = []
        via_soft = []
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
    paths = sorted(ROOT.glob("r*_h*/model_seed*.npz"))
    with ProcessPoolExecutor(max_workers=20) as ex:
        res = list(ex.map(analyze, paths))
    (ROOT / "state_vs_letters.json").write_text(json.dumps(res), encoding="utf-8")
    print(f"Saved {len(res)} runs")
