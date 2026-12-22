"""Torch-free probe utilities shared by the GPU sweeps (safe to import in worker processes)."""
from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

BURN = 100
N_PROBE = 2000
KMAX = 4
TRAJ_L = 4  # max trajectory length; per vocab uses min(word length, TRAJ_L)


def cv_cc_logreg(X: np.ndarray, y: np.ndarray) -> float:
    """Stratified 3-fold L2 LogisticRegression chance-corrected accuracy (same as run_2d_dfa_h_linear_gpu)."""
    cnt = Counter(y.tolist())
    keep = np.array([cnt[v] >= 3 for v in y], dtype=bool)
    if keep.sum() < 20:
        return float("nan")
    X, y = X[keep], y[keep]
    classes = np.unique(y)
    if len(classes) < 2:
        return float("nan")
    yi = np.searchsorted(classes, y)
    n_sp = min(3, int(min(Counter(yi.tolist()).values())))
    if n_sp < 2:
        return float("nan")
    hits = 0
    for tr, te in StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=0).split(X, yi):
        clf = LogisticRegression(C=5.0, max_iter=180, solver="lbfgs")
        clf.fit(X[tr], yi[tr])
        hits += int((clf.predict(X[te]) == yi[te]).sum())
    chance = 1.0 / len(classes)
    return float((hits / len(yi) - chance) / (1.0 - chance))


# ---------------------------------------------------------------- probe metadata

_META: list[dict] | None = None


def _init_worker(meta):
    global _META
    _META = meta


def build_stream_with_word_meta(words: list[str], n_steps: int, burn: int, seed: int = 42):
    """Exact RNG stream draw returning labels plus word_idx, pos_in_word, is_end, cur_word, prev_word."""
    from pathlib import Path
    import sys
    lib_dir = str(Path(__file__).resolve().parent)
    repo_dir = str(Path(__file__).resolve().parents[3])
    for d in (repo_dir, lib_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    from trie_oracle import sample_labels
    from vocab_diagrams import build_minimized_vocabulary_automaton

    dfa = build_minimized_vocabulary_automaton(words)
    lab = sample_labels(words, n_steps + burn, 0, seed, dfa)
    rng = np.random.default_rng(seed)
    w_id, pos_in_w, is_end, cur_w, prev_w = [], [], [], [], []
    wi = 0
    last_w = ""
    while len(w_id) < n_steps + burn:
        w = words[int(rng.integers(0, len(words)))]
        L = len(w)
        for i in range(L):
            w_id.append(wi)
            pos_in_w.append(i)
            is_end.append(i == L - 1)
            cur_w.append(w)
            prev_w.append(last_w)
        last_w = w
        wi += 1
    n_tot = n_steps + burn
    return lab, np.array(w_id[:n_tot]), np.array(pos_in_w[:n_tot]), np.array(is_end[:n_tot]), np.array(cur_w[:n_tot]), np.array(prev_w[:n_tot])


def build_meta(vocabs: list[dict]) -> tuple[list[dict], dict[int, dict]]:
    meta_list, oracles = [], {}
    for v in vocabs:
        words, chars = v["words"], v["chars"]
        c2i = {c: i for i, c in enumerate(chars)}
        # identical probe stream to run_2d_100x100_linear_gpu.prepare_probe_meta_12
        lab, w_id, pos_in_w, _, cur_w, _ = build_stream_with_word_meta(words, N_PROBE, BURN, seed=100 + v["vid"])
        s = lab["char"]
        seq_idx = np.array([c2i[c] for c in s], dtype=np.int64)
        L = len(seq_idx) - 1
        T = np.arange(BURN, L)
        _, y_dfa = np.unique(np.array([str(x) for x in lab["dfa"][BURN:L]]), return_inverse=True)
        _, y_trie = np.unique(np.array([str(x) for x in lab["prefix"][BURN:L]]), return_inverse=True)
        wl = sorted(words)
        y_word = np.array([wl.index(cur_w[t]) for t in T], dtype=np.int64)
        y_k = {k: np.array([c2i[s[t - k]] for t in T], dtype=np.int64) for k in range(1, KMAX + 1)}
        same = {k: (w_id[T] == w_id[T - k]) for k in range(1, KMAX + 1)}
        pos = np.asarray(pos_in_w)[T]
        wid = np.asarray(w_id)[T]
        Lt = min(TRAJ_L, min(len(w) for w in words))
        starts = np.array([i for i in range(len(T) - Lt + 1)
                           if pos[i] == 0 and wid[i + Lt - 1] == wid[i]], dtype=np.int64)
        m = {"seq_idx": seq_idx, "y_dfa": y_dfa, "y_trie": y_trie, "y_word": y_word,
             "y_k": y_k, "same": same, "starts": starts, "Lt": Lt, "c2i": c2i}
        meta_list.append(m)
        Xd = np.eye(int(y_dfa.max()) + 1, dtype=np.float32)[y_dfa]
        o = {"trie": cv_cc_logreg(Xd, y_trie), "word_direct": cv_cc_logreg(Xd, y_word)}
        for k in range(1, KMAX + 1):
            o[f"k{k}"] = cv_cc_logreg(Xd, y_k[k])
            o[f"k{k}_in"] = cv_cc_logreg(Xd[same[k]], y_k[k][same[k]])
            o[f"k{k}_out"] = cv_cc_logreg(Xd[~same[k]], y_k[k][~same[k]])
        Xt = Xd[starts[:, None] + np.arange(Lt)[None, :]].reshape(len(starts), -1)
        o["word_traj"] = cv_cc_logreg(Xt, y_word[starts])
        oracles[v["vid"]] = o
    return meta_list, oracles


# ---------------------------------------------------------------- metrics

def geometry(X: np.ndarray, y_dfa: np.ndarray, y_trie: np.ndarray, n_sub: int = 600) -> dict:
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    ev = np.clip(np.linalg.eigvalsh(cov)[::-1], 0.0, None)
    s = float(ev.sum())
    pr = float(s * s / float(np.sum(ev * ev))) if s > 1e-12 else 0.0
    d90 = int(np.searchsorted(np.cumsum(ev) / s, 0.90) + 1) if s > 1e-12 else 0
    # single-timestep cosine (Fig 2E definition)
    Xs, qd, pt = X[:n_sub], y_dfa[:n_sub], y_trie[:n_sub]
    u = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-12)
    C = u @ u.T
    iu, ju = np.triu_indices(len(Xs), k=1)
    sd, sp = qd[iu] == qd[ju], pt[iu] == pt[ju]
    wm = sd & ~sp
    if wm.sum() < 10:
        wm = sd
    w = float(C[iu[wm], ju[wm]].mean()) if wm.any() else float("nan")
    b = float(C[iu[~sd], ju[~sd]].mean()) if (~sd).any() else float("nan")
    sd_u = X.std(axis=0)
    keep = sd_u > 1e-6
    if keep.sum() >= 2:
        R = np.corrcoef(X[:, keep].T)
        a, c = np.triu_indices(R.shape[0], k=1)
        ucorr = float(np.mean(np.abs(R[a, c])))
    else:
        ucorr = float("nan")
    return {"pr": pr, "d90": d90, "cos_within": w, "cos_between": b, "cos_delta": w - b,
            "unit_corr": ucorr, "ev_pct": (100.0 * ev[:25] / max(s, 1e-12)).tolist()}


def induced_word_readout(X: np.ndarray, y_state: np.ndarray, y_word: np.ndarray) -> float:
    """argmax_w sum_s P(w|s) P_net(s|h), cross-validated; chance-corrected."""
    cnt = Counter(y_state.tolist())
    keep = np.array([cnt[v] >= 3 for v in y_state])
    X, ys, yw = X[keep], y_state[keep], y_word[keep]
    cls = np.unique(ys)
    ysi = np.searchsorted(cls, ys)
    n_sp = min(3, int(min(Counter(ysi.tolist()).values())))
    if n_sp < 2 or len(cls) < 2:
        return float("nan")
    nW = int(y_word.max()) + 1
    hits = 0
    for tr, te in StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=0).split(X, ysi):
        clf = LogisticRegression(C=5.0, max_iter=180).fit(X[tr], ysi[tr])
        P = clf.predict_proba(X[te])  # (n, n_cls_seen)
        M = np.zeros((len(cls), nW))
        np.add.at(M, (ysi[tr], yw[tr]), 1.0)
        M /= np.maximum(M.sum(axis=1, keepdims=True), 1e-12)
        pred = np.argmax(P @ M[clf.classes_], axis=1)
        hits += int((pred == yw[te]).sum())
    ch = 1.0 / len(np.unique(yw))
    return float((hits / len(yw) - ch) / (1.0 - ch))


def probe_worker(args):
    vid, X, final = args
    m = _META[vid]
    n = len(m["y_dfa"])
    X = X[:n].astype(np.float64)
    out = geometry(X, m["y_dfa"], m["y_trie"])
    out["dfa"] = cv_cc_logreg(X, m["y_dfa"])
    out["trie"] = cv_cc_logreg(X, m["y_trie"])
    for k in range(1, KMAX + 1):
        out[f"k{k}"] = cv_cc_logreg(X, m["y_k"][k])
    s1 = m["same"][1]
    out["k1_in"] = cv_cc_logreg(X[s1], m["y_k"][1][s1])
    out["k1_out"] = cv_cc_logreg(X[~s1], m["y_k"][1][~s1])
    if final:
        for k in range(2, KMAX + 1):
            sk = m["same"][k]
            out[f"k{k}_in"] = cv_cc_logreg(X[sk], m["y_k"][k][sk])
            out[f"k{k}_out"] = cv_cc_logreg(X[~sk], m["y_k"][k][~sk])
        out["word_direct"] = cv_cc_logreg(X, m["y_word"])
        out["word_via_trie"] = induced_word_readout(X, m["y_trie"], m["y_word"])
        out["word_via_dfa"] = induced_word_readout(X, m["y_dfa"], m["y_word"])
        st = m["starts"]
        Xt = X[st[:, None] + np.arange(m["Lt"])[None, :]].reshape(len(st), -1)
        out["word_traj"] = cv_cc_logreg(Xt, m["y_word"][st])
    else:
        out.pop("ev_pct")
    return out


