"""Compute linear prefix (unminimized trie state) decoding vs minimal DFA-state oracle for:
  1) 7-word C3 demo (seed 1): top-k PCs (1..20, full 50) and random neurons (1..20, 15 draws, full 50)
     -> updates experiments/seven_word_c3_demo_ns/analysis_summary.json['1']['decoding']['prefix'].
  2) All 50 mixed-length vocabularies (saved final checkpoints): top-k PCs (1..20, full 100) + DFA oracle
     -> saves to scratch/mixed50/prefix_decoding_50.json['final'].
  3) Early learning (progress 0.00-0.21, full H=100) across 50 mixed vocabularies (parallel)
     -> saves to scratch/mixed50/prefix_decoding_50.json['early'].
"""

from __future__ import annotations

import json
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(r"c:\Code\statistical_learning")
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
CKPT_DIR = SCRATCH / "checkpoints"
C3_DIR = REPO / "experiments" / "seven_word_c3_demo_ns"
OUT_JSON = SCRATCH / "prefix_decoding_50.json"

sys.path.insert(0, str(SCRATCH))
sys.path.insert(0, str(REPO))

import vocab_mixed_dfa as vmd
from vocab_diagrams import build_minimized_vocabulary_automaton

C3_WORDS = ["ate", "cat", "hat", "plate", "plum", "slate", "slum"]


def rollout_states(Wxh, Whh, bh, chars, words, n_steps=1200, burn=200, seed=42):
    c2i = {c: i for i, c in enumerate(chars)}
    dfa = build_minimized_vocabulary_automaton(list(words))
    rng = np.random.default_rng(seed)
    seq_c, ds, prefs = [], [], []
    while len(seq_c) < n_steps + burn:
        w = words[int(rng.integers(0, len(words)))]
        st = dfa.dfa.start
        for i, ch in enumerate(w):
            st = dfa.dfa.transition(st, ch)
            seq_c.append(ch)
            ds.append(st)
            prefs.append(w[: i + 1])
    H = Whh.shape[0]
    h = np.zeros(H, dtype=float)
    hs = np.empty((len(seq_c), H), dtype=float)
    for t, ch in enumerate(seq_c):
        h = np.tanh(Wxh[:, c2i[ch]] + Whh @ h + bh)
        hs[t] = h
    s = slice(burn, burn + n_steps)
    return hs[s], np.array(ds[s]), np.array(prefs[s]), len(dfa.dfa.states)


def cv_acc(X, y, n_splits=5, C=2.0):
    counts = Counter(y)
    min_c = min(counts.values())
    ns = min(n_splits, min_c)
    if ns < 2:
        return float("nan")
    skf = StratifiedKFold(n_splits=ns, shuffle=True, random_state=0)
    accs = []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=250, C=C)
        clf.fit(X[tr], y[tr])
        accs.append(float(np.mean(clf.predict(X[te]) == y[te])))
    return float(np.mean(accs))


def prefix_oracle_cc(prefs, dfa_arr):
    uniq_p = sorted(set(prefs))
    p2i = {p: i for i, p in enumerate(uniq_p)}
    y = np.array([p2i[p] for p in prefs], dtype=int)
    ch = 1.0 / len(uniq_p)
    hits = sum(Counter(y[dfa_arr == st]).most_common(1)[0][1] for st in set(dfa_arr))
    return y, ch, (hits / len(y) - ch) / (1.0 - ch)


def compute_c3_prefix():
    npz = np.load(C3_DIR / "model_seed1.npz", allow_pickle=True)
    Wxh = npz["weights_input_to_hidden"]
    Whh = npz["weights_hidden_to_hidden"]
    bh = npz["bias_hidden"].reshape(-1)
    chars = [str(c) for c in npz["chars"]]
    hs, dfa_arr, prefs, _ = rollout_states(Wxh, Whh, bh, chars, C3_WORDS, n_steps=600, burn=200, seed=42)
    y, ch, oc = prefix_oracle_cc(prefs, dfa_arr)
    H = hs.shape[1]
    X_pca = PCA(n_components=H).fit_transform(hs)
    by_k = [cv_acc(X_pca[:, :k], y) for k in range(1, 21)]
    full_acc = cv_acc(hs, y)
    rng_n = np.random.default_rng(1 * 17 + 3)
    by_k_n, by_k_n_sd = [], []
    for k in range(1, 21):
        draws = [cv_acc(hs[:, rng_n.choice(H, size=k, replace=False)], y) for _ in range(15)]
        by_k_n.append(float(np.mean(draws)))
        by_k_n_sd.append(float(np.std(draws)))

    p_dict = {
        "null_chance": ch,
        "dfa_oracle_cc": oc,
        "by_k": by_k,
        "full_hidden": full_acc,
        "by_k_neurons": by_k_n,
        "by_k_neurons_std": by_k_n_sd,
        "full_hidden_neurons": full_acc,
    }
    summ_path = C3_DIR / "analysis_summary.json"
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    summ["1"]["decoding"]["prefix"] = p_dict
    summ_path.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    f_cc = (full_acc - ch) / (1.0 - ch)
    print(f"C3 seed 1 prefix: full_cc={f_cc:.3f} (oracle={oc:.3f}), k5_cc={(by_k[4]-ch)/(1-ch):.3f}", flush=True)


def _worker_final(args):
    rid, words = args
    npz = np.load(CKPT_DIR / f"{rid}_seed1.npz", allow_pickle=True)
    Wxh = npz["weights_input_to_hidden"]
    Whh = npz["weights_hidden_to_hidden"]
    bh = npz["bias_hidden"].reshape(-1)
    chars = [str(c) for c in npz["chars"]]
    hs, dfa_arr, prefs, n_dfa = rollout_states(Wxh, Whh, bh, chars, words, n_steps=1200, burn=200, seed=42)
    y, ch, oc = prefix_oracle_cc(prefs, dfa_arr)
    X_pca = PCA(n_components=min(20, hs.shape[1])).fit_transform(hs)
    by_k_cc = [((cv_acc(X_pca[:, :k], y) - ch) / (1.0 - ch)) for k in range(1, 21)]
    full_cc = (cv_acc(hs, y) - ch) / (1.0 - ch)
    return {"rid": rid, "n_dfa": n_dfa, "n_prefixes": len(set(prefs)), "oracle_cc": oc, "by_k_cc": by_k_cc, "full_cc": full_cc}


def _worker_early(args):
    rid, words, n_dfa = args
    torch.set_num_threads(1)
    torch.manual_seed(1)
    np.random.seed(1)
    rng = np.random.default_rng(1009 + n_dfa)
    chars = sorted(set("".join(words)))
    c2i = {c: i for i, c in enumerate(chars)}
    V, H = len(chars), 100
    parts, tot = [], 0
    while tot < 40000:
        w = words[int(rng.integers(0, len(words)))]
        parts.append(w); tot += len(w)
    train_idx = torch.tensor([c2i[c] for c in "".join(parts)[:40000]], dtype=torch.long)
    eye = torch.eye(V)

    rnn = nn.RNN(V, H, nonlinearity="tanh", batch_first=True)
    head = nn.Linear(H, V)
    nn.init.normal_(rnn.weight_ih_l0, std=0.01)
    nn.init.normal_(rnn.weight_hh_l0, std=0.01)
    nn.init.zeros_(rnn.bias_ih_l0); nn.init.zeros_(rnn.bias_hh_l0)
    nn.init.normal_(head.weight, std=0.01); nn.init.zeros_(head.bias)
    opt = torch.optim.Adam(list(rnn.parameters()) + list(head.parameters()), lr=0.010, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    drop = nn.Dropout(p=0.15)
    seq_len = 24

    # Track progress 0.00 -> 0.21 (7 checkpoints)
    est_total = int(np.clip(250 + 55 * n_dfa, 450, 2600))
    end_it = max(60, int(0.21 * est_total))
    check_its = sorted(set(np.linspace(0, end_it, 7).round().astype(int).tolist()))
    check_set = set(check_its)

    progs, accs = [], []
    oracle_cc = float("nan")
    ptr, h_state = 0, torch.zeros(1, 1, H)
    for it in range(0, end_it + 1):
        if it in check_set:
            Wxh = rnn.weight_ih_l0.detach().cpu().numpy().astype(np.float64)
            Whh = rnn.weight_hh_l0.detach().cpu().numpy().astype(np.float64)
            bh = (rnn.bias_ih_l0 + rnn.bias_hh_l0).detach().cpu().numpy().astype(np.float64)
            hs, dfa_arr, prefs, _ = rollout_states(Wxh, Whh, bh, chars, words, n_steps=800, burn=120, seed=42)
            y, ch, oc = prefix_oracle_cc(prefs, dfa_arr)
            oracle_cc = oc
            acc = (cv_acc(hs, y, C=1.0) - ch) / (1.0 - ch)
            progs.append(0.21 * it / max(end_it, 1))
            accs.append(acc)
        if it == end_it:
            break
        rnn.train()
        if ptr + seq_len + 2 >= len(train_idx):
            ptr, h_state = 0, torch.zeros(1, 1, H)
        x = eye[train_idx[ptr : ptr + seq_len]].unsqueeze(0)
        y_t = train_idx[ptr + 1 : ptr + 1 + seq_len]
        ptr += seq_len
        opt.zero_grad()
        out, h_next = rnn(x, h_state.detach())
        h_state = h_next.detach()
        loss = loss_fn(head(drop(out.squeeze(0))), y_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(rnn.parameters()) + list(head.parameters()), 5.0)
        opt.step()

    return {"rid": rid, "n_dfa": n_dfa, "oracle_cc": oracle_cc, "progress": progs, "full_cc": accs}


def main():
    compute_c3_prefix()
    runs = []
    for r in vmd.iter_runs():
        rid = f"r{int(r['run_id']):02d}"
        words = list(r["words"])
        n_dfa = len(build_minimized_vocabulary_automaton(words).dfa.states)
        runs.append((rid, words, n_dfa))

    print(f"Computing final prefix decoding across all {len(runs)} checkpoints...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        final_res = list(ex.map(_worker_final, [(rid, w) for rid, w, _ in runs]))
    final_res.sort(key=lambda d: d["n_dfa"])
    low_f = [d["full_cc"] for d in final_res if d["n_dfa"] < 29]
    high_f = [d["full_cc"] for d in final_res if d["n_dfa"] >= 29]
    low_ex = [d["full_cc"] - d["oracle_cc"] for d in final_res if d["n_dfa"] < 29]
    high_ex = [d["full_cc"] - d["oracle_cc"] for d in final_res if d["n_dfa"] >= 29]
    print(f"  Final prefix full_cc: low={np.mean(low_f):.3f} (ex={np.mean(low_ex):+.3f}), high={np.mean(high_f):.3f} (ex={np.mean(high_ex):+.3f})", flush=True)

    print(f"Computing early-learning prefix decoding across all {len(runs)} vocabs...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        early_res = list(ex.map(_worker_early, runs))
    early_res.sort(key=lambda d: d["n_dfa"])

    OUT_JSON.write_text(json.dumps({"final": final_res, "early": early_res}, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
