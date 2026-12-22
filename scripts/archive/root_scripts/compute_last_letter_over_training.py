"""Train 10 representative mixed-length vocabularies spanning minimal DFA 8 -> 49 (H=100, seed 1)
and log last-letter (pos_end == 0) linear word-identity readout across training progress.
Saves results to scratch/mixed50/last_letter_over_training.json for Figure 6C.
"""

from __future__ import annotations

import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(r"c:\Code\statistical_learning")
SCRATCH = Path(r"C:\Users\tmold\.gemini\antigravity\brain\6800929b-6999-424e-8006-02762d1a31e7\scratch\mixed50")
OUT_JSON = SCRATCH / "last_letter_over_training.json"

sys.path.insert(0, str(SCRATCH))
sys.path.insert(0, str(REPO))

import vocab_mixed_dfa as vmd
from vocab_diagrams import build_minimized_vocabulary_automaton


def build_corpus(words: list[str], n_chars: int, rng: np.random.Generator) -> str:
    parts, tot = [], 0
    while tot < n_chars:
        w = words[int(rng.integers(0, len(words)))]
        parts.append(w)
        tot += len(w)
    return "".join(parts)[:n_chars]


def word_error_frac(stream: str, words: list[str]) -> float:
    sorted_words = sorted(words, key=len, reverse=True)
    i, valid = 0, 0
    while i < len(stream):
        hit = next((w for w in sorted_words if stream.startswith(w, i)), None)
        if hit:
            valid += len(hit)
            i += len(hit)
        else:
            i += 1
    return 1.0 - valid / max(len(stream), 1)


@torch.no_grad()
def free_rollout_text(Wxh, Whh, Why, bh, by, chars, n_chars=450, burn=80, seed=123) -> str:
    V = len(chars)
    rng = np.random.default_rng(seed)
    h = np.zeros(Whh.shape[0], dtype=float)
    idx = int(rng.integers(0, V))
    out = []
    for t in range(n_chars + burn):
        h = np.tanh(Wxh[:, idx] + Whh @ h + bh)
        logits = Why @ h + by
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        idx = int(rng.choice(V, p=p))
        if t >= burn:
            out.append(chars[idx])
    return "".join(out)


def eval_last_letter_word_readout(Wxh, Whh, bh, chars, words, n_words_eval=420, burn_words=20) -> float:
    c2i = {c: i for i, c in enumerate(chars)}
    rng = np.random.default_rng(42)
    w_seq = [words[int(rng.integers(0, len(words)))] for _ in range(burn_words + n_words_eval)]
    H = Whh.shape[0]
    h = np.zeros(H, dtype=float)
    end_hs, end_y = [], []
    w2i = {w: i for i, w in enumerate(sorted(words))}
    for wi, w in enumerate(w_seq):
        for i, ch in enumerate(w):
            h = np.tanh(Wxh[:, c2i[ch]] + Whh @ h + bh)
            if wi >= burn_words and i == len(w) - 1:
                end_hs.append(h.copy())
                end_y.append(w2i[w])
    X = np.asarray(end_hs, dtype=float)
    y = np.asarray(end_y, dtype=int)
    K = len(words)
    chance = 1.0 / K
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    accs = []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=200, C=1.0)
        clf.fit(X[tr], y[tr])
        accs.append(float(np.mean(clf.predict(X[te]) == y[te])))
    return (float(np.mean(accs)) - chance) / (1.0 - chance)


def train_and_track(words: list[str], n_dfa: int, seed: int = 1, H: int = 100):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed * 1009 + n_dfa)
    chars = sorted(set("".join(words)))
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)

    train_str = build_corpus(words, 80000, rng)
    train_idx = torch.tensor([c2i[c] for c in train_str], dtype=torch.long)
    eye = torch.eye(V)

    rnn = nn.RNN(V, H, nonlinearity="tanh", batch_first=True)
    head = nn.Linear(H, V)
    # Match vanilla RNN small-weight initialization (std=0.01) so iter=0 starts near chance!
    nn.init.normal_(rnn.weight_ih_l0, std=0.01)
    nn.init.normal_(rnn.weight_hh_l0, std=0.01)
    nn.init.zeros_(rnn.bias_ih_l0)
    nn.init.zeros_(rnn.bias_hh_l0)
    nn.init.normal_(head.weight, std=0.01)
    nn.init.zeros_(head.bias)

    opt = torch.optim.Adam(list(rnn.parameters()) + list(head.parameters()), lr=0.010, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    drop = nn.Dropout(p=0.15)
    seq_len = 24

    def get_np():
        return (
            rnn.weight_ih_l0.detach().cpu().numpy().astype(np.float64),
            rnn.weight_hh_l0.detach().cpu().numpy().astype(np.float64),
            head.weight.detach().cpu().numpy().astype(np.float64),
            (rnn.bias_ih_l0 + rnn.bias_hh_l0).detach().cpu().numpy().astype(np.float64),
            head.bias.detach().cpu().numpy().astype(np.float64),
        )

    # Dense early checkpoints + clean spacing up to convergence
    max_iters = int(np.clip(250 + 55 * n_dfa, 450, 2600))
    check_pts = sorted(set([0, 10, 20, 35, 50, 75, 100, 140, 180, 240, 320, 420] + list(range(500, max_iters + 1, 150)) + [max_iters]))
    check_set = set(c for c in check_pts if c <= max_iters)

    iters_log, acc_log, we_log = [], [], []
    ptr = 0
    h_state = torch.zeros(1, 1, H)
    consec_good = 0

    for it in range(0, max_iters + 1):
        if it in check_set:
            Wxh, Whh, Why, bh, by = get_np()
            acc = eval_last_letter_word_readout(Wxh, Whh, bh, chars, words)
            txt = free_rollout_text(Wxh, Whh, Why, bh, by, chars, seed=100 + it)
            we = word_error_frac(txt, words)
            iters_log.append(it)
            acc_log.append(acc)
            we_log.append(we)
            if it >= 140 and we <= 0.03:
                consec_good += 1
                if consec_good >= 2:
                    break
            else:
                consec_good = 0

        if it == max_iters:
            break

        rnn.train()
        if ptr + seq_len + 2 >= len(train_idx):
            ptr = 0
            h_state = torch.zeros(1, 1, H)
        x = eye[train_idx[ptr : ptr + seq_len]].unsqueeze(0)
        y = train_idx[ptr + 1 : ptr + 1 + seq_len]
        ptr += seq_len

        opt.zero_grad()
        out, h_next = rnn(x, h_state.detach())
        h_state = h_next.detach()
        logits = head(drop(out.squeeze(0)))
        loss = loss_fn(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(rnn.parameters()) + list(head.parameters()), 5.0)
        opt.step()

    total_it = max(iters_log[-1], 1)
    prog = [it / total_it for it in iters_log]
    print(f"  DFA={n_dfa:2d} ({len(words):2d}w): iters={total_it:4d}, final_we={we_log[-1]:.1%}, last-letter acc={acc_log[0]:.2f} -> {acc_log[-1]:.2f}", flush=True)
    return {
        "n_dfa": n_dfa,
        "n_words": len(words),
        "words": words,
        "iters": iters_log,
        "progress": prog,
        "last_letter_cc": acc_log,
        "word_err": we_log,
    }


def _worker(args):
    n_dfa, rid, words = args
    torch.set_num_threads(1)
    return train_and_track(words, n_dfa, seed=1, H=100)


def main():
    from concurrent.futures import ProcessPoolExecutor

    runs = []
    for r in vmd.iter_runs():
        words = list(r["words"])
        if len(words) < 2:
            continue
        n_dfa = len(build_minimized_vocabulary_automaton(words).dfa.states)
        runs.append((n_dfa, int(r["run_id"]), words))
    runs.sort(key=lambda x: x[0])

    print(f"Tracking last-letter word readout over training for ALL {len(runs)} multi-word vocabularies (parallel)...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        out = list(ex.map(_worker, runs))
    out.sort(key=lambda d: d["n_dfa"])

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON} ({len(out)} vocabularies)", flush=True)


if __name__ == "__main__":
    main()
