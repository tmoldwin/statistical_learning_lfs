"""Train H=50 Elman RNNs (6 seeds) on the compact 5-word / 14-prefix diagnostic lexicon:
    ['ate', 'hat', 'hate', 'slate', 'slum']
and compute L2 separation + linear decoding vs DFA-state oracle for Figures 1C, 2, 3, and S1.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

REPO = Path(r"c:\Code\statistical_learning")
OUT_DIR = REPO / "experiments" / "five_word_rich_demo_ns"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))
from vocab_diagrams import build_minimized_vocabulary_automaton

WORDS = ["ate", "hat", "hate", "slate", "slum"]
SEEDS = [1, 2, 3, 5, 7, 8]
H = 50
SEQ_LEN = 20
FEATURES = ("char", "dfa", "position", "position_from_end", "word")


def build_corpus(words: list[str], n_chars: int, rng: np.random.Generator) -> str:
    parts, tot = [], 0
    while tot < n_chars:
        w = words[int(rng.integers(0, len(words)))]
        parts.append(w)
        tot += len(w)
    return "".join(parts)[:n_chars]


def segment_valid_and_tv(stream: str, words: list[str]) -> tuple[float, float]:
    sorted_words = sorted(words, key=len, reverse=True)
    counts = Counter()
    i, valid_chars = 0, 0
    while i < len(stream):
        matched = None
        for w in sorted_words:
            if stream.startswith(w, i):
                matched = w
                break
        if matched is not None:
            counts[matched] += 1
            valid_chars += len(matched)
            i += len(matched)
        else:
            i += 1
    word_err = 1.0 - (valid_chars / max(len(stream), 1))
    total = sum(counts.values())
    if total == 0:
        return word_err, 1.0
    probs = np.array([counts[w] / total for w in words], dtype=float)
    tv = 0.5 * float(np.sum(np.abs(probs - 1.0 / len(words))))
    return word_err, tv


@torch.no_grad()
def free_rollout_text(Wxh, Whh, Why, bh, by, chars, n_chars=600, burn=100, seed=123) -> str:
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


def train_one_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed * 1009 + 7)
    chars = sorted(set("".join(WORDS)))
    c2i = {c: i for i, c in enumerate(chars)}
    V = len(chars)

    train_str = build_corpus(WORDS, 60000, rng)
    val_str = build_corpus(WORDS, 6000, rng)
    train_idx = torch.tensor([c2i[c] for c in train_str], dtype=torch.long)
    val_idx = torch.tensor([c2i[c] for c in val_str], dtype=torch.long)
    eye = torch.eye(V)

    rnn = nn.RNN(V, H, nonlinearity="tanh", batch_first=True)
    head = nn.Linear(H, V)
    nn.init.normal_(rnn.weight_ih_l0, std=0.15)
    nn.init.normal_(rnn.weight_hh_l0, std=0.15)
    nn.init.zeros_(rnn.bias_ih_l0)
    nn.init.zeros_(rnn.bias_hh_l0)
    nn.init.normal_(head.weight, std=0.15)
    nn.init.zeros_(head.bias)

    opt = torch.optim.Adam(list(rnn.parameters()) + list(head.parameters()), lr=0.015, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    drop = nn.Dropout(p=0.10)

    def extract_np():
        return (
            rnn.weight_ih_l0.detach().cpu().numpy().astype(np.float64),
            rnn.weight_hh_l0.detach().cpu().numpy().astype(np.float64),
            head.weight.detach().cpu().numpy().astype(np.float64),
            (rnn.bias_ih_l0 + rnn.bias_hh_l0).detach().cpu().numpy().astype(np.float64),
            head.bias.detach().cpu().numpy().astype(np.float64),
        )

    sample_before = free_rollout_text(*extract_np(), chars, n_chars=45, burn=50, seed=seed)
    loss_iters, loss_vals = [], []
    m_iters, m_val_ce, m_we, m_tv = [], [], [], []
    max_iters = 900
    batch_size = 16

    for it in range(max_iters + 1):
        if it % 50 == 0:
            rnn.eval()
            with torch.no_grad():
                vx = eye[val_idx[:-1]].unsqueeze(0)
                vh, _ = rnn(vx)
                vce = float(loss_fn(head(vh).squeeze(0), val_idx[1:]).item())
            Wxh, Whh, Why, bh, by = extract_np()
            wes, tvs = [], []
            for k in range(3):
                txt = free_rollout_text(Wxh, Whh, Why, bh, by, chars, n_chars=600, burn=100, seed=seed * 100 + it + k)
                we, tv = segment_valid_and_tv(txt, WORDS)
                wes.append(we)
                tvs.append(tv)
            m_iters.append(it)
            m_val_ce.append(vce)
            m_we.append(float(np.mean(wes)))
            m_tv.append(float(np.mean(tvs)))
            if it == max_iters:
                break

        rnn.train()
        starts = rng.integers(0, len(train_idx) - SEQ_LEN - 1, size=batch_size)
        bx = torch.stack([eye[train_idx[s : s + SEQ_LEN]] for s in starts])
        by_t = torch.stack([train_idx[s + 1 : s + 1 + SEQ_LEN] for s in starts])
        opt.zero_grad()
        out, _ = rnn(bx)
        loss = loss_fn(head(drop(out)).reshape(-1, V), by_t.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(rnn.parameters()) + list(head.parameters()), 5.0)
        opt.step()
        loss_iters.append(it)
        loss_vals.append(float(loss.item()))

    Wxh, Whh, Why, bh, by = extract_np()
    sample_after = free_rollout_text(Wxh, Whh, Why, bh, by, chars, n_chars=45, burn=100, seed=seed + 99)
    long_txt = free_rollout_text(Wxh, Whh, Why, bh, by, chars, n_chars=12000, burn=200, seed=seed + 777)
    final_we, final_tv = segment_valid_and_tv(long_txt, WORDS)
    print(f"5w seed {seed}: val_ce={m_val_ce[-1]:.3f}, long_we={final_we:.4f}, long_tv={final_tv:.4f}, after='{sample_after[:36]}'", flush=True)

    np.savez(
        OUT_DIR / f"model_seed{seed}.npz",
        weights_input_to_hidden=Wxh,
        weights_hidden_to_hidden=Whh,
        weights_hidden_to_output=Why,
        bias_hidden=bh.reshape(-1, 1),
        bias_output=by.reshape(-1, 1),
        chars=np.array(chars),
        vocab_words=np.array(WORDS),
        hidden_size=H,
        sequence_length=SEQ_LEN,
        loss_iterations=np.array(loss_iters, dtype=np.int32),
        loss_window=np.array(loss_vals, dtype=np.float64),
        metric_iterations=np.array(m_iters, dtype=np.int32),
        metric_val_ce=np.array(m_val_ce, dtype=np.float64),
        metric_word_error_frac=np.array(m_we, dtype=np.float64),
        metric_tv_dist=np.array(m_tv, dtype=np.float64),
        sample_before=sample_before,
        sample_after=sample_after,
        final_long_we=final_we,
        final_long_tv=final_tv,
    )


def evaluate_seed_metrics(seed: int, do_neuron_draws: bool = False):
    npz = np.load(OUT_DIR / f"model_seed{seed}.npz", allow_pickle=True)
    Wxh = npz["weights_input_to_hidden"]
    Whh = npz["weights_hidden_to_hidden"]
    bh = npz["bias_hidden"].reshape(-1)
    chars = [str(c) for c in npz["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    dfa = build_minimized_vocabulary_automaton(list(WORDS))

    rng = np.random.default_rng(42)
    n_steps, burn = 2000, 200
    seq_c, w_lbl, pb, pe, ds, prefs = [], [], [], [], [], []
    while len(seq_c) < n_steps + burn:
        w = WORDS[int(rng.integers(0, len(WORDS)))]
        L = len(w)
        st = dfa.dfa.start
        for i, ch in enumerate(w):
            st = dfa.dfa.transition(st, ch)
            seq_c.append(ch)
            w_lbl.append(w)
            pb.append(i)
            pe.append(L - 1 - i)
            ds.append(st)
            prefs.append(w[: i + 1])

    h = np.zeros(H, dtype=float)
    hs = np.empty((len(seq_c), H), dtype=float)
    for t, ch in enumerate(seq_c):
        h = np.tanh(Wxh[:, c2i[ch]] + Whh @ h + bh)
        hs[t] = h
    s = slice(burn, burn + n_steps)
    hs = hs[s]
    labels = {
        "char": seq_c[s], "dfa": ds[s], "position": pb[s],
        "position_from_end": pe[s], "word": w_lbl[s], "prefix": prefs[s],
    }

    uniq = sorted(set(labels["prefix"]))
    groups = [np.array([t for t, x in enumerate(labels["prefix"]) if x == u], dtype=int) for u in uniq]
    cond_h = np.vstack([hs[g].mean(axis=0) for g in groups])
    cond_lbl = {f: [labels[f][g[0]] for g in groups] for f in FEATURES}

    iu, ju = np.triu_indices(len(uniq), k=1)
    dists = np.linalg.norm(cond_h[iu] - cond_h[ju], axis=1)
    l2_sep = {}
    rng_sh = np.random.default_rng(0)
    for f in FEATURES:
        vals = cond_lbl[f]
        same = np.array([vals[i] == vals[j] for i, j in zip(iu, ju)], dtype=bool)
        sh_vals = []
        for _ in range(50):
            perm = rng_sh.permutation(vals)
            sm_p = np.array([perm[i] == perm[j] for i, j in zip(iu, ju)], dtype=bool)
            if np.any(sm_p):
                sh_vals.append(float(np.median(dists[sm_p])))
        l2_sep[f] = {
            "within": float(np.median(dists[same])) if np.any(same) else float("nan"),
            "between": float(np.median(dists[~same])) if np.any(~same) else float("nan"),
            "shuffle": float(np.mean(sh_vals)) if sh_vals else float("nan"),
        }

    X_full = hs[:600]
    pca = PCA(n_components=H).fit(X_full)
    X_pca = pca.transform(X_full)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    def cv_acc(X, y):
        accs = []
        for tr, te in skf.split(X, y):
            clf = LogisticRegression(max_iter=300, C=2.0)
            clf.fit(X[tr], y[tr])
            accs.append(float(np.mean(clf.predict(X[te]) == y[te])))
        return float(np.mean(accs))

    dec_out = {}
    rng_n = np.random.default_rng(seed * 17 + 3)
    dfa_arr = np.array(labels["dfa"][:600])
    for f in FEATURES:
        y_raw = labels[f][:600]
        uniq_y = sorted(set(y_raw), key=str)
        y_map = {v: i for i, v in enumerate(uniq_y)}
        y = np.array([y_map[v] for v in y_raw], dtype=int)
        ch = 1.0 / len(uniq_y)

        oracle_hits = sum(Counter(y[dfa_arr == st]).most_common(1)[0][1] for st in set(dfa_arr))
        oracle_cc = (oracle_hits / len(y) - ch) / (1.0 - ch)

        by_k = [cv_acc(X_pca[:, :k], y) for k in range(1, 21)]
        full_acc = cv_acc(X_full, y)
        by_k_n, by_k_n_sd = [], []
        if do_neuron_draws:
            for k in range(1, 21):
                draws = [cv_acc(X_full[:, rng_n.choice(H, size=k, replace=False)], y) for _ in range(15)]
                by_k_n.append(float(np.mean(draws)))
                by_k_n_sd.append(float(np.std(draws)))

        dec_out[f] = {
            "null_chance": ch,
            "dfa_oracle_cc": oracle_cc,
            "by_k": by_k,
            "full_hidden": full_acc,
            "by_k_neurons": by_k_n,
            "by_k_neurons_std": by_k_n_sd,
            "full_hidden_neurons": full_acc,
        }

    return {"seed": seed, "n_prefixes": len(uniq), "l2_sep": l2_sep, "decoding": dec_out}


def main():
    for s in SEEDS:
        train_one_seed(s)
    res = {}
    for s in SEEDS:
        res[str(s)] = evaluate_seed_metrics(s, do_neuron_draws=(s == 1))
        fd = res[str(s)]["decoding"]["word"]
        w_cc = (fd["full_hidden"] - fd["null_chance"]) / (1 - fd["null_chance"])
        print(f"  5w evaluated seed {s}: word full_cc={w_cc:.3f} (oracle={fd['dfa_oracle_cc']:.3f})", flush=True)
    (OUT_DIR / "analysis_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("DONE 5w!", flush=True)


if __name__ == "__main__":
    main()
