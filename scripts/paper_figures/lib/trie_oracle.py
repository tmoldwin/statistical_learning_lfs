"""Exact (analytic) chance-corrected oracles for linear-decoding benchmarks.

The decoded stream is a concatenation of words drawn uniformly from the vocabulary, with one
sample per character. Each (word, position) pair therefore carries equal weight, and the
oracle accuracy of a "state" variable S for a label Y is

    Acc_oracle = sum_s P(s) max_y P(y | s),

chance-corrected against p0 = 1/K (K = number of distinct labels), the same scale as the decoders.

- trie oracle: S = within-word prefix (prefix-tree / trie state); the causal ceiling.
- DFA oracle:  S = minimal-DFA state (kept for validation / comparison only).
"""

from __future__ import annotations

from collections import Counter, defaultdict

FEATURES = ("char", "dfa", "position", "position_from_end", "word", "prefix")


def _samples(words, dfa_obj=None):
    out = []
    for w in words:
        st = dfa_obj.dfa.start if dfa_obj is not None else None
        for i, ch in enumerate(w):
            if dfa_obj is not None:
                st = dfa_obj.dfa.transition(st, ch)
            out.append({
                "char": ch, "dfa": st, "position": i, "position_from_end": len(w) - 1 - i,
                "word": w, "prefix": w[: i + 1],
            })
    return out


def _oracle_cc(samples, state_key, feature):
    labels = {s[feature] for s in samples}
    k = len(labels)
    if k < 2:
        return float("nan")
    groups = defaultdict(Counter)
    for s in samples:
        groups[s[state_key]][s[feature]] += 1
    acc = sum(c.most_common(1)[0][1] for c in groups.values()) / len(samples)
    ch = 1.0 / k
    return (acc - ch) / (1.0 - ch)


def trie_oracle_cc(words, feature: str) -> float:
    """Chance-corrected accuracy of the best readout that knows only the within-word prefix."""
    if feature == "dfa":  # the prefix determines the minimal-DFA state
        return 1.0
    return _oracle_cc(_samples(list(words)), "prefix", feature)


def trie_oracles(words) -> dict[str, float]:
    return {f: trie_oracle_cc(words, f) for f in FEATURES}


def dfa_oracle_cc(words, feature: str, dfa_obj) -> float:
    return _oracle_cc(_samples(list(words), dfa_obj), "dfa", feature)


def empirical_oracle_cc(state_labels, y_labels) -> float:
    """Oracle on a concrete sample: majority label of y within each state, chance-corrected (p0 = 1/K)."""
    k = len(set(y_labels))
    if k < 2:
        return float("nan")
    groups = defaultdict(Counter)
    for s, y in zip(state_labels, y_labels):
        groups[s][y] += 1
    acc = sum(c.most_common(1)[0][1] for c in groups.values()) / len(y_labels)
    ch = 1.0 / k
    return (acc - ch) / (1.0 - ch)


def sample_labels(words, n_steps: int, burn: int, seed: int, dfa_obj):
    """Label stream with the decoding scripts' convention: rng(seed) draws words uniformly,
    one sample per character, keep [burn : burn + n_steps]."""
    import numpy as np
    rng = np.random.default_rng(seed)
    lab = {f: [] for f in FEATURES}
    while len(lab["char"]) < n_steps + burn:
        w = words[int(rng.integers(0, len(words)))]
        st = dfa_obj.dfa.start
        for i, ch in enumerate(w):
            st = dfa_obj.dfa.transition(st, ch)
            lab["char"].append(ch); lab["dfa"].append(st); lab["position"].append(i)
            lab["position_from_end"].append(len(w) - 1 - i); lab["word"].append(w); lab["prefix"].append(w[: i + 1])
    return {f: v[burn: burn + n_steps] for f, v in lab.items()}
