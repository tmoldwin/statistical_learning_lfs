"""Controlled orthogonal cross of 5 real-English 5-letter vocabularies separating Minimal DFA size vs. Trie size.

Horizontal arm (Fixed Trie = 60, Fixed N = 12, Fixed L = 5, Fixed H/char = 0.717):
  - dfa13_trie60 : DFA = 13, Trie = 60  (3 rhyming families x 4 words, 12 distinct starts)
  - dfa25_trie60 : DFA = 25, Trie = 60  (6 rhyming families x 2 words, 12 distinct starts) [CENTER]
  - dfa49_trie60 : DFA = 49, Trie = 60  (12 unmerged words, 12 distinct starts & endings)

Vertical arm (Fixed DFA = 25, Fixed L = 5, Matched alphabet = 19-20):
  - dfa25_trie30  : DFA = 25, Trie = 30  (6 unmerged words)
  - dfa25_trie60  : DFA = 25, Trie = 60  [CENTER]
  - dfa25_trie120 : DFA = 25, Trie = 120 (27 rhyming words across 5 families)
"""
from __future__ import annotations

VOCABS: dict[str, list[str]] = {
    "dfa13_trie60": [
        "fight", "light", "night", "right",
        "bound", "hound", "pound", "wound",
        "cable", "gable", "sable", "table",
    ],
    "dfa25_trie60": [
        "light", "night",
        "bound", "found",
        "catch", "watch",
        "gable", "table",
        "joker", "poker",
        "dally", "rally",
    ],
    "dfa49_trie60": [
        "apple", "brick", "cloud", "forum",
        "giant", "hobby", "index", "marsh",
        "nylon", "optic", "pixel", "zebra",
    ],
    "dfa25_trie30": [
        "apple", "brick", "cloud", "forum", "giant", "hobby",
    ],
    "dfa25_trie120": [
        "fight", "light", "might", "night", "right", "sight",
        "bound", "found", "hound", "pound", "round", "sound", "wound",
        "batch", "catch", "hatch", "latch", "match", "patch", "watch",
        "cable", "fable", "gable", "sable", "table",
        "cower", "lower",
    ],
}

META: dict[str, dict[str, int | str]] = {
    "dfa13_trie60":  {"dfa": 13, "trie": 60,  "n_words": 12, "alpha": 18, "label": "DFA 13, Trie 60"},
    "dfa25_trie60":  {"dfa": 25, "trie": 60,  "n_words": 12, "alpha": 20, "label": "DFA 25, Trie 60"},
    "dfa49_trie60":  {"dfa": 49, "trie": 60,  "n_words": 12, "alpha": 22, "label": "DFA 49, Trie 60"},
    "dfa25_trie30":  {"dfa": 25, "trie": 30,  "n_words": 6,  "alpha": 19, "label": "DFA 25, Trie 30"},
    "dfa25_trie120": {"dfa": 25, "trie": 120, "n_words": 27, "alpha": 19, "label": "DFA 25, Trie 120"},
}


def task_config(vocab_name: str, *, hidden_size: int) -> dict[str, object]:
    """Identical training hyperparameters across all 5 vocabularies for an exact apples-to-apples test."""
    words = VOCABS[vocab_name]
    return {
        "regime": vocab_name,
        "word_space": False,
        "chars": 100_000,
        "steps": 40_000,
        "target_word_error_frac": 0.03,
        "early_stop_patience": 3,
        "min_checkpoint_iter": 100,
        "viz_length": min(int(sum(len(w) for w in words) + 20), 500),
        "hidden_size": int(hidden_size),
        "sequence_length": 20,
        "eval_interval": 50,
        "eval_iterations": 20,
        "metric_rollout_len": 2500,
        "train_ratio": 0.9,
        "dropout": 0.0,
        "l2_lambda": 0.0,
        "learning_rate": 0.01,
        "stall_patience_evals": 100,
        "stall_min_delta": 0.001,
        "stall_min_iter": 15_000,
        "comparison": "dfa_vs_trie_cross_sgd_ns",
    }
