"""Long-memory vocabularies designed to separate minimal DFA from both a short letter buffer and the full trie.

Each vocabulary has multiple tracks (distinguished by their ending letter) that share a 5- or 6-letter middle,
so the minimal DFA must remember the start letter across 5-6 intervening letters (window oracle < 0.7 at n=2,
reaching 1.0 only at n=5 or n=6). Multiple start letters share the same ending and therefore merge in the
minimal DFA while remaining distinct in the trie (2.2x to 4.3x trie-to-DFA state ratio).
"""
from __future__ import annotations

VOCABS: dict[str, list[str]] = {
    # 3 tracks x 2 merged prefixes = 6 words; distinct 5-letter middle (DFA=19, Trie=42, 2.2x)
    "lm_6w_distinct": [
        "aijklmx", "bijklmx",
        "cijklmy", "dijklmy",
        "eijklmz", "fijklmz",
    ],
    # 3 tracks x 2 merged prefixes = 6 words; repeating 5-letter middle (DFA=19, Trie=42, 2.2x)
    "lm_6w_repeat": [
        "arsrsrx", "brsrsrx",
        "crsrsry", "drsrsry",
        "ersrsrz", "frsrsrz",
    ],
    # 2 tracks x 4 merged prefixes = 8 words; repeating 6-letter middle (DFA=15, Trie=64, 4.3x)
    "lm_8w_repeat6": [
        "arsrsrsx", "brsrsrsx", "crsrsrsx", "drsrsrsx",
        "ersrsrsy", "frsrsrsy", "grsrsrsy", "hrsrsrsy",
    ],
    # 4 tracks x 3 merged prefixes = 12 words; repeating 5-letter middle (DFA=25, Trie=84, 3.4x)
    "lm_12w_repeat": [
        "arsrsrw", "brsrsrw", "crsrsrw",
        "drsrsrx", "ersrsrx", "frsrsrx",
        "grsrsry", "hrsrsry", "nrsrsry",
        "orsrsrz", "prsrsrz", "qrsrsrz",
    ],
}

VOCAB_LABELS: dict[str, str] = {
    "lm_6w_distinct": "6w distinct-5 (DFA 19, Trie 42)",
    "lm_6w_repeat": "6w repeat-5 (DFA 19, Trie 42)",
    "lm_8w_repeat6": "8w repeat-6 (DFA 15, Trie 64)",
    "lm_12w_repeat": "12w repeat-5 (DFA 25, Trie 84)",
}


def task_config(vocab_name: str, *, hidden_size: int) -> dict[str, object]:
    words = VOCABS[vocab_name]
    n_words = len(words)
    mean_len = sum(len(w) for w in words) / n_words
    max_len = max(len(w) for w in words)
    chars = max(50_000, int(n_words * mean_len * 800))
    steps = 40_000 if n_words <= 8 else 60_000
    lr = 0.08 if vocab_name == "lm_6w_distinct" else 0.04
    return {
        "regime": vocab_name,
        "word_space": False,
        "chars": int(chars),
        "steps": int(steps),
        "target_word_error_frac": 0.03,
        "early_stop_patience": 3,
        "min_checkpoint_iter": max(1_000, int(steps * 0.05)),
        "viz_length": min(int(sum(len(w) for w in words) + 20), 500),
        "hidden_size": int(hidden_size),
        "sequence_length": max(24, 3 * max_len),
        "eval_interval": 50,
        "eval_iterations": 20,
        "metric_rollout_len": 1500,
        "train_ratio": 0.9,
        "dropout": 0.0,
        "l2_lambda": 1e-4,
        "learning_rate": lr,
        "stall_patience_evals": 60,
        "stall_min_delta": 0.0015,
        "stall_min_iter": int(steps * 0.35),
        "comparison": "long_memory_snap_ns",
    }
