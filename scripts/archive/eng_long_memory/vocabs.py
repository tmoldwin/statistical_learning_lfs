"""Real-English long-memory vocabularies mixing multiple word families (different lengths, middles, suffixes)."""
from __future__ import annotations

VOCABS: dict[str, list[str]] = {
    # 2 families (-ight- and -press-), 14 real English words, lengths 6-10
    "eng_ight_press": [
        # -ight- family (3 tracks: -s, -ly, -en)
        "fights", "nights", "sights",
        "lightly", "rightly", "tightly",
        "brighten", "frighten",
        # -press- family (2 tracks: -ion, -ive)
        "expression", "impression", "oppression",
        "depressive", "repressive", "suppressive",
    ],
}

# Family metadata for within-word decomposition: (family_name, shared_middle, {word: (track, prefix)})
FAMILIES: dict[str, list[dict]] = {
    "eng_ight_press": [
        {
            "name": "-ight- family (6-8 letters)",
            "middle": "ight",
            "words": [
                ("fights", "-s", "f"), ("nights", "-s", "n"), ("sights", "-s", "s"),
                ("lightly", "-ly", "l"), ("rightly", "-ly", "r"), ("tightly", "-ly", "t"),
                ("brighten", "-en", "br"), ("frighten", "-en", "fr"),
            ],
        },
        {
            "name": "-press- family (10 letters)",
            "middle": "press",
            "words": [
                ("expression", "-ion", "ex"), ("impression", "-ion", "im"), ("oppression", "-ion", "op"),
                ("depressive", "-ive", "de"), ("repressive", "-ive", "re"), ("suppressive", "-ive", "sup"),
            ],
        },
    ],
}


def task_config(vocab_name: str, *, hidden_size: int) -> dict[str, object]:
    words = VOCABS[vocab_name]
    n_words = len(words)
    mean_len = sum(len(w) for w in words) / n_words
    max_len = max(len(w) for w in words)
    chars = max(80_000, int(n_words * mean_len * 800))
    steps = 80_000
    return {
        "regime": vocab_name,
        "word_space": False,
        "chars": int(chars),
        "steps": int(steps),
        "target_word_error_frac": 0.03,
        "early_stop_patience": 3,
        "min_checkpoint_iter": 2_000,
        "viz_length": min(int(sum(len(w) for w in words) + 20), 500),
        "hidden_size": int(hidden_size),
        "sequence_length": max(24, 3 * max_len),
        "eval_interval": 50,
        "eval_iterations": 20,
        "metric_rollout_len": 2000,
        "train_ratio": 0.9,
        "dropout": 0.0,
        "l2_lambda": 1e-4,
        "learning_rate": 0.06,
        "stall_patience_evals": 80,
        "stall_min_delta": 0.0015,
        "stall_min_iter": 25_000,
        "comparison": "eng_long_memory_snap_ns",
    }
