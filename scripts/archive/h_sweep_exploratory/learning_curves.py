"""Learning curves for the H sweep (experiments/h_sweep_snap_ns): word accuracy and history retention
(linear decoding of the letter k steps back, k = 1..BPTT length) over training, from saved weight snapshots.
Saves experiments/h_sweep_snap_ns/learning_curves.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from collections import Counter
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
sys.path[:0] = [str(REPO), str(SCRATCH)]

import vocab_mixed_dfa as vmd  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
sys.path.insert(0, str(REPO / "scripts"))
from trie_oracle import sample_labels  # noqa: E402

N_STEPS, BURN, N_CKPT = 2500, 100, 25
K_MAX = 8  # letters back (words are <= 6 letters)


def unpack(vec, H, V):
    """Inverse of rnn_dyn.flatten_weight_snapshot: Wxh rows, then per unit (Whh col, Why col)."""
    Wxh = vec[: H * V].reshape(H, V)
    rest = vec[H * V:].reshape(H, H + V)
    Whh = rest[:, :H].T
    return Wxh.astype(np.float64), Whh.astype(np.float64)


def cv_cc(X, y):
    cnt = Counter(y)
    keep = np.array([cnt[v] >= 5 for v in y])
    X, y = X[keep], np.asarray(y)[keep]
    classes = sorted(set(y))
    if len(classes) < 2:
        return float("nan")
    yi = np.searchsorted(classes, y)
    skf = StratifiedKFold(n_splits=min(5, min(Counter(yi).values())), shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=300, C=1.0)
        clf.fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def stream(words, n, seed=42):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        out.extend(words[int(rng.integers(0, len(words)))])
    return out[:n]


def snapshot_states(z, H, V, xi):
    """Yield (iteration, hidden states after burn-in) for ~N_CKPT log-spaced weight snapshots."""
    it_all = np.asarray(z["weight_snap_iterations"])
    targets = np.unique(np.round(np.geomspace(1, max(int(it_all[-1]), 2), N_CKPT)).astype(int))
    pick = sorted({0} | {int(np.argmin(np.abs(it_all - t))) for t in targets})
    for j in pick:
        Wxh, Whh = unpack(z["weight_snap_outgoing"][j], H, V)
        bh = z["weight_snap_bias_hidden"][j].reshape(-1).astype(np.float64)
        h = np.zeros(H)
        hs = np.empty((len(xi), H))
        for t, c in enumerate(xi):
            h = np.tanh(Wxh[:, c] + Whh @ h + bh)
            hs[t] = h
        yield int(it_all[j]), hs[BURN:]


def setup(path: Path):
    rid = int(path.parent.name.split("_")[0][1:])
    H = int(path.parent.name.split("_h")[1])
    z = np.load(path, allow_pickle=True)
    words = vmd.words_for_run(rid)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}
    lab = sample_labels(words, N_STEPS + BURN, 0, 42, build_minimized_vocabulary_automaton(words))
    seq = lab["char"]
    assert seq == stream(words, N_STEPS + BURN)
    lab = {f: [str(v) for v in lab[f][BURN:]] for f in ("char", "dfa", "prefix")}
    return z, H, len(chars), seq, np.array([c2i[c] for c in seq]), lab


def extras(X, lab):
    """Decoding of current letter (k = 0), minimal-DFA state and trie state (prefix)."""
    return {"cur": cv_cc(X, lab["char"]), "dfa": cv_cc(X, lab["dfa"]), "prefix": cv_cc(X, lab["prefix"])}


def add_extras(res: dict, path: Path) -> dict:
    """Fill in current-letter / DFA / trie decoding for a cached result that lacks it."""
    z, H, V, seq, xi, lab = setup(path)
    ex = {it: extras(X, lab) for it, X in snapshot_states(z, H, V, xi)}
    for q in res["ckpts"]:
        q.update(ex[q["iter"]])
    return res


def analyze(path: Path):
    z, H, V, seq, xi, lab = setup(path)
    rows = []
    for it, X in snapshot_states(z, H, V, xi):
        back = [cv_cc(X, [seq[t - k] for t in range(BURN, len(seq))]) for k in range(1, K_MAX + 1)]
        rows.append({"iter": it, "back": back, **extras(X, lab)})
    return {
        "rid": int(path.parent.name.split("_")[0][1:]), "H": H,
        "seed": int(path.stem.removeprefix("model_seed")), "bptt": int(z["sequence_length"]),
        "metric_iters": [int(v) for v in z["metric_iterations"]],
        "word_acc": [float(1 - v) for v in z["metric_word_error_frac"]],
        "ckpts": rows,
    }


def cached(path: Path):
    """Per-run cache next to the model, so finished runs can be analyzed while others train."""
    out = path.with_name(path.stem.replace("model_", "lc_") + ".json")
    if out.is_file() and out.stat().st_mtime >= path.stat().st_mtime:
        res = json.loads(out.read_text(encoding="utf-8"))
        if all("prefix" in q for q in res["ckpts"]):
            return res
        res = add_extras(res, path)
    else:
        res = analyze(path)
    out.write_text(json.dumps(res), encoding="utf-8")
    return res


if __name__ == "__main__":
    paths = sorted(ROOT.glob("r*_h*/model_seed*.npz"))
    if "--reverse" in sys.argv:  # second pool working from the other end
        paths = paths[::-1]
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(cached, paths))
    (ROOT / "learning_curves.json").write_text(json.dumps(res), encoding="utf-8")
    print(f"Saved {len(res)} runs -> {ROOT / 'learning_curves.json'}")
