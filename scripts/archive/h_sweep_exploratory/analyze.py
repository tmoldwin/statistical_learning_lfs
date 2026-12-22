"""Analyze the H sweep: does trie information get merged into DFA states as capacity shrinks?

Per trained network (experiments/h_sweep_ns/r{rid}_h{H}/model_seed{s}.npz):
  word_acc   : 1 - best_metric_word_error_frac (the training run's own free-generation metric)
  retention  : merged-prefix discrimination. For every minimal-DFA state that merges >= 2 trie prefixes,
               cross-validated linear decoding of WHICH prefix, using only samples in that state,
               chance-corrected (1/K_state), sample-weighted over states. 0 = pure DFA, 1 = full trie.
  dfa_cc     : chance-corrected DFA-state decoding (sanity: is the DFA learned?)
  prev_word  : chance-corrected decoding of the previous word at the first letter of the next word
               (information finer than the trie).
Saves experiments/h_sweep_ns/analysis.json.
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
ROOT = REPO / "experiments" / "h_sweep_ns"
sys.path[:0] = [str(REPO), str(SCRATCH), str(REPO / "scripts")]

import vocab_mixed_dfa as vmd  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402
from trie_oracle import sample_labels  # noqa: E402

N_STEPS, BURN, MIN_PER_CLASS = 6000, 200, 8


def cv_cc(X, y):
    cnt = Counter(y)
    keep = np.array([cnt[v] >= MIN_PER_CLASS for v in y])
    X, y = X[keep], np.asarray(y)[keep]
    classes = sorted(set(y))
    if len(classes) < 2:
        return float("nan"), 0
    yi = np.array([classes.index(v) for v in y])
    ns = min(5, min(Counter(yi).values()))
    skf = StratifiedKFold(n_splits=ns, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=500, C=1.0)
        clf.fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    acc, ch = hits / len(yi), 1.0 / len(classes)
    return (acc - ch) / (1.0 - ch), len(yi)


def analyze(path: Path):
    rid = int(path.parent.name.split("_")[0][1:])
    H = int(path.parent.name.split("_h")[1])
    seed = int(path.stem.removeprefix("model_seed"))
    z = np.load(path, allow_pickle=True)
    words = vmd.words_for_run(rid)
    dfa = build_minimized_vocabulary_automaton(words)
    Wxh, Whh = z["weights_input_to_hidden"], z["weights_hidden_to_hidden"]
    bh = z["bias_hidden"].reshape(-1)
    c2i = {str(c): i for i, c in enumerate(z["chars"])}

    lab = sample_labels(words, N_STEPS + BURN, 0, 42, dfa)  # keep everything, cut burn after rollout
    h = np.zeros(H)
    hs = np.empty((len(lab["char"]), H))
    for t, ch in enumerate(lab["char"]):
        h = np.tanh(Wxh[:, c2i[ch]] + Whh @ h + bh)
        hs[t] = h
    sl = slice(BURN, None)
    X = hs[sl]
    L = {f: np.asarray(v[sl], dtype=object) for f, v in lab.items()}

    # retention: prefix discrimination within each merging DFA state
    by_state = defaultdict(list)
    for i, s in enumerate(L["dfa"]):
        by_state[s].append(i)
    num, den, n_merge_states = 0.0, 0, 0
    for s, idx in by_state.items():
        idx = np.asarray(idx)
        if len(set(L["prefix"][idx])) < 2:
            continue
        cc, n = cv_cc(X[idx], list(L["prefix"][idx]))
        if np.isfinite(cc):
            num += cc * n
            den += n
            n_merge_states += 1
    retention = num / den if den else float("nan")

    # strict retention: same DFA state AND same current letter (differ only in earlier path -> needs memory)
    by_sc = defaultdict(list)
    for i, (s, c) in enumerate(zip(L["dfa"], L["char"])):
        by_sc[(s, c)].append(i)
    num2, den2, n_sc = 0.0, 0, 0
    for key, idx in by_sc.items():
        idx = np.asarray(idx)
        if len(set(L["prefix"][idx])) < 2:
            continue
        cc, n = cv_cc(X[idx], list(L["prefix"][idx]))
        if np.isfinite(cc):
            num2 += cc * n
            den2 += n
            n_sc += 1
    retention_strict = num2 / den2 if den2 else float("nan")

    dfa_cc, _ = cv_cc(X, [str(v) for v in L["dfa"]])

    # previous word at the first letter of each word
    pos, wl = L["position"], L["word"]
    first = [i for i in range(1, len(pos)) if pos[i] == 0]
    prev = []
    for i in first:
        prev.append(wl[i - 1])
    prev_cc, _ = cv_cc(X[first], prev) if len(set(prev)) > 1 else (float("nan"), 0)

    return {
        "rid": rid, "H": H, "seed": seed, "n_words": len(words), "n_dfa": len(dfa.dfa.states),
        "n_prefixes": len({w[: i + 1] for w in words for i in range(len(w))}),
        "word_acc": 1.0 - float(z["best_metric_word_error_frac"]),
        "stop_iter": int(z["metric_iterations"][-1]),
        "retention": retention, "n_merge_states": n_merge_states,
        "retention_strict": retention_strict, "n_strict_groups": n_sc,
        "dfa_cc": dfa_cc, "prev_word_cc": prev_cc,
    }


if __name__ == "__main__":
    paths = sorted(ROOT.glob("r*_h*/model_seed*.npz"))
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(analyze, paths))
    res.sort(key=lambda d: (d["rid"], d["H"], d["seed"]))
    (ROOT / "analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for d in res:
        print("r%02d H=%3d s%d  word_acc=%.3f  retention=%.3f  strict=%.3f  dfa=%.3f  prev=%.3f  stop=%d" % (
            d["rid"], d["H"], d["seed"], d["word_acc"], d["retention"], d["retention_strict"], d["dfa_cc"], d["prev_word_cc"], d["stop_iter"]))
