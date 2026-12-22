"""Compute word-identity decoding from the FULL 5-step word trajectory
([h_1, h_2, h_3, h_4, h_5] concatenated, plus trajectory-mean pool) across all 162
trained vanilla SGD models (DFA 13, 25, 49 x H = 8..128 x 6 seeds), alongside
exact full-trajectory DFA oracle.

Saves experiments/sgd_multi_dfa_decay/full_traj_word_readout.json.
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
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "h_sweep"))

from scripts.dfa_vs_trie_cross.vocabs import META, VOCABS
from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta

MULTI_ROOT = REPO / "experiments" / "sgd_multi_dfa_decay"
OUT_JSON = MULTI_ROOT / "full_traj_word_readout.json"

VNAMES = ("dfa13_trie60", "dfa25_trie60", "dfa49_trie60")
HS = (8, 12, 16, 24, 32, 48, 64, 96, 128)
SEEDS = (1, 2, 3, 4, 5, 6)
N_STEPS, BURN = 4000, 100  # ~800 5-letter words


def cv_cc(X: np.ndarray, y) -> float:
    y = np.asarray(y, dtype=str)
    classes = sorted(set(y))
    yi = np.searchsorted(classes, y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    hits = 0
    for tr, te in skf.split(X, yi):
        clf = LogisticRegression(max_iter=250, C=1.0).fit(X[tr], yi[tr])
        hits += int(np.sum(clf.predict(X[te]) == yi[te]))
    ch = 1.0 / len(classes)
    return (hits / len(yi) - ch) / (1.0 - ch)


def extract_word_trajectories(X: np.ndarray, w_id: np.ndarray, pos: np.ndarray, cur_w: np.ndarray, L: int = 5):
    """Return (X_concat [N_words, L*H], X_mean [N_words, H], words [N_words]) for complete words."""
    Xc, Xm, ys = [], [], []
    # Find indices where pos == 0 and a full L-step word follows with same w_id
    N = len(w_id)
    for i in range(N - L + 1):
        if pos[i] == 0 and w_id[i + L - 1] == w_id[i]:
            seg = X[i : i + L]
            Xc.append(seg.reshape(-1))
            Xm.append(seg.mean(axis=0))
            ys.append(cur_w[i])
    return np.asarray(Xc), np.asarray(Xm), np.asarray(ys)


def analyze_job(job: tuple[str, int, int]) -> dict:
    vname, H, seed = job
    words = list(VOCABS[vname])
    mp = MULTI_ROOT / vname / f"h{H}" / f"model_seed{seed}.npz"
    z = np.load(mp, allow_pickle=True)
    chars = [str(c) for c in z["chars"]]
    c2i = {c: i for i, c in enumerate(chars)}

    lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(words, N_STEPS, BURN, seed=42)
    xi = np.array([c2i[c] for c in lab["char"]], dtype=np.int32)
    T = np.arange(BURN, len(xi))

    Wxh = z["weights_input_to_hidden"].astype(np.float64)
    Whh = z["weights_hidden_to_hidden"].astype(np.float64)
    bh = z["bias_hidden"].reshape(-1).astype(np.float64)

    h = np.zeros(H)
    hs = np.empty((len(xi), H))
    for t, c in enumerate(xi):
        h = np.tanh(Wxh[:, c] + Whh @ h + bh)
        hs[t] = h

    Xc, Xm, yw = extract_word_trajectories(hs[T], w_id[T], pos_in_w[T], cur_w[T], L=5)
    return {
        "vname": vname, "dfa_states": META[vname]["dfa"],
        "H": H, "seed": seed,
        "traj_concat": cv_cc(Xc, yw),
        "traj_mean": cv_cc(Xm, yw),
    }


def compute_dfa_traj_oracles() -> dict[str, float]:
    out = {}
    for vname in VNAMES:
        words = list(VOCABS[vname])
        lab, w_id, pos_in_w, is_end, cur_w, prev_w = build_stream_with_word_meta(words, N_STEPS, BURN, seed=42)
        T = np.arange(BURN, len(lab["char"]))
        q = np.array([str(v) for v in lab["dfa"][BURN:]])
        qs = sorted(set(q))
        Xd = np.eye(len(qs))[np.searchsorted(qs, q)]
        Xc, _, yw = extract_word_trajectories(Xd, w_id[T], pos_in_w[T], cur_w[T], L=5)
        out[vname] = cv_cc(Xc, yw)
    return out


if __name__ == "__main__":
    oracles = compute_dfa_traj_oracles()
    print("Full-trajectory DFA oracles:", {k: round(v, 3) for k, v in oracles.items()}, flush=True)

    jobs = [(v, H, s) for v in VNAMES for H in HS for s in SEEDS]
    print(f"Analyzing {len(jobs)} models...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        runs = list(ex.map(analyze_job, jobs))

    for vn in VNAMES:
        print(f"\n=== {vn} (DFA traj oracle = {oracles[vn]:.3f}) ===", flush=True)
        for H in HS:
            rr = [r for r in runs if r["vname"] == vn and r["H"] == H]
            tc = np.mean([r["traj_concat"] for r in rr])
            tm = np.mean([r["traj_mean"] for r in rr])
            print(f"  H={H:3d}: full_traj_concat={tc:.3f}  traj_mean={tm:.3f}", flush=True)

    OUT_JSON.write_text(json.dumps({"dfa_traj_oracles": oracles, "runs": runs}), encoding="utf-8")
    print("Saved", OUT_JSON, flush=True)
