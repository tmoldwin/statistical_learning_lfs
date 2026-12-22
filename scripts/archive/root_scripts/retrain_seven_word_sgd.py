"""Retrain the 7-word diagnostic lexicon (ate, cat, hat, plate, plum, slate, slum) with pure
vanilla SGD (lr=0.01, dropout=0, l2=0, H=50, 6 seeds), recompute exact decoding summary,
and regenerate Figures 1, 2, and 3 directly from the SGD runs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from task import generate_sequence
from vocab_diagrams import segment_corpus_by_words

WORDS = ["ate", "cat", "hat", "plate", "plum", "slate", "slum"]
OUT_DIR = REPO / "experiments" / "seven_word_c3_demo_ns"
SEEDS = (1, 2, 3, 5, 7, 8)
H = 50
LR = 0.01
STEPS = 2500
SEQ_LEN = 20


def tv_from_rollout(text: str, words: list[str]) -> float:
    segs = [s[2] for s in segment_corpus_by_words(text, set(words))]
    # Trim edges
    if len(segs) > 2:
        segs = segs[1:-1]
    valid = [w for w in segs if w in words]
    if not valid:
        return 1.0
    cnt = Counter(valid)
    u = 1.0 / len(words)
    return 0.5 * sum(abs(cnt.get(w, 0) / len(valid) - u) for w in words)


def train_seed(seed: int) -> str:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"input_sgd_seed{seed}.txt"
    inp.write_text(generate_sequence(WORDS, 60000, seed=100 + seed), encoding="utf-8")
    mp = OUT_DIR / f"model_seed{seed}.npz"
    code = f"""
import runpy, sys
sys.path.insert(0, {str(REPO)!r})
from experiment import TASKS
from task import REGIMES
REGIMES["seven_word_c3"] = {WORDS!r}
TASKS["seven_word_c3_sgd"] = {{
    "regime": "seven_word_c3", "word_space": False, "chars": 60000,
    "steps": {STEPS}, "target_word_error_frac": 0.03, "early_stop_patience": 3,
    "min_checkpoint_iter": 100, "viz_length": 80, "hidden_size": {H},
    "sequence_length": {SEQ_LEN}, "eval_interval": 25, "eval_iterations": 20,
    "metric_rollout_len": 1000, "train_ratio": 0.9, "dropout": 0.0,
    "l2_lambda": 0.0, "learning_rate": {LR},
    "stall_patience_evals": 60, "stall_min_delta": 0.001, "stall_min_iter": 1500,
}}
sys.argv = [
    "min_char_rnn.py",
    "--input", {str(inp)!r},
    "--model", {str(mp)!r},
    "--hidden-size", "{H}",
    "--sequence-length", "{SEQ_LEN}",
    "--optimizer", "sgd",
    "--learning-rate", "{LR}",
    "--steps", "{STEPS}",
    "--exp", "seven_word_c3_sgd",
    "--seed", "{seed}",
]
runpy.run_path({str(REPO / 'rnn' / 'min_char_rnn.py')!r}, run_name="__main__")
"""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"7-word seed {seed} failed:\n{r.stderr[-800:]}")

    # Enrich npz with metric_train_ce, metric_word_err, metric_tv expected by build_fig1c
    z = dict(np.load(mp, allow_pickle=True))
    m_it = np.asarray(z["metric_iterations"], dtype=int)
    loss_w = np.asarray(z["loss_window"], dtype=float) / float(SEQ_LEN)
    # Smooth local window around each metric iteration
    m_tr = []
    for it in m_it:
        lo = max(0, it - 10)
        hi = min(len(loss_w), max(lo + 1, it + 10))
        m_tr.append(float(np.mean(loss_w[lo:hi])) if len(loss_w) > 0 else float(z["metric_val_ce"][0]))
    rollouts = [str(x) for x in z["metric_rollout_samples"]]
    m_tv = np.array([tv_from_rollout(txt, WORDS) for txt in rollouts], dtype=float)
    z["metric_train_ce"] = np.array(m_tr, dtype=float)
    z["metric_word_err"] = np.asarray(z["metric_word_error_frac"], dtype=float)
    z["metric_tv"] = m_tv
    np.savez(mp, **z)
    return f"seed {seed}: stop={int(m_it[-1])}, err={100*z['metric_word_err'][-1]:.2f}%, tv={100*m_tv[-1]:.1f}%, val_ce={z['metric_val_ce'][-1]:.3f}"


def compute_seed1_summary() -> dict:
    import generate_demo_c3_figs as g3
    npz = np.load(OUT_DIR / "model_seed1.npz", allow_pickle=True)
    rng = np.random.default_rng(11)
    long_words = [WORDS[int(rng.integers(0, len(WORDS)))] for _ in range(450)]
    hs_all, _, _, _, lbl_all = g3.forward_stream(npz, long_words)

    # Top-k PCs and random k units decoding for dfa and prefix (15 draws)
    pca = PCA(n_components=H).fit(hs_all)
    pcs = pca.transform(hs_all)

    def cv_acc(X, y):
        classes = sorted(set(y))
        yi = np.searchsorted(classes, y)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        hits = 0
        for tr, te in skf.split(X, yi):
            clf = LogisticRegression(max_iter=200, C=1.0).fit(X[tr], yi[tr])
            hits += int(np.sum(clf.predict(X[te]) == yi[te]))
        return hits / len(yi), 1.0 / len(classes)

    dec = {}
    rng_u = np.random.default_rng(0)
    for feat in ("dfa", "prefix"):
        y = np.asarray([str(v) for v in lbl_all[feat]])
        full_acc, ch = cv_acc(hs_all, y)
        by_k = [cv_acc(pcs[:, :k], y)[0] for k in range(1, 21)]
        by_u_mean, by_u_std = [], []
        for k in range(1, 21):
            draws = [cv_acc(hs_all[:, rng_u.choice(H, size=k, replace=False)], y)[0] for _ in range(15)]
            by_u_mean.append(float(np.mean(draws)))
            by_u_std.append(float(np.std(draws)))
        dec[feat] = {
            "null_chance": float(ch),
            "full_hidden": float(full_acc),
            "by_k": [float(v) for v in by_k],
            "by_k_neurons": by_u_mean,
            "by_k_neurons_std": by_u_std,
        }
        print(f"  seed1 decoding {feat}: full_cc={(full_acc-ch)/(1-ch):.3f}, pc4_cc={(by_k[3]-ch)/(1-ch):.3f}", flush=True)

    summary = {"1": {"decoding": dec}}
    (OUT_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def rebuild_figs_1_2_3() -> None:
    import generate_demo_c3_figs as g3
    import generate_fig2_fig3_clean as g23
    import generate_fig1_fig2_unified as g12
    import generate_fig3_v6_with_trajs as g3v6

    # 1. Regenerate Panel C into fig01_dfa_rnn_learning_c3.jpg, then copy to v2 so build_fig1 uses it
    npz = np.load(OUT_DIR / "model_seed1.npz", allow_pickle=True)
    g3.build_fig1c(npz)
    c3_img = Image.open(REPO / "paper/figures/demo/fig01_dfa_rnn_learning_c3.jpg").convert("RGB")
    v2_path = REPO / "paper/figures/demo/fig01_dfa_rnn_learning_c3_v2.jpg"
    # Replace Panel C (bottom right) inside v2 so Panel B (Elman RNN + BPTT) stays untouched
    v2_img = Image.open(v2_path).convert("RGB")
    W, H_img = v2_img.size
    if c3_img.size != v2_img.size:
        c3_img = c3_img.resize((W, H_img), Image.LANCZOS)
    x0, y0 = int(round(1150 * W / 1980)), int(round(850 * H_img / v2_img.size[1]))
    panel_c = c3_img.crop((x0, y0, W, H_img))
    v2_img.paste(panel_c, (x0, y0))
    v2_img.save(v2_path, quality=95)

    # 2. Rebuild Fig 1 (v3) & Fig 2 (v5)
    D = g23.compute_shared_data()
    g12.build_fig1(D)
    g12.build_fig2_stacked(D)

    # 3. Rebuild Fig 3 (v6)
    g3v6.main()


if __name__ == "__main__":
    print("Training 6 vanilla SGD seeds on 7-word lexicon...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        for msg in ex.map(train_seed, SEEDS):
            print(" ", msg, flush=True)
    print("Computing seed 1 PC/unit decoding summary...", flush=True)
    compute_seed1_summary()
    print("Rebuilding Figures 1, 2, 3...", flush=True)
    rebuild_figs_1_2_3()
