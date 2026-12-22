"""Final-network readouts vs number of top PCs (H sweep).

For each trained network (final weights), decode the current letter (k = 0), the letter k = 1..8 back,
minimal-DFA state and trie state (prefix) from the top-K principal components of the hidden state.
Saves experiments/h_sweep_snap_ns/pc_readouts.json.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learning_curves import BURN, K_MAX, ROOT, cv_cc, setup  # noqa: E402

H_SHOW = (8, 16, 32, 100)
KS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 50, 100)


def analyze(path: Path):
    z, H, V, seq, xi, lab = setup(path)
    Wxh, Whh = z["weights_input_to_hidden"], z["weights_hidden_to_hidden"]
    bh = z["bias_hidden"].reshape(-1)
    h = np.zeros(H)
    hs = np.empty((len(xi), H))
    for t, c in enumerate(xi):
        h = np.tanh(Wxh[:, c] + Whh @ h + bh)
        hs[t] = h
    X = PCA(n_components=H).fit_transform(hs[BURN:])
    targets = {"k0": lab["char"], "dfa": lab["dfa"], "prefix": lab["prefix"]}
    for k in range(1, K_MAX + 1):
        targets[f"k{k}"] = [seq[t - k] for t in range(BURN, len(seq))]
    ks = [k for k in KS if k <= H]
    out = {name: [cv_cc(X[:, :k], y) for k in ks] for name, y in targets.items()}
    return {"rid": int(path.parent.name.split("_")[0][1:]), "H": H,
            "seed": int(path.stem.removeprefix("model_seed")), "ks": ks, "dec": out}


if __name__ == "__main__":
    paths = [p for p in sorted(ROOT.glob("r*_h*/model_seed*.npz"))
             if int(p.parent.name.split("_h")[1]) in H_SHOW]
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        res = list(ex.map(analyze, paths))
    (ROOT / "pc_readouts.json").write_text(json.dumps(res), encoding="utf-8")
    print(f"Saved {len(res)} runs")
