"""Compute exact Figure 2E single-timestep minimal-DFA cosine alignment
(within-DFA distinct prefixes, between-DFA, and Delta cos = within - between)
across ALL saved checkpoints of:
  1. Controlled 5-vocab real-English cross (Fig 4 & Appendix B: H=32, H=100, 5 seeds)
  2. Pure H-sweep (Fig 5: DFA 13, 25, 49 x H=8..128 x 6 seeds = 162 runs)
and combine with the 100-vocab artificial H=100 sweep (Fig 3).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "dfa_vs_trie_cross"), str(REPO / "scripts" / "h_sweep")]

from vocabs import VOCABS as CROSS_VOCABS  # noqa: E402
from analyze_memory_bumps import build_stream_with_word_meta, unpack_all  # noqa: E402
from generate_fig3_artificial_100 import within_between_dfa_cosine  # noqa: E402

OUT_JSON = REPO / "experiments" / "within_between_all_sweeps.json"


def eval_npz_cosine(npz_path: Path, words: list[str], seed: int = 42) -> tuple[float, float, float]:
    d = np.load(npz_path, allow_pickle=True)
    # Handle snapshot-bundle vs final-checkpoint formats
    if "weights_input_to_hidden" in d:
        Wxh = d["weights_input_to_hidden"]
        Whh = d["weights_hidden_to_hidden"]
        bh = d["bias_hidden"].reshape(-1)
        chars = [str(c) for c in d["chars"]]
    else:
        Wxh, Whh, _, bh, _, chars = unpack_all(d, -1)
    c2i = {c: i for i, c in enumerate(chars)}
    lab, _, _, _, _, _ = build_stream_with_word_meta(words, 800, 100, seed=seed)
    seq = lab["char"]
    h = np.zeros(Whh.shape[0], dtype=float)
    hs = []
    for t, ch in enumerate(seq):
        h = np.tanh(Wxh[:, c2i[ch]] + Whh @ h + bh)
        if t >= 100:
            hs.append(h.copy())
    X = np.asarray(hs)
    dfa_raw = np.array([str(x) for x in lab["dfa"][100:]])
    trie_raw = np.array([str(x) for x in lab["prefix"][100:]])
    _, y_dfa = np.unique(dfa_raw, return_inverse=True)
    _, y_trie = np.unique(trie_raw, return_inverse=True)
    return within_between_dfa_cosine(X, y_dfa, y_trie, n_sub=600)


def main() -> None:
    out = {"cross": [], "hsweep": []}

    # 1. Controlled 5-vocab cross (Fig 4 & Appendix B)
    cross_root = REPO / "experiments" / "dfa_vs_trie_cross_sgd_ns"
    for H in (32, 100):
        for vname, words in CROSS_VOCABS.items():
            for seed in range(1, 6):
                p = cross_root / f"{vname}_h{H}" / f"model_seed{seed}.npz"
                if p.exists():
                    w, b, dc = eval_npz_cosine(p, list(words))
                    out["cross"].append({"H": H, "vocab": vname, "seed": seed, "within": w, "between": b, "delta": dc})

    print("=== Controlled 5-vocab cross (mean Delta cos) ===")
    for H in (32, 100):
        for vname in CROSS_VOCABS:
            rr = [r for r in out["cross"] if r["H"] == H and r["vocab"] == vname]
            if rr:
                print(f"  H={H:3d} {vname:15s}: within={np.mean([r['within'] for r in rr]):.3f}  "
                      f"between={np.mean([r['between'] for r in rr]):+.3f}  delta={np.mean([r['delta'] for r in rr]):.3f}")

    # 2. Pure H-sweep (Fig 5: DFA 13, 25, 49 x H=8..128 x 6 seeds)
    hs_root = REPO / "experiments" / "sgd_multi_dfa_decay"
    for p in sorted(hs_root.glob("**/*.npz")):
        parts = p.stem.split("_")
        # Find vocab name in path
        vname = next((vn for vn in CROSS_VOCABS if vn in str(p)), None)
        if not vname:
            continue
        # Parse H and seed from path
        import re
        mH = re.search(r"h(\d+)", str(p), re.I)
        mS = re.search(r"seed(\d+)", str(p), re.I)
        if not (mH and mS):
            continue
        H_val, s_val = int(mH.group(1)), int(mS.group(1))
        w, b, dc = eval_npz_cosine(p, list(CROSS_VOCABS[vname]))
        out["hsweep"].append({"vocab": vname, "H": H_val, "seed": s_val, "within": w, "between": b, "delta": dc})

    print("\n=== Pure H-sweep on dfa25_trie60 (mean within/between/delta) ===")
    for H_val in sorted(set(r["H"] for r in out["hsweep"] if r["vocab"] == "dfa25_trie60")):
        rr = [r for r in out["hsweep"] if r["vocab"] == "dfa25_trie60" and r["H"] == H_val]
        print(f"  H={H_val:3d}: within={np.mean([r['within'] for r in rr]):.3f}  "
              f"between={np.mean([r['between'] for r in rr]):+.3f}  delta={np.mean([r['delta'] for r in rr]):.3f}")

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} ({len(out['cross'])} cross + {len(out['hsweep'])} hsweep runs)")


if __name__ == "__main__":
    main()
