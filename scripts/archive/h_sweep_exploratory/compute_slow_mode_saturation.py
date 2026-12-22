"""What are the slow modes? Saturation (mean 1-h^2), sigma_1(W_hh) and DFA/trie decoding from the
slow vs fast Lyapunov subspaces, for the same run subset as compute_slow_mode_projection.py.
Output: experiments/sgd_2d_100x100_rich/slow_mode_what.json
"""
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]
from probe_utils import BURN, build_meta, cv_cc_logreg
RICH = REPO / "experiments" / "sgd_2d_100x100_rich"

def one(job):
    key, si, Wxh, Whh, bh, seq, ydfa, ytrie = job
    H = Whh.shape[0]; h = np.zeros(H); Q = np.eye(H); acc = np.zeros(H); Hs, Qs, G = [], [], []
    L = len(seq) - 1
    for t in range(L):
        h = np.tanh(Wxh[:, seq[t]] + Whh @ h + bh)
        g = 1 - h * h
        Q, R = np.linalg.qr((g[:, None] * Whh) @ Q)
        if t >= BURN:
            acc += np.log(np.abs(np.diag(R)) + 1e-30); Hs.append(h.copy()); Qs.append(Q.copy()); G.append(g)
    lam = acc / (L - BURN); order = np.argsort(-lam); m = int((lam > np.log(0.5)).sum())
    G = np.array(G)
    out = {"key": key, "si": si, "m": m, "gain": float(G.mean()), "frac_unsat": float((G > 0.5).mean()),
           "sigma_hh": float(np.linalg.svd(Whh, compute_uv=False)[0])}
    if m:
        X = np.array(Hs); Qs = np.array(Qs)[:, :, order]
        for name, P in (("slow", Qs[:, :, :m]), ("fast", Qs[:, :, -m:])):
            Z = np.einsum("thm,th->tm", P, X)
            Z = np.einsum("thm,tm->th", P, Z)
            out[f"dfa_{name}"] = cv_cc_logreg(Z, ydfa); out[f"trie_{name}"] = cv_cc_logreg(Z, ytrie)
    return out

if __name__ == "__main__":
    d = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    meta, _ = build_meta(d["vocabs"]); vsz = {v["vid"]: len(v["chars"]) for v in d["vocabs"]}
    jobs = []
    for bi in range(4):
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8")); w = None
        for i, r in enumerate(rr):
            if r["dfa_n"] in (24, 48, 72, 96) and r["H"] in (32, 64, 100) and r["rep"] in (0, 1) and r["iters_to_solve"] is not None:
                w = w if w is not None else np.load(RICH / f"weights_bucket_{bi}.npz")
                H, V, mm = r["H"], vsz[r["vid"]], meta[r["vid"]]
                for si in range(4, 15):
                    jobs.append((f"{bi}:{i}", si, w["Wxh"][si, i, :H, :V].astype(float), w["Whh"][si, i, :H, :H].astype(float),
                                 w["bh"][si, i, :H].astype(float), mm["seq_idx"], mm["y_dfa"], mm["y_trie"]))
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(one, jobs, chunksize=2))
    (RICH / "slow_mode_what.json").write_text(json.dumps(res), encoding="utf-8")
    print("saved", len(res))
