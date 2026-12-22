"""Do the slow modes carry the letter history?

For a subset of runs and snapshots, run the network on its probe stream and track the slow subspace
at every step: the first m columns of the QR-propagated basis Q_t (backward Lyapunov vectors), where
m = # Lyapunov exponents > ln 1/2. Old perturbations end up in this subspace.
For k = 1..4 letters back:
  align   fraction of the k-back decoder's weight that lies in the slow subspace, / chance (m / H)
  dec_*   chance-corrected k-back decoding from h_t projected onto
          slow (first m), fast (last m) or a random m-dim subspace, and from the full h_t

Output: experiments/sgd_2d_100x100_rich/slow_mode_projection.json
Usage:  python scripts/h_sweep/compute_slow_mode_projection.py
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]
from probe_utils import BURN, KMAX, build_meta, cv_cc_logreg  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT = RICH / "slow_mode_projection.json"
DFAS, HS, REPS = (24, 48, 72, 96), (32, 64, 100), (0, 1)
SNAPS = list(range(6, 15))          # step 650 .. 25000
SLOW = np.log(0.5)


def one(job):
    from sklearn.linear_model import LogisticRegression
    key, si, Wxh, Whh, bh, seq, y_k = job
    H = Whh.shape[0]
    h = np.zeros(H); Q = np.eye(H); acc = np.zeros(H)
    Hs, Qs = [], []
    L = len(seq) - 1
    for t in range(L):
        h = np.tanh(Wxh[:, seq[t]] + Whh @ h + bh)
        Q, R = np.linalg.qr(((1 - h * h)[:, None] * Whh) @ Q)
        if t >= BURN:
            acc += np.log(np.abs(np.diag(R)) + 1e-30)
            Hs.append(h.copy()); Qs.append(Q.copy())
    lam = acc / (L - BURN)
    order = np.argsort(-lam)                         # QR columns are not always sorted
    m = int((lam > SLOW).sum())
    out = {"key": key, "si": si, "H": H, "m": m, "lam": np.sort(lam)[::-1][:12].tolist()}
    if m == 0:
        return out
    X = np.array(Hs); Qs = np.array(Qs)[:, :, order]
    Xc = X - X.mean(0)
    rng = np.random.default_rng(0)
    Qr, _ = np.linalg.qr(rng.standard_normal((H, m)))
    proj = {"slow": Qs[:, :, :m], "fast": Qs[:, :, -m:]}
    Xp = {k: np.einsum("thm,tm->th", P, np.einsum("thm,th->tm", P, X)) for k, P in proj.items()}
    Xp["random"] = X @ Qr @ Qr.T
    Xp["full"] = X
    for k in range(1, KMAX + 1):
        y = y_k[k]
        for name, Z in Xp.items():
            out[f"dec_{name}_k{k}"] = cv_cc_logreg(Z, y)
        clf = LogisticRegression(C=5.0, max_iter=300).fit(Xc, y)
        W = clf.coef_ - clf.coef_.mean(0)            # class contrasts, H-dim each
        Ps = Qs[:, :, :m]
        frac = np.mean([np.sum((W @ P) ** 2) for P in Ps]) / np.sum(W ** 2)
        out[f"align_k{k}"] = float(frac / (m / H))
    return out


def main():
    t0 = time.perf_counter()
    d = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    meta, _ = build_meta(d["vocabs"])
    vsz = {v["vid"]: len(v["chars"]) for v in d["vocabs"]}
    jobs = []
    for bi in range(4):
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = None
        for i, r in enumerate(rr):
            if r["dfa_n"] in DFAS and r["H"] in HS and r["rep"] in REPS and r["iters_to_solve"] is not None:
                w = w if w is not None else np.load(RICH / f"weights_bucket_{bi}.npz")
                H, V, m_ = r["H"], vsz[r["vid"]], meta[r["vid"]]
                for si in SNAPS:
                    jobs.append((f"{bi}:{i}", si, w["Wxh"][si, i, :H, :V].astype(float),
                                 w["Whh"][si, i, :H, :H].astype(float), w["bh"][si, i, :H].astype(float),
                                 m_["seq_idx"], m_["y_k"]))
    print(f"{len(jobs)} run-snapshots", flush=True)
    res = []
    with ProcessPoolExecutor(12) as ex:
        for n, o in enumerate(ex.map(one, jobs, chunksize=2)):
            res.append(o)
            if n % 20 == 0:
                print(f"  {n}/{len(jobs)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    OUT.write_text(json.dumps(res), encoding="utf-8")
    print(f"saved {len(res)} -> {OUT.name} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
