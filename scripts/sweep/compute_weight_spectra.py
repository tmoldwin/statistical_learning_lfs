"""Weight-matrix and spectral analysis for every run x snapshot of the rich 100x100 (DFA x H) sweep.

Per run and weight snapshot (15 snapshots, init .. 25k steps), on the exact H x H / H x V blocks:
  norms        ||Wxh||_F, ||Whh||_F, ||Why||_F
  W_hh eigen   spectral radius rho, eigen participation ratio, fraction of complex eigenvalues,
               non-normality (Henrici departure / ||W||_F), symmetry index (||S||^2-||A||^2)/||W||^2
  W_hh SVD     sigma_1, singular-value participation ratio (effective rank), stable rank
  dynamics     full Lyapunov spectrum of the driven network h_t = tanh(Wxh x_t + Whh h_{t-1} + b)
               along the teacher-forced probe stream (QR method, J_t = diag(1-h_t^2) Whh):
               lambda_1, memory timescale tau = -1/lambda_1 (characters), # slow modes (lambda > ln 1/2)

Output: experiments/sgd_2d_100x100_rich/weight_spectra.json   {"bi:i": {metric: [per snapshot]}}
        experiments/sgd_2d_100x100_rich/weight_spectra.npz    eig / sv / lyap spectra (NaN-padded to 100)

Usage: python scripts/h_sweep/compute_weight_spectra.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "h_sweep")]
from probe_utils import BURN, N_PROBE  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT_J = RICH / "weight_spectra.json"
OUT_N = RICH / "weight_spectra.npz"
T_LYAP = 400            # steps after burn-in used to average the Lyapunov exponents
HMAX = 100
SLOW = np.log(0.5)      # a mode is "slow" if it keeps more than half its amplitude per character


def probe_streams(vocabs):
    from scripts.h_sweep.analyze_memory_bumps import build_stream_with_word_meta
    out = {}
    for v in vocabs:
        c2i = {c: k for k, c in enumerate(v["chars"])}
        lab, *_ = build_stream_with_word_meta(v["words"], N_PROBE, BURN, seed=100 + v["vid"])
        out[v["vid"]] = np.array([c2i[c] for c in lab["char"]], np.int64)
    return out


def static_metrics(Wxh, Whh, Why):
    ev = np.linalg.eigvals(Whh)
    s = np.linalg.svd(Whh, compute_uv=False)
    a2 = np.abs(ev) ** 2
    f2 = float((Whh ** 2).sum())
    S = (Whh + Whh.T) / 2; A = (Whh - Whh.T) / 2
    return ev, s, {
        "n_xh": float(np.linalg.norm(Wxh)), "n_hh": float(np.sqrt(f2)), "n_hy": float(np.linalg.norm(Why)),
        "rho": float(np.abs(ev).max()),
        "eig_pr": float(a2.sum() ** 2 / max((a2 ** 2).sum(), 1e-30)),
        "frac_complex": float(np.mean(np.abs(ev.imag) > 1e-6 * max(np.abs(ev).max(), 1e-12))),
        "nonnormal": float(np.sqrt(max(f2 - a2.sum(), 0.0) / max(f2, 1e-30))),
        "sym": float(((S ** 2).sum() - (A ** 2).sum()) / max(f2, 1e-30)),
        "sigma1": float(s[0]),
        "sv_pr": float((s ** 2).sum() ** 2 / max((s ** 4).sum(), 1e-30)),
        "stable_rank": float(f2 / max(s[0] ** 2, 1e-30)),
    }


@torch.no_grad()
def lyapunov(Wxh, Whh, bh, seqs, dev):
    """Full Lyapunov spectrum (per character, natural log) for a batch of same-H networks."""
    Wxh = torch.tensor(Wxh, device=dev); Whh = torch.tensor(Whh, device=dev); bh = torch.tensor(bh, device=dev)
    seq = torch.tensor(seqs, device=dev)
    B, H = Whh.shape[0], Whh.shape[1]
    bi = torch.arange(B, device=dev)
    h = torch.zeros(B, H, device=dev)
    Q = torch.eye(H, device=dev).expand(B, H, H).contiguous()
    acc = torch.zeros(B, H, device=dev)
    for t in range(seq.shape[1]):
        h = torch.tanh(Wxh[bi, :, seq[:, t]] + torch.bmm(Whh, h.unsqueeze(-1)).squeeze(-1) + bh)
        J = (1 - h * h).unsqueeze(-1) * Whh
        Q, R = torch.linalg.qr(torch.bmm(J, Q))
        if t >= BURN:
            acc += torch.log(torch.diagonal(R, dim1=1, dim2=2).abs().clamp_min(1e-30))
    lam = (acc / (seq.shape[1] - BURN)).cpu().numpy()
    return -np.sort(-lam, axis=1)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    streams = probe_streams(d["vocabs"])
    L = BURN + T_LYAP
    assert min(len(s) for s in streams.values()) >= L
    res, keys = {}, []
    n_snap = len(d["snap_steps"])
    EIG, SV, LY = [], [], []
    t0 = time.perf_counter()
    for bi in range(4):
        w = np.load(RICH / f"weights_bucket_{bi}.npz")
        rr = json.loads((RICH / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        vids, Hs = w["vid"], w["H"]
        nb = len(rr)
        eig = np.full((nb, n_snap, HMAX), np.nan, np.complex64)
        sv = np.full((nb, n_snap, HMAX), np.nan, np.float32)
        ly = np.full((nb, n_snap, HMAX), np.nan, np.float32)
        met = [{} for _ in range(nb)]
        vsz = {v["vid"]: len(v["chars"]) for v in d["vocabs"]}
        for si in range(n_snap):
            Wxh_all = w["Wxh"][si].astype(np.float64); Whh_all = w["Whh"][si].astype(np.float64)
            Why_all = w["Why"][si].astype(np.float64); bh_all = w["bh"][si].astype(np.float64)
            for i in range(nb):
                H = int(Hs[i]); V = vsz[int(vids[i])]
                ev, s, m = static_metrics(Wxh_all[i, :H, :V], Whh_all[i, :H, :H], Why_all[i, :V, :H])
                eig[i, si, :H] = ev[np.argsort(-np.abs(ev))]; sv[i, si, :H] = s
                for k, val in m.items():
                    met[i].setdefault(k, []).append(val)
            for H in sorted(set(Hs.tolist())):
                idx = np.where(Hs == H)[0]
                lam = lyapunov(Wxh_all[idx, :H].astype(np.float32), Whh_all[idx, :H, :H].astype(np.float32),
                               bh_all[idx, :H].astype(np.float32),
                               np.stack([streams[int(vids[i])][:L] for i in idx]), dev)
                ly[idx, si, :H] = lam
                for j, i in enumerate(idx):
                    l1 = float(lam[j, 0])
                    met[i].setdefault("lyap1", []).append(l1)
                    met[i].setdefault("tau", []).append(float(-1.0 / l1) if l1 < 0 else np.inf)
                    met[i].setdefault("n_slow", []).append(int((lam[j] > SLOW).sum()))
            print(f"bucket {bi} snap {si + 1}/{n_snap} ({time.perf_counter() - t0:.0f}s)", flush=True)
        for i in range(nb):
            res[f"{bi}:{i}"] = met[i]; keys.append(f"{bi}:{i}")
        EIG.append(eig); SV.append(sv); LY.append(ly)
    OUT_J.write_text(json.dumps(res), encoding="utf-8")
    np.savez_compressed(OUT_N, keys=np.array(keys), snap_steps=np.array(d["snap_steps"]),
                        eig=np.concatenate(EIG), sv=np.concatenate(SV), lyap=np.concatenate(LY))
    print(f"saved {len(res)} runs -> {OUT_J.name}, {OUT_N.name} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
