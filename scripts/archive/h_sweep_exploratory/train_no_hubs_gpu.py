"""Do hubs cause DFA learning? Retrain with hubs blocked.

Same vanilla-SGD Elman setup as the 100x100 sweep. Every network is trained twice from the same
initial weights and the same training stream:
  normal   plain SGD
  no_hubs  after every SGD step, rescale the columns and rows of W_hh (2 alternating passes) so every
           unit's out-strength sum_i |W_ij| and in-strength sum_j |W_ij| equals the mean; total weight
           is free to grow, only hubs are blocked
Subset: DFA {24, 48, 72, 96} x H {32, 64, 100} x vocab reps {0, 1}.
Logged at the sweep's snapshot steps: DFA-state decoding, val CE, hub CV; word error every 500 steps.

Output: experiments/sgd_2d_100x100_rich/no_hubs.json
Usage:  python scripts/h_sweep/train_no_hubs_gpu.py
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
from probe_utils import build_meta, cv_cc_logreg  # noqa: E402
from run_2d_dfa_h_linear_gpu import (BURN, LR, T_BPTT, compute_word_accuracy, forward_hidden_jit,  # noqa: E402
                                     free_generate_gpu, train_chunk_jit)
from run_100x100_rich_gpu import EVAL_EVERY, GEN_LEN, SNAP_STEPS, TARGET_ACC, TOTAL_STEPS  # noqa: E402

RICH = REPO / "experiments" / "sgd_2d_100x100_rich"
OUT = RICH / "no_hubs.json"
DFAS, HS, REPS = (24, 48, 72, 96), (32, 64, 100), (0, 1)
CONDS = ("normal", "no_hubs")


def equalize(Whh, m, n_pass=2):
    """Rescale columns then rows of each W_hh so active units have equal L1 out/in-strength."""
    msum = m.sum(1, keepdim=True)
    for _ in range(n_pass):
        for dim in (1, 2):                        # dim 1: column sums (out-strength); dim 2: row sums
            s = Whh.abs().sum(dim)
            sbar = (s * m).sum(1, keepdim=True) / msum
            f = torch.where(s > 0, sbar / s.clamp_min(1e-12), torch.ones_like(s)) * m + (1 - m)
            Whh.mul_(f.unsqueeze(1) if dim == 1 else f.unsqueeze(2))


def hub_cv(Whh, H):
    A = np.abs(Whh[:H, :H]); np.fill_diagonal(A, 0)
    o, i = A.sum(0), A.sum(1)
    return float(o.std() / o.mean()), float(i.std() / i.mean())


def main():
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    d = json.loads((RICH / "rich.json").read_text(encoding="utf-8"))
    meta, _ = build_meta(d["vocabs"])
    vocabs = [v for v in d["vocabs"] if v["dfa_n"] in DFAS and v["rep"] in REPS]
    base = [(v, H) for v in vocabs for H in HS]
    jobs = [(v, H, c) for c in CONDS for (v, H) in base]
    B = len(jobs); Hp = max(HS); Vp = max(len(v["chars"]) for v in vocabs)
    stream_len = TOTAL_STEPS * T_BPTT + 1
    streams = np.zeros((B, stream_len), np.int64)
    pmax = max(len(meta[v["vid"]]["seq_idx"]) for v in vocabs)
    probe = np.zeros((B, pmax), np.int64)
    hm = np.zeros((B, Hp), np.float32); vm = np.full((B, Vp), -1e9, np.float32)
    for b, (v, H, _) in enumerate(jobs):
        c2i = meta[v["vid"]]["c2i"]
        rng = np.random.default_rng(30000 + v["vid"] * 1000 + H)
        n_draw = stream_len // min(len(w) for w in v["words"]) + 32
        txt = "".join(v["words"][i] for i in rng.integers(0, len(v["words"]), n_draw))
        streams[b] = [c2i[ch] for ch in txt[:stream_len]]
        sp = meta[v["vid"]]["seq_idx"]; probe[b, :len(sp)] = sp
        hm[b, :H] = 1; vm[b, :len(v["chars"])] = 0
    g = torch.Generator().manual_seed(777)
    nb = len(base)
    W0 = [torch.randn((nb,) + s, generator=g) * 0.01 for s in ((Hp, Vp), (Hp, Hp), (Vp, Hp))]
    Wxh, Whh, Why = (torch.cat([w, w.clone()]) for w in W0)          # identical init per condition
    for b, (v, H, _) in enumerate(jobs):
        V = len(v["chars"])
        Wxh[b, H:] = 0; Wxh[b, :, V:] = 0; Whh[b, H:] = 0; Whh[b, :, H:] = 0; Why[b, V:] = 0; Why[b, :, H:] = 0
    Wxh, Whh, Why = Wxh.to(dev), Whh.to(dev), Why.to(dev)
    bh = torch.zeros((B, Hp), device=dev); by = torch.zeros((B, Vp), device=dev)
    h = torch.zeros((B, Hp), device=dev)
    h_mask = torch.from_numpy(hm).to(dev); v_mask = torch.from_numpy(vm).to(dev)
    stream = torch.from_numpy(streams).to(dev); probe_t = torch.from_numpy(probe).to(dev)
    cmask = torch.tensor([c == "no_hubs" for _, _, c in jobs], device=dev)
    seed_x = torch.tensor([meta[v["vid"]]["c2i"][v["words"][0][0]] for v, _, _ in jobs], device=dev)
    nh = cmask.nonzero().squeeze(1)
    with torch.no_grad():
        tmp = Whh[nh].clone(); equalize(tmp, h_mask[nh]); Whh[nh] = tmp   # no-hub start (init is ~flat)
    rec = [{"vid": v["vid"], "dfa_n": v["dfa_n"], "rep": v["rep"], "H": H, "cond": c, "snaps": [], "err": [],
            "solved_at": None} for v, H, c in jobs]
    milestones = sorted(set(SNAP_STEPS) | set(range(0, TOTAL_STEPS + 1, EVAL_EVERY)))
    prev = 0
    with torch.no_grad():
        for step in milestones:
            while prev < step:
                h = train_chunk_jit(Wxh, Whh, Why, bh, by, h, h_mask, v_mask, stream, LR, prev, 1, T_BPTT)
                tmp = Whh[nh].clone(); equalize(tmp, h_mask[nh]); Whh[nh] = tmp
                prev += 1
            if step % EVAL_EVERY == 0:
                ids = free_generate_gpu(Wxh, Whh, Why, bh, by, h_mask, v_mask, seed_x, GEN_LEN)
                for b, (v, _, _) in enumerate(jobs):
                    acc = compute_word_accuracy("".join(v["chars"][i] for i in ids[b]), v["words"])
                    rec[b]["err"].append(1 - acc)
                    if rec[b]["solved_at"] is None and acc >= TARGET_ACC and step > 0:
                        rec[b]["solved_at"] = step
            if step in SNAP_STEPS:
                Hpr, ce = forward_hidden_jit(Wxh, Whh, Why, bh, by, h_mask, v_mask, probe_t, BURN)
                Hn = Hpr.cpu().numpy(); ce = ce.cpu().numpy(); W = Whh.cpu().numpy()
                for b, (v, H, _) in enumerate(jobs):
                    ho, hi = hub_cv(W[b], H)
                    rec[b]["snaps"].append({"step": step, "dfa": cv_cc_logreg(Hn[b, :, :H], meta[v["vid"]]["y_dfa"]),
                                            "ce": float(ce[b]), "hub_out": ho, "hub_in": hi})
                print(f"step {step} ({time.perf_counter() - t0:.0f}s)", flush=True)
    OUT.write_text(json.dumps(rec), encoding="utf-8")
    print(f"saved {len(rec)} -> {OUT.name}")


if __name__ == "__main__":
    main()
