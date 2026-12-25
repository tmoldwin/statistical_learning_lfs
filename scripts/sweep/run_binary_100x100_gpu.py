"""Full 100x100 (DFA x H) binary-alphabet (V = 2, {0, 1}) unconstrained ReLU GPU sweep.

Grid:
  - Minimal DFA states: 4, 8, 12, ..., 100  (25 linear steps, 2 distinct prefix-free binary vocabs each = 50 vocabs)
  - Hidden size H:      4, 8, 12, ..., 100  (25 linear steps)
  - Total models:       50 x 25 = 1,250 unconstrained ReLU RNNs (2 GPU buckets of B = 625 on RTX 5060)
  - Training:           SGD with cosine LR 0.01 -> 0.001, T_BPTT = 16, grad clip [-5, 5], 60,000 steps

Saves exact same schema as experiments/relu_paper/sgd_2d_100x100_rich/ into:
  experiments/relu_paper/binary_100x100/{vocabs.json, bucket_0.json, bucket_1.json,
                                         weights_bucket_0.npz, weights_bucket_1.npz, rich.json}
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO),
    str(REPO / "scripts"),
    str(REPO / "scripts" / "sweep"),
    str(REPO / "scripts" / "paper_figures" / "lib"),
]

from probe_utils import _init_worker, build_meta, probe_worker  # noqa: E402
from vocab_diagrams import build_minimized_vocabulary_automaton  # noqa: E402

DFA_TARGETS = list(range(4, 101, 4))
H_VALUES = list(range(4, 101, 4))
N_REPS = 2
LR = 0.01
LR_MIN = 0.001
T_BPTT = 16
TOTAL_STEPS = 60_000
EVAL_EVERY = 1000
TARGET_ACC = 0.97
GEN_LEN = 800
BURN = 100
SNAP_STEPS = [0, 500, 2000, 6000, 15000, 30000, 45000, 60000]

OUT_ROOT = REPO / "experiments" / "relu_paper" / "binary_100x100"
OUT_JSON = OUT_ROOT / "rich.json"


def build_binary_100x100_vocab_bank(seed: int = 2026) -> list[dict]:
    """Build 2 distinct prefix-free binary ({0, 1}) vocabularies for every DFA in 4, 8, ..., 100."""
    cache = OUT_ROOT / "vocabs.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    found: dict[int, list[list[str]]] = {d: [] for d in DFA_TARGETS}
    seen: set[tuple[str, ...]] = set()
    rng = random.Random(seed)

    for traj in range(2500):
        need = [d for d in DFA_TARGETS if len(found[d]) < N_REPS]
        if not need:
            break
        hi_need = max(need)
        lo_need = min(need)
        if lo_need <= 12 and rng.random() < 0.25:
            L_lo = rng.choice([2, 3])
            L_hi = L_lo + rng.choice([1, 2])
        elif hi_need >= 80 and rng.random() < 0.65:
            L_lo = rng.choice([7, 8, 9])
            L_hi = L_lo + rng.choice([1, 2, 3])
        else:
            L_lo = rng.choice([3, 4, 5, 6, 7])
            L_hi = L_lo + rng.choice([1, 2, 3])
        words: list[str] = []
        for _ in range(45):
            added = False
            for _ in range(40):
                w = "".join(rng.choices("01", k=rng.randint(L_lo, L_hi)))
                if any(w.startswith(u) or u.startswith(w) for u in words):
                    continue
                words.append(w)
                added = True
                break
            if not added or len(words) < 2:
                continue
            d = len(build_minimized_vocabulary_automaton(words).dfa.states)
            if d > 100:
                break
            if d in found and len(found[d]) < N_REPS:
                wt = tuple(sorted(words))
                if wt not in seen:
                    seen.add(wt)
                    found[d].append(list(wt))

    vocabs: list[dict] = []
    vid = 0
    for d in DFA_TARGETS:
        for rep, words in enumerate(found[d]):
            trie_n = len(set(w[:i] for w in words for i in range(1, len(w) + 1)))
            vocabs.append({
                "vid": vid, "dfa_n": d, "trie_n": trie_n, "n_words": len(words),
                "rep": rep, "words": words, "chars": ["0", "1"],
            })
            vid += 1
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(vocabs, indent=2), encoding="utf-8")
    print(f"Built {len(vocabs)}/{N_REPS * len(DFA_TARGETS)} binary vocabs in {time.perf_counter()-t0:.1f}s", flush=True)
    return vocabs


def run_bucket(bucket_hs, bucket_vocabs, meta_list, device, pool, tag, w_path):
    import torch
    from run_2d_dfa_h_linear_gpu import compute_word_accuracy

    @torch.jit.script
    def train_relu_jit(Wxh, Whh, Why, bh, by, h, h_mask, stream, lr0: float, lr_min: float, total_steps: int, start_step: int, n_steps: int, T: int):
        B, H, V = Wxh.size(0), Wxh.size(1), Why.size(1)
        hs = torch.empty((T + 1, B, H), device=Wxh.device, dtype=Wxh.dtype)
        ps = torch.empty((T, B, V), device=Wxh.device, dtype=Wxh.dtype)
        dWxh = torch.empty_like(Wxh)
        dWhh = torch.empty_like(Whh)
        dWhy = torch.empty_like(Why)
        dbh = torch.empty_like(bh)
        dby = torch.empty_like(by)
        dhnext = torch.empty((B, H), device=Wxh.device, dtype=Wxh.dtype)
        bidx = torch.arange(B, device=Wxh.device)

        for s in range(n_steps):
            step_g = start_step + s
            p = step_g * T
            hs[0] = h
            for t in range(T):
                x = stream[:, p + t].long()
                pre = Wxh[bidx, :, x] + torch.bmm(Whh, h.unsqueeze(-1)).squeeze(-1) + bh
                h = torch.relu(pre.clamp(-50.0, 50.0)) * h_mask
                hs[t + 1] = h
                logits = torch.bmm(Why, h.unsqueeze(-1)).squeeze(-1) + by
                ps[t] = torch.softmax(logits, dim=-1)

            dWxh.zero_(); dWhh.zero_(); dWhy.zero_(); dbh.zero_(); dby.zero_(); dhnext.zero_()
            for t in range(T - 1, -1, -1):
                x = stream[:, p + t].long()
                y = stream[:, p + t + 1].long()
                dy = ps[t]
                dy[bidx, y] -= 1.0
                ht = hs[t + 1]
                hprev = hs[t]
                dWhy.baddbmm_(dy.unsqueeze(-1), ht.unsqueeze(1))
                dby.add_(dy)
                dh = torch.bmm(Why.transpose(1, 2), dy.unsqueeze(-1)).squeeze(-1) + dhnext
                dhraw = (ht > 0.0).to(ht.dtype) * dh * h_mask
                dbh.add_(dhraw)
                dWxh[bidx, :, x] += dhraw
                dWhh.baddbmm_(dhraw.unsqueeze(-1), hprev.unsqueeze(1))
                dhnext = torch.bmm(Whh.transpose(1, 2), dhraw.unsqueeze(-1)).squeeze(-1)

            lr = lr_min + 0.5 * (lr0 - lr_min) * (1.0 + math.cos(3.14159265 * float(step_g) / float(total_steps)))
            Wxh.add_(dWxh.clamp_(-5.0, 5.0), alpha=-lr)
            Whh.add_(dWhh.clamp_(-5.0, 5.0), alpha=-lr)
            Why.add_(dWhy.clamp_(-5.0, 5.0), alpha=-lr)
            bh.add_(dbh.clamp_(-5.0, 5.0), alpha=-lr)
            by.add_(dby.clamp_(-5.0, 5.0), alpha=-lr)
        return h

    @torch.jit.script
    def forward_relu_jit(Wxh, Whh, Why, bh, by, h_mask, seq, burn: int):
        B, H = Wxh.size(0), Wxh.size(1)
        L = seq.size(1) - 1
        out_len = L - burn
        H_out = torch.empty((B, out_len, H), device=Wxh.device, dtype=Wxh.dtype)
        ce_sum = torch.zeros(B, device=Wxh.device, dtype=Wxh.dtype)
        h = torch.zeros((B, H), device=Wxh.device, dtype=Wxh.dtype)
        bidx = torch.arange(B, device=Wxh.device)
        for t in range(L):
            x = seq[:, t]
            y = seq[:, t + 1]
            pre = Wxh[bidx, :, x] + torch.bmm(Whh, h.unsqueeze(-1)).squeeze(-1) + bh
            h = torch.relu(pre.clamp(-50.0, 50.0)) * h_mask
            if t >= burn:
                H_out[:, t - burn, :] = h
                logits = torch.bmm(Why, h.unsqueeze(-1)).squeeze(-1) + by
                logp = torch.log_softmax(logits, dim=-1)
                ce_sum -= logp[bidx, y]
        return H_out, ce_sum / float(out_len)

    @torch.no_grad()
    def free_gen_relu(Wxh, Whh, Why, bh, by, h_mask, seed_x, gen_len: int):
        B, H = Wxh.size(0), Wxh.size(1)
        bidx = torch.arange(B, device=Wxh.device)
        h = torch.zeros((B, H), device=Wxh.device, dtype=Wxh.dtype)
        x = seed_x.clone()
        out = torch.empty((B, gen_len), device=Wxh.device, dtype=torch.long)
        for t in range(gen_len):
            pre = Wxh[bidx, :, x] + torch.bmm(Whh, h.unsqueeze(-1)).squeeze(-1) + bh
            h = torch.relu(pre.clamp(-50.0, 50.0)) * h_mask
            probs = torch.softmax(torch.bmm(Why, h.unsqueeze(-1)).squeeze(-1) + by, dim=-1)
            x = torch.multinomial(probs, 1).squeeze(-1)
            out[:, t] = x
        return out.cpu().numpy()

    H_pad = max(bucket_hs)
    V_pad = 2
    jobs = [(v, H) for v in bucket_vocabs for H in bucket_hs]
    B = len(jobs)
    t0 = time.perf_counter()
    stream_len = TOTAL_STEPS * T_BPTT + 1
    streams_np = np.zeros((B, stream_len), dtype=np.uint8)
    probe_max = max(len(meta_list[v["vid"]]["seq_idx"]) for v in bucket_vocabs)
    probe_np = np.zeros((B, probe_max), dtype=np.int64)
    h_mask_np = np.zeros((B, H_pad), dtype=np.float32)

    for b, (v, H) in enumerate(jobs):
        c2i = meta_list[v["vid"]]["c2i"]
        rng_s = np.random.default_rng(40000 + v["vid"] * 1000 + H)
        wv = v["words"]
        n_draw = (stream_len // max(min(len(w) for w in wv), 1)) + 32
        txt = "".join(wv[i] for i in rng_s.integers(0, len(wv), size=n_draw))
        lut = np.zeros(128, dtype=np.uint8)
        for ch_, ci_ in c2i.items():
            lut[ord(ch_)] = ci_
        streams_np[b] = lut[np.frombuffer(txt[:stream_len].encode("ascii"), dtype=np.uint8)]
        sp = meta_list[v["vid"]]["seq_idx"]
        probe_np[b, : len(sp)] = sp
        h_mask_np[b, :H] = 1.0

    gen = torch.Generator(device="cpu").manual_seed(200 + H_pad)
    Wxh_c = torch.randn((B, H_pad, V_pad), generator=gen) * 0.01
    Whh_c = torch.randn((B, H_pad, H_pad), generator=gen) * 0.01
    Why_c = torch.randn((B, V_pad, H_pad), generator=gen) * 0.01
    for b, (v, H) in enumerate(jobs):
        Wxh_c[b, H:, :] = 0.0
        Whh_c[b, H:, :] = 0.0; Whh_c[b, :, H:] = 0.0
        Why_c[b, :, H:] = 0.0

    eval_steps = list(range(0, TOTAL_STEPS + 1, EVAL_EVERY))
    milestones = sorted(set(SNAP_STEPS) | set(eval_steps))
    ce_curve = np.full((B, len(eval_steps)), np.nan, np.float32)
    err_curve = np.full((B, len(eval_steps)), np.nan, np.float32)
    snaps: list[list[dict]] = [[] for _ in range(B)]
    final_probe: list[dict] = [None] * B
    # Save init (0) and final (TOTAL_STEPS) weights in float16 for compact LFS storage
    W_save = {k: np.zeros((2,) + s, np.float16) for k, s in
              [("Wxh", (B, H_pad, V_pad)), ("Whh", (B, H_pad, H_pad)), ("Why", (B, V_pad, H_pad)),
               ("bh", (B, H_pad)), ("by", (B, V_pad))]}
    solved_at = np.full(B, np.nan, np.float32)
    seed_x = torch.tensor([meta_list[v["vid"]]["c2i"][v["words"][0][0]] for v, _ in jobs],
                          device=device, dtype=torch.long)

    with torch.no_grad():
        Wxh = Wxh_c.to(device); Whh = Whh_c.to(device); Why = Why_c.to(device)
        bh = torch.zeros((B, H_pad), device=device); by = torch.zeros((B, V_pad), device=device)
        h = torch.zeros((B, H_pad), device=device)
        h_mask = torch.from_numpy(h_mask_np).to(device)
        stream = torch.from_numpy(streams_np).to(device)
        probe_seq = torch.from_numpy(probe_np).to(device)
        prev = 0
        for step in milestones:
            if step > prev:
                h = train_relu_jit(Wxh, Whh, Why, bh, by, h, h_mask, stream, LR, LR_MIN, TOTAL_STEPS, prev, step - prev, T_BPTT)
                prev = step
            need_eval = step in eval_steps
            need_snap = step in SNAP_STEPS
            if need_eval or need_snap:
                Hp, ce = forward_relu_jit(Wxh, Whh, Why, bh, by, h_mask, probe_seq, BURN)
            if need_eval:
                ei = eval_steps.index(step)
                ce_curve[:, ei] = ce.cpu().numpy()
                gen_ids = free_gen_relu(Wxh, Whh, Why, bh, by, h_mask, seed_x, GEN_LEN)
                for b, (v, _) in enumerate(jobs):
                    acc = compute_word_accuracy("".join(v["chars"][i] for i in gen_ids[b]), v["words"])
                    err_curve[b, ei] = 1.0 - acc
                    if np.isnan(solved_at[b]) and acc >= TARGET_ACC and step > 0:
                        solved_at[b] = float(step)
            if need_snap:
                if step == 0 or step == SNAP_STEPS[-1]:
                    wi = 0 if step == 0 else 1
                    for k, t in [("Wxh", Wxh), ("Whh", Whh), ("Why", Why), ("bh", bh), ("by", by)]:
                        W_save[k][wi] = t.cpu().numpy().astype(np.float16)
                Hn = Hp.cpu().numpy()
                final = (step == SNAP_STEPS[-1])
                tasks = [(v["vid"], Hn[b, :, :H], final) for b, (v, H) in enumerate(jobs)]
                res = list(pool.map(probe_worker, tasks, chunksize=8))
                for b, r in enumerate(res):
                    if final:
                        final_probe[b] = r
                    snaps[b].append({k: r[k] for k in ("dfa", "trie", "k1", "k2", "k3", "k4", "k1_in", "k1_out",
                                                       "pr", "d90", "cos_within", "cos_between", "cos_delta",
                                                       "unit_corr")})
                print(f"  [{tag}, B={B}] snap {step:5d} solved={int(np.sum(~np.isnan(solved_at)))}/{B} "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)

    np.savez_compressed(w_path, snap_steps=np.array([0, TOTAL_STEPS]),
                        vid=np.array([v["vid"] for v, _ in jobs]), H=np.array([H for _, H in jobs]), **W_save)
    rows = []
    for b, (v, H) in enumerate(jobs):
        rows.append({
            "vid": v["vid"], "dfa_n": v["dfa_n"], "trie_n": v["trie_n"], "n_words": v["n_words"],
            "rep": v["rep"], "H": H,
            "iters_to_solve": None if np.isnan(solved_at[b]) else float(solved_at[b]),
            "ce_curve": ce_curve[b].tolist(), "err_curve": err_curve[b].tolist(),
            "snaps": snaps[b], "final": final_probe[b],
        })
    return rows


def main() -> None:
    import torch
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    vocabs = build_binary_100x100_vocab_bank()
    meta_list, oracles = build_meta(vocabs)
    (OUT_ROOT / "oracles.json").write_text(json.dumps({str(k): v for k, v in oracles.items()}), encoding="utf-8")
    print(f"{len(vocabs)} binary vocabs, oracles done ({time.perf_counter() - t0:.0f}s) on {device}", flush=True)

    h_buckets = [[h for h in H_VALUES if h <= 52], [h for h in H_VALUES if h > 52]]
    all_runs = []
    with ProcessPoolExecutor(max_workers=12, initializer=_init_worker, initargs=(meta_list,)) as pool:
        for bi, h_sub in enumerate(h_buckets):
            ckp = OUT_ROOT / f"bucket_{bi}.json"
            tag = f"b{bi} H={h_sub[0]}..{h_sub[-1]}"
            if ckp.exists():
                rows = json.loads(ckp.read_text(encoding="utf-8"))
                print(f"cached {tag}", flush=True)
            else:
                print(f"running {tag} ({len(h_sub) * len(vocabs)} models)", flush=True)
                rows = run_bucket(h_sub, vocabs, meta_list, device, pool, tag,
                                  OUT_ROOT / f"weights_bucket_{bi}.npz")
                ckp.write_text(json.dumps(rows), encoding="utf-8")
            all_runs.extend(rows)

    OUT_JSON.write_text(json.dumps({
        "dfa_targets": DFA_TARGETS, "h_values": H_VALUES, "n_reps": N_REPS,
        "total_steps": TOTAL_STEPS, "eval_every": EVAL_EVERY, "snap_steps": SNAP_STEPS,
        "vocabs": vocabs, "oracles": {str(k): v for k, v in oracles.items()}, "runs": all_runs,
    }), encoding="utf-8")
    n_sol = sum(r["iters_to_solve"] is not None for r in all_runs)
    n_tight = sum(r["iters_to_solve"] is not None and r["err_curve"][-1] <= 0.03 for r in all_runs)
    print(f"DONE: {len(all_runs)} runs ({n_sol} solved, {n_tight} tight) -> {OUT_JSON} ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
