"""CPU version of the paper's two artificial sweeps, for the active network variant.

  rich  100 vocabularies x 25 hidden sizes, 25k steps   (run_100x100_rich_gpu.py; Figs 3-5)
  grid  DFA x trie grid at H = 50, 20k steps            (run_dfa_trie_grid_gpu.py; Fig A1)

Vocabularies, training streams, probe streams, learning rate, evaluation schedule and probes are
those of the GPU scripts. Each network is one job (train + probe) with its own cached result file,
so an interrupted sweep resumes. Outputs use the GPU scripts' file formats; `rich` also writes
rms_dist.json, unit_si_snaps_raw.json and weight_spectra.json (sv_pr only) directly.

Usage: RNN_VARIANT=dale python scripts/sweep/run_sweeps_cpu.py {rich,grid} [--jobs 26] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts" / "sweep"), str(REPO / "scripts" / "sweep" / "artificial_cross"),
                str(REPO / "scripts" / "paper_figures" / "lib")]
import probe_utils as pu  # noqa: E402
import run_100x100_rich_gpu as rich  # noqa: E402
import run_dfa_trie_grid_gpu as grid  # noqa: E402
from compute_rms_dist import N_SUB, rms_dist_stats  # noqa: E402
from compute_unit_si_snaps import si_mean, stream as si_stream  # noqa: E402
from cpu_rnn import forward, generate, train  # noqa: E402
from rnn.rnn_dyn import init_dale_weights, make_dale_signs  # noqa: E402
from rnn.variant import DALE, EXP, RELU, VARIANT  # noqa: E402

LR, T_BPTT, BURN, E_FRACTION = 0.01, 16, 100, 0.8
OUT = {"rich": EXP / "sgd_2d_100x100_rich", "grid": EXP / "dfa_trie_grid_h50"}
_CTX: dict = {}


def word_accuracy(text: str, words: list[str]) -> float:
    """Max fraction of characters covered by non-overlapping vocabulary words."""
    wset, lens = set(words), sorted({len(w) for w in words})
    dp = [0] * (len(text) + 1)
    for i in range(1, len(text) + 1):
        dp[i] = max([dp[i - 1]] + [dp[i - n] + n for n in lens if n <= i and text[i - n:i] in wset])
    return dp[-1] / max(len(text), 1)


def init_net(H: int, V: int, seed: int):
    rng = np.random.default_rng(seed)
    if DALE:
        signs = make_dale_signs(H, E_FRACTION)
        W, n_exc = init_dale_weights(H, V, signs, rng=rng), int((signs > 0).sum())
    else:
        W, n_exc = [rng.standard_normal(s) * 0.01 for s in ((H, V), (H, H), (V, H))], 0
    return [np.ascontiguousarray(w, np.float32) for w in W], n_exc


def run_net(words, chars, H, stream, probe_seq, snap_steps, eval_every, total, gen_len, seed, on_snap):
    """Train one network; calls on_snap(step_index, X, weights) at every snapshot step."""
    V = len(chars)
    (Wxh, Whh, Why), n_exc = init_net(H, V, seed)
    bh, by, h = np.zeros(H, np.float32), np.zeros(V, np.float32), np.zeros(H, np.float32)
    P = (Wxh, Whh, Why, bh, by)
    rng_gen = np.random.default_rng(seed + 1)
    x0 = chars.index(words[0][0])
    ce_c, acc_c, solved, prev = [], [], None, 0
    for step in sorted(set(snap_steps) | set(range(0, total + 1, eval_every))):
        if step > prev:
            train(*P, h, stream, LR, prev, step - prev, T_BPTT, n_exc, RELU, DALE)
            prev = step
        X, ce = forward(*P, probe_seq, BURN, RELU)
        if step % eval_every == 0:
            ids = generate(*P, x0, rng_gen.random(gen_len), RELU)
            acc = word_accuracy("".join(chars[i] for i in ids), words)
            ce_c.append(float(ce)); acc_c.append(float(acc))
            if solved is None and step > 0 and acc >= 0.97:
                solved = float(step)
        if step in snap_steps:
            on_snap(snap_steps.index(step), X, P)
    return ce_c, acc_c, solved


def char_stream(words, c2i, seed, n):
    rng = np.random.default_rng(seed)
    n_draw = n // max(min(len(w) for w in words), 1) + 32
    txt = "".join(words[i] for i in rng.integers(0, len(words), size=n_draw))
    return np.array([c2i[c] for c in txt[:n]], np.int64)


def weight_store(n_snap, H, V):
    return {k: np.zeros((n_snap,) + s, np.float16) for k, s in
            (("Wxh", (H, V)), ("Whh", (H, H)), ("Why", (V, H)), ("bh", (H,)), ("by", (V,)))}


# ---------------------------------------------------------------- rich sweep

def probe_rich(m, X, final):
    """The probes of probe_utils.probe_worker that Figs 3-5 use."""
    X = X[:len(m["y_dfa"])].astype(np.float64)
    cc, yk, same = pu.cv_cc_logreg, m["y_k"], m["same"]
    out = pu.geometry(X, m["y_dfa"], m["y_trie"])
    out["dfa"], out["trie"] = cc(X, m["y_dfa"]), cc(X, m["y_trie"])
    for k in range(1, pu.KMAX + 1):
        out[f"k{k}"] = cc(X, yk[k])
        if final or k == 1:
            out[f"k{k}_out"] = cc(X[~same[k]], yk[k][~same[k]])
        if final:
            out[f"k{k}_in"] = cc(X[same[k]], yk[k][same[k]])
    if not final:
        out.pop("ev_pct")
    return out


def job_rich(vid, H):
    v, m = _CTX["vocabs"][vid], _CTX["meta"][vid]
    snap_steps, total = rich.SNAP_STEPS, rich.TOTAL_STEPS
    W = weight_store(len(snap_steps), H, len(v["chars"]))
    snaps, extra, last = [], {"within": [], "between": [], "ratio": [], "si": [], "sv_pr": []}, {}
    _, yd, yt = _CTX["rms"][vid]
    C = _CTX["si"][vid][1]

    def on_snap(si, X, P):
        for k, w in zip(W, P):
            W[k][si] = w
        r = probe_rich(m, X, si == len(snap_steps) - 1)
        snaps.append({k: x for k, x in r.items() if k != "ev_pct"})
        last.update(r)
        Xd = X.astype(np.float64)
        dw, db = rms_dist_stats(Xd[:N_SUB], yd, yt)
        extra["within"].append(dw); extra["between"].append(db)
        extra["ratio"].append(dw / db if db > 1e-12 else float("nan"))
        n = min(C.shape[1], len(Xd))
        extra["si"].append(si_mean(C[:, :n] @ Xd[:n], min_range=0.0))
        s2 = np.linalg.svd(P[1].astype(np.float64), compute_uv=False) ** 2
        extra["sv_pr"].append(float(s2.sum() ** 2 / max((s2 ** 2).sum(), 1e-30)))

    ce, acc, solved = run_net(
        v["words"], v["chars"], H, char_stream(v["words"], m["c2i"], 30000 + vid * 1000 + H, total * T_BPTT + 1),
        m["seq_idx"], snap_steps, rich.EVAL_EVERY, total, rich.GEN_LEN, 900_000 + vid * 1000 + H, on_snap)
    row = {**{k: v[k] for k in ("vid", "dfa_n", "trie_n", "n_words", "rep")}, "H": H, "iters_to_solve": solved,
           "ce_curve": ce, "err_curve": [1.0 - a for a in acc], "snaps": snaps, "final": last}
    return row, extra, W


def context_rich():
    from run_2d_100x100_linear_gpu import build_100x100_vocab_bank
    from compute_rms_dist import stream as rms_stream
    vocabs = build_100x100_vocab_bank()
    meta, oracles = pu.build_meta(vocabs)
    return {"vocabs": vocabs, "meta": meta, "oracles": oracles,
            "rms": {v["vid"]: rms_stream(v) for v in vocabs}, "si": {v["vid"]: si_stream(v) for v in vocabs}}


def assemble_rich(ctx, load):
    """Write bucket files in the GPU sweep's layout: 4 buckets = rep pair x (H <= 52, H > 52)."""
    out = OUT["rich"]
    head = {"dfa_targets": rich.DFA_TARGETS, "h_values": rich.H_VALUES, "n_reps": rich.N_REPS,
            "total_steps": rich.TOTAL_STEPS, "vocabs": ctx["vocabs"]}
    oracles = {str(k): v for k, v in ctx["oracles"].items()}
    all_rows, rms, si, sv, bi = [], {}, {}, {}, 0
    for reps in ((0, 1), (2, 3)):
        for hs in ([h for h in rich.H_VALUES if h <= 52], [h for h in rich.H_VALUES if h > 52]):
            jobs = [(v["vid"], h) for v in ctx["vocabs"] if v["rep"] in reps for h in hs]
            V = max(len(ctx["vocabs"][vid]["chars"]) for vid, _ in jobs)
            full = weight_store(len(rich.SNAP_STEPS) * len(jobs), max(hs), V)
            full = {k: a.reshape((len(rich.SNAP_STEPS), len(jobs)) + a.shape[1:]) for k, a in full.items()}
            rows = []
            for i, job in enumerate(jobs):
                row, ex, W = load(job)
                rows.append(row)
                for k, a in W.items():
                    full[k][(slice(None), i) + tuple(slice(0, n) for n in a.shape[1:])] = a
                key = f"{bi}:{i}"
                rms[key] = {k: ex[k] for k in ("within", "between", "ratio")}
                si[key], sv[key] = ex["si"], {"sv_pr": ex["sv_pr"]}
            np.savez(out / f"weights_bucket_{bi}.npz", snap_steps=np.array(rich.SNAP_STEPS),
                     vid=np.array([j[0] for j in jobs]), H=np.array([j[1] for j in jobs]), **full)
            (out / f"bucket_{bi}.json").write_text(json.dumps(rows), encoding="utf-8")
            all_rows += rows
            bi += 1
    for name, obj in (("oracles", oracles), ("rms_dist", rms), ("unit_si_snaps_raw", si), ("weight_spectra", sv),
                      ("rich", {**head, "snap_steps": rich.SNAP_STEPS, "oracles": oracles, "runs": all_rows})):
        (out / f"{name}.json").write_text(json.dumps(obj), encoding="utf-8")
    p4 = EXP / "sgd_2d_100x100_4rep" / "dfa_h_100x100_4rep.json"       # vocabulary bank read by the figure scripts
    p4.parent.mkdir(parents=True, exist_ok=True)
    p4.write_text(json.dumps(head), encoding="utf-8")
    return all_rows


# ---------------------------------------------------------------- DFA x trie grid

def job_grid(vid, seed):
    v, m = _CTX["vocabs"][vid], _CTX["meta"][vid]
    grid._META = _CTX["meta"]
    total, snap_steps = grid.TOTAL_STEPS, grid.SNAP_STEPS
    W, snaps, last = weight_store(len(snap_steps), grid.H, len(v["chars"])), [], {}

    def on_snap(si, X, P):
        for k, w in zip(W, P):
            W[k][si] = w
        r = grid.probe((vid, X, si == len(snap_steps) - 1))
        snaps.append({k: r[k] for k in ("pr", "d90", "cos_within", "cos_between", "cos_delta", "unit_corr", "dfa", "trie")})
        last.update(r)

    ce, acc, solved = run_net(
        v["words"], v["chars"], grid.H, char_stream(v["words"], m["c2i"], 70000 + vid * 100 + seed, total * T_BPTT + 1),
        m["seq"], snap_steps, grid.EVAL_EVERY, total, grid.GEN_LEN, 500_000 + vid * 100 + seed, on_snap)
    row = {**{k: v[k] for k in ("vid", "cell", "arm", "dfa_n", "trie_n", "rep", "n_words")}, "n_chars": len(v["chars"]),
           "seed": seed, "iters_to_solve": solved, "ce_curve": ce, "acc_curve": acc, "snaps": snaps, "final": last}
    return row, None, W


def context_grid():
    vocabs = grid.build_cross_vocabs()
    return {"vocabs": vocabs, "meta": grid.build_meta(vocabs)}


def assemble_grid(ctx, load):
    jobs = [(v["vid"], s) for v in ctx["vocabs"] for s in grid.SEEDS]
    V, n = max(len(v["chars"]) for v in ctx["vocabs"]), len(grid.SNAP_STEPS)
    full = {k: a.reshape((n, len(jobs)) + a.shape[1:]) for k, a in weight_store(n * len(jobs), grid.H, V).items()}
    rows = []
    for i, job in enumerate(jobs):
        row, _, W = load(job)
        rows.append(row)
        for k, a in W.items():
            full[k][(slice(None), i) + tuple(slice(0, q) for q in a.shape[1:])] = a
    np.savez(OUT["grid"] / "weights.npz", snap_steps=np.array(grid.SNAP_STEPS), **full)
    (OUT["grid"] / "summary.json").write_text(json.dumps({
        "H": grid.H, "total_steps": grid.TOTAL_STEPS, "snap_steps": grid.SNAP_STEPS, "topk": grid.TOPK,
        "eval_steps": list(range(0, grid.TOTAL_STEPS + 1, grid.EVAL_EVERY)), "vocabs": ctx["vocabs"], "runs": rows,
    }), encoding="utf-8")
    return rows


# ---------------------------------------------------------------- driver

def _init_worker(ctx):
    _CTX.update(ctx)


def _run(which, job, path):
    t = time.perf_counter()
    res = {"rich": job_rich, "grid": job_grid}[which](*job)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(res, f, protocol=5)
    os.replace(tmp, path)
    return job, res[0]["iters_to_solve"], time.perf_counter() - t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["rich", "grid"])
    ap.add_argument("--jobs", type=int, default=26)
    ap.add_argument("--limit", type=int, default=None, help="run only N evenly spaced jobs and skip assembly (timing)")
    a = ap.parse_args()
    cache = OUT[a.which] / "runs"
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ctx = {"rich": context_rich, "grid": context_grid}[a.which]()
    second = rich.H_VALUES if a.which == "rich" else grid.SEEDS
    jobs = [(v["vid"], s) for v in ctx["vocabs"] for s in second]
    path = lambda job: cache / f"{job[0]}_{job[1]}.pkl"  # noqa: E731
    if a.limit:
        jobs = [jobs[i] for i in np.linspace(0, len(jobs) - 1, a.limit).astype(int)]
    # largest first, so the pool stays full until the end
    todo = sorted((j for j in jobs if not path(j).exists()),
                  key=lambda j: -ctx["vocabs"][j[0]]["dfa_n"] * j[1])
    print(f"{a.which} ({VARIANT}): {len(jobs)} networks, {len(todo)} to run, "
          f"setup {time.perf_counter() - t0:.0f}s", flush=True)
    busy = 0.0
    with ProcessPoolExecutor(a.jobs, initializer=_init_worker, initargs=(ctx,)) as ex:
        futs = [ex.submit(_run, a.which, j, path(j)) for j in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            job, solved, dt = fut.result()
            busy += dt
            if a.limit or n % 50 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} {job} solved={solved} {dt:.0f}s | {time.perf_counter() - t0:.0f}s elapsed", flush=True)
    if a.limit:
        print(f"mean {busy / max(len(todo), 1):.1f}s per network")
        return

    def load(job):
        with path(job).open("rb") as f:
            return pickle.load(f)
    rows = assemble_rich(ctx, load) if a.which == "rich" else assemble_grid(ctx, load)
    print(f"done: {sum(r['iters_to_solve'] is not None for r in rows)}/{len(rows)} reached 97% word accuracy "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
