"""Generate paper Figures 3 and 4 for the binary-alphabet (V = 2) 100x100 ReLU sweep.

Precomputes and caches the 5 auxiliary JSON files under experiments/relu_paper/binary_100x100/:
  - unit_si_snaps_raw.json  (Fig 3C: trained - untrained single-unit SI)
  - rms_dist.json           (Fig 3D: between - within per-unit RMS distance)
  - topk_dfa.json           (Fig 3E: minimal-DFA decoding vs. top-k PCs + k90 inset)
  - history_vs_pcs.json     (Fig 4G-H: top-k PC readout at DFA=24, H=16 vs H=100)
  - pc_depth_sweep.json     (Fig 4I: scale-free PC depth k_80 / d_90 across DFA x H)

Then renders the exact paper layouts via make_figs3_4_5_sweep.py to:
  - paper/figures/relu/binary/fig3_capacity_scaling.jpg
  - paper/figures/relu/binary/fig4_lookback_vs_prefix.jpg

Usage: python scripts/paper_figures/make_binary_figs3_4.py [--force] [--fig 3 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["RNN_VARIANT"] = "relu"

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO),
    str(REPO / "scripts" / "sweep"),
    str(REPO / "scripts" / "paper_figures"),
    str(REPO / "scripts" / "paper_figures" / "lib"),
]

from rnn.variant import act, EXP, FIGS  # noqa: E402
from probe_utils import BURN  # noqa: E402
import compute_unit_si_snaps as c_si  # noqa: E402
import compute_rms_dist as c_rms  # noqa: E402
import compute_topk_dfa as c_tk  # noqa: E402
import compute_pc_depth_sweep as c_pd  # noqa: E402
import plot_history_vs_pcs_units as c_hp  # noqa: E402
import make_figs3_4_5_sweep as mf  # noqa: E402

BIN_DIR = EXP / "binary_100x100"
OUT_DIR = FIGS / "binary"
N_BUCKETS = 2
DFA_EXEMPLAR = 20
H_TIGHT = 16
H_AMPLE = 100


def is_tightly_solved(r: dict) -> bool:
    ec = r.get("err_curve") or []
    return r["iters_to_solve"] is not None and len(ec) > 0 and float(ec[-1]) <= 0.03


def load_meta() -> tuple[dict, dict[int, dict], dict]:
    rich = json.loads((BIN_DIR / "rich.json").read_text(encoding="utf-8"))
    vocabs = {v["vid"]: v for v in rich["vocabs"]}
    oracles = json.loads((BIN_DIR / "oracles.json").read_text(encoding="utf-8"))
    return rich, vocabs, oracles


def ensure_unit_si_snaps(vocabs: dict[int, dict], force: bool = False) -> None:
    out_raw = BIN_DIR / "unit_si_snaps_raw.json"
    out_cut = BIN_DIR / "unit_si_snaps.json"
    if out_raw.exists() and not force:
        print("Cached:", out_raw.name, flush=True)
        return
    t0 = time.perf_counter()
    S = {vid: c_si.stream(v) for vid, v in vocabs.items()}
    out, raw = {}, {}
    for bi in range(N_BUCKETS):
        runs = json.loads((BIN_DIR / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(BIN_DIR / f"weights_bucket_{bi}.npz")
        for i in range(len(runs)):
            out[f"{bi}:{i}"] = []
            raw[f"{bi}:{i}"] = []
        for si_ in range(w["Wxh"].shape[0]):
            Wxh_all, Whh_all, bh_all = w["Wxh"][si_], w["Whh"][si_], w["bh"][si_]
            for c0 in range(0, len(runs), c_si.CHUNK):
                idx = np.arange(c0, min(c0 + c_si.CHUNK, len(runs)))
                seq = np.stack([S[runs[i]["vid"]][0] for i in idx])
                Wxh = Wxh_all[idx].astype(np.float32)
                Whh = Whh_all[idx].astype(np.float32)
                bh = bh_all[idx].astype(np.float32)
                h = np.zeros(bh.shape, np.float32)
                Xs = []
                b_ = np.arange(len(idx))
                for t in range(seq.shape[1]):
                    h = act(Wxh[b_, :, seq[:, t]] + np.einsum("bij,bj->bi", Whh, h) + bh)
                    if t >= BURN:
                        Xs.append(h)
                X = np.stack(Xs, 1)
                for j, i in enumerate(idx):
                    r = runs[i]
                    M = S[r["vid"]][1] @ X[j, :, :r["H"]].astype(np.float64)
                    out[f"{bi}:{i}"].append(c_si.si_mean(M))
                    raw[f"{bi}:{i}"].append(c_si.si_mean(M, min_range=0.0))
    out_cut.write_text(json.dumps(out), encoding="utf-8")
    out_raw.write_text(json.dumps(raw), encoding="utf-8")
    print(f"Computed {out_raw.name} ({len(raw)} runs, {time.perf_counter() - t0:.1f}s)", flush=True)


def ensure_rms_dist(vocabs: dict[int, dict], force: bool = False) -> None:
    out_path = BIN_DIR / "rms_dist.json"
    if out_path.exists() and not force:
        print("Cached:", out_path.name, flush=True)
        return
    t0 = time.perf_counter()
    streams = {vid: c_rms.stream(v) for vid, v in vocabs.items()}
    out = {}
    for bi in range(N_BUCKETS):
        runs = json.loads((BIN_DIR / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(BIN_DIR / f"weights_bucket_{bi}.npz")
        B = len(runs)
        seq = np.stack([streams[r["vid"]][0] for r in runs])
        for i in range(B):
            out[f"{bi}:{i}"] = {"within": [], "between": [], "ratio": []}
        for si_ in range(w["Wxh"].shape[0]):
            Wxh = w["Wxh"][si_].astype(np.float32)
            Whh = w["Whh"][si_].astype(np.float32)
            bh = w["bh"][si_].astype(np.float32)
            h = np.zeros(bh.shape, np.float32)
            Xs = []
            bidx = np.arange(B)
            for t in range(seq.shape[1]):
                h = act(Wxh[bidx, :, seq[:, t]] + np.einsum("bij,bj->bi", Whh, h) + bh)
                if t >= BURN:
                    Xs.append(h)
            X = np.stack(Xs, 1)
            for i, r in enumerate(runs):
                _, yd, yt = streams[r["vid"]]
                dw, db = c_rms.rms_dist_stats(X[i, :, :r["H"]].astype(np.float64), yd, yt)
                o = out[f"{bi}:{i}"]
                o["within"].append(dw)
                o["between"].append(db)
                o["ratio"].append(dw / db if (np.isfinite(dw) and np.isfinite(db) and db > 1e-12) else float("nan"))
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(f"Computed {out_path.name} ({len(out)} runs, {time.perf_counter() - t0:.1f}s)", flush=True)


def ensure_topk_dfa(vocabs: dict[int, dict], force: bool = False) -> None:
    out_path = BIN_DIR / "topk_dfa.json"
    if out_path.exists() and not force:
        print("Cached:", out_path.name, flush=True)
        return
    t0 = time.perf_counter()
    streams = {vid: c_tk.build_stream(v) for vid, v in vocabs.items()}
    jobs = []
    for bi in range(N_BUCKETS):
        rr = json.loads((BIN_DIR / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(BIN_DIR / f"weights_bucket_{bi}.npz")
        Wxh_all, Whh_all, bh_all = w["Wxh"][-1], w["Whh"][-1], w["bh"][-1]
        for i, r in enumerate(rr):
            if not is_tightly_solved(r):
                continue
            H = r["H"]
            V = len(vocabs[r["vid"]]["chars"])
            jobs.append((
                f"{bi}:{i}", H,
                Wxh_all[i, :H, :V].astype(np.float64),
                Whh_all[i, :H, :H].astype(np.float64),
                bh_all[i, :H].astype(np.float64),
                streams[r["vid"]],
            ))
    print(f"Computing topk_dfa on {len(jobs)} solved runs...", flush=True)
    runs_out: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for idx, (key, val) in enumerate(ex.map(c_tk.eval_job, jobs, chunksize=4), 1):
            runs_out[key] = val
            if idx % 100 == 0 or idx == len(jobs):
                print(f"  topk_dfa {idx}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    out_path.write_text(json.dumps({"ks": c_tk.KS, "runs": runs_out}), encoding="utf-8")
    print(f"Saved {out_path.name} ({time.perf_counter() - t0:.1f}s)", flush=True)


def ensure_history_vs_pcs(vocabs: dict[int, dict], oracles: dict, force: bool = False) -> None:
    out_path = BIN_DIR / "history_vs_pcs.json"
    if out_path.exists() and not force:
        print("Cached:", out_path.name, flush=True)
        return
    t0 = time.perf_counter()
    configs = [
        (H_TIGHT, [1, 2, 3, 4, 6, 8, 10, 12, 14, 16]),
        (H_AMPLE, [1, 2, 4, 6, 8, 12, 16, 24, 36, 50, 75, 100]),
    ]
    payload = {}
    for H_tgt, ks in configs:
        jobs = []
        vids_used = []
        for bi in range(N_BUCKETS):
            rr = json.loads((BIN_DIR / f"bucket_{bi}.json").read_text(encoding="utf-8"))
            w = np.load(BIN_DIR / f"weights_bucket_{bi}.npz")
            for i, r in enumerate(rr):
                if r["dfa_n"] == DFA_EXEMPLAR and r["H"] == H_tgt and is_tightly_solved(r):
                    v = vocabs[r["vid"]]
                    V = len(v["chars"])
                    st = c_hp.build_stream(v)
                    jobs.append((
                        H_tgt,
                        w["Wxh"][-1, i, :H_tgt, :V].astype(float),
                        w["Whh"][-1, i, :H_tgt, :H_tgt].astype(float),
                        w["bh"][-1, i, :H_tgt].astype(float),
                        st, ks,
                    ))
                    vids_used.append(str(r["vid"]))
        print(f"history_vs_pcs H={H_tgt} (DFA={DFA_EXEMPLAR}): {len(jobs)} runs...", flush=True)
        with ProcessPoolExecutor(max_workers=max(1, min(8, len(jobs)))) as ex:
            res_list = list(ex.map(c_hp.eval_run, jobs))
        payload[str(H_tgt)] = {
            "ks": ks,
            "runs": res_list,
            "oracles": {
                "prefix": float(np.mean([oracles[vid]["trie"] for vid in vids_used])),
                "k1_in":  float(np.mean([oracles[vid]["k1_in"] for vid in vids_used])),
                "k2_in":  float(np.mean([oracles[vid]["k2_in"] for vid in vids_used])),
                "k1_out": float(np.mean([oracles[vid]["k1_out"] for vid in vids_used])),
                "k2_out": float(np.mean([oracles[vid]["k2_out"] for vid in vids_used])),
            },
        }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved {out_path.name} ({time.perf_counter() - t0:.1f}s)", flush=True)


def ensure_pc_depth_sweep(rich: dict, vocabs: dict[int, dict], oracles: dict, force: bool = False) -> None:
    out_path = BIN_DIR / "pc_depth_sweep.json"
    if out_path.exists() and not force:
        print("Cached:", out_path.name, flush=True)
        return
    t0 = time.perf_counter()
    dfa_keep = set(rich["dfa_targets"][::2])
    h_keep = set(rich["h_values"][::2])
    sel_vocabs = {vid: v for vid, v in vocabs.items() if v["dfa_n"] in dfa_keep}
    streams = {vid: c_pd.build_stream(v) for vid, v in sel_vocabs.items()}
    jobs = []
    for bi in range(N_BUCKETS):
        rr = json.loads((BIN_DIR / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        w = np.load(BIN_DIR / f"weights_bucket_{bi}.npz")
        Wxh_all, Whh_all, bh_all = w["Wxh"][-1], w["Whh"][-1], w["bh"][-1]
        for i, r in enumerate(rr):
            if not is_tightly_solved(r) or r["vid"] not in streams or r["H"] not in h_keep:
                continue
            H = r["H"]
            V = len(sel_vocabs[r["vid"]]["chars"])
            jobs.append((
                f"{bi}:{i}", r["dfa_n"], H, r["final"]["d90"],
                Wxh_all[i, :H, :V].astype(float),
                Whh_all[i, :H, :H].astype(float),
                bh_all[i, :H].astype(float),
                streams[r["vid"]], oracles[str(r["vid"])],
            ))
    print(f"Computing pc_depth_sweep on {len(jobs)} runs...", flush=True)
    res = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for idx, row in enumerate(ex.map(c_pd.eval_job, jobs, chunksize=2), 1):
            res.append(row)
            if idx % 25 == 0 or idx == len(jobs):
                print(f"  pc_depth {idx}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    out_path.write_text(json.dumps(res), encoding="utf-8")
    print(f"Saved {out_path.name} ({time.perf_counter() - t0:.1f}s)", flush=True)


def build_dataset(rich: dict, oracles: dict) -> dict:
    runs = []
    for bi in range(N_BUCKETS):
        rr = json.loads((BIN_DIR / f"bucket_{bi}.json").read_text(encoding="utf-8"))
        for i, r in enumerate(rr):
            r["_key"] = f"{bi}:{i}"
            r.setdefault("final", {})
        runs.extend(rr)
    return {
        "dfa_targets": rich["dfa_targets"],
        "h_values": rich["h_values"],
        "snap_steps": rich["snap_steps"],
        "eval_every": rich["eval_every"],
        "total_steps": rich["total_steps"],
        "vocabs": rich["vocabs"],
        "oracles": oracles,
        "runs": runs,
        "live_note": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fig", nargs="*", type=int, default=[3, 4])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rich, vocabs, oracles = load_meta()

    if 3 in args.fig:
        ensure_unit_si_snaps(vocabs, force=args.force)
        ensure_rms_dist(vocabs, force=args.force)
        ensure_topk_dfa(vocabs, force=args.force)
    if 4 in args.fig:
        ensure_history_vs_pcs(vocabs, oracles, force=args.force)
        ensure_pc_depth_sweep(rich, vocabs, oracles, force=args.force)

    d = build_dataset(rich, oracles)
    print(f"Loaded {len(d['runs'])} binary runs", flush=True)

    # Point make_figs3_4_5_sweep at binary_100x100 and paper/figures/relu/binary/
    mf.RICH = BIN_DIR
    mf._BUCKET_CACHE.clear()
    mf.OUT3 = OUT_DIR / "fig3_capacity_scaling.jpg"
    mf.OUT4 = OUT_DIR / "fig4_lookback_vs_prefix.jpg"

    if 3 in args.fig:
        # Pick 3 solved DFA levels at H=48 (binary solves up to DFA ~= H)
        solved_h48 = {r["dfa_n"] for r in d["runs"] if r["H"] == 48 and is_tightly_solved(r)}
        raster_dfa = (8, 24, 48) if {8, 24, 48} <= solved_h48 else (8, 24, max(solved_h48))
        mf.fig3_capacity(d, raster_h=48, raster_dfa=raster_dfa)
    if 4 in args.fig:
        mf.fig4_lookback(d, dfa_row=DFA_EXEMPLAR, h_tight=H_TIGHT, h_ample=H_AMPLE)


if __name__ == "__main__":
    main()
