"""Device-time profile of the traced decode step (tt_qwen4/fast.py, T rows): every region captured as its own trace
(one layer's worth), replayed N times, timed; times the per-token count of that region.

  tools/card_run.sh python3 -m tt_qwen4.profile_fast [--T 1]
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import ttnn


def timed(dev, fn, reps=20):
    fn()
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    fn()
    ttnn.end_trace_capture(dev, tid, cq_id=0)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(reps):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    ttnn.release_trace(dev, tid)
    return (time.perf_counter() - t0) / reps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/models/q4-p100a-w")
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--out", default="logs/profile_fast.json")
    a = ap.parse_args()
    from .fast import Qwen4Fast
    from .weights import ConvertedSource
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=512 * 1024 * 1024)
    res = {"T": a.T}
    try:
        m = Qwen4Fast(dev, ConvertedSource(a.weights), T=a.T)
        c, w = m.cfg, m.w
        m.capture()
        toks = [198] * a.T
        m._inputs(toks)
        tid, out = m.traces["pass"]
        t0 = time.perf_counter()
        for _ in range(10):
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        res["pass_ms"] = (time.perf_counter() - t0) / 10 * 1e3
        res["commit_ms"] = timed(dev, m.seg_commit)
        # region inputs
        R = m._up(torch.randn(1, m.HC, 32, m.H) * 0.5)
        x = m._up(torch.randn(1, 1, 32, m.H) * 0.5)
        ng = m._up(torch.randn(1, 1, 32, m.H) * 0.1)
        _, Rn = m.hc_read(R, w["layers.0.hca"])
        rope_box = {}

        G, A = m.gdn_layers[0], m.attn_layers[0]
        D, Di, NQ, NI, T = c.head_dim, c.idx_dim, c.n_head, c.idx_heads, a.T
        ro = m.ropes

        def rope():
            part = lambda p0, p1: ttnn.slice(ro, [0, 0, 0, p0], [1, 1, T, p1])
            cr, sr, cir, sir = part(0, D), part(D, 2 * D), part(2 * D, 2 * D + Di), part(2 * D + Di, 2 * D + 2 * Di)
            rope_box["r"] = (ttnn.reshape(ttnn.to_layout(cr, ttnn.TILE_LAYOUT), [1, T, 1, D]),
                             ttnn.reshape(ttnn.to_layout(sr, ttnn.TILE_LAYOUT), [1, T, 1, D]),
                             ttnn.to_layout(ttnn.repeat_interleave(cr, NQ, dim=2), ttnn.TILE_LAYOUT),
                             ttnn.to_layout(ttnn.repeat_interleave(sr, NQ, dim=2), ttnn.TILE_LAYOUT),
                             m._pad32(ttnn.repeat_interleave(cir, NI, dim=2)), m._pad32(ttnn.repeat_interleave(sir, NI, dim=2)))
        rope()
        regions = {
            "prologue (embed, RoPE rows)": (1, rope),
            "GDN mixer": (len(m.gdn_layers), lambda: m.gdn_t(G, x)),
            "attention mixer (dense QSA)": (len(m.attn_layers), lambda: m.attn_t(A, x, rope_box["r"])),
            "HC read": (2 * c.n_layers + 1, lambda: m.hc_read(R, w["layers.0.hca"])),
            "HC write": (2 * c.n_layers, lambda: m.hc_write(R, Rn, x, w["layers.0.hca"])),
            "MoE (router + route + experts)": (c.n_layers, lambda: m.moe_t(0, x)),
            "PLE": (1, lambda: m.ple_t(R, ng)),
            "LM head + argmax": (1, lambda: ttnn.argmax(ttnn.slice(ttnn.to_layout(m._mm(x, w["lm_head"]),
                                                                                  ttnn.ROW_MAJOR_LAYOUT),
                                                                   [0, 0, 0, 0], [1, 1, T, c.vocab]), dim=-1)),
        }
        tot = 0.0
        for name, (n, fn) in regions.items():
            ms = timed(dev, fn)
            res[name] = {"ms_each": ms, "count": n, "ms_per_pass": ms * n}
            tot += ms * n
            print(f"{name:32s} {ms:7.3f} ms x {n:3d} = {ms * n:7.2f} ms", flush=True)
        res["sum_of_regions_ms"] = tot
        print(f"sum {tot:.1f} ms; traced pass {res['pass_ms']:.1f} ms; commit {res['commit_ms']:.2f} ms", flush=True)
    finally:
        ttnn.close_device(dev)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
