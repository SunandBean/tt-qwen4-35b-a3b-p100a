"""Part C speed, session C6: QSA attention variants (accuracy vs torch, eager time per length bucket, T = 4 and 23), then
the full model with every traced flavour (main T=4 + 23-row reader, bucketed QSA) and per-flavour replay times.
Writes the most accurate-then-fastest traceable variant to logs/qsa_choice (read by tools/s5_c6.sh).
  tools/card_run.sh python3 tools/qsa_speed.py --out logs/qsa_speed.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, "/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/work/logs/qsa_speed.json")
    ap.add_argument("--trace-mb", type=int, default=2048)
    a = ap.parse_args()
    import ttnn
    from tt_qwen4.engine import Qwen4Spec
    from tt_qwen4.weights import ConvertedSource, weights_dir
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=a.trace_mb * 1024 * 1024)
    res = {"acc": {}, "eager_ms": {}, "trace_ms": {}}

    def save():
        json.dump(res, open(a.out, "w"), indent=1)
    sync = lambda: ttnn.synchronize_device(dev)
    try:
        t0 = time.time()
        m = Qwen4Spec(dev, ConvertedSource(weights_dir()), drafts=3, max_ctx=32768)
        res["load_s"] = round(time.time() - t0, 1)
        pre = m.pre
        c = m.cfg
        NQ, NKV, D, Di, NI = c.n_head, c.n_kv, c.head_dim, c.idx_dim, c.idx_heads
        L = m.attn_layers[0]
        torch.manual_seed(0)
        # fill layer L's caches with random keys / values (bf16) for the accuracy check
        S = m.S
        Kt = torch.randn(NKV, 1, S, D) * 2
        Vt = torch.randn(NKV, 1, S, D)
        ttnn.copy(ttnn.from_torch(Kt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev), m.kc[L])
        ttnn.copy(ttnn.from_torch(Vt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev), m.vc[L])
        Kt, Vt = Kt.bfloat16().float(), Vt.bfloat16().float()
        for mm in (m, pre):
            T = mm.T
            for pos in (1500, 3000, 12000, 30000):
                mm.pos, mm.tokens, mm.ple_state = pos, [198] * pos, None
                mm._inputs([198] * T)
                qt = (torch.randn(1, 1, NQ * T, D) * 2).bfloat16()
                qr = ttnn.from_torch(qt, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
                iq = ttnn.from_torch(torch.nn.functional.pad(torch.randn(1, 1, T * NI, Di), (0, 0, 0, (-T * NI) % 32)),
                                     dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
                sb = next(b for b in mm.buckets if b >= pos + T)
                # torch reference: dense causal attention for rows in the dense range (pos < 2,048), else only timing
                for va in ("soft", "ck", "sdpa"):
                    mm.qsa_att, mm.qsa_sb = va, sb
                    o = mm._attn_qsa(L, qr, iq)
                    sync()
                    ts = []
                    for _ in range(3):
                        t1 = time.perf_counter()
                        o = mm._attn_qsa(L, qr, iq)
                        sync()
                        ts.append((time.perf_counter() - t1) * 1000)
                    key = f"T{T}_pos{pos}_Sb{sb}_{va}"
                    res["eager_ms"][key] = round(sorted(ts)[1], 2)
                    if pos + T <= 2048:
                        got = ttnn.to_torch(o).float().reshape(T, NQ, D)
                        q = qt.float().reshape(T, NKV, NQ // NKV, D)
                        err = 0.0
                        for r in range(T):
                            vis = pos + r + 1
                            for h in range(NKV):
                                s = q[r, h] @ Kt[h, 0, :vis].T / math.sqrt(D)
                                want = torch.softmax(s, -1) @ Vt[h, 0, :vis]
                                g = got[r, h * (NQ // NKV):(h + 1) * (NQ // NKV)]
                                err = max(err, float((g - want).abs().max() / want.abs().max()))
                        res["acc"][key] = round(err, 5)
                    print(key, res["eager_ms"][key], res["acc"].get(key), flush=True)
                    save()
                m.qsa_att = pre.qsa_att = "soft"
        # choice: rel err <= 0.01 at both T, then the fastest at the largest bucket for T=23
        ok = [va for va in ("soft", "ck", "sdpa")
              if all(v <= 0.01 for k, v in res["acc"].items() if k.endswith("_" + va))]
        slow = lambda va: res["eager_ms"][f"T{pre.T}_pos30000_Sb{S}_{va}"]
        choice = min(ok, key=slow) if ok else "sdpa"
        res["choice"] = choice
        open("/work/logs/qsa_choice", "w").write(choice)
        m.qsa_att = pre.qsa_att = choice
        print("choice", choice, flush=True)
        # full traced flavours
        t0 = time.time()
        m.capture_all()
        res["capture_s"] = round(time.time() - t0, 1)
        res["traces"] = {"main": sorted(m.traces), "pre": sorted(pre.traces)}
        print("captured", res["capture_s"], res["traces"], flush=True)
        for nm, mm in (("main", m), ("pre", pre)):
            for name, (tid, _) in mm.traces.items():
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                ts = []
                for _ in range(5):
                    t1 = time.perf_counter()
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                    ts.append((time.perf_counter() - t1) * 1000)
                res["trace_ms"][f"{nm}_{name}"] = round(sorted(ts)[2], 2)
                print(nm, name, res["trace_ms"][f"{nm}_{name}"], flush=True)
        save()
    finally:
        ttnn.close_device(dev)
        save()


if __name__ == "__main__":
    main()
