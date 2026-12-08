"""Step 7 track K: time the expert programs (kmoe A / B) on random BFP4 weights, decode shapes T=1 / T=4, with timing
variants passed through Q4_MOE_DBG (DBG_SKIPW: no weight reads -> compute floor; DBG_MM2: 2x matmul work).
  tools/card_run.sh timeout 900 python -m tools.k_moe_bench
"""
import os, time, json
import torch
import ttnn
from tt_qwen4 import kmoe
from tt_qwen4.kmoe import Moe, H, F, NE

dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
torch.manual_seed(0)
TOT = NE + 1
gu = ttnn.from_torch(torch.randn(1, TOT, H, 2 * F) * 0.02, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
dn = ttnn.from_torch(torch.randn(1, TOT, F, H) * 0.02, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
res = []
for T in (1, 4):
    for dbg in ("", "DBG_STAIR4", "DBG_STAIR"):
        os.environ["Q4_MOE_DBG"] = dbg
        m = Moe(dev, picks_T=T)
        lg = torch.full((1, 1, 32, 288), -30.0)
        for r in range(T):
            lg[0, 0, r, torch.randperm(NE)[:8]] = torch.randn(8)
        lg[0, 0, :T, 256] = 0.0
        lgt = ttnn.from_torch(lg, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        ctl, nv = m.new_ctl(), m.new_nvalid()
        m.route_rows(lgt, ctl, nv)
        x = ttnn.from_torch(torch.randn(1, 1, 32, H) * (torch.arange(32) < T).float()[:, None], dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT, device=dev)
        y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, H]), ttnn.float32, ttnn.TILE_LAYOUT, dev,
                                           ttnn.DRAM_MEMORY_CONFIG)
        for parts in ("A",):
            for _ in range(5):
                m.experts(x, gu, dn, ctl, y, parts)
            ttnn.synchronize_device(dev)
            R = 20                                   # 20 calls per trace, trace replayed N times
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(R):
                m.experts(x, gu, dn, ctl, y, parts)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            N = 20
            t0 = time.perf_counter()
            for _ in range(N):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            us = (time.perf_counter() - t0) / (N * R) * 1e6
            ttnn.release_trace(dev, tid)
            r = {"T": T, "dbg": dbg or "base", "parts": parts, "us": round(us, 1)}
            print(json.dumps(r), flush=True); res.append(r)
json.dump(res, open(os.environ.get("K_OUT", "logs/k_moe_bench.json"), "w"))
ttnn.close_device(dev)
