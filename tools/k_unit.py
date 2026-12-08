"""Step 7 track K: a15k expert kernels (kmoe ak_* / bk_*) vs torch, and timing vs the bfp4 kernels.
Random int4 experts q in -7..7 (Bfp4_b, exact) + Bfp8_b scale/offset tensors, routing from route_rows on random
logits (the picks are read back for the reference). Modes: gate_up / down each a15k (k) or plain (the same q tensor
read as bfp4 weights).
  tools/card_run.sh timeout 1500 python -m tools.k_unit [--no-time] [--T 1,4]
"""
import argparse
import json
import time

import torch
import ttnn
from tt_qwen4.kmoe import Moe, H, F, NE

ap = argparse.ArgumentParser()
ap.add_argument("--T", default="1,4")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--modes", default="kk,kp,pk,pp")
ap.add_argument("--block", type=int, default=32, help="a15k block along K: 32 (a15k) or 64 (a15k64)")
ap.add_argument("--pack", action="store_true", help="block 64: down dc packed 2 experts per tile (fast.py layout)")
ap.add_argument("--dbg", default="", help="semicolon-separated Q4_MOE_DBG variants (timing; '-' = none)")
a = ap.parse_args()

dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
torch.manual_seed(0)
E = NE + 1
TL = ttnn.TILE_LAYOUT


def up(x, dt):
    return ttnn.from_torch(x, dtype=dt, layout=TL, device=dev)


def held(x, dt):                        # the values a host Bfp8_b tensor holds
    return ttnn.to_torch(ttnn.from_torch(x, dtype=dt, layout=TL)).float()


t0 = time.time()
qg = torch.randint(-7, 8, (1, E, H, 2 * F), dtype=torch.int8)
qd = torch.randint(-7, 8, (1, E, F, H), dtype=torch.int8)
gu = up(qg.float(), ttnn.bfloat4_b)
dn = up(qd.float(), ttnn.bfloat4_b)
B = a.block
RG, RD = H // B, F // B                 # d (and c) rows per expert: gate_up, down
dcg = torch.cat([0.002 * (1 + torch.rand(1, E, RG, 2 * F)), 0.003 * torch.randn(1, E, RG, 2 * F)], 2)
dcd = torch.cat([0.002 * (1 + torch.rand(1, E, RD, H)), 0.003 * torch.randn(1, E, RD, H)], 2)
dcg, dcd = held(dcg, ttnn.bfloat8_b), held(dcd, ttnn.bfloat8_b)
gu_dc, dn_dc = up(dcg, ttnn.bfloat8_b), up(dcd, ttnn.bfloat8_b)
if a.pack:
    from tt_qwen4.kmoe import pack_down_dc
    ttnn.deallocate(dn_dc)
    dn_dc = up(pack_down_dc(dcd), ttnn.bfloat8_b)
    assert torch.equal(held(pack_down_dc(dcd), ttnn.bfloat8_b), pack_down_dc(dcd)), "packing changed Bfp8_b values"
print(f"weights up {time.time() - t0:.0f} s", flush=True)


def wmat(kind, e, k):                   # [K, N] float64 as the card's kernels see it
    if kind == "g":
        q = qg[0, e].double()
        if not k:
            return q
        d, c = dcg[0, e, :RG].double(), dcg[0, e, RG:].double()
    else:
        q = qd[0, e].double()
        if not k:
            return q
        d, c = dcd[0, e, :RD].double(), dcd[0, e, RD:].double()
    return q * d.repeat_interleave(B, 0) + c.repeat_interleave(B, 0)


res = []
import os
for T, dbg in [(int(v), d) for v in a.T.split(",") for d in (a.dbg.split(";") if a.dbg else ["0"])]:
    os.environ["Q4_MOE_DBG"] = "" if dbg == "0" else dbg
    m = Moe(dev, picks_T=T) if T <= 4 else Moe(dev, nc_a=64, nq=4, chunk=32, kc=16, picks_T=T)   # as fast.py
    torch.manual_seed(100 + T)
    lg = torch.full((1, 1, 32, 288), -30.0)
    for r in range(T):
        lg[0, 0, r, torch.randperm(NE)[:8]] = torch.randn(8)
    lg[0, 0, :T, 256] = torch.randn(T)
    lgt = up(lg, ttnn.float32)
    ctl, nv = m.new_ctl(), m.new_nvalid()
    m.route_rows(lgt, ctl, nv)
    picks = ttnn.to_torch(ctl).reshape(32, 32).to(torch.int32)
    xh = torch.zeros(1, 1, 32, H)
    xh[0, 0, :T] = torch.randn(T, H) * 0.1
    xh = xh.bfloat16().float()
    x = up(xh, ttnn.bfloat16)
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, H]), ttnn.float32, TL, dev, ttnn.DRAM_MEMORY_CONFIG)
    for mode in a.modes.split(","):
        kg, kd = mode[0] == "k", mode[1] == "k"
        kw = dict(gu_dc=gu_dc if kg else None, dn_dc=dn_dc if kd else None)
        m.experts(x, gu, dn, ctl, y, **kw)
        yc = ttnn.to_torch(y).reshape(32, H)[:T].double()
        yr = torch.zeros(T, H, dtype=torch.float64)
        for r in range(T):
            for i in range(9):
                e = int(picks[r, 2 * i])
                if e < 0 or e > NE:
                    continue
                wgt = float(picks[r, 2 * i + 1:2 * i + 2].view(torch.float32))
                Wgu = wmat("g", e, kg)
                hv = xh[0, 0, r].double() @ Wgu
                hh = torch.nn.functional.silu(hv[:F]) * hv[F:] * wgt
                yr[r] += hh.bfloat16().double() @ wmat("d", e, kd)
        rel = [float((yc[r] - yr[r]).norm() / yr[r].norm()) for r in range(T)]
        rec = {"T": T, "block": B, "pack": a.pack, "dbg": dbg, "mode": mode, "rel_max": max(rel), "rel": [round(v, 5) for v in rel]}
        if not a.no_time:
            for _ in range(3):
                m.experts(x, gu, dn, ctl, y, **kw)
            ttnn.synchronize_device(dev)
            R = 20
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(R):
                m.experts(x, gu, dn, ctl, y, **kw)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            N = 20
            t1 = time.perf_counter()
            for _ in range(N):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            rec["us"] = round((time.perf_counter() - t1) / (N * R) * 1e6, 1)
            ttnn.release_trace(dev, tid)
        print(json.dumps(rec), flush=True)
        res.append(rec)
json.dump(res, open("logs/k_unit.json", "w"))
ttnn.close_device(dev)
