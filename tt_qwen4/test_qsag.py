"""Unit test of the QSA gather (tt_qwen4/kqsa.py, kernels/qsag/gather.cpp) on the card, no model weights.

Random bf16 K / V caches [2,1,S,256], random block selections (512 complete blocks per row, one row with more than
CAP - 1 to check the cap, a dense row set at small positions), T = 23 rows at a position past the budget. Checks:
  1. the packed K / V rows < n of every user equal the torch model bit for bit;
  2. paged SDPA over the packed cache (cur_pos = n - 1) vs float32 torch attention over the selected keys (PCC, max
     abs err), and vs the same torch attention over a WRONG selection (to show the check would catch a mix-up);
  3. ms per gather and per SDPA call (median of 20, synchronized).
  tools/card_run.sh python -m tt_qwen4.test_qsag [--S 32768 131072] [--pos 30000 ...]
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, nargs="+", default=[32768, 131072])
    ap.add_argument("--pos", type=int, nargs="+", default=[0], help="0: S - 40 (rows near the end)")
    ap.add_argument("--T", type=int, default=23)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--out", default="logs/test_qsag.jsonl")
    a = ap.parse_args()
    import ttnn
    from .kqsa import QsaGather, gather_rows, packed_attention, reference, select_reference
    from .model import DRAM, RM, TILE

    T, NKV, D, NQ = a.T, 2, 256, 16
    k = a.budget // 4
    SG = gather_rows(a.budget)
    cap = SG // 4
    dev = ttnn.open_device(device_id=0, l1_small_size=32768)
    up = lambda t, dt=ttnn.bfloat16, lay=TILE: ttnn.from_torch(t, dtype=dt, layout=lay, device=dev, memory_config=DRAM)
    g = torch.Generator().manual_seed(7)
    res = []
    try:
        for S in a.S:
            kc_t = torch.randn(NKV, 1, S, D, generator=g).bfloat16()
            vc_t = torch.randn(NKV, 1, S, D, generator=g).bfloat16()
            kc, vc = up(kc_t), up(vc_t)
            NU = 2 * 23
            kg = up(torch.zeros(NU, 1, SG, D))
            vg = up(torch.zeros(NU, 1, SG, D))
            gk = QsaGather(dev, T, NKV, D, S, SG)
            npg = SG // 32
            ptab = up(torch.stack([torch.arange(npg, dtype=torch.int32) + u * npg for u in range(NKV * T)]),
                      ttnn.int32, RM)
            cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8, 8), exp_approx_mode=False,
                                         q_chunk_size=0, k_chunk_size=128)
            ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                  fp32_dest_acc_en=True, packer_l1_acc=True)
            for pos in a.pos:
                pos = pos or S - T - 17
                nb = S // 4
                sel = torch.zeros(32, nb)
                qc = torch.zeros(32, 32)
                for r in range(32):
                    vis = min(pos + r + 1, S) if r < T else 1
                    cb = vis // 4
                    qc[r, 0], qc[r, 1], qc[r, 2] = vis, cb * 4, cb
                    if r >= T:
                        continue
                    if cb <= k:
                        sel[r, :cb] = 1
                    else:
                        n_r = cap + 40 if r == 1 else k                     # row 1: more than the cap
                        sel[r, torch.randperm(cb, generator=g)[:n_r]] = 1
                ref_k, ns = reference(sel, qc, kc_t[:, 0].float(), T, SG)
                ref_v, _ = reference(sel, qc, vc_t[:, 0].float(), T, SG)
                sel_d = up(sel.bfloat16().reshape(1, 1, 32, nb), ttnn.bfloat16, RM)
                qc_d = up(qc.reshape(1, 1, 32, 32), ttnn.float32, RM)
                gk(sel_d, qc_d, kc, vc, kg, vg)
                kg_t = ttnn.to_torch(kg).float()[:, 0]
                vg_t = ttnn.to_torch(vg).float()[:, 0]
                bad = 0
                for u in range(NKV * T):
                    n = ns[u]
                    bad += int((kg_t[u, :n] != ref_k[u, :n]).any()) + int((vg_t[u, :n] != ref_v[u, :n]).any())
                # attention over the packed cache vs float32 torch over the selected keys
                q_t = torch.randn(1, NKV * T, NQ // NKV, D, generator=g).bfloat16()
                cur = up(torch.tensor([n - 1 for n in ns], dtype=torch.int32), ttnn.int32, RM)
                kp = ttnn.reshape(kg, [NU * npg, 1, 32, D])
                vp = ttnn.reshape(vg, [NU * npg, 1, 32, D])
                run_sdpa = lambda: ttnn.transformer.paged_scaled_dot_product_attention_decode(
                    up(q_t), kp, vp, ptab, cur_pos_tensor=cur, scale=1.0 / math.sqrt(D), program_config=cfg,
                    compute_kernel_config=ck, memory_config=DRAM)
                o = ttnn.to_torch(run_sdpa()).float()[0, : NKV * T, : NQ // NKV]
                o_ref, o_wrong = torch.zeros_like(o), torch.zeros_like(o)
                for u in range(NKV * T):
                    n = ns[u]
                    for dst, kk, vv in ((o_ref, ref_k[u, :n], ref_v[u, :n]),
                                        (o_wrong, ref_k[u, :n].roll(4, 0)[:-4], ref_v[u, :n][4:])):
                        p = torch.softmax(q_t[0, u].float() @ kk.T / math.sqrt(D), -1)
                        dst[u] = p @ vv
                ncol = torch.zeros(1, 1, 32, 1)
                ncol[0, 0, :T, 0] = torch.tensor(ns[::NKV], dtype=torch.float32)
                n_d, iota = up(ncol, ttnn.float32), up(torch.arange(SG, dtype=torch.float32).reshape(1, 1, 1, SG),
                                                       ttnn.float32)
                qr = up(q_t.reshape(1, 1, NQ * T, D), ttnn.bfloat16, RM)
                run_pk = lambda: packed_attention(qr, kg, vg, n_d, iota, ck, NKV, T, 1.0 / math.sqrt(D))
                o2 = ttnn.to_torch(run_pk()).float().reshape(NKV * T, NQ // NKV, D)
                ttnn.synchronize_device(dev)
                tp = []
                for _ in range(20):
                    t0 = time.perf_counter()
                    run_pk()
                    ttnn.synchronize_device(dev)
                    tp.append(time.perf_counter() - t0)
                ts, tq = [], []
                for _ in range(20):
                    t0 = time.perf_counter()
                    gk(sel_d, qc_d, kc, vc, kg, vg)
                    ttnn.synchronize_device(dev)
                    t1 = time.perf_counter()
                    run_sdpa()
                    ttnn.synchronize_device(dev)
                    ts.append(t1 - t0)
                    tq.append(time.perf_counter() - t1)
                # round 2: selection inside the kernel from block scores (ties + zeros, and distinct values)
                sel_res = {}
                for kind in ("ties", "distinct"):
                    if kind == "ties":
                        sc = (torch.rand(32, nb, generator=g) * 8).floor() / 8 * (torch.rand(32, nb, generator=g) > 0.2)
                    else:
                        sc = torch.rand(32, nb, generator=g)
                    sc = sc.float()
                    sel2 = select_reference(sc, qc, k)
                    rk2, ns2 = reference(sel2, qc, kc_t[:, 0].float(), T, SG)
                    sc_d = up(sc.reshape(1, 1, 32, nb), ttnn.float32, RM)
                    gk(sc_d, qc_d, kc, vc, kg, vg, K=k)
                    kg2 = ttnn.to_torch(kg).float()[:, 0]
                    bad2 = sum(int((kg2[u, :ns2[u]] != rk2[u, :ns2[u]]).any()) for u in range(NKV * T))
                    ttnn.synchronize_device(dev)
                    tsl = []
                    for _ in range(10):
                        t0 = time.perf_counter()
                        gk(sc_d, qc_d, kc, vc, kg, vg, K=k)
                        ttnn.synchronize_device(dev)
                        tsl.append(time.perf_counter() - t0)
                    sel_res[kind] = {"users_mismatch": bad2, "select_gather_ms": round(1000 * sorted(tsl)[5], 3)}
                r = {"S": S, "pos": pos, "T": T, "select": sel_res, "n_min": min(ns), "n_max": max(ns), "users_mismatch": bad,
                     "sdpa_pcc": pcc(o, o_ref), "sdpa_max_abs": float((o - o_ref).abs().max()),
                     "wrong_selection_pcc": pcc(o, o_wrong),
                     "packed_pcc": pcc(o2, o_ref), "packed_max_abs": float((o2 - o_ref).abs().max()),
                     "gather_ms": 1000 * sorted(ts)[10], "sdpa_ms": 1000 * sorted(tq)[10],
                     "packed_ms": 1000 * sorted(tp)[10]}
                print(json.dumps(r), flush=True)
                res.append(r)
            del kc, vc
    finally:
        ttnn.close_device(dev)
        with open(a.out, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
