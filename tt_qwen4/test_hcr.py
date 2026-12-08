"""Unit test of the fused HC read (khc.HcRead) vs the ttnn ops path (fast.Qwen4Fast.hc_read, C2b fold+bsum) and a
torch fp32 reference on the same card weight values. Qwen4 shapes: H 2048, rank 256, 4 branches, T = 1, 4, 23.
  tools/card_run.sh timeout 900 python3 -m tt_qwen4.test_hcr [--real 3] [--out logs/test_hcr.json]
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import ttnn

from .khc import HcRead
from .profile_fast import timed

HC, H, LR = 4, 2048, 256
TILE, DRAM = ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG
EPS = 1e-6


def pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten().double(), b.flatten().double()]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", type=int, default=-1, help="layer of the converted weights (attn HC); -1 = random")
    ap.add_argument("--weights", default="/models/q4-p100a-w")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out", default="logs/test_hcr.json")
    ap.add_argument("--bench", action="store_true", help="only the timing breakdown (launch cost, skip read / math, "
                                                         "P1 splits)")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
    res = {"real": a.real, "cases": []}
    try:
        g = dev.compute_with_storage_grid_size()
        print("grid", g.x, g.y, flush=True)
        ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, packer_l1_acc=True)
        up_ = lambda t, dt=ttnn.float32: ttnn.from_torch(t.contiguous(), dtype=dt, layout=TILE, device=dev,
                                                         memory_config=DRAM)
        back = lambda t: ttnn.to_torch(t).float()
        if a.real >= 0:
            from .weights import ConvertedSource
            src = ConvertedSource(a.weights)
            p = f"layers.{a.real}.attn_hyper_connection."
            dn = back(src.dense_tile(p + "input_mix_weight_down.weight")).reshape(HC, H, LR)
            upw = back(src.dense_tile(p + "input_mix_weight_up.weight")).reshape(LR, HC, H).permute(1, 0, 2)
            wn = (1.0 + src.t(p + "hc_norm.weight")).reshape(HC, H) / HC
            inj = src.t(p + "block_inject_weight.weight").T.reshape(HC, H, HC)
        else:
            dn = torch.randn(HC, H, LR) * 0.02
            upw = torch.randn(HC, LR, H) * 0.05
            wn = (1.0 + 0.2 * torch.randn(HC, H)) / HC
            inj = torch.randn(HC, H, HC) * 0.02
        # card weight values (BFP8 rounding of down / up as on the card; inject bf16)
        dn = back(up_(dn[None], ttnn.bfloat8_b))[0]
        up_d = up_(upw[None], ttnn.bfloat8_b)
        upw = back(up_d)[0]
        inj = inj.to(torch.bfloat16).float()
        down = torch.zeros(HC, H, LR + 32)
        down[..., :LR] = dn
        down[..., LR: LR + HC] = inj
        # ops path weights (fast.py fold layout)
        w_norm = up_(wn.reshape(1, HC, 1, H))
        w_down = up_(down[None], ttnn.bfloat16)
        # fused weights
        dnw_h, wfull_h = HcRead.weights(down, wn)
        dnw, wfull = up_(dnw_h, ttnn.bfloat16), up_(wfull_h)
        kr = HcRead(dev, DN=(LR + 32) // 32, H=H, LR=LR)
        kr8 = HcRead(dev, DN=LR // 32, H=H, LR=LR)
        dnw8 = up_(dnw_h[..., :LR].contiguous(), ttnn.bfloat16)

        mm = lambda x, w: ttnn.matmul(x, w, dtype=ttnn.float32, compute_kernel_config=ck)
        b16 = lambda x: ttnn.typecast(x, ttnn.bfloat16)

        def bsum(t):
            W = t.shape[-1]
            s = [ttnn.slice(t, [0, b, 0, 0], [1, b + 1, 32, W]) for b in range(HC)]
            return ttnn.add(ttnn.add(s[0], s[1]), ttnn.add(s[2], s[3]))

        def ops(R):
            Rn = ttnn.multiply(ttnn.rms_norm(R, epsilon=EPS, compute_kernel_config=ck), w_norm)
            d = bsum(mm(b16(Rn), w_down))
            lo = ttnn.silu(ttnn.slice(d, [0, 0, 0, 0], [1, 1, 32, LR]))
            gg = ttnn.sigmoid(mm(b16(ttnn.repeat(lo, ttnn.Shape([1, HC, 1, 1]))), up_d))
            cc = ttnn.slice(d, [0, 0, 0, LR], [1, 1, 32, LR + 32])
            return bsum(ttnn.multiply(gg, Rn)), cc

        def ref(R, dnv):
            """fp32 on the given (folded) down values: Rn = R/rms * w; d = sum_b Rn_b @ down_b ..."""
            inv = 1.0 / torch.sqrt((R * R).mean(-1, keepdim=True) + EPS)            # [4,32,1]
            d = ((R * inv) @ dnv).sum(0)                                            # dnv already holds w
            lo = torch.nn.functional.silu(d[:, :LR])
            gg = torch.sigmoid(lo @ upw)                                            # [4,32,H]
            return (gg * R * inv * wn[:, None, :]).sum(0), d[:, LR: LR + 32]

        # HC write (khc.HcWrite) vs torch: out_b = mask * (R_b + y * 2 sigmoid(c[:, b]))
        from .khc import HcWrite
        for T in (1, 4, 23):
            R = torch.randn(1, HC, 32, H) * 3
            y = torch.randn(1, 1, 32, H)
            cw = torch.randn(1, 1, 32, 32)
            hw = HcWrite(dev, T, H)
            Rd, yd, cd = up_(R), up_(y), up_(cw)
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, HC, 32, H]), ttnn.float32, TILE, dev, DRAM)
            hw(Rd, yd, cd, out)
            ref_w = (R + y * 2 * torch.sigmoid(cw[0, 0, :, :HC]).T[None, :, :, None]) * (torch.arange(32) < T)[:, None]
            o = back(out)
            hc = {"hcw_T": T, "hcw_maxabs": float((o - ref_w).abs().max()), "hcw_absmax": float(ref_w.abs().max())}
            if T == 1:
                hc["us_hcw"] = round(timed(dev, lambda: hw(Rd, yd, cd, out), reps=a.reps) * 1000, 1)
            print(json.dumps(hc), flush=True)
            res.setdefault("hcw", []).append(hc)
        if a.bench:
            R = torch.randn(HC, 32, H)
            Rd = up_(R[None])
            us = lambda fn: round(timed(dev, fn, reps=a.reps) * 1000, 1)
            b = {"empty64": us(lambda: kr.empty(64)), "empty9": us(lambda: kr.empty(9)),
                 "ops": us(lambda: ops(Rd))}
            for dbg in [(), ("SKIP_READ",), ("SKIP_MATH",), ("SKIP_READ", "SKIP_MATH")]:
                k = HcRead(dev, DN=9, H=H, LR=LR, dbg=dbg)
                x, cc = k(Rd, dnw, up_d, wfull)
                nm = "+".join(dbg) or "normal"
                b[nm] = {"all": us(lambda: k(Rd, dnw, up_d, wfull)), "p1": us(lambda: k._p1(Rd, dnw)),
                         "p2": us(lambda: k._p2(cc)), "p3": us(lambda: k._p3(Rd, up_d, wfull, x))}
                print(nm, b[nm], flush=True)
            for KS, NGC, CH, l1 in [(4, 1, 4, True), (4, 1, 4, False), (8, 1, 4, True), (16, 1, 4, True),
                                    (2, 1, 8, True), (4, 3, 4, True), (8, 3, 4, True)]:
                k = HcRead(dev, DN=9, H=H, LR=LR, KS=KS, NGC=NGC, CH=CH, l1=l1)
                x, cc = k(Rd, dnw, up_d, wfull)
                xr = back(x)[0, 0]
                nm = f"KS{KS}_NGC{NGC}_CH{CH}_{'L1' if l1 else 'DRAM'}"
                b[nm] = {"all": us(lambda: k(Rd, dnw, up_d, wfull)), "p1": us(lambda: k._p1(Rd, dnw)),
                         "p2": us(lambda: k._p2(cc)), "x_pcc_vs_default": pcc(xr, back(kr(Rd, dnw, up_d, wfull)[0])[0, 0])}
                print(nm, b[nm], flush=True)
            res["bench"] = b
            print("bench", b["empty64"], b["empty9"], b["ops"], flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
            return
        for T in (1, 4, 23):
            R = torch.randn(HC, 32, H) * (1.0 + 3.0 * torch.rand(HC, 1, H))         # uneven column scales
            R[:, :, :8] *= 20.0                                                     # a few large channels
            R[:, T:] = 0.0                                                          # hc_write keeps rows < T
            Rd = up_(R[None])
            x_r, cc_r = ref(R, down * wn[:, :, None])
            x_o, cc_o = (back(t)[0, 0] for t in ops(Rd))
            xf, ccf = kr(Rd, dnw, up_d, wfull)
            x_f, cc_f = back(xf)[0, 0], back(ccf)[0, 0]
            x8, _ = kr8(Rd, dnw8, up_d, wfull)
            x_8 = back(x8)[0, 0]
            # the no-inject variant: same math, reference on the first LR columns
            x_r8, _ = ref(R, (down * wn[:, :, None])[..., :LR])
            row = slice(0, T)
            c = {"T": T,
                 "x_pcc_fused": pcc(x_f[row], x_r[row]), "x_pcc_ops": pcc(x_o[row], x_r[row]),
                 "x_maxabs_fused": float((x_f[row] - x_r[row]).abs().max()),
                 "x_maxabs_ops": float((x_o[row] - x_r[row]).abs().max()),
                 "x_absmax_ref": float(x_r[row].abs().max()),
                 "x_pcc_fused_vs_ops": pcc(x_f[row], x_o[row]),
                 "cc_pcc_fused": pcc(cc_f[row, :HC], cc_r[row, :HC]), "cc_pcc_ops": pcc(cc_o[row, :HC], cc_r[row, :HC]),
                 "cc_maxabs_fused": float((cc_f[row, :HC] - cc_r[row, :HC]).abs().max()),
                 "cc_maxabs_ops": float((cc_o[row, :HC] - cc_r[row, :HC]).abs().max()),
                 "x_pcc_fused_noinj": pcc(x_8[row], x_r8[row]),
                 "pad_rows_fused_absmax": float(x_f[T:].abs().max()) if T < 32 else 0.0}
            if T == 1:
                c["us_ops"] = timed(dev, lambda: ops(Rd), reps=a.reps) * 1000
                c["us_fused"] = timed(dev, lambda: kr(Rd, dnw, up_d, wfull), reps=a.reps) * 1000
                c["us_fused_noinj"] = timed(dev, lambda: kr8(Rd, dnw8, up_d, wfull), reps=a.reps) * 1000
                c["us_p1"] = timed(dev, lambda: kr._p1(Rd, dnw), reps=a.reps) * 1000
                c["us_p2"] = timed(dev, lambda: kr._p2(ccf), reps=a.reps) * 1000
                c["us_p3"] = timed(dev, lambda: kr._p3(Rd, up_d, wfull, xf), reps=a.reps) * 1000
            print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()}), flush=True)
            res["cases"].append(c)
    finally:
        ttnn.close_device(dev)
    res["time"] = time.strftime("%Y-%m-%d %H:%M")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
