"""Op-level device times of the hyper-connection read / write at Qwen4 widths (random tensors, no model), traced.
  tools/card_run.sh python3 -m tt_qwen4.bench_hc
"""
from __future__ import annotations

import torch
import ttnn

from .profile_fast import timed

HC, H, LR = 4, 2048, 256
TILE, RM, DRAM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG


def main():
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
    try:
        ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, packer_l1_acc=True)
        up = lambda t, dt=ttnn.float32: ttnn.from_torch(t, dtype=dt, layout=TILE, device=dev, memory_config=DRAM)
        R = up(torch.randn(1, HC, 32, H))
        nw = up(torch.rand(1, HC, 1, H))
        dn4, up4 = up(torch.randn(1, HC, H, LR) * 0.02, ttnn.bfloat8_b), up(torch.randn(1, HC, LR, H) * 0.02, ttnn.bfloat8_b)
        dnf, upf = up(torch.randn(1, 1, HC * H, LR) * 0.02, ttnn.bfloat8_b), up(torch.randn(1, 1, LR, HC * H) * 0.02,
                                                                               ttnn.bfloat8_b)
        inj4, injf = up(torch.randn(1, HC, H, 32) * 0.02, ttnn.bfloat16), up(torch.randn(1, 1, HC * H, 32) * 0.02,
                                                                            ttnn.bfloat16)
        mm = lambda a, b: ttnn.matmul(a, b, dtype=ttnn.float32, compute_kernel_config=ck)
        b16 = lambda a: ttnn.typecast(a, ttnn.bfloat16)
        Rn = ttnn.multiply(ttnn.rms_norm(R, epsilon=1e-6, compute_kernel_config=ck), nw)
        Rn16 = b16(Rn)
        lo = ttnn.silu(ttnn.sum(mm(Rn16, dn4), dim=1, keepdim=True))
        lo4 = b16(ttnn.repeat(lo, ttnn.Shape([1, HC, 1, 1])))
        g = ttnn.sigmoid(mm(lo4, up4))
        Rflat = b16(ttnn.reshape(ttnn.permute(Rn, (0, 2, 1, 3)), [1, 1, 32, HC * H]))
        lo16 = b16(lo)
        y = up(torch.randn(1, 1, 32, H))
        ops = {
            "rms_norm [1,4,32,2048]": lambda: ttnn.rms_norm(R, epsilon=1e-6, compute_kernel_config=ck),
            "multiply by norm weight": lambda: ttnn.multiply(Rn, nw),
            "typecast fp32->bf16 [1,4,32,2048]": lambda: b16(Rn),
            "matmul batched down [4x 32x2048 @ 2048x256]": lambda: mm(Rn16, dn4),
            "sum dim1 [1,4,32,256]": lambda: ttnn.sum(mm(Rn16, dn4), dim=1, keepdim=True),
            "repeat lo x4": lambda: ttnn.repeat(lo, ttnn.Shape([1, HC, 1, 1])),
            "matmul batched up [4x 32x256 @ 256x2048]": lambda: mm(lo4, up4),
            "sigmoid [1,4,32,2048]": lambda: ttnn.sigmoid(g),
            "multiply g*Rn": lambda: ttnn.multiply(g, Rn),
            "sum dim1 [1,4,32,2048]": lambda: ttnn.sum(Rn, dim=1, keepdim=True),
            "slices+adds over branches [1,4,32,2048]": lambda: ttnn.add(
                ttnn.add(ttnn.slice(Rn, [0, 0, 0, 0], [1, 1, 32, H]), ttnn.slice(Rn, [0, 1, 0, 0], [1, 2, 32, H])),
                ttnn.add(ttnn.slice(Rn, [0, 2, 0, 0], [1, 3, 32, H]), ttnn.slice(Rn, [0, 3, 0, 0], [1, 4, 32, H]))),
            "permute(0,2,1,3)+reshape -> [1,1,32,8192]": lambda: ttnn.reshape(ttnn.permute(Rn, (0, 2, 1, 3)),
                                                                             [1, 1, 32, HC * H]),
            "matmul flat down [32x8192 @ 8192x256]": lambda: mm(Rflat, dnf),
            "matmul flat up [32x256 @ 256x8192]": lambda: mm(lo16, upf),
            "reshape+permute back [1,1,32,8192]->[1,4,32,2048]": lambda: ttnn.permute(
                ttnn.reshape(mm(lo16, upf), [1, 32, HC, H]), (0, 2, 1, 3)),
            "matmul batched inj + sum": lambda: ttnn.sum(mm(Rn16, inj4), dim=1, keepdim=True),
            "matmul flat inj [32x8192 @ 8192x32]": lambda: mm(Rflat, injf),
            "repeat y x4 (HC write op path)": lambda: ttnn.repeat(y, ttnn.Shape([1, HC, 1, 1])),
        }
        gr = dev.compute_with_storage_grid_size()

        def cfg(kt, nt_total, pn, kb=8):
            cores = nt_total // pn
            gx = min(gr.x, cores)
            return ttnn.MatmulMultiCoreReuseProgramConfig(compute_with_storage_grid_size=(gx, -(-cores // gx)),
                                                          in0_block_w=kb, out_subblock_h=1, out_subblock_w=1,
                                                          per_core_M=1, per_core_N=pn)
        dninj = up(torch.randn(1, HC, H, LR + 32) * 0.02, ttnn.bfloat16)
        dn16 = up(torch.randn(1, HC, H, LR) * 0.02, ttnn.bfloat16)
        ops["down+inj bf16 default cfg"] = lambda: mm(Rn16, dninj)
        ops["down bf16 default cfg"] = lambda: mm(Rn16, dn16)
        tr = lambda t: ttnn.transpose(t, -2, -1)
        dnT = up(torch.randn(1, HC, LR + 32, H) * 0.02, ttnn.bfloat16)
        RnT = tr(Rn16)
        ops["transpose Rn [1,4,32,2048] -> [1,4,2048,32]"] = lambda: tr(Rn16)
        ops["down^T matmul [4x 288x2048 @ 2048x32]"] = lambda: mm(dnT, RnT)
        ops["slices+adds small [1,4,32,288]"] = lambda: (lambda d: ttnn.add(
            ttnn.add(ttnn.slice(d, [0, 0, 0, 0], [1, 1, 32, 288]), ttnn.slice(d, [0, 1, 0, 0], [1, 2, 32, 288])),
            ttnn.add(ttnn.slice(d, [0, 2, 0, 0], [1, 3, 32, 288]), ttnn.slice(d, [0, 3, 0, 0], [1, 4, 32, 288]))))(
            mm(Rn16, dninj))
        for name, fn in ops.items():
            if "cfg" in name or "^T" in name or "transpose" in name or "small" in name or "batched down" in name:
                print(f"{name:52s} {timed(dev, fn, reps=50) * 1000:8.1f} us", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
