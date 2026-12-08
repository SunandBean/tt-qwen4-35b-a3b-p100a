"""Fused GDN programs (ttnn.generic_op), from tt-qwen3.6-35b-a3b-p100a tt_qwen36/kgdn.py + tt_qwen36/q36/kgdn.py (same
author), at the Qwen4 = Qwen3.6 GDN shapes: 32 value heads (one per core), q/k head = h / 2, conv over 8192 channels,
ab = [alpha 32 | beta 32]; the only change is Qwen4's sigmoid output gate (kernels/gdn_core/compute.cpp).
  GdnConv36   E = hist3 + SH3 @ qkv, conv = silu(sum_k (UP_k @ E) * w_k)        (kernels/gdn_conv)
  GdnCore36   conv -> q/k L2 norms, decay, chunk solve, output, rms norm * w * sigmoid(z) = y, plus kn / U / gamma
              for the commit                                                       (kernels/gdn_core)
  GdnCommit36 S_n = exp(gamma_r) S0 + K^T (D[r,:]^T * U), r = n - 1                (kernels/gdn_commit)
"""
from __future__ import annotations

import math
import os
import struct

import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gdn_core")
NH = 32                     # GDN value heads (one per core)


def f2u(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class GdnCore:
    # CB index -> tiles (fp32 4 KB each unless the tensor says otherwise)
    CBS = {0: 4, 1: 4, 2: 4, 3: 1, 4: 1, 5: 16, 6: 4, 7: 4, 8: 4, 9: 4, 10: 1, 11: 4, 12: 4, 13: 1, 14: 1, 15: 1,
           16: 4, 17: 4, 18: 4, 19: 1, 20: 1, 21: 4, 22: 4, 23: 4, 24: 4, 25: 4, 26: 1, 27: 4, 28: 4, 29: 4}

    def __init__(self, dev, T: int, eps: float = 1e-6, eps_l2: float = 1e-6):
        self.dev, self.T = dev, T
        self.stage = 0                                   # ABG debug stage (see compute.cpp)
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(h % g.x, h // g.x) for h in range(NH)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.ct_args = [T, f2u(eps_l2), f2u(1 / math.sqrt(128)), f2u(1.0), f2u(1 / 128), f2u(eps)]
        c = torch.zeros(1, 1, 32, 128)
        c[0, 0, :, 0:32] = torch.tril(torch.ones(32, 32))
        c[0, 0, :, 32:64] = torch.tril(torch.ones(32, 32), -1)
        c[0, 0, :, 64:96] = 1.0
        c[0, 0, :, 96:128] = torch.eye(32)
        self.consts = ttnn.from_torch(c, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _cbs(self, fmt: dict):
        out = []
        for idx, n in self.CBS.items():
            dt = fmt.get(idx, ttnn.float32)
            page = 4096 if dt == ttnn.float32 else 2048
            out.append(ttnn.CBDescriptor(total_size=page * n, core_ranges=self.grid,
                                         format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt,
                                                                                     page_size=page)]))
        return out

    def __call__(self, conv, gcol, bcol, S0, z, nw, y, kn, U, ab=None, dt=None, a=None, gout=None):
        """ABG mode (ab given): alpha/beta/gamma are computed in the kernel from the ab projection [1,1,32,128] fp32 and
        the per-head dt/a values (lists of 48 floats); gamma column tiles go to gout [1,48,32,32] for the commit."""
        abg = ab is not None
        dummy = self.consts
        ins = [conv, gcol if not abg else dummy, bcol if not abg else dummy, S0, self.consts, z, nw,
               ab if abg else dummy]
        outs = [y, kn, U, gout if abg else kn]
        fmt = {0: conv.dtype, 1: conv.dtype, 2: conv.dtype, 5: S0.dtype, 7: z.dtype, 8: nw.dtype,
               16: y.dtype, 17: kn.dtype, 18: U.dtype}
        if not abg:
            fmt.update({3: gcol.dtype, 4: bcol.dtype})
        r_ct, w_ct = [], []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        r_ct.append(int(abg))
        for t in outs:
            w_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct.append(int(abg))
        r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, c in enumerate(self.cores):
            r_rt[c.x][c.y] = [h] + [t.buffer_address() for t in ins]
            w_rt[c.x][c.y] = [h] + [t.buffer_address() for t in outs]
            c_rt[c.x][c.y] = [h // 32, (48 + h) // 32, f2u(dt[h]), f2u(a[h])] if abg else [0, 0, 0, 0]
        cbs = self._cbs(fmt)
        if abg:
            extra = {30: (ttnn.bfloat16, 1), 31: (ttnn.float32, 4), 32: (ttnn.float32, 2), 33: (ttnn.float32, 1),
                     35: (ttnn.float32, 2), 36: (ttnn.float32, 1), 37: (ttnn.float32, 1)}
            for idx, (dtp, n) in extra.items():
                page = 4096 if dtp == ttnn.float32 else 2048
                cbs.append(ttnn.CBDescriptor(total_size=page * n, core_ranges=self.grid, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtp, page_size=page)]))
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        if abg:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for i in (31, 35, 36, 37):
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
            ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=f"{KDIR}/reader.cpp", core_ranges=self.grid,
                                  compile_time_args=r_ct, runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=f"{KDIR}/writer.cpp", core_ranges=self.grid,
                                  compile_time_args=w_ct, runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=f"{KDIR}/compute.cpp", core_ranges=self.grid,
                                  compile_time_args=self.ct_args + [int(abg), self.stage], runtime_args=c_rt, config=ccfg,
                                  defines=[("INP_FLOAT32", "1")]),     # fp32 softplus polynomial (ttnn sets it too)
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        return ttnn.generic_op(ins + outs, prog)

class GdnCommit:
    """the commit of the GDN state for an accepted prefix of n rows, one head per core (48 cores), exact fp32
    state update on the SFPU. Kernels: tt_qwen4/kernels/gdn_commit/*.cpp.
        c = GdnCommit(dev); c.write_sel(n)   (host, once per commit, shared by all layers)
        c(S, kn, U, gcol)                    (S updated in place)"""
    KD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gdn_commit")
    CBS = {0: 16, 1: 4, 2: 4, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1, 11: 1, 12: 4, 13: 4, 14: 2, 16: 2}
    EXACT = (0, 4, 6, 9, 11, 14)   # CBs read with copy_tile into fp32 dest; NOT matmul operands (they read as 0)

    def __init__(self, dev, debug: int = 0):
        self.dev = dev
        self.debug = debug
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(h % g.x, h // g.x) for h in range(NH)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.sel = ttnn.from_torch(torch.zeros(1, 1, 32, 64), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)

    @staticmethod
    def sel_host(n: int) -> torch.Tensor:
        t = torch.zeros(1, 1, 32, 64)
        t[0, 0, :, n - 1] = 1.0                 # SELROW: every row picks row r = n-1
        t[0, 0, :n, 32] = 1.0                   # mask column (column 0 of the second tile)
        return t

    def write_sel(self, n: int):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(self.sel_host(n), dtype=ttnn.float32,
                                                        layout=ttnn.TILE_LAYOUT), self.sel)

    def __call__(self, S, kn, U, gcol):
        ins = [S, kn, U, gcol, self.sel]
        r_ct = []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct = ttnn.TensorAccessorArgs(S).get_compile_time_args()
        r_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, c in enumerate(self.cores):
            r_rt[c.x][c.y] = [h] + [t.buffer_address() for t in ins]
            w_rt[c.x][c.y] = [h, S.buffer_address()]
        # CB 7 (hi) is bf16: packing gamma into it rounds to bf16, which a TF32 matmul then reads exactly (an FPU
        # datacopy of fp32 is NOT truncated to TF32, so it cannot make the hi part)
        fmt = lambda i: (ttnn.bfloat16, 2048) if i == 7 else (ttnn.float32, 4096)
        cbs = [ttnn.CBDescriptor(total_size=fmt(i)[1] * n, core_ranges=self.grid,
                                 format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt(i)[0],
                                                                             page_size=fmt(i)[1])])
               for i, n in self.CBS.items()]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in self.EXACT:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        ks = [ttnn.KernelDescriptor(kernel_source=f"{self.KD}/reader.cpp", core_ranges=self.grid,
                                    compile_time_args=r_ct, runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{self.KD}/writer.cpp", core_ranges=self.grid,
                                    compile_time_args=w_ct, runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{self.KD}/compute.cpp", core_ranges=self.grid,
                                    compile_time_args=[self.debug], runtime_args=[], config=ccfg)]
        return ttnn.generic_op(ins, ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))


class GdnConv:
    """GDN causal conv over the qkv projection, one program (channel tiles spread over the cores):
    E = hist3 + SH3 @ qkv, conv = silu(sum_k (UP_k @ E) * w_k). Kernels: tt_qwen4/kernels/gdn_conv/*.cpp.
        k = GdnConv(dev); k(qkv, hist3, [w0, w1, w2, w3], conv_out, E_out)"""
    KD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "gdn_conv")

    def __init__(self, dev, ncores: int = 80):
        self.dev = dev
        g = dev.compute_with_storage_grid_size()
        nt = 320
        per = -(-nt // ncores)
        self.work = [(j0, min(per, nt - j0)) for j0 in range(0, nt, per)]
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(len(self.work))]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        c = torch.zeros(1, 1, 32, 160)
        for r in range(29):
            c[0, 0, r + 3, r] = 1.0                          # SH3: E row r+3 <- qkv row r
        for k in range(4):
            for r in range(32 - k):
                c[0, 0, r, 32 * (k + 1) + r + k] = 1.0       # UP_k: row r <- E row r+k
        self.consts = ttnn.from_torch(c, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def __call__(self, qkv, hist, ws, conv, E):
        ins = [qkv, hist, self.consts] + list(ws)
        r_ct, w_ct = [], []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        for t in (conv, E):
            w_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (j0, n), cc in zip(self.work, self.cores):
            r_rt[cc.x][cc.y] = [j0, n] + [t.buffer_address() for t in ins]
            w_rt[cc.x][cc.y] = [j0, n, conv.buffer_address(), E.buffer_address()]
            c_rt[cc.x][cc.y] = [n]
        sizes = {0: 2, 1: 2, 2: 5, 3: 8, 4: 1, 5: 1, 6: 4, 7: 1, 16: 2, 17: 2}
        cbs = [ttnn.CBDescriptor(total_size=4096 * n, core_ranges=self.grid, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.float32, page_size=4096)]) for i, n in sizes.items()]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (1, 4, 6):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        ks = [ttnn.KernelDescriptor(kernel_source=f"{self.KD}/reader.cpp", core_ranges=self.grid,
                                    compile_time_args=r_ct, runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{self.KD}/writer.cpp", core_ranges=self.grid,
                                    compile_time_args=w_ct, runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{self.KD}/compute.cpp", core_ranges=self.grid,
                                    compile_time_args=[], runtime_args=c_rt, config=ccfg)]
        return ttnn.generic_op(ins + [conv, E], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))




def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])




KDIR36 = KDIR


class GdnCore36(GdnCore):
    def __init__(self, dev, T: int, eps: float = 1e-6, eps_l2: float = 1e-6):
        super().__init__(dev, T, eps, eps_l2)
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(h % g.x, h // g.x) for h in range(NH)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])

    def __call__(self, conv, S0, z, nw, y, kn, U, ab, dt, a, gout, z_off: int = 0, ab_off: int = 0):
        """ABG mode only: conv [1,1,32,8192], S0 [1,32,128,128], z [1,1,32,4096], nw [1,1,1|32,128], ab [1,1,32,64]
        (fp32 TILE); dt / a: 32 floats; outputs y [1,1,32,4096], kn / U [1,32,32,128], gout [1,32,32,32]."""
        dummy = self.consts
        ins = [conv, dummy, dummy, S0, self.consts, z, nw, ab]
        outs = [y, kn, U, gout]
        fmt = {0: conv.dtype, 1: conv.dtype, 2: conv.dtype, 5: S0.dtype, 7: z.dtype, 8: nw.dtype,
               16: y.dtype, 17: kn.dtype, 18: U.dtype}
        r_ct, w_ct = [], []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        r_ct.append(1)
        for t in outs:
            w_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct.append(1)
        r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, c in enumerate(self.cores):
            r_rt[c.x][c.y] = [h] + [t.buffer_address() for t in ins] + [z_off, ab_off]
            w_rt[c.x][c.y] = [h] + [t.buffer_address() for t in outs]
            c_rt[c.x][c.y] = [h // 32, (NH + h) // 32, f2u(dt[h]), f2u(a[h])]
        cbs = self._cbs(fmt)
        extra = {30: (ttnn.bfloat16, 1), 31: (ttnn.float32, 2), 32: (ttnn.float32, 2), 33: (ttnn.float32, 1),
                 35: (ttnn.float32, 2), 36: (ttnn.float32, 1), 37: (ttnn.float32, 1)}
        for idx, (dtp, n) in extra.items():
            page = 4096 if dtp == ttnn.float32 else 2048
            cbs.append(ttnn.CBDescriptor(total_size=page * n, core_ranges=self.grid, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtp, page_size=page)]))
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (31, 35, 36, 37):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=f"{KDIR36}/reader.cpp", core_ranges=self.grid,
                                  compile_time_args=r_ct, runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=f"{KDIR36}/writer.cpp", core_ranges=self.grid,
                                  compile_time_args=w_ct, runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
            ttnn.KernelDescriptor(kernel_source=f"{KDIR36}/compute.cpp", core_ranges=self.grid,
                                  compile_time_args=self.ct_args + [1, self.stage], runtime_args=c_rt, config=ccfg,
                                  defines=[("INP_FLOAT32", "1")]),
        ]
        return ttnn.generic_op(ins + outs, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


class GdnCommit36(GdnCommit):
    def __init__(self, dev, debug: int = 0):
        super().__init__(dev, debug)
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(h % g.x, h // g.x) for h in range(NH)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])


class GdnConv36(GdnConv):
    def __init__(self, dev, ncores: int = 64):
        super().__init__(dev, ncores)
        g = dev.compute_with_storage_grid_size()
        nt = 256                                               # 8192 channels
        per = -(-nt // ncores)
        self.work = [(j0, min(per, nt - j0)) for j0 in range(0, nt, per)]
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(len(self.work))]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])


def reference(conv, gam, beta, S0, z, nw, T, eps=1e-6, eps_l2=1e-6):
    """float64, Qwen4 = Qwen3.6 shapes, sigmoid output gate: conv [32,8192], gam/beta [32,32], S0 [32,128,128], z [32,4096], nw [128]"""
    import math
    d = torch.float64
    hd = conv.to(d).reshape(32, 64, 128).permute(1, 0, 2)
    q = hd[:16].repeat_interleave(2, 0)
    k = hd[16:32].repeat_interleave(2, 0)
    v = hd[32:64]
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + eps_l2) / math.sqrt(128)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + eps_l2)
    g = gam.to(d).T[:, :, None]
    b = beta.to(d).T[:, :, None]
    tril = torch.tril(torch.ones(32, 32, dtype=d))
    D = torch.exp((g - g.transpose(1, 2)) * tril) * tril
    A = (k @ k.transpose(1, 2)) * D * torch.tril(torch.ones(32, 32, dtype=d), -1) * b
    eG = torch.exp(g)
    S = S0.to(d)
    VB = (v - (k @ S) * eG) * b
    U = VB.clone()
    for _ in range(T - 1):
        U = VB - A @ U
    O = (q @ S) * eG + ((q @ k.transpose(1, 2)) * D) @ U
    O = O / torch.sqrt((O * O).mean(-1, keepdim=True) + eps) * nw.to(d)
    zz = z.to(d).reshape(32, 32, 128).permute(1, 0, 2)
    y = (O * torch.nn.functional.sigmoid(zz)).permute(1, 0, 2).reshape(32, 4096)
    return y, k, U


if __name__ == "__main__":       # tools/card_run.sh python3 -m tt_qwen4.kgdn [T]
    import sys
    import time
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    dev = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=64 * 1024 * 1024)
    try:
        torch.manual_seed(0)
        rows = torch.arange(32)[:, None] < T
        f = lambda t, shape: ttnn.from_torch(t.reshape(shape).float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                             device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        conv = torch.randn(32, 8192) * rows
        dtv = (torch.randn(32) * 0.5).tolist()
        av = (-torch.rand(32) * 2 - 0.1).tolist()
        abm = torch.zeros(32, 64)
        abm[:T] = torch.randn(T, 64)
        g_step = torch.nn.functional.softplus(abm[:, :32].double() + torch.tensor(dtv, dtype=torch.float64)) * \
            torch.tensor(av, dtype=torch.float64)
        gam = torch.cumsum(g_step, 0)
        beta = torch.sigmoid(abm[:, 32:].double())
        S0 = torch.randn(32, 128, 128) * 0.05
        z = torch.randn(32, 4096)
        nw = 1 + 0.1 * torch.randn(128)
        ts = [f(conv, (1, 1, 32, 8192)), f(S0, (1, 32, 128, 128)), f(z, (1, 1, 32, 4096)), f(nw, (1, 1, 1, 128))]
        y_t, kn_t, U_t = f(torch.zeros(32, 4096), (1, 1, 32, 4096)), f(torch.zeros(32, 32, 128), (1, 32, 32, 128)), \
            f(torch.zeros(32, 32, 128), (1, 32, 32, 128))
        gout = f(torch.zeros(32, 32, 32), (1, 32, 32, 32))
        ab_t = f(abm, (1, 1, 32, 64))
        k = GdnCore36(dev, T)
        k(*ts, y_t, kn_t, U_t, ab_t, dtv, av, gout)
        yr, kr, Ur = reference(conv, gam.float(), beta.float(), S0, z, nw, T)
        yd = ttnn.to_torch(y_t).reshape(32, 4096)
        Ud = ttnn.to_torch(U_t).reshape(32, 32, 128)
        kd = ttnn.to_torch(kn_t).reshape(32, 32, 128)
        gd = ttnn.to_torch(gout).double().reshape(32, 32, 32)[:, :, 0].T
        print(f"T={T}: y PCC {pcc(yd[:T], yr[:T]):.6f} rel {float((yd[:T].double() - yr[:T]).norm() / yr[:T].norm()):.2e}"
              f" | U PCC {pcc(Ud[:, :T], Ur[:, :T]):.6f} | kn PCC {pcc(kd[:, :T], kr[:, :T]):.6f}"
              f" | gamma max rel {float(((gd[:T] - gam[:T]).abs() / gam[:T].abs()).max()):.2e}", flush=True)
        kc = GdnCommit36(dev)
        for n in (1, T):
            S0c = torch.randn(32, 128, 128)
            S_dev = f(S0c, (1, 32, 128, 128))
            kc.write_sel(n)
            kc(S_dev, kn_t, U_t, gout)
            g = gam.double().T
            dcol = torch.exp(g[:, n - 1:n] - g) * (torch.arange(32) < n)
            ref = torch.exp(g[:, n - 1])[:, None, None] * S0c.double() + kd.double().transpose(1, 2) @ (Ud.double() * dcol[:, :, None])
            got = ttnn.to_torch(S_dev).double().reshape(32, 128, 128)
            print(f"commit n={n}: max rel err {float(((got - ref).abs() / ref.abs().clamp_min(1e-3)).max()):.2e} PCC {pcc(got, ref):.8f}",
                  flush=True)
        kv = GdnConv36(dev)
        qkv = torch.randn(32, 8192)
        qkv[T:] = 0
        hist = torch.zeros(32, 8192)
        hist[:3] = torch.randn(3, 8192).bfloat16().float()
        wts = [torch.randn(8192) * 0.3 for _ in range(4)]
        conv_o, E_o = f(torch.zeros(32, 8192), (1, 1, 32, 8192)), f(torch.zeros(32, 8192), (1, 1, 32, 8192))
        q_t, h_t, w_t = f(qkv, (1, 1, 32, 8192)), f(hist, (1, 1, 32, 8192)), [f(w, (1, 1, 1, 8192)) for w in wts]
        kv(q_t, h_t, w_t, conv_o, E_o)
        Eref = hist.double().clone()
        Eref[3:] += qkv.double()[:29]
        cref = torch.zeros(32, 8192, dtype=torch.float64)
        for kk in range(4):
            sh = torch.zeros(32, 8192, dtype=torch.float64)
            sh[:32 - kk] = Eref[kk:]
            cref += sh * wts[kk].double()
        cref = torch.nn.functional.silu(cref)
        cd = ttnn.to_torch(conv_o).double().reshape(32, 8192)
        print(f"conv: PCC {pcc(cd[:T], cref[:T]):.7f}", flush=True)

        def timed(fn, reps=10):
            fn()
            ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            for _ in range(reps):
                fn()
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            t0 = time.perf_counter()
            for _ in range(3):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            ttnn.release_trace(dev, tid)
            return (time.perf_counter() - t0) / (3 * reps) * 1e3
        print(f"core {timed(lambda: k(*ts, y_t, kn_t, U_t, ab_t, dtv, av, gout)):.3f} ms | "
              f"commit {timed(lambda: kc(S_dev, kn_t, U_t, gout)):.3f} ms | "
              f"conv {timed(lambda: kv(q_t, h_t, w_t, conv_o, E_o)):.3f} ms",
              flush=True)
    finally:
        ttnn.close_device(dev)
