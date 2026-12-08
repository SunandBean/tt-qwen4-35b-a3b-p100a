"""hyper-connection write as one tt-metal program (H/32 cores, one column tile each, all 4 branches):
    out_b = mask * (R_b + y * 2 sigmoid(c[:, b]))
Replaces sigmoid, multiply, permute, slice, repeat, multiply, add, where (+ the copy into self.R) of
the HC write. R and the increment are added on the SFPU from fp32 dest (exact residual add).
From tt-qwen3.8-flash-next-p100a tt_qwen38/khc.py (same author); the width (80 tiles there, 64 here) is now the NT
define. Kernels: kernels/hcw/*.cpp. Track E: the cores form one or two rectangles and get the addresses as common
runtime args (each core takes its column from its logical coordinates); same math as before.
"""
from __future__ import annotations

import os
import struct

import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "hcw")
PAGE = {ttnn.float32: 4096, ttnn.bfloat16: 2048}


def _cb(idx, dt, n, grid):
    return ttnn.CBDescriptor(total_size=PAGE[dt] * n, core_ranges=grid,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt,
                                                                         page_size=PAGE[dt])])


class HcWrite:
    def __init__(self, dev, T: int, H: int = 2048):
        self.dev, self.nt = dev, H // 32
        g = dev.compute_with_storage_grid_size()
        self.gx = g.x
        full, rest = divmod(self.nt, g.x)                   # cores 0..NT-1 row-major: at most two rectangles
        rs = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, full - 1))] if full else []
        if rest:
            rs.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rest - 1, full)))
        self.grid = ttnn.CoreRangeSet(rs)
        e = torch.zeros(1, 1, 32, 128)
        for b in range(4):
            e[0, 0, b, 32 * b] = 1.0
        self.onehot = ttnn.from_torch(e, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG)
        m = torch.zeros(1, 1, 32, 32)
        m[0, 0, :T] = 1.0
        self.mask = ttnn.from_torch(m, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.two = struct.unpack("<I", struct.pack("<f", 2.0))[0]

    def __call__(self, R, y, c, out):
        """R [1,4,32,H] fp32, y [1,1,32,H] fp32, c [1,1,32,32] fp32 (inject logits in columns 0..3),
        out [1,4,32,H] fp32 (preallocated; may be the model's persistent residual)."""
        ins = [R, y, c, self.onehot, self.mask]
        r_ct = []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct = ttnn.TensorAccessorArgs(out).get_compile_time_args()
        g = self.grid
        df = [("NT", str(self.nt)), ("GX", str(self.gx))]
        cbs = [_cb(0, R.dtype, 2, g), _cb(1, y.dtype, 1, g), _cb(2, c.dtype, 1, g), _cb(3, ttnn.float32, 4, g),
               _cb(4, ttnn.float32, 1, g), _cb(5, ttnn.float32, 4, g), _cb(6, ttnn.float32, 1, g),
               _cb(16, out.dtype, 2, g)]
        ccfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (0, 4, 6):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
        ks = [ttnn.KernelDescriptor(kernel_source=f"{KDIR}/reader.cpp", core_ranges=g, compile_time_args=r_ct,
                                    runtime_args=[], config=ttnn.ReaderConfigDescriptor(), defines=df),
              ttnn.KernelDescriptor(kernel_source=f"{KDIR}/writer.cpp", core_ranges=g, compile_time_args=w_ct,
                                    runtime_args=[], config=ttnn.WriterConfigDescriptor(), defines=df),
              ttnn.KernelDescriptor(kernel_source=f"{KDIR}/compute.cpp", core_ranges=g, compile_time_args=[self.two],
                                    runtime_args=[], config=ccfg)]
        ks[0].common_runtime_args = [t.buffer_address() for t in ins]       # per call: addresses, same on every core
        ks[1].common_runtime_args = [out.buffer_address()]
        return ttnn.generic_op(ins + [out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=cbs))


# ---------------------------------------------------------------------------------------------------------------- read
KDIR_R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "hcr")
PAGE_R = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}


def _cbr(idx, dt, n, grid):
    return ttnn.CBDescriptor(total_size=PAGE_R[dt] * n, core_ranges=grid,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt,
                                                                         page_size=PAGE_R[dt])])


def _f2u(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _ccfg(fp32_cbs=()):
    c = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    if fp32_cbs:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in fp32_cbs:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        c.unpack_to_dest_mode = ttnn._ttnn.program_descriptor.VectorUnpackToDestMode(modes)
    return c


def _acc_args(*ts):
    a = []
    for t in ts:
        a += ttnn.TensorAccessorArgs(t).get_compile_time_args()
    return a


class HcRead:
    """hyper-connection read as three tt-metal programs (Q4_FUSED token `hcr`), for R [1,4,32,H] fp32:
        Rn_b = R_b / rms(R_b) * w_b;  d = sum_b Rn_b @ down_b;  lo = silu(d[:, :LR]);  cc = d[:, LR:LR+32]
        x = sum_b sigmoid(lo @ up_b) * Rn_b
    P1  cores (b, K slice, group of NN down column tiles): partial R_b @ dnw_b (dnw = w * down, bf16, folded at load),
        plus G cores (b, K slice): partial elementwise sums of R_b^2 (exact fp32, SFPU)
    P2  one core per down column tile: 1/rms per branch (row sum by a ones-matmul), d = sum_b inv_b * P_b, silu -> lo
        (bf16) or the inject logits cc (fp32); core 0 also writes inv [1,4,32,32] (every column = 1/rms of the row)
    P3  one core per H column tile: x = sum_b sigmoid(lo @ up_b) * R_b * w_b * inv_b (fp32 SFPU products)
    Weights per HC: dnw [1,4,H,DN*32] bf16, up [1,4,LR,H] BFP8 (as the ops path), wfull [1,4,32,H] fp32 (w rows repeated).
    """

    def __init__(self, dev, DN: int, H: int = 2048, LR: int = 256, KS: int = 4, NN: int | None = None,
                 NGC: int = 1, eps: float = 1e-6, CH: int = 4, l1: bool = True, dbg=()):
        self.dbg = [(d, "1") for d in dbg]                   # test-only defines: SKIP_READ, SKIP_MATH
        self.dev, self.H, self.NT, self.LRT, self.DN, self.KS = dev, H, H // 32, LR // 32, DN, KS
        self.NN = NN or (3 if DN % 3 == 0 else 4 if DN % 4 == 0 else 1)
        assert DN % self.NN == 0 and self.NT % KS == 0 and (self.NT // KS) % CH == 0
        self.KT, self.CH, self.eps, self.NGC = self.NT // KS, CH, eps, NGC
        assert (DN // self.NN) % NGC == 0
        g = dev.compute_with_storage_grid_size()
        self.GX = g.x
        assert self.NN <= 4, "P1 accumulates NN tiles in fp32 dest (4 tiles)"
        n_p1 = 4 * KS * NGC
        assert max(n_p1, self.NT, DN) <= g.x * g.y, (n_p1, g.x * g.y)
        mc = ttnn.L1_MEMORY_CONFIG if l1 else ttnn.DRAM_MEMORY_CONFIG     # intermediates: L1 keeps the broadcast
        al = lambda shape, dt: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dt, ttnn.TILE_LAYOUT, dev, mc)
        self.Pp = al([1, 4 * KS, 32, DN * 32], ttnn.float32)
        self.Gp = al([1, 4 * KS, 32, 32], ttnn.float32)
        self.lo = al([1, 1, 32, LR], ttnn.bfloat16)
        self.inv = al([1, 4, 32, 32], ttnn.float32)
        self.one = ttnn.from_torch(torch.ones(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                   memory_config=mc)

    @staticmethod
    def weights(down: torch.Tensor, wn: torch.Tensor):
        """host prep: down [4,H,DN*32] (inject columns included), wn [4,H] (norm weight incl. 1/HC) ->
        dnw [1,4,H,DN*32] (upload bf16), wfull [1,4,32,H] (upload fp32)."""
        HC, H = wn.shape
        dnw = (down.float() * wn.float()[:, :, None])[None]
        wfull = wn.float()[None, :, None, :].expand(1, HC, 32, H).contiguous()
        return dnw, wfull

    def _rect(self, n: int):
        """cores 0..n-1 in row-major order on the GX-wide grid as at most two rectangles (the kernels derive their
        index from their logical coordinates, so binaries, CB configs and args go out per rectangle, not per core)"""
        GX = self.GX
        full, rest = divmod(n, GX)
        rs = []
        if full:
            rs.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(GX - 1, full - 1)))
        if rest:
            rs.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rest - 1, full)))
        return ttnn.CoreRangeSet(rs)

    def _kd(self, src, grid, ct, common, config, df):
        k = ttnn.KernelDescriptor(kernel_source=f"{KDIR_R}/{src}", core_ranges=grid, compile_time_args=ct,
                                  runtime_args=[], config=config, defines=df)
        k.common_runtime_args = common
        return k

    def _p1(self, R, dnw):
        KS, NN, DN, CH, NGC, KT = self.KS, self.NN, self.DN, self.CH, self.NGC, self.KT
        g = self._rect(4 * KS * NGC)
        df = [("GX", str(self.GX)), ("NT", str(self.NT)), ("DN", str(DN)), ("KT", str(KT)), ("CH", str(CH)),
              ("KS", str(KS)), ("NN", str(NN)), ("NGC", str(NGC)), ("GPC", str(DN // NN // NGC))] + self.dbg
        ks_ = [self._kd("p1_reader.cpp", g, _acc_args(R, dnw), [R.buffer_address(), dnw.buffer_address()],
                        ttnn.ReaderConfigDescriptor(), df),
               self._kd("p1_writer.cpp", g, _acc_args(self.Pp, self.Gp),
                        [self.Pp.buffer_address(), self.Gp.buffer_address()], ttnn.WriterConfigDescriptor(), df),
               self._kd("p1_compute.cpp", g, [], [], _ccfg((2,)), df)]
        cbs = [_cbr(0, ttnn.float32, KT, g), _cbr(1, dnw.dtype, 2 * CH * NN, g), _cbr(2, ttnn.float32, KT, g),
               _cbr(16, ttnn.float32, 2 * NN, g), _cbr(17, ttnn.float32, 1, g)]
        ttnn.generic_op([R, dnw, self.Pp, self.Gp], ttnn.ProgramDescriptor(kernels=ks_, semaphores=[], cbs=cbs))

    def _p2(self, cc):
        KS, DN, LRT = self.KS, self.DN, self.LRT
        g = self._rect(DN)
        ccb = cc if cc is not None else self.lo
        df = [("GX", str(self.GX)), ("KS", str(KS)), ("DN", str(DN)), ("LRT", str(LRT))] + self.dbg
        ks_ = [self._kd("p2_reader.cpp", g, _acc_args(self.Gp, self.one, self.Pp),
                        [self.Gp.buffer_address(), self.one.buffer_address(), self.Pp.buffer_address()],
                        ttnn.ReaderConfigDescriptor(), df),
               self._kd("p2_writer.cpp", g, _acc_args(self.lo, ccb, self.inv),
                        [self.lo.buffer_address(), ccb.buffer_address(), self.inv.buffer_address()],
                        ttnn.WriterConfigDescriptor(), df),
               self._kd("p2_compute.cpp", g, [_f2u(1.0 / self.H), _f2u(self.eps)], [], _ccfg((2, 4)), df)]
        cbs = [_cbr(0, ttnn.float32, 4 * KS, g), _cbr(1, ttnn.bfloat16, 1, g), _cbr(2, ttnn.float32, 4 * KS, g),
               _cbr(4, ttnn.float32, 4, g), _cbr(16, ttnn.bfloat16, 1, g),
               _cbr(17, ttnn.float32, 1, g), _cbr(18, ttnn.float32, 4, g)]
        ins = [self.Gp, self.one, self.Pp, self.lo, self.inv] + ([cc] if cc is not None else [])
        ttnn.generic_op(ins, ttnn.ProgramDescriptor(kernels=ks_, semaphores=[], cbs=cbs))

    def _p3(self, R, up, wfull, x):
        LRT, NT = self.LRT, self.NT
        g = self._rect(NT)
        df = [("GX", str(self.GX)), ("NT", str(NT)), ("LRT", str(LRT))] + self.dbg
        ks_ = [self._kd("p3_reader.cpp", g, _acc_args(self.lo, up, R, wfull, self.inv),
                        [self.lo.buffer_address(), up.buffer_address(), R.buffer_address(), wfull.buffer_address(),
                         self.inv.buffer_address()], ttnn.ReaderConfigDescriptor(), df),
               self._kd("p3_writer.cpp", g, _acc_args(x), [x.buffer_address()], ttnn.WriterConfigDescriptor(), df),
               self._kd("p3_compute.cpp", g, [], [], _ccfg((2, 3, 4, 5)), df)]
        cbs = [_cbr(0, ttnn.bfloat16, LRT, g), _cbr(1, up.dtype, 4 * LRT, g), _cbr(2, ttnn.float32, 4, g),
               _cbr(3, ttnn.float32, 4, g), _cbr(4, ttnn.float32, 4, g), _cbr(5, ttnn.float32, 2, g),
               _cbr(16, ttnn.float32, 1, g)]
        ttnn.generic_op([self.lo, up, R, wfull, self.inv, x], ttnn.ProgramDescriptor(kernels=ks_, semaphores=[],
                                                                                   cbs=cbs))

    def empty(self, n: int = 64):
        """test-only: an empty reader / writer / compute program on n cores (fixed launch cost)"""
        g = self._rect(n)
        ks_ = [ttnn.KernelDescriptor(kernel_source=f"{KDIR_R}/empty_dm.cpp", core_ranges=g, compile_time_args=[],
                                     runtime_args=[], config=ttnn.ReaderConfigDescriptor()),
               ttnn.KernelDescriptor(kernel_source=f"{KDIR_R}/empty_dm.cpp", core_ranges=g, compile_time_args=[],
                                     runtime_args=[], config=ttnn.WriterConfigDescriptor()),
               ttnn.KernelDescriptor(kernel_source=f"{KDIR_R}/empty_compute.cpp", core_ranges=g,
                                     compile_time_args=[], runtime_args=[], config=_ccfg())]
        ttnn.generic_op([self.inv, self.lo], ttnn.ProgramDescriptor(kernels=ks_, semaphores=[], cbs=[]))

    def __call__(self, R, dnw, up, wfull):
        """-> x [1,1,32,H] fp32, cc [1,1,32,32] fp32 (None when DN == LR/32: no inject columns)"""
        al = lambda shape: ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.float32, ttnn.TILE_LAYOUT,
                                                          self.dev, ttnn.DRAM_MEMORY_CONFIG)
        cc = al([1, 1, 32, 32]) if self.DN > self.LRT else None
        x = al([1, 1, 32, self.H])
        self._p1(R, dnw)
        self._p2(cc)
        self._p3(R, up, wfull, x)
        return x, cc
