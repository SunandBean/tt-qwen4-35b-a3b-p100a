"""MoE entirely on the card (from tt-qwen3.6-35b-a3b-p100a tt_qwen36/q36/kmoe.py, same widths H 2048, F 512, 256 experts
+ the shared expert as entry 256): route (kernels/route.cpp): fp32 router logits [32, 288] (column 256 = shared-expert
gate) -> top 8, softmax weights renormalized, shared weight sigmoid(gate) -> control row; A, B (kernels/moe/): gate/up
and down projections of the active experts only, all 257 experts resident in BFP4.
Weights: gu [1, 257, 2048, 1024] (gate | up), dn [1, 257, 512, 2048].
"""
from __future__ import annotations

import os

import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
CTL_WORDS, CTL_SLOTS, CTL_ROWS, MAX_ACTIVE = 1024, 2, 258, 256
H, F, NE = 2048, 512, 256
PAGE = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat4_b: 576, ttnn.bfloat8_b: 1088, ttnn.uint32: 4096}


_HBUF = {}


def _cb(idx, dt, n, grid, page=None):
    page = page or PAGE[dt]
    return ttnn.CBDescriptor(total_size=page * n, core_ranges=grid,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt,
                                                                         page_size=page)])


def _cb_rows(idx, idx_rows, n, grid):
    """bf16 CB of n tiles, aliased by idx_rows with 32 B pages (page p = a tile starting at byte 32 p: row broadcasts
    of single rows, step 7 a15k prefill)"""
    return ttnn.CBDescriptor(total_size=2048 * n, core_ranges=grid, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=2048),
        ttnn.CBFormatDescriptor(buffer_index=idx_rows, data_format=ttnn.bfloat16, page_size=32)])


def _kbk(K, dc):
    """a15k block in K-tiles from a dc tensor [.., 2K/B, N] (tt_qwen4/a15k.py): 1 = a15k (B=32), 2 = a15k64"""
    bk = K // (dc.shape[-2] // 2) // 32
    assert bk in (1, 2), (K, list(dc.shape))
    return bk


def _dn_blk(dn_dc):
    """(block in K-tiles, packed) of a down dc tensor: [1, 257, 2F/B, H], or a15k64 packed 2 experts per tile
    [1, 129, 32, H] (pack_down_dc)"""
    if dn_dc.shape[1] < NE + 1:
        assert dn_dc.shape[1] == (NE + 2) // 2 and dn_dc.shape[-2] == 32, list(dn_dc.shape)
        return 2, 1
    return _kbk(F, dn_dc), 0


def pack_down_dc(dc: torch.Tensor) -> torch.Tensor:
    """a15k64 down dc [1, 257, 16, H] -> [1, 129, 32, H]: experts 2p, 2p + 1 in rows 0-15, 16-31 of one tile row
    (a 16-row dc is padded to a whole tile on the card otherwise; rows move whole, so Bfp8_b values are kept)"""
    E, R = dc.shape[1], dc.shape[2]
    assert R == 16, list(dc.shape)
    if E % 2:
        dc = torch.cat([dc, torch.zeros_like(dc[:, :1])], 1)
    return dc.reshape(1, dc.shape[1] // 2, 2 * R, dc.shape[3])


class Moe:
    def __init__(self, dev, nc_a: int = 64, nq: int = 2, fidelity=ttnn.MathFidelity.HiFi2, chunk: int = 8, kc: int = 4,
                 hdt=None, picks_T: int = 0, dualnoc=None, hl1=None):
        self.dev = dev
        self.picks_T = picks_T     # > 0: route one row per core (route_rows.cpp); the MoE readers build ctl from picks
        self.hdt = hdt or (ttnn.bfloat8_b if os.environ.get("Q4_HBFP8", "0") == "1" else ttnn.bfloat16)
        self.chunk, self.kc = chunk, kc            # weight tiles per reader push (A), H tiles per push (B)
        self.defs_a, self.defs_b = [("A_CHUNK", str(chunk))], [("B_KC", str(kc))]
        for d in os.environ.get("Q4_MOE_DBG", "").split(","):     # timing experiments only (wrong results)
            if d:
                self.defs_a.append((d, "1"))
        if dualnoc if dualnoc is not None else os.environ.get("Q4_DUALNOC", "1") == "1":
            self.defs_a.append(("DUALNOC", "1"))
        if picks_T:
            self.defs_a.append(("PICKS", str(picks_T)))
            self.defs_b.append(("PICKS", str(picks_T)))
            self.cores_r = [ttnn.CoreCoord(10 - (i % 4), 9 - i // 4) for i in range(picks_T)]   # top-right corner
            self.grid_rr = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores_r])
        g = dev.compute_with_storage_grid_size()
        self.nc_a = min(nc_a, g.x * g.y)
        self.nq = nq
        self.nc_b = (H // 32) // nq
        self.cores_a = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self.nc_a)]
        self.cores_b = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(self.nc_b)]
        self.grid_a = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores_a])
        self.grid_b = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores_b])
        last = ttnn.CoreCoord(g.x - 1, g.y - 1)               # routing core: away from the busy low cores
        self.grid_r = ttnn.CoreRangeSet([ttnn.CoreRange(last, last)])
        self.core_r = last
        self.fid = fidelity
        # H tiles in L1 (interleaved over the cores' SRAM, <= 8 MB): program B's re-reads stay off DRAM
        self.hl1 = hl1 if hl1 is not None else os.environ.get("Q4_HL1", "1") == "1"
        key = (id(dev), self.hl1, str(self.hdt))       # one H buffer per device (the passes run one after another)
        if key not in _HBUF:
            _HBUF[key] = ttnn.from_torch(torch.zeros(1, MAX_ACTIVE, 32, F), dtype=self.hdt, layout=ttnn.TILE_LAYOUT,
                                         device=dev, memory_config=ttnn.L1_MEMORY_CONFIG if self.hl1 else
                                         ttnn.DRAM_MEMORY_CONFIG)
        self.hbuf = _HBUF[key]
        self._kconst = None
        self.kconst()                 # a15k constants up front (not inside a trace capture)

    def new_ctl(self):
        """the control row (route) or, in picks mode, the per-row picks [1,1,32,32] (route_rows)"""
        if self.picks_T:
            return ttnn.from_torch(torch.full((1, 1, 32, 32), -1, dtype=torch.int32), dtype=ttnn.uint32,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.from_torch(torch.zeros(1, 1, 1, CTL_WORDS, dtype=torch.int32), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def new_nvalid(self):
        """uint32 [1,1,1,8]: word 0 = rows of the pass that are real tokens (the host writes it per pass)"""
        return ttnn.from_torch(torch.full((1, 1, 1, 8), self.picks_T, dtype=torch.int32), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def route_rows(self, logits, picks, nvalid):
        T = self.picks_T
        shared = int(logits.shape[-1] > NE)
        ct = [shared] + ttnn.TensorAccessorArgs(logits).get_compile_time_args() + \
            ttnn.TensorAccessorArgs(picks).get_compile_time_args() + ttnn.TensorAccessorArgs(nvalid).get_compile_time_args()
        rt = ttnn.RuntimeArgs()
        for r, c in enumerate(self.cores_r):
            rt[c.x][c.y] = [r, logits.buffer_address(), picks.buffer_address(), nvalid.buffer_address()]
        g = self.grid_rr
        cbs = [_cb(0, ttnn.float32, 1, g, page=128 * (NE // 32 + shared) + 128), _cb(1, ttnn.uint32, 1, g, page=128)]
        k = [ttnn.KernelDescriptor(kernel_source=f"{KDIR}/route_rows.cpp", core_ranges=g, compile_time_args=ct,
                                   runtime_args=rt, config=ttnn.ReaderConfigDescriptor())]
        return ttnn.generic_op([logits, picks, nvalid], ttnn.ProgramDescriptor(kernels=k, semaphores=[], cbs=cbs))

    # ---- routing: logits fp32 TILE [1,1,32,256] -> ctl
    def route(self, logits, ctl, T: int):
        """logits [1,1,32,256] or [1,1,32,288] (column 256 = shared-expert gate logit: shared expert = entry 256)"""
        ins, outs = [logits], [ctl]
        shared = int(logits.shape[-1] > NE)
        ct = [T, shared] + ttnn.TensorAccessorArgs(logits).get_compile_time_args() + \
            ttnn.TensorAccessorArgs(ctl).get_compile_time_args()
        rt = ttnn.RuntimeArgs()
        c = self.core_r
        rt[c.x][c.y] = [logits.buffer_address(), ctl.buffer_address()]
        gr = self.grid_r
        cbs = [_cb(0, ttnn.float32, NE // 32 + shared, gr), _cb(1, ttnn.uint32, 1, gr)]
        k = [ttnn.KernelDescriptor(kernel_source=f"{KDIR}/route.cpp", core_ranges=gr, compile_time_args=ct,
                                   runtime_args=rt, config=ttnn.ReaderConfigDescriptor())]
        return ttnn.generic_op(ins + outs, ttnn.ProgramDescriptor(kernels=k, semaphores=[], cbs=cbs))

    def _ctl_page(self):
        return 4096 + (32 * 128 if self.picks_T else 0)

    # ---- experts: x bf16 TILE [1,1,32,2048] (rows >= T zero), ctl from route(), y fp32 TILE [1,1,32,2048]
    def experts(self, x, gu, dn, ctl, y, parts: str = "AB", gu_dc=None, dn_dc=None):
        """gu_dc / dn_dc (step 7 a15k, per tensor): Bfp8_b scale/offset tensors [1, 257, 128, 1024] / [1, 257, 32, 2048];
        then gu / dn hold int4 values (-7..7) in Bfp4_b and the a15k kernels (ak_*, bk_*) run that projection."""
        D = f"{KDIR}/moe"
        ak = gu_dc is not None
        if (ak or dn_dc is not None) and not (self.picks_T and self.hdt == ttnn.bfloat16):
            raise NotImplementedError("a15k experts: picks mode, bf16 H only")
        ins, outs = [x, gu, ctl] + ([gu_dc, self.kconst()] if ak else []), [self.hbuf]
        r_ct = []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct = ttnn.TensorAccessorArgs(self.hbuf).get_compile_time_args() + \
            ttnn.TensorAccessorArgs(gu).get_compile_time_args()
        if ak:
            w_ct += ttnn.TensorAccessorArgs(gu_dc).get_compile_time_args()
        r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores_a):
            r_rt[c.x][c.y] = [i, self.nc_a, x.buffer_address(), gu.buffer_address(), ctl.buffer_address()] + \
                ([gu_dc.buffer_address(), self.kconst().buffer_address()] if ak else [])
            w_rt[c.x][c.y] = [i, self.nc_a, self.hbuf.buffer_address(), gu.buffer_address()] + \
                ([gu_dc.buffer_address()] if ak else [])
            c_rt[c.x][c.y] = [i, self.nc_a]
        ga = self.grid_a
        cbs = [_cb(0, ttnn.bfloat16, H // 32, ga), _cb(1, gu.dtype, 2 * self.chunk, ga), _cb(2, gu.dtype, 2 * self.chunk, ga),
               _cb(3, ttnn.float32, 2, ga), _cb(4, ttnn.uint32, 1, ga, page=self._ctl_page()), _cb(5, ttnn.float32, 1, ga),
               _cb(6, ttnn.float32, 1, ga), _cb(7, ttnn.float32, 1, ga), _cb(8, ttnn.float32, 1, ga),
               _cb(16, self.hdt, 2, ga)]
        if any(d == "DBG_DEQ" for d, _ in self.defs_a):          # step 7 track K timing proxies
            cbs.append(_cb(9, ttnn.bfloat16, H // 32, ga))
        if any(d in ("DBG_STAIR", "DBG_STAIR4") for d, _ in self.defs_a):
            cbs += [_cb(10, ttnn.float32, 8, ga), _cb(11, ttnn.float32, 8, ga)]
        hifi = ttnn.MathFidelity.HiFi2 if any(d == "K_HIFI2" for d, _ in self.defs_a) else ttnn.MathFidelity.HiFi4
        pre, fid = ("ak", hifi) if ak else ("a", self.fid)
        if ak:
            T = self.picks_T
            cbs[1], cbs[2] = _cb(1, gu.dtype, 2 * H // 32, ga), _cb(2, gu.dtype, 2 * H // 32, ga)   # 2 whole columns
            cbs += [_cb(13, ttnn.bfloat16, 37, ga), _cb(14, ttnn.float32, 2, ga), _cb(15, gu_dc.dtype, 8, ga),
                    _cb(17, gu_dc.dtype, 8, ga)]
            if T <= 4:                    # decode: per-token staircase
                cbs += [_cb(12, ttnn.bfloat16, T * (H // 32), ga), _cb(18, ttnn.float32, 4 * T, ga),
                        _cb(19, ttnn.float32, 4 * T, ga)]
            else:                         # prefill: one dequantized column (bf16)
                cbs += [_cb(9, ttnn.bfloat16, H // 32, ga), _cb_rows(20, 21, 2, ga)]
        defs_a = self.defs_a + ([("KBK", str(_kbk(H, gu_dc)))] if ak else [])
        ka = [ttnn.KernelDescriptor(kernel_source=f"{D}/{pre}_reader.cpp", core_ranges=ga, compile_time_args=r_ct,
                                    runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor(), defines=defs_a),
              ttnn.KernelDescriptor(kernel_source=f"{D}/{pre}_writer.cpp", core_ranges=ga, compile_time_args=w_ct,
                                    runtime_args=w_rt, config=ttnn.WriterConfigDescriptor(), defines=defs_a),
              ttnn.KernelDescriptor(kernel_source=f"{D}/{pre}_compute.cpp", core_ranges=ga, compile_time_args=[],
                                    runtime_args=c_rt, defines=defs_a,
                                    config=ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True))]
        if "A" in parts:
            ttnn.generic_op(ins + outs, ttnn.ProgramDescriptor(kernels=ka, semaphores=[], cbs=cbs))
        if "B" not in parts:
            return y
        if dn_dc is not None:
            return self._experts_bk(dn, dn_dc, ctl, y) if self.picks_T <= 4 else self._experts_bkd(dn, dn_dc, ctl, y)
        nq = self.nq
        ins, outs = [self.hbuf, dn, ctl], [y]
        r_ct = [nq]
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct = [nq] + ttnn.TensorAccessorArgs(y).get_compile_time_args()
        r_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores_b):
            r_rt[c.x][c.y] = [i * nq, self.hbuf.buffer_address(), dn.buffer_address(), ctl.buffer_address()]
            w_rt[c.x][c.y] = [i * nq, y.buffer_address()]
        gb = self.grid_b
        cbs = [_cb(0, self.hdt, 2 * self.kc, gb), _cb(1, dn.dtype, 2 * self.kc * nq, gb),
               _cb(4, ttnn.uint32, 1, gb, page=self._ctl_page()),
               _cb(16, y.dtype, nq, gb)]
        kb = [ttnn.KernelDescriptor(kernel_source=f"{D}/b_reader.cpp", core_ranges=gb, compile_time_args=r_ct,
                                    runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor(), defines=self.defs_b),
              ttnn.KernelDescriptor(kernel_source=f"{D}/b_writer.cpp", core_ranges=gb, compile_time_args=w_ct,
                                    runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{D}/b_compute.cpp", core_ranges=gb, compile_time_args=[nq],
                                    runtime_args=[], defines=self.defs_b,
                                    config=ttnn.ComputeConfigDescriptor(math_fidelity=self.fid, fp32_dest_acc_en=True))]
        return ttnn.generic_op(ins + outs, ttnn.ProgramDescriptor(kernels=kb, semaphores=[], cbs=cbs))

    def _grid_bk(self):
        if not hasattr(self, "grid_bk"):
            g = self.dev.compute_with_storage_grid_size()
            self.cores_bk = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(H // 32)]
            self.grid_bk = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores_bk])

    def _experts_bkd(self, dn, dn_dc, ctl, y):
        """step 7 track K: a15k down projection for prefill (T > 4): the program B layout (nq output tiles per core),
        weights dequantized per entry in L1 (bkd_*)"""
        D, nq = f"{KDIR}/moe", 1                     # one output tile per core, 64 cores: the dequant work is per weight tile
        self._grid_bk()
        ins, outs = [self.hbuf, dn, ctl, dn_dc, self.kconst()], [y]
        r_ct = [nq]
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct = [nq] + ttnn.TensorAccessorArgs(y).get_compile_time_args()
        r_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores_bk):
            r_rt[c.x][c.y] = [i * nq, self.hbuf.buffer_address(), dn.buffer_address(), ctl.buffer_address(),
                              dn_dc.buffer_address(), self.kconst().buffer_address()]
            w_rt[c.x][c.y] = [i * nq, y.buffer_address()]
        gb, FT = self.grid_bk, F // 32
        cbs = [_cb(0, self.hdt, 2 * FT, gb), _cb(1, dn.dtype, 2 * FT * nq, gb),
               _cb(4, ttnn.uint32, 1, gb, page=self._ctl_page()), _cb(16, y.dtype, nq, gb),
               _cb(9, ttnn.bfloat16, FT * nq, gb), _cb(13, ttnn.bfloat16, 32, gb), _cb(14, ttnn.float32, 2, gb),
               _cb(15, dn_dc.dtype, 2 * nq, gb), _cb_rows(20, 21, nq, gb)]
        defs = [d for d in self.defs_b if d[0] == "PICKS"] + [d for d in self.defs_a if d[0].startswith("K_")]
        bk, pk = _dn_blk(dn_dc)
        defs += [("KBK", str(bk)), ("KPK", str(pk))]
        hifi = ttnn.MathFidelity.HiFi2 if any(d == "K_HIFI2" for d, _ in defs) else ttnn.MathFidelity.HiFi4
        kb = [ttnn.KernelDescriptor(kernel_source=f"{D}/bkd_reader.cpp", core_ranges=gb, compile_time_args=r_ct,
                                    runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor(), defines=defs),
              ttnn.KernelDescriptor(kernel_source=f"{D}/b_writer.cpp", core_ranges=gb, compile_time_args=w_ct,
                                    runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{D}/bkd_compute.cpp", core_ranges=gb, compile_time_args=[nq],
                                    runtime_args=[], defines=defs,
                                    config=ttnn.ComputeConfigDescriptor(math_fidelity=hifi, fp32_dest_acc_en=True))]
        return ttnn.generic_op(ins + outs, ttnn.ProgramDescriptor(kernels=kb, semaphores=[], cbs=cbs))

    def kconst(self):
        """a15k constant tiles (bf16 [1, 37, 32, 32]): 0-31 COL_c (ones in column c), 32-35 SEL_t (ones in row t), 36 ONES"""
        if getattr(self, "_kconst", None) is None:
            k = torch.zeros(1, 37, 32, 32)
            for c in range(32):
                k[0, c, :, c] = 1
            for t in range(4):
                k[0, 32 + t, t, :] = 1
            k[0, 36] = 1
            self._kconst = ttnn.from_torch(k, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev,
                                           memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return self._kconst

    # ---- step 7 track K: a15k down projection (bk_*), NQ = 1: one output tile per core, 64 cores
    def _experts_bk(self, dn, dn_dc, ctl, y):
        D = f"{KDIR}/moe"
        self._grid_bk()
        ins, outs = [self.hbuf, dn, ctl, dn_dc, self.kconst()], [y]
        r_ct = []
        for t in ins:
            r_ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        w_ct = [1] + ttnn.TensorAccessorArgs(y).get_compile_time_args()
        r_rt, w_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(self.cores_bk):
            r_rt[c.x][c.y] = [i, self.hbuf.buffer_address(), dn.buffer_address(), ctl.buffer_address(),
                              dn_dc.buffer_address(), self.kconst().buffer_address()]
            w_rt[c.x][c.y] = [i, y.buffer_address()]
        gb = self.grid_bk
        NQM = 40                                      # Q / S / dc tiles kept for the final sum (<= 9 * T entries x rows)
        T = self.picks_T
        GBJ = 8 if T == 1 else (4 if T == 2 else 2)             # bk_reader.cpp batches
        cbs = [_cb(0, self.hdt, 1, gb), _cb(1, dn.dtype, 2 * GBJ * F // 32, gb),
               _cb(4, ttnn.uint32, 1, gb, page=self._ctl_page()), _cb(16, y.dtype, 1, gb),
               _cb(12, ttnn.bfloat16, 2 * GBJ * T * (F // 32 + _dn_blk(dn_dc)[0]), gb), _cb(13, ttnn.bfloat16, 37, gb),
               _cb(15, dn_dc.dtype, NQM, gb), _cb(18, ttnn.float32, NQM, gb), _cb(19, ttnn.float32, NQM, gb)]
        defs = [d for d in self.defs_b if d[0] == "PICKS"] + [d for d in self.defs_a if d[0].startswith("K_")]
        bk, pk = _dn_blk(dn_dc)
        defs += [("KBK", str(bk)), ("KPK", str(pk))]
        hifi = ttnn.MathFidelity.HiFi2 if any(d == "K_HIFI2" for d, _ in defs) else ttnn.MathFidelity.HiFi4
        kb = [ttnn.KernelDescriptor(kernel_source=f"{D}/bk_reader.cpp", core_ranges=gb, compile_time_args=r_ct,
                                    runtime_args=r_rt, config=ttnn.ReaderConfigDescriptor(), defines=defs),
              ttnn.KernelDescriptor(kernel_source=f"{D}/b_writer.cpp", core_ranges=gb, compile_time_args=w_ct,
                                    runtime_args=w_rt, config=ttnn.WriterConfigDescriptor()),
              ttnn.KernelDescriptor(kernel_source=f"{D}/bk_compute.cpp", core_ranges=gb, compile_time_args=[],
                                    runtime_args=[], defines=defs,
                                    config=ttnn.ComputeConfigDescriptor(math_fidelity=hifi, fp32_dest_acc_en=True))]
        return ttnn.generic_op(ins + outs, ttnn.ProgramDescriptor(kernels=kb, semaphores=[], cbs=cbs))
