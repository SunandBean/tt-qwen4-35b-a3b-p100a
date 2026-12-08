"""QSA gather (track L): past the QSA budget, pack the keys / values each row attends to (its selected blocks, then the
incomplete tail block) into a small paged cache, and run the dense path's paged SDPA over it with cur_pos = n - 1.
Attention cost per pass then stays at ~2k keys per row whatever the context. Kernel: kernels/qsag/gather.cpp.

Same selection as `_attn_qsa`'s masked path (`Q4_QSA_ATT=ck`): the block mask comes from the same `_select_bisect`;
only the attention changes (softmax over the gathered keys = softmax over the masked full cache: masked keys add
exp(-1e9) = 0 there). One difference: at most CAP - 1 selected blocks are kept per row (CAP = SG / 4; SG = the
gathered rows per user, budget + 4 rounded up to 128): only reachable when more than `budget` blocks have exactly
equal non-zero scores at the threshold (the bisection keeps all of them; the reference keeps the lower indices).
"""
from __future__ import annotations

import os

import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "qsag")
CH = 2048


def gather_rows(budget: int) -> int:
    """gathered rows per user: budget + one tail block, rounded up to the SDPA k chunk (128)"""
    return (budget + 4 + 127) // 128 * 128


class QsaGather:
    def __init__(self, dev, T: int, n_kv: int, W: int, S: int, SG: int):
        self.T, self.NKV, self.WT, self.ST, self.SG = T, n_kv, W // 32, S // 32, SG
        g = dev.compute_with_storage_grid_size()
        ncores = g.x * g.y
        work = [(r, h) for r in range(T) for h in range(n_kv)]
        # K and V items run on separate cores; items beyond the grid share cores round-robin
        per_kv = max(1, ncores // 2)
        self.items = [work[i::per_kv] for i in range(min(per_kv, len(work)))]
        n = len(self.items)
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(2 * n)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.cap = SG // 4
        self.l1 = 128 + CH * 2 + (self.cap * 4 + 127) // 128 * 128 + 2 * self.WT * 2048

    def __call__(self, sel, qcols, kc, vc, kg, vg, K: int | None = None):
        """sel: row-major bf16 [1,1,32,nb] (0/1) block mask; or, with K (round 2, kernels/qsag/select_gather.cpp),
        row-major fp32 [1,1,32,nb] block scores (>= 0) and the kernel selects the top K per row itself.
        qcols: row-major fp32 [1,1,32,32]; kc / vc: bf16 TILE [NKV,1,S,W]; kg / vg: bf16 TILE [NU,1,SG,W]
        (NU >= 2T). Writes kg / vg in place."""
        nb = sel.shape[-1]
        assert nb % 32 == 0
        n = len(self.items)
        ct = [self.WT, self.ST, self.SG // 32, self.cap, self.NKV]
        for name, t in (("sel", sel), ("qcols", qcols), ("kc", kc), ("kg", kg)):
            try:
                ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
            except TypeError as e:
                raise TypeError(f"QsaGather {name}: {type(t)} {getattr(t, 'shape', None)}") from e
        rt = ttnn.RuntimeArgs()
        for i, cc in enumerate(self.cores):
            src, dst = (kc, kg) if i < n else (vc, vg)
            its = self.items[i % n]
            rt[cc.x][cc.y] = [sel.buffer_address(), nb, qcols.buffer_address(), src.buffer_address(),
                              dst.buffer_address()] + ([] if K is None else [K]) + [len(its)] + \
                [v for it in its for v in it]
        l1 = self.l1 if K is None else \
            128 + 4096 * 4 + (self.cap * 4 + 127) // 128 * 128 + 2 * self.WT * 2048 + nb * 4 + nb * 2
        cbs = [ttnn.CBDescriptor(total_size=l1, core_ranges=self.grid, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=l1)])]
        src_f = "gather.cpp" if K is None else "select_gather.cpp"
        k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/{src_f}", core_ranges=self.grid, compile_time_args=ct,
                                  runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        return ttnn.generic_op([sel, qcols, kc, vc, kg, vg], ttnn.ProgramDescriptor(kernels=[k], semaphores=[],
                                                                                    cbs=cbs))


def select_reference(sc: torch.Tensor, qcols: torch.Tensor, K: int) -> torch.Tensor:
    """the reference rule on block scores sc [32, nb]: per row, the top K of blocks b < cb by a stable descending
    sort (equal scores: lower index first); all of them when cb <= K. Returns a 0/1 mask [32, nb]."""
    sel = torch.zeros_like(sc)
    for r in range(sc.shape[0]):
        cb = min(int(qcols[r, 2]), sc.shape[1])
        if cb <= K:
            sel[r, :cb] = 1
        else:
            sel[r, sc[r, :cb].sort(descending=True, stable=True).indices[:K]] = 1
    return sel


def reference(sel: torch.Tensor, qcols: torch.Tensor, kc: torch.Tensor, T: int, SG: int):
    """torch model of the kernel for the unit test: sel [32, nb] 0/1, qcols [32, 32], kc [NKV, S, W] ->
    (gathered [2T, SG, W] with rows >= n left as NaN = don't care, n per user [2T])"""
    NKV, S, W = kc.shape
    cap = SG // 4
    out = torch.full((NKV * T, SG, W), float("nan"))
    ns = []
    for r in range(T):
        vis, cb = int(qcols[r, 0]), int(qcols[r, 2])
        blocks = [b for b in range(min(cb, sel.shape[1])) if sel[r, b] != 0][: cap - 1]
        if vis > 4 * cb:
            blocks.append(cb)
        n = 4 * len(blocks) - (4 - (vis - 4 * cb) if vis > 4 * cb else 0)
        for h in range(NKV):
            u = NKV * r + h
            for j, b in enumerate(blocks):
                out[u, 4 * j: 4 * j + 4] = kc[h, 4 * b: 4 * b + 4]
            ns.append(n)
    return out, ns


def packed_attention(qr, kg, vg, n, iota, ck, NKV: int, T: int, scale: float):
    """attention over the packed cache with the masked path's numerics (`Q4_QSA_ATT=ck`: fp32 scores, fp32 mask,
    HiFi4 softmax, fp32 PV), as batched matmuls over the NKV*T users. qr: RM bf16 [1,1,NQ*T,D] rows (r, head);
    kg / vg: bf16 TILE [NU,1,SG,D]; n: fp32 TILE [1,1,32,1] keys per row r; iota: fp32 TILE [1,1,1,SG] (0..SG-1).
    Returns RM [1,1,NQ*T,D] rows (r, head)."""
    NU2, SG, D = NKV * T, kg.shape[2], kg.shape[3]
    rep = qr.shape[2] // NU2
    q = ttnn.to_layout(ttnn.reshape(qr, [NU2, 1, rep, D]), ttnn.TILE_LAYOUT)               # user u = NKV*r + h
    K, V = kg, vg
    if NU2 < kg.shape[0]:
        K = ttnn.slice(kg, [0, 0, 0, 0], [NU2, 1, SG, D])
        V = ttnn.slice(vg, [0, 0, 0, 0], [NU2, 1, SG, D])
    ncol = ttnn.repeat_interleave(n, NKV, dim=2)                                           # [1,1,NKV*32,1]
    madd = ttnn.multiply(ttnn.subtract(ttnn.lt(iota, ncol), 1.0), 1e9)                    # [1,1,NKV*32,SG]
    madd = ttnn.slice(ttnn.to_layout(madd, ttnn.ROW_MAJOR_LAYOUT), [0, 0, 0, 0], [1, 1, NU2, SG])
    madd = ttnn.to_layout(ttnn.reshape(madd, [NU2, 1, 1, SG]), ttnn.TILE_LAYOUT)
    s = ttnn.matmul(q, K, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=ck)   # [NU2,1,rep,SG]
    s = ttnn.add(ttnn.multiply(s, scale), madd, dtype=ttnn.float32)
    sm = ttnn.softmax(s, dim=-1, compute_kernel_config=ck)
    o = ttnn.matmul(sm, V, dtype=ttnn.float32, compute_kernel_config=ck)                   # [NU2,1,rep,D]
    o = ttnn.slice(ttnn.to_layout(o, ttnn.ROW_MAJOR_LAYOUT), [0, 0, 0, 0], [NU2, 1, rep, D])
    return ttnn.reshape(o, [1, 1, NU2 * rep, D])
