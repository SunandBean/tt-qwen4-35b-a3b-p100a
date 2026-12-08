"""KV-cache row writer as one data-movement program. Replaces, per attention layer and pass, the per-row loop
slice -> reshape -> pad -> to_layout -> to_memory_config -> paged_update_cache (2T times for K/V, T times for the
indexer keys). One core per (cache, head, 32-column tile) read-modify-writes the cache tiles that hold the new rows.
Kernel: kernels/kvw/writer.cpp. From tt-qwen3.6-35b-a3b-p100a tt_qwen36/kkv.py (same author), unchanged.
"""
from __future__ import annotations

import os

import torch
import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "kvw")


class KvWrite:
    def __init__(self, dev, T: int, B: int, W: int, S: int, ncaches: int = 2):
        self.dev, self.T, self.B, self.WT, self.ST, self.nc = dev, T, B, W // 32, S // 32, ncaches
        g = dev.compute_with_storage_grid_size()
        self.work = [(q, b, c) for q in range(ncaches) for b in range(B) for c in range(self.WT)]
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(len(self.work))]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])

    def __call__(self, caches: list, srcs: list, cur):
        """caches: [K cache, V cache] (or one), bf16 TILE [B,1,S,W]; srcs: matching row-major bf16 [1,T,B,W];
        cur: int32 row-major [2T] (row r at position cur[2r])."""
        c0, s0 = caches[0], srcs[0]
        c1, s1 = (caches[1], srcs[1]) if self.nc > 1 else (c0, s0)
        ins = [c0, s0, c1, s1, cur]
        ct = [self.T, self.B, self.WT, self.ST, 2]
        for t in ins:
            ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
        pbytes = 8 * self.T
        rt = ttnn.RuntimeArgs()
        for (q, b, c), cc in zip(self.work, self.cores):
            rt[cc.x][cc.y] = [q, b, c, c0.buffer_address(), s0.buffer_address(), c1.buffer_address(),
                              s1.buffer_address(), cur.buffer_address(), pbytes]
        rowb = self.WT * 64
        cbs = [ttnn.CBDescriptor(total_size=2048, core_ranges=self.grid, format_descriptors=[
                   ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)]),
               ttnn.CBDescriptor(total_size=rowb, core_ranges=self.grid, format_descriptors=[
                   ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=rowb)]),
               ttnn.CBDescriptor(total_size=max(64, pbytes), core_ranges=self.grid, format_descriptors=[
                   ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.int32, page_size=max(64, pbytes))])]
        k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/writer.cpp", core_ranges=self.grid, compile_time_args=ct,
                                  runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
        return ttnn.generic_op(ins, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
