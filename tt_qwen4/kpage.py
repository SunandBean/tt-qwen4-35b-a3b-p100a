"""KV-row page copy between [B,1,S,W] TILE tensors of different S (prefix-cache / time-slicing slots that keep only the
first slot_rows rows past 32k context). Kernel kernels/pagecopy.cpp. From tt-qwen3.6-35b-a3b-p100a tt_qwen36/q36/kmoe.py
PageCopy (same author), without its block-layout branch."""
from __future__ import annotations

import os

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
PAGE = {ttnn.bfloat16: 2048, ttnn.float32: 4096}


class PageCopy:
    def __init__(self, dev, ncores: int = 32):
        g = dev.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(ncores)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])

    def __call__(self, src, dst, rows: int):
        """rows [0, rows) of every head of src -> dst"""
        B, S_s, S_d, W = src.shape[0], src.shape[2], dst.shape[2], src.shape[3]
        wt, page = W // 32, PAGE[src.dtype]
        n = -(-rows // 32) * wt                                  # pages per head
        per = -(-n // len(self.cores))
        for b in range(B):
            rt = ttnn.RuntimeArgs()
            for i, c in enumerate(self.cores):
                rt[c.x][c.y] = [src.buffer_address(), dst.buffer_address(), b * (S_s // 32) * wt,
                                b * (S_d // 32) * wt, min(n, i * per), min(n, (i + 1) * per)]
            ct = [page] + ttnn.TensorAccessorArgs(src).get_compile_time_args() + \
                ttnn.TensorAccessorArgs(dst).get_compile_time_args()
            cbs = [ttnn.CBDescriptor(total_size=8 * page, core_ranges=self.grid, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=src.dtype, page_size=page)])]
            k = ttnn.KernelDescriptor(kernel_source=f"{KDIR}/pagecopy.cpp", core_ranges=self.grid,
                                      compile_time_args=ct, runtime_args=rt, config=ttnn.ReaderConfigDescriptor())
            ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=cbs))
