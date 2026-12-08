"""Prefix cache (port of Qwen3.6 tt_qwen36/prefix.py). Agent loops and multi-turn chats resend the whole history;
this keeps the model state at chosen prompt positions and resumes from the longest cached one.

State at position b (b tokens read): GDN recurrent state Sg[L] + conv history hist3[L] (30 layers), the PLE conv
history hist9, attention K/V rows < b and the QSA indexer raw-key rows < b (10 layers + the MTP layer's own cache,
whose cells < b are built), and the host PLE state (last 2 tokens for the n-gram ids). Snapshots live in fixed slots
on the card (allocated before the traces are captured; ~0.86 GB per slot at 32k), copied device to device. LRU.

Exactness: prompts are read in chunks aligned at absolute positions 0, P, 2P, ... and snapshots are taken only at
chunk ends, so a resumed run reads exactly the chunks a cold run reads.
Boundaries: the last chunk end <= n-1 (at least one token is always read: it gives the first logits) and the chunk
end at or below the end of the leading system turns (Qwen4's reasoning-effort / tools turn and the client's own
system prompt, shared by every request of an agent). A snapshot at b is keyed by tokens [0, b] (b+1 tokens): MTP
cell b-1 is built from token b.
K/V shortcut: the live caches still hold the rows of the previous prompt (`live`); when a snapshot's key is a prefix
of it, only the recurrent part (~0.1 GB) is copied back.
"""
from __future__ import annotations

import copy
import time

import ttnn

IM_START, IM_END, SYSTEM, NL = 248045, 248046, 8678, 198


class Slot:
    def __init__(self, bufs):
        self.bufs = bufs
        self.key = None
        self.b = 0
        self.ple = None
        self.used = 0.0


def state_tensors(model):
    """(rec, kv): name -> live device tensor. rec = recurrent part (always copied), kv = positional caches."""
    rec, kv = {}, {}
    for L in model.Sg:
        rec[f"S{L}"] = model.Sg[L]
        rec[f"h{L}"] = model.hist3[L]
    rec["p9"] = model.hist9
    for L in model.kc:
        kv[f"k{L}"], kv[f"v{L}"], kv[f"i{L}"] = model.kc[L], model.vc[L], model.ik[L]
    return rec, kv


def alloc_like(tensors: dict, dev, kv_rows: int = 0) -> dict:
    """uninitialized device copies (call before any trace capture); kv_rows > 0: positional caches keep only
    kv_rows rows (long context, see copy_state)"""
    out = {}
    for name, t in tensors.items():
        shape = t.shape
        if kv_rows and name[0] in "kvi" and len(shape) == 4 and shape[2] > kv_rows:
            shape = ttnn.Shape([shape[0], shape[1], kv_rows, shape[3]])
        out[name] = ttnn.allocate_tensor_on_device(shape, t.dtype, t.layout, dev, ttnn.DRAM_MEMORY_CONFIG)
    return out


def copy_state(model, src: dict, dst: dict, names, rows: int):
    for name in names:
        a, b = src[name], dst[name]
        if list(a.shape) != list(b.shape):
            model.page_copy(a, b, rows)
        else:
            ttnn.copy(a, b)


def system_end(ids) -> int:
    """position after the leading run of system turns (<|im_start|>system ... <|im_end|>\\n), else 0"""
    p = 0
    while p + 1 < len(ids) and ids[p] == IM_START and ids[p + 1] == SYSTEM:
        try:
            p = ids.index(IM_END, p) + 2
        except ValueError:
            return 0
    return p


class PrefixCache:
    def __init__(self, model, slots: int, unit: int):
        self.m, self.unit = model, unit
        self.rec, self.kv = state_tensors(model)
        self.cap = getattr(model, "slot_rows", 0)
        self.slots = [Slot(alloc_like({**self.rec, **self.kv}, model.dev, self.cap)) for _ in range(slots)]
        self.slot_bytes = sum(_nbytes(t) for t in list(self.rec.values()) + list(self.kv.values()))
        self.live = []
        self.stats = {"lookups": 0, "hits": 0, "hit_tokens": 0, "saves": 0, "kv_restores": 0,
                      "restore_s": 0.0, "save_s": 0.0}

    def plan(self, ids, unit: int | None = None) -> set:
        n, u = len(ids), unit or self.unit
        pts = {((n - 1) // u) * u, (min(system_end(ids), n - 1) // u) * u}
        return {b for b in pts if b > 0}

    def lookup(self, ids):
        best, bb = None, 0
        n = len(ids)
        for s in self.slots:
            if s.key is None or s.b > n - 1 or s.b <= bb:
                continue
            if ids[:s.b + 1] == s.key:
                best, bb = s, s.b
        return best, bb

    def restore(self, s: Slot):
        """-> the slot's host PLE state"""
        t0 = time.perf_counter()
        for name, t in self.rec.items():
            ttnn.copy(s.bufs[name], t)
        if self.live[:s.b + 1] != s.key:
            copy_state(self.m, s.bufs, self.kv, list(self.kv), s.b)
            self.stats["kv_restores"] += 1
            self.live = list(s.key)
        s.used = time.time()
        self.stats["restore_s"] += time.perf_counter() - t0
        return copy.deepcopy(s.ple)

    def save(self, ids, b: int, ple):
        key = list(ids[:b + 1])
        for s in self.slots:
            if s.key == key:
                s.used = time.time()
                return
        if not self.slots or (self.cap and b > self.cap):
            return
        t0 = time.perf_counter()
        s = min(self.slots, key=lambda x: x.used)
        for name, t in self.rec.items():
            ttnn.copy(t, s.bufs[name])
        copy_state(self.m, self.kv, s.bufs, list(self.kv), b)
        s.key, s.b, s.ple, s.used = key, b, copy.deepcopy(ple), time.time()
        self.stats["saves"] += 1
        self.stats["save_s"] += time.perf_counter() - t0


def _nbytes(t) -> int:
    n = 1
    for d in t.shape:
        n *= d
    return n * (2 if t.dtype == ttnn.bfloat16 else 4)
