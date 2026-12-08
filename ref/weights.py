"""Qwen4-35B-A3B BF16 safetensors, memory-mapped, read one tensor at a time.

Names are the text-model names without the `model.language_model.` prefix (`layers.L.linear_attn.in_proj_qkv.weight`,
`embed_tokens.weight`, `hyper_connection_mixer.hc_norm.weight`); `lm_head.weight` is the top-level LM head.
Never materializes the whole checkpoint: every call reads only the bytes of the tensor (or rows) asked for.
The n-gram table (PLE, decoder layer 1) is stored as `split_ngram_parts` row shards `...ngram_embedding.shard_i.weight`
that upstream concatenates along dim 0 in index order; `ngram_rows(ids)` gathers rows across them.
"""
from __future__ import annotations

import json
import os
import pathlib
import struct

import numpy as np
import torch

MTP_LAYER = 40      # the MTP block's decoder layer `mtp.layers.0.*` is addressed as `layers.40.*` (one past the last)
MTP_PREFIX = "mtp.layers.0."

DEFAULT_DIR = pathlib.Path(os.environ.get("Q4_BF16_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B")))
TEXT = "model.language_model."
_DT = {"BF16": (np.uint16, 2), "F32": (np.float32, 4), "F16": (np.float16, 2), "I64": (np.int64, 8)}


class _File:
    def __init__(self, path: pathlib.Path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def raw(self, name: str, rows=None) -> tuple[np.ndarray, str]:
        h = self.header[name]
        dt, sz = _DT[h["dtype"]]
        a, b = h["data_offsets"]
        shape = h["shape"]
        arr = self.mm[self.base + a: self.base + b].view(dt).reshape(shape)
        if rows is not None:
            arr = arr[rows]
        return np.array(arr), h["dtype"]   # copy out of the mmap


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.uint32) << 16).view(np.float32)


class Weights:
    def __init__(self, root: pathlib.Path | str = DEFAULT_DIR):
        self.root = pathlib.Path(root)
        self.cfg = json.load(open(self.root / "config.json"))["text_config"]
        idx = self.root / "model.safetensors.index.json"
        if idx.exists():
            self.where = json.load(open(idx))["weight_map"]
        else:   # partial download: scan headers
            self.where = {}
            for p in sorted(self.root.glob("model-*.safetensors")):
                for k in _File(p).header:
                    self.where[k] = p.name
        self._files: dict[str, _File] = {}
        self.ngram_parts = sum(1 for k in self.where if ".ngram_embedding.shard_" in k)
        self._ngram_rows = None

    def _full(self, name: str) -> str:
        if name in self.where:
            return name
        if TEXT + name in self.where:
            return TEXT + name
        if name.startswith(f"layers.{MTP_LAYER}."):                       # the MTP decoder layer (tt_qwen4/layout.py)
            return self._full(MTP_PREFIX + name[len(f"layers.{MTP_LAYER}."):])
        raise KeyError(name)

    def has(self, name: str) -> bool:
        try:
            self._full(name)
            return True
        except KeyError:
            return False

    def _file(self, full: str) -> _File:
        fn = self.where[full]
        if fn not in self._files:
            self._files[fn] = _File(self.root / fn)
        return self._files[fn]

    def shape(self, name: str) -> list:
        full = self._full(name)
        return self._file(full).header[full]["shape"]

    def numpy(self, name: str, rows=None) -> np.ndarray:
        """float32 copy of a tensor (or of some of its rows)."""
        full = self._full(name)
        a, dt = self._file(full).raw(full, rows)
        return bf16_to_f32(a) if dt == "BF16" else a.astype(np.float32)

    def bf16(self, name: str) -> np.ndarray:
        """the stored BF16 bits (uint16), for the converter."""
        full = self._full(name)
        a, dt = self._file(full).raw(full)
        assert dt == "BF16", (name, dt)
        return a

    def t(self, name: str) -> torch.Tensor:
        return torch.from_numpy(self.numpy(name))

    def rows(self, name: str, ids) -> torch.Tensor:
        return torch.from_numpy(self.numpy(name, np.asarray(ids, dtype=np.int64)))

    # ---- experts: per-expert tensors (HF layout) or fused 3D (transformers 5 layout), whichever the file has
    def expert(self, L: int, e: int):
        p = f"layers.{L}.mlp.experts."
        if self.has(p + f"{e}.gate_proj.weight"):
            return tuple(self.t(p + f"{e}.{n}_proj.weight") for n in ("gate", "up", "down"))
        gu = torch.from_numpy(self.numpy(p + "gate_up_proj", [e]))[0]
        d = torch.from_numpy(self.numpy(p + "down_proj", [e]))[0]
        I = gu.shape[0] // 2
        return gu[:I], gu[I:], d

    # ---- n-gram table
    def ngram_name(self, i: int, layer: int = 1) -> str:
        return f"layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{i}.weight"

    def ngram_rows(self, ids, layer: int = 1) -> torch.Tensor:
        """rows of the concatenated table, float32 [len(ids), 128]."""
        ids = np.asarray(ids, dtype=np.int64).ravel()
        if self._ngram_rows is None:
            full = self._full(self.ngram_name(0, layer))
            self._ngram_rows = self._file(full).header[full]["shape"][0]
        n = self._ngram_rows
        out = np.empty((len(ids), 128), dtype=np.float32)
        shard, row = ids // n, ids % n
        for s in np.unique(shard):
            m = shard == s
            out[m] = self.numpy(self.ngram_name(int(s), layer), row[m])
        return torch.from_numpy(out)
