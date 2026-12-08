"""Host n-gram table (PLE) storage: the 160,003,584 x 128 BF16 table (41 GB) re-encoded row-wise, mmap'd at run time.

Formats (per 128-value row; candidates measured during the port):
  int8   128 int8 + one fp16 scale (absmax / 127)                      130 B/row  20.8 GB
  bfp8   8 blocks of 16: one shared exponent byte + 16 int8 sign|7-bit mantissa (tt bfloat8_b style)  136 B/row
  int4   128 4-bit (two per byte) + one fp16 scale (absmax / 7)          66 B/row  10.6 GB
  bfp4   8 blocks of 16: one shared exponent byte + 16 4-bit sign|3-bit mantissa (tt bfloat4_b style), 72 B/row 11.5 GB
All round to nearest. File = header-less fixed-size records, row r at offset r * record_bytes.
"""
from __future__ import annotations

import pathlib

import numpy as np

FORMATS = {"int8": 130, "bfp8": 136, "int4": 66, "bfp4": 72}


# ------------------------------------------------------------------ block floating point (shared exponent per 16)
def _bfp_encode(x: np.ndarray, mbits: int) -> tuple[np.ndarray, np.ndarray]:
    """x [N, 128] f32 -> (exp uint8 [N, 8], codes uint8 [N, 128] = sign << mbits | mantissa)."""
    b = x.reshape(len(x), 8, 16)
    amax = np.abs(b).max(-1)                                            # [N, 8]
    e = np.where(amax > 0, np.floor(np.log2(np.maximum(amax, 1e-38))), -127).astype(np.int32)
    # mantissa m in [0, 2^mbits - 1] with value = m / 2^(mbits-1) * 2^e  (largest |x| in [2^e, 2^(e+1)))
    scale = np.ldexp(1.0, e - (mbits - 1)).astype(np.float32)[..., None]
    m = np.rint(np.abs(b) / scale)
    top = (1 << mbits) - 1
    m = np.minimum(m, top).astype(np.uint8)
    code = (np.signbit(b).astype(np.uint8) << mbits) | m
    exp = np.clip(e + 127, 0, 255).astype(np.uint8)
    return exp, code.reshape(len(x), 128)


def _bfp_decode(exp: np.ndarray, code: np.ndarray, mbits: int) -> np.ndarray:
    m = (code & ((1 << mbits) - 1)).astype(np.float32).reshape(len(code), 8, 16)
    s = np.where(code & (1 << mbits), -1.0, 1.0).astype(np.float32).reshape(len(code), 8, 16)
    scale = np.ldexp(1.0, exp.astype(np.int32) - 127 - (mbits - 1)).astype(np.float32)[..., None]
    return (s * m * scale).reshape(len(code), 128)


def encode(x: np.ndarray, fmt: str) -> np.ndarray:
    """x [N, 128] float32 -> uint8 records [N, FORMATS[fmt]]."""
    N = len(x)
    if fmt == "int8":
        sc = (np.abs(x).max(1) / 127).astype(np.float16)
        q = np.rint(x / np.maximum(sc.astype(np.float32), 1e-30)[:, None]).clip(-127, 127).astype(np.int8)
        return np.concatenate([q.view(np.uint8), sc[:, None].view(np.uint8).reshape(N, 2)], 1)
    if fmt == "int4":
        sc = (np.abs(x).max(1) / 7).astype(np.float16)
        q = np.rint(x / np.maximum(sc.astype(np.float32), 1e-30)[:, None]).clip(-7, 7).astype(np.int8) + 8
        q = q.astype(np.uint8)
        packed = q[:, 0::2] | (q[:, 1::2] << 4)
        return np.concatenate([packed, sc[:, None].view(np.uint8).reshape(N, 2)], 1)
    if fmt in ("bfp8", "bfp4"):
        mbits = 7 if fmt == "bfp8" else 3
        exp, code = _bfp_encode(x, mbits)
        if fmt == "bfp4":
            code = code[:, 0::2] | (code[:, 1::2] << 4)
        return np.concatenate([exp, code], 1)
    raise ValueError(fmt)


def decode(rec: np.ndarray, fmt: str) -> np.ndarray:
    """uint8 records [N, B] -> float32 [N, 128]."""
    N = len(rec)
    if fmt == "int8":
        q = rec[:, :128].view(np.int8).astype(np.float32)
        sc = rec[:, 128:130].copy().view(np.float16).astype(np.float32)
        return q * sc
    if fmt == "int4":
        p = rec[:, :64]
        q = np.empty((N, 128), np.float32)
        q[:, 0::2] = (p & 0xF).astype(np.float32) - 8
        q[:, 1::2] = (p >> 4).astype(np.float32) - 8
        return q * rec[:, 64:66].copy().view(np.float16).astype(np.float32)
    if fmt in ("bfp8", "bfp4"):
        mbits = 7 if fmt == "bfp8" else 3
        exp = rec[:, :8]
        code = rec[:, 8:]
        if fmt == "bfp4":
            c = np.empty((N, 128), np.uint8)
            c[:, 0::2], c[:, 1::2] = code & 0xF, code >> 4
            code = c
        return _bfp_decode(exp, code, mbits)
    raise ValueError(fmt)


SUFFIX = "q4ng"         # not *.bin: tt-model's staging drops *.bin files


def table_path(root, fmt: str) -> pathlib.Path:
    """ngram.<fmt>.q4ng, else the pre-rename ngram.<fmt>.bin of an older conversion"""
    root = pathlib.Path(root)
    new, old = root / f"ngram.{fmt}.{SUFFIX}", root / f"ngram.{fmt}.bin"
    return old if old.exists() and not new.exists() else new


class Table:
    """mmap'd converted table; rows(ids) -> float32 [len(ids), 128]."""

    def __init__(self, path, fmt: str):
        self.fmt = fmt
        self.rb = FORMATS[fmt]
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.n = len(self.mm) // self.rb
        self.mm = self.mm[: self.n * self.rb].reshape(self.n, self.rb)

    def rows(self, ids) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64).ravel()
        return decode(np.asarray(self.mm[ids]), self.fmt)
