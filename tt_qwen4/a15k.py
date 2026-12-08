"""a15k expert format (step 7): w[k, n] ~ d[kt, n] * q[k, n] + c[kt, n], q an integer in -7..7 (held exactly in a
Bfp4_b tile), d (scale) and c (offset) per 32 along K (kt = k // 32) and per output column, held as Bfp8_b.
Card tensors per expert group (the existing experts/*.tensorbin keep q):
  q   [1, G, K, N] Bfp4_b
  dc  [1, G, 2 * K / 32, N] Bfp8_b: rows 0 .. K/32-1 = d, rows K/32 .. = c   (gate_up: [1, G, 128, 1024], down: 32 rows)
Kernels: tt_qwen4/kernels/moe/ak_* (gate_up), bk_* (down), chosen per tensor in Moe.experts(gu_dc=, dn_dc=).
Plan (convert --expert-format): "bfp4" | "a15k" | "a15k64" | "gate_up=a15k,down:20-39=a15k" (part[:lo-hi]=fmt, later
wins). a15k64 (step 7 shipping set): d, c per 64 along K, dc [1, G, 2K/64, N] (the block is dc rows / 2 vs K).
"""
from __future__ import annotations

import torch


BLOCK = {"a15k": 32, "a15k64": 64}                    # format -> rows of K per scale / offset


def block_of(q: torch.Tensor, dc: torch.Tensor) -> int:
    return q.shape[-2] // (dc.shape[-2] // 2)


def plan(spec: str):
    """-> fmt(L, kind) for kind in gate_up | down"""
    rules = []
    for item in filter(None, (spec or "bfp4").split(",")):
        if "=" not in item:
            rules += [("gate_up", 0, 10 ** 6, item), ("down", 0, 10 ** 6, item)]
            continue
        lhs, fmt = item.split("=")
        part, _, rng = lhs.partition(":")
        lo, hi = (int(v) for v in rng.split("-")) if rng else (0, 10 ** 6)
        assert part in ("gate_up", "down"), part
        rules.append((part, lo, hi, fmt))
    for r in rules:
        assert r[3] in BLOCK or r[3] == "bfp4", r

    def fmt(L: int, kind: str) -> str:
        f = "bfp4"
        for p, lo, hi, fm in rules:
            if p == kind and lo <= L <= hi:
                f = fm
        return f
    return fmt


def parts(w: torch.Tensor, B: int = 32, nstep: int = 20):
    """w [..., K, N] -> q [..., K, N] (float ints -7..7), d, c [..., K // B, N] (fp16-rounded): per (32 along K,
    column) a grid over the scale, then a least-squares refit of (d, c) for each candidate's q; least squared error."""
    *lead, K, N = w.shape
    f = w.float().transpose(-1, -2).reshape(-1, B)               # rows = (lead, n, kblock)
    mn, mx = f.amin(-1, keepdim=True), f.amax(-1, keepdim=True)
    c0 = (mx + mn) / 2
    rng = (mx - mn).clamp(min=1e-30)
    best_err = torch.full_like(mx, float("inf"))
    bq, bd, bc = torch.zeros_like(f), torch.zeros_like(mx), c0.clone()
    for k in range(nstep + 1):
        d = rng / 14 * (0.75 + 0.25 * k / nstep)
        q = ((f - c0) / d).round().clamp(-7, 7)
        sq, sx = q.sum(-1, keepdim=True), f.sum(-1, keepdim=True)
        sqq, sqx = (q * q).sum(-1, keepdim=True), (q * f).sum(-1, keepdim=True)
        den = B * sqq - sq * sq
        dd = torch.where(den > 0, (B * sqx - sq * sx) / den.clamp(min=1e-30), d).to(torch.float16).float()
        cc = ((sx - dd * sq) / B).to(torch.float16).float()
        qq = ((f - cc) / dd.clamp(min=1e-30)).round().clamp(-7, 7)
        err = ((qq * dd + cc - f) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        bq, bd, bc = torch.where(better, qq, bq), torch.where(better, dd, bd), torch.where(better, cc, bc)
    q = bq.reshape(*lead, N, K).transpose(-1, -2).contiguous()
    d = bd.reshape(*lead, N, K // B).transpose(-1, -2).contiguous()
    c = bc.reshape(*lead, N, K // B).transpose(-1, -2).contiguous()
    return q, d, c


def quantize(w: torch.Tensor, held=None, B: int = 32):
    """w [1, G, K, N] float -> (q, dc) as stored. held(dc) -> the values a Bfp8_b tensor holds (ttnn round trip);
    q is re-rounded against the held d, c so the card's values are the best q for them."""
    if w.dim() == 4 and w.shape[1] > 1:                      # per expert: bit-identical, 2.3x faster (cache)
        q, d, c = (torch.cat(t, 1) for t in zip(*[parts(w[:, e:e + 1], B) for e in range(w.shape[1])]))
    else:
        q, d, c = parts(w, B)
    dc = torch.cat([d, c], -2)
    if held is not None:
        dc = held(dc)
        R = d.shape[-2]
        dh, ch = dc[..., :R, :].repeat_interleave(B, -2), dc[..., R:, :].repeat_interleave(B, -2)
        q = ((w.float() - ch) / dh.clamp(min=1e-30)).round().clamp(-7, 7)
    return q, dc


def dequant(q: torch.Tensor, dc: torch.Tensor) -> torch.Tensor:
    """q [..., K, N], dc [..., 2K/32, N] -> w [..., K, N] float32 (the values the card computes with)."""
    R = dc.shape[-2] // 2
    B = block_of(q, dc)
    return q.float() * dc[..., :R, :].float().repeat_interleave(B, -2) + dc[..., R:, :].float().repeat_interleave(B, -2)
