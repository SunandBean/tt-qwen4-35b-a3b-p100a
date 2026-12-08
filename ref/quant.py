"""Weight formats for the step-7 quantization study, emulated in torch (any device), values returned as float32.

bfp(x, mbits): tt-metal's Bfp*_b packing (tt_metal/impl/data_format/blockfloat_common.cpp, convert_u32_to_bfp, not
truncating): blocks of 16 consecutive values along the last dim (a tile face row) share the largest fp32 exponent;
each value's 24-bit mantissa (implicit 1) is shifted right by its exponent difference, rounded half-to-even to
`mbits` bits (3 = bfp4_b, 7 = bfp8_b, 1 = bfp2_b) and saturated at 2^mbits - 1 (no exponent bump); zero / denormal
inputs give 0. Value = m * 2^(shared - 127 - (mbits - 1)), signed.
"""
from __future__ import annotations

import torch


def bfp(x: torch.Tensor, mbits: int = 3) -> torch.Tensor:
    shape = x.shape
    assert shape[-1] % 16 == 0, shape
    f = x.float().contiguous().reshape(-1, 16)
    bits = f.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exp = (bits >> 23) & 0xFF
    sign = (bits >> 31) & 1
    mant = (bits & 0x7FFFFF) | (1 << 23)
    mant = torch.where(exp == 0, torch.zeros_like(mant), mant)
    shared = exp.amax(-1, keepdim=True)
    diff = (shared - exp).clamp(max=40)
    m = mant >> diff
    shift = 24 - mbits
    keep = m >> shift
    rnd = m & ((1 << shift) - 1)
    tie = 1 << (shift - 1)
    keep = keep + ((rnd > tie) | ((rnd == tie) & ((keep & 1) == 1))).to(torch.int64)
    keep = keep.clamp(max=(1 << mbits) - 1)
    keep = torch.where(exp == 0, torch.zeros_like(keep), keep)
    scale = torch.pow(2.0, (shared - 127 - (mbits - 1)).to(torch.float64)).to(f.dtype if f.is_cuda else torch.float64)
    v = keep.to(scale.dtype) * scale
    v = torch.where(sign == 1, -v, v)
    return v.to(torch.float32).reshape(shape)


class Format:
    def __init__(self, fn, bf16_exact: bool, bits: float, note: str):
        self.fn, self.bf16_exact, self.bits, self.note = fn, bf16_exact, bits, note

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


FORMATS = {
    "bf16": Format(lambda x: x.to(torch.bfloat16).float(), True, 16, "the checkpoint"),
    "bfp8": Format(lambda x: bfp(x, 7), True, 8.5, "Bfp8_b"),
    "bfp4": Format(lambda x: bfp(x, 3), True, 4.5, "Bfp4_b, tt-metal rounding (= the converted weights)"),
    "bfp2": Format(lambda x: bfp(x, 1), True, 2.5, "Bfp2_b"),
}


# ---- step 7 track K: Q4_K-like formats (int4 + scale [+ min] per 32), emulated -----------------------------------
def _q4_blocks(x: torch.Tensor, axis: int, B: int = 32):
    """[in, out] -> rows of B values along `axis` (0 = K = in, 1 = N = out), plus the inverse reshape."""
    xt = x.float() if axis == 1 else x.float().T
    shape = xt.shape
    assert shape[-1] % B == 0, shape
    return xt.contiguous().reshape(-1, B), (lambda v: v.reshape(shape) if axis == 1 else v.reshape(shape).T.contiguous())


def _q6(v: torch.Tensor, sb: int = 8) -> torch.Tensor:
    """llama.cpp Q4_K stores the per-32 scales / mins as 6-bit ints times an fp16 super-scale per 256 (8 blocks)."""
    v = v.reshape(-1, sb)
    d = (v.amax(-1, keepdim=True) / 63).to(torch.float16).float()
    q = torch.where(d > 0, (v / d.clamp(min=1e-30)).round().clamp(0, 63), torch.zeros_like(v))
    return (q * d).reshape(-1, 1)


def q4_asym(x: torch.Tensor, axis: int = 0, B: int = 32, nstep: int = 20, q6: bool = True) -> torch.Tensor:
    """Q4_K-like: v = d * q - m, q in 0..15, per B values along `axis`; d, m >= 0 searched for least squared error
    (llama.cpp make_qkx2_quants grid: iscale = (15 + rmin + k * rdelta) / (max - min), rmin -1, rdelta 0.1, then the
    least-squares refit of d, m for each candidate's q). q6: d, m stored 6-bit per 256 like Q4_K (else exact)."""
    f, back = _q4_blocks(x, axis, B)
    mn = f.amin(-1, keepdim=True).clamp(max=0)
    mx = f.amax(-1, keepdim=True)
    rng = (mx - mn).clamp(min=1e-30)
    best_err = torch.full_like(mx, float("inf")); best_d = rng / 15; best_m = -mn
    for k in range(nstep + 1):
        isc = (15 - 1 + 0.1 * k) / rng
        q = ((f - mn) * isc).round().clamp(0, 15)
        # least squares for v ~ d*q + b (b = -m)
        n = B
        sq, sx, sqq, sqx = q.sum(-1, keepdim=True), f.sum(-1, keepdim=True), (q * q).sum(-1, keepdim=True), (q * f).sum(-1, keepdim=True)
        den = n * sqq - sq * sq
        d = torch.where(den > 0, (n * sqx - sq * sx) / den.clamp(min=1e-30), rng / 15)
        b = ((sx - d * sq) / n).clamp(max=0)
        d = torch.where(den > 0, (sqx - b * sq) / sqq.clamp(min=1e-30), d).clamp(min=0)
        err = ((d * q + b - f) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_d = torch.where(better, d, best_d); best_m = torch.where(better, -b, best_m)
    if q6:
        best_d, best_m = _q6(best_d), _q6(best_m)
    q = torch.where(best_d > 0, ((f + best_m) / best_d.clamp(min=1e-30)).round().clamp(0, 15), torch.zeros_like(f))
    return back(best_d * q - best_m)


def q4_sym(x: torch.Tensor, axis: int = 0, B: int = 32, nstep: int = 20) -> torch.Tensor:
    """Symmetric 15-level (sign + 3-bit magnitude, q in -7..7: a Bfp4_b tile with one fixed exponent holds exactly
    these) times an fp16 scale per B values along `axis`, scale searched (amax/7 * (0.75 .. 1.0)) for least error."""
    f, back = _q4_blocks(x, axis, B)
    amax = f.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    best_err = torch.full_like(amax, float("inf")); best_d = amax / 7
    for k in range(nstep + 1):
        d = (amax / 7 * (0.75 + 0.25 * k / nstep)).to(torch.float16).float()
        err = ((((f / d).round().clamp(-7, 7)) * d - f) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err); best_d = torch.where(better, d, best_d)
    return back((f / best_d).round().clamp(-7, 7) * best_d)


FORMATS.update({
    "q4k_k": Format(lambda x: q4_asym(x, 0), False, 4.5, "Q4_K-like along K (in): int4 + 6-bit scale/min per 32"),
    "q4kn": Format(lambda x: q4_asym(x, 1), False, 4.5, "Q4_K-like along N (out): int4 + 6-bit scale/min per 32"),
    "q4s": Format(lambda x: q4_sym(x, 0), False, 4.5, "symmetric -7..7 x fp16 scale per 32 along K"),
    "q4s_n": Format(lambda x: q4_sym(x, 1), False, 4.5, "symmetric -7..7 x fp16 scale per 32 along N"),
})


def b4f(x: torch.Tensor, G: int = 32, nd: int = 64) -> torch.Tensor:
    """Bfp4_b (tt-metal rounding, exponent per 16 along N) times a fractional scale d = 1 + i/64 per (row k,
    G output columns) [d stored as Bfp8_b: exact]: w ~ d * bfp4(w / d), d searched for least squared error per group.
    Card: d multiplies the activation (x * d[:, j] for output tile j), the weight tiles stay native Bfp4_b."""
    K, N = x.shape
    f = x.float().reshape(K, N // G, G)
    best_err = torch.full(f.shape[:2] + (1,), float("inf"), device=f.device); best = torch.zeros_like(f)
    for i in range(nd):
        d = 1 + i / nd
        r = bfp(f / d, 3) * d
        err = ((r - f) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err); best = torch.where(better, r, best)
    return best.reshape(K, N)


def a15(x: torch.Tensor, axis: int = 1, B: int = 32, nstep: int = 20) -> torch.Tensor:
    """Asymmetric 15 levels: v = d * q + c, q in -7..7 (a fixed-exponent Bfp4_b tile), d, c fp16 per B along axis."""
    f, back = _q4_blocks(x, axis, B)
    mn, mx = f.amin(-1, keepdim=True), f.amax(-1, keepdim=True)
    c0 = (mx + mn) / 2; rng = (mx - mn).clamp(min=1e-30)
    best_err = torch.full_like(mx, float("inf")); best = f
    for k in range(nstep + 1):
        d = (rng / 14 * (0.75 + 0.25 * k / nstep))
        q = ((f - c0) / d).round().clamp(-7, 7)
        # refit d, c by least squares for this q
        n = B; sq, sx, sqq, sqx = q.sum(-1, keepdim=True), f.sum(-1, keepdim=True), (q*q).sum(-1, keepdim=True), (q*f).sum(-1, keepdim=True)
        den = n * sqq - sq * sq
        dd = torch.where(den > 0, (n * sqx - sq * sx) / den.clamp(min=1e-30), d).to(torch.float16).float()
        cc = ((sx - dd * sq) / n).to(torch.float16).float()
        r = ((f - cc) / dd.clamp(min=1e-30)).round().clamp(-7, 7) * dd + cc
        err = ((r - f) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err); best = torch.where(better, r, best)
    return back(best)


FORMATS.update({
    "b4f": Format(b4f, False, 4.77, "Bfp4_b x fractional scale (Bfp8_b) per (k, 32 out cols), on the activation"),
    "a15n": Format(lambda x: a15(x, 1), False, 5.0, "q -7..7 (fixed-exp Bfp4_b) x scale + offset per 32 along N"),
})


def b4fc(x: torch.Tensor, G: int = 32) -> torch.Tensor:
    """b4f plus an offset c per (k, G out cols) (bf16; card: y += x @ C, a [K, N/G] matmul): w ~ c + d * bfp4((w-c)/d)."""
    K, N = x.shape
    f = x.float().reshape(K, N // G, G)
    c = ((f.amax(-1, keepdim=True) + f.amin(-1, keepdim=True)) / 2).to(torch.bfloat16).float()
    return (b4f((f - c).reshape(K, N), G).reshape(K, N // G, G) + c).reshape(K, N)


FORMATS["b4fc"] = Format(b4fc, False, 5.27, "b4f + bf16 offset per (k, 32 out cols)")
FORMATS["a15k"] = Format(lambda x: a15(x, 0), False, 5.0, "q -7..7 (fixed-exp Bfp4_b) x scale + offset per 32 along K (bf16)")


def a15k_parts(x: torch.Tensor, B: int = 32, nstep: int = 20):
    """a15 along K, split for the card: x [K, N] ~ q * d[k // B] + c[k // B]; q int in -7..7 (float tensor), d, c
    [K // B, N] (fp16-rounded). a15(x, 0) == q * d.repeat_interleave(B, 0) + c.repeat... (same search)."""
    K, N = x.shape
    f = x.float().T.contiguous().reshape(-1, B)           # rows = (n, kblock)
    mn, mx = f.amin(-1, keepdim=True), f.amax(-1, keepdim=True)
    c0 = (mx + mn) / 2; rng = (mx - mn).clamp(min=1e-30)
    best_err = torch.full_like(mx, float("inf")); bq, bd, bc = f, mx, mx
    for k in range(nstep + 1):
        d = (rng / 14 * (0.75 + 0.25 * k / nstep))
        q = ((f - c0) / d).round().clamp(-7, 7)
        n = B; sq, sx, sqq, sqx = q.sum(-1, keepdim=True), f.sum(-1, keepdim=True), (q*q).sum(-1, keepdim=True), (q*f).sum(-1, keepdim=True)
        den = n * sqq - sq * sq
        dd = torch.where(den > 0, (n * sqx - sq * sx) / den.clamp(min=1e-30), d).to(torch.float16).float()
        cc = ((sx - dd * sq) / n).to(torch.float16).float()
        qq = ((f - cc) / dd.clamp(min=1e-30)).round().clamp(-7, 7)
        err = ((qq * dd + cc - f) ** 2).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        bq = torch.where(better, qq, bq); bd = torch.where(better, dd, bd); bc = torch.where(better, cc, bc)
    q = bq.reshape(N, K).T.contiguous()
    return q, bd.reshape(N, K // B).T.contiguous(), bc.reshape(N, K // B).T.contiguous()
# CD (step 7): a15k with d, c per 64 along K: half the overhead (+5.9 % expert bytes, ~+1.03 GiB) so it fits the
# card at long context (1.2 GiB free at --ctx 131072).
FORMATS["a15k64"] = Format(lambda x: a15(x, 0, B=64), False, 4.77, "a15k with scale + offset per 64 along K")


def a15k_card(x: torch.Tensor, B: int = 32, nstep: int = 20):
    """a15k exactly as the converter writes it for the card (tools/convert.py --expert-format a15k): the a15k_parts
    search, then d and c rounded to Bfp8_b ([K // B, N], 16-wide blocks along N), then q re-picked against the
    rounded d, c. Returns q (ints -7..7 as float; exact in Bfp4_b), d, c (the Bfp8_b values). x ~ q * d[k//B] + c[k//B]."""
    q, d, c = a15k_parts(x, B, nstep)
    d, c = bfp(d, 7), bfp(c, 7)
    dr, cr = d.repeat_interleave(B, 0), c.repeat_interleave(B, 0)
    q = torch.where(dr != 0, ((x.float() - cr) / torch.where(dr != 0, dr, torch.ones_like(dr))).round().clamp(-7, 7),
                    torch.zeros_like(dr))
    return q, d, c


def _a15kc(x: torch.Tensor, B: int) -> torch.Tensor:
    q, d, c = a15k_card(x, B)
    return q * d.repeat_interleave(B, 0) + c.repeat_interleave(B, 0)


FORMATS["a15kc"] = Format(lambda x: _a15kc(x, 32), False, 5.03, "a15k as converted for the card (Bfp8_b d, c per 32 along K)")
FORMATS["a15kc64"] = Format(lambda x: _a15kc(x, 64), False, 4.77, "a15kc with d, c per 64 along K")
