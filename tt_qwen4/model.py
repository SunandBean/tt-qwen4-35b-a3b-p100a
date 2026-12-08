"""Qwen4-35B-A3B plain greedy decode on one p100a: one token per step, everything on the card except the token
embedding lookup and PLE (host, layer 1).

Structure from tt-qwen3.8-flash-next-p100a tt_qwen38/model.py (hyper-connections, gated attention, GDN through
tt-metal's decode delta-rule helper) at Qwen4 widths, with the MoE of tt-qwen3.6-35b-a3b-p100a (route + active-expert
programs, all 257 experts resident in BFP4: tt_qwen4/kmoe.py). Formulas: ref/model.py (float32 reference).

Every vector is a [1,1,32,N] TILE tensor whose row 0 is the token (rows 1..31 zero). The 4-branch residual is one fp32
[1,4,32,2048] tensor. KV caches grow by one row per step (simple, O(P) per step; the cache for 32,768 positions is
10 layers x 2 x 2 x 32768 x 256 x 2 B = 0.67 GB). QSA: dense while the complete 4-token key blocks fit the 2,048-token
budget; past it the block scores are computed on the card, the top 512 blocks chosen on the host (stable order, ties
to the lowest block as the reference) and applied as an additive mask.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import ttnn

from ref.model import Config, PLEState, Reference

from .kmoe import Moe
from .layout import GROUP

RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


class _HostPLE:
    """Weights view for the host-side PLE (and embedding): PLE tensors dequantized once."""

    def __init__(self, src):
        self.src, self.cfg, self.c = src, src.cfg, {}

    def t(self, n):
        if ".ple." in n:
            if n not in self.c:
                self.c[n] = self.src.t(n)
            return self.c[n]
        return self.src.t(n)

    def rows(self, n, ids):
        return self.src.rows(n, ids)

    def ngram_rows(self, ids, layer=1):
        return self.src.ngram_rows(ids, layer)

    def expert(self, L, e):
        return self.src.expert(L, e)


class Qwen4Card:
    def __init__(self, dev, src, n_layers: int | None = None, max_ctx: int = 32768, verbose: bool = True):
        self.dev, self.src = dev, src
        self.cfg = Config.from_dict(src.cfg)
        if n_layers is not None:
            self.cfg.n_layers = n_layers
        c = self.cfg
        self.H, self.HC = c.hidden, c.hc
        self.max_ctx = max_ctx
        self.host = Reference(_HostPLE(src), threads=1)
        self.host.cfg = c
        self.ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                   fp32_dest_acc_en=True, packer_l1_acc=True)
        self.moe_k = Moe(dev)
        # activations kept in fp32 into matmuls (default: bf16 into every matmul except the fp32 router):
        # "hc" = the hyper-connection read/write matmuls, "all" = every matmul (step 4 PCC recheck, part A2)
        self.fp32 = set(filter(None, os.environ.get("Q4_FP32", "").split(",")))
        self.router_obs = None          # callable(L, host fp32 [n_exp]) to see the router logits
        self.w, self.bytes = {}, 0
        t0 = time.time()
        self._load(verbose)
        if verbose:
            print(f"  weights on the card: {self.bytes / 2**30:.2f} GiB in {time.time() - t0:.0f} s", flush=True)
        self.rope_P = self._rot(c.head_dim)
        self.rope_P128 = self._rot(c.idx_dim)
        m4 = torch.zeros(1, self.HC, 32, self.H)
        m4[:, :, 0] = 1
        self._row0_4 = self._up(m4)
        self._zero_4 = self._up(torch.zeros(1, self.HC, 32, self.H))
        self.y_moe = self._up(torch.zeros(1, 1, 32, self.H))
        self.ctl = self.moe_k.new_ctl()
        from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_ops import (
            recurrent_gated_delta_rule_decode_ttnn,
        )
        self._delta = recurrent_gated_delta_rule_decode_ttnn
        self.reset()

    # ------------------------------------------------------------------ helpers
    def _up(self, t: torch.Tensor, dtype=ttnn.float32, layout=TILE, count=False):
        x = ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=self.dev, memory_config=DRAM)
        if count:
            self.bytes += t.numel() * {ttnn.float32: 4, ttnn.bfloat16: 2, ttnn.bfloat8_b: 1.0625,
                                       ttnn.bfloat4_b: 0.5625}[dtype]
        return x

    def _dev(self, host_tile, per_value: float):
        """host ttnn tile tensor -> card (DRAM)."""
        self.bytes += host_tile.volume() * per_value
        return ttnn.to_device(host_tile, self.dev, memory_config=DRAM)

    def _rot(self, D: int):
        """rotate-half on dims 0..rope_dim-1 of a D-wide head: x @ P = [-x[32:64], x[0:32], 0...]"""
        P = torch.zeros(D, D)
        r = self.cfg.rope_dim // 2
        for i in range(r):
            P[i + r, i] = -1.0
            P[i, i + r] = 1.0
        return self._up(P.reshape(1, 1, D, D), ttnn.bfloat16)

    def _pad32(self, rm):
        r = rm.shape[2]
        if r % 32:
            rm = ttnn.pad(rm, [(0, 0), (0, 0), (0, 32 - r % 32), (0, 0)], 0.0)
        return ttnn.to_layout(rm, TILE)

    def _bvec(self, v: torch.Tensor, dtype=ttnn.float32):
        """[N] -> [1,1,1,N] tile that broadcasts over rows."""
        rm = ttnn.from_torch(v.float().reshape(1, 1, 1, -1).contiguous(), dtype=dtype, layout=RM, device=self.dev,
                             memory_config=DRAM)
        return ttnn.to_layout(rm, TILE)

    def _row(self, t, n: int | None = None) -> torch.Tensor:
        """row 0 of a [1,1,32,N] tile -> host fp32 [N] (fp32 transfer)."""
        x = ttnn.to_torch(t).float()[0, 0, 0]
        return x if n is None else x[:n]

    def _heads(self, t, n_rows: int, width: int, start: int = 0, rm: bool = False):
        """row 0 columns [start, start + n_rows*width) of [1,1,32,N] -> [1,1,n_rows,width] (TILE, or RM)."""
        r = ttnn.to_layout(t, RM)
        r = ttnn.slice(r, [0, 0, 0, start], [1, 1, 1, start + n_rows * width])
        r = ttnn.reshape(r, [1, 1, n_rows, width])
        return r if rm else self._pad32(r)

    def _flat(self, t, n_rows: int, width: int):
        """[1,1,>=n_rows,width] -> [1,1,32,n_rows*width] (row 0)."""
        r = ttnn.to_layout(t, RM)
        r = ttnn.slice(r, [0, 0, 0, 0], [1, 1, n_rows, width])
        r = ttnn.reshape(r, [1, 1, 1, n_rows * width])
        return self._pad32(r)

    def _mm(self, a, b, dtype=ttnn.float32, hc: bool = False):
        keep = "all" in self.fp32 or (hc and "hc" in self.fp32)
        if a.dtype != ttnn.bfloat16 and not keep:
            a = ttnn.typecast(a, ttnn.bfloat16)
        return ttnn.matmul(a, b, dtype=dtype, compute_kernel_config=self.ck)

    def _norm(self, x, w):
        """RMS over the last dim (fp32, HiFi4) times a broadcast weight row."""
        return ttnn.multiply(ttnn.rms_norm(x, epsilon=self.cfg.eps, compute_kernel_config=self.ck), w)

    def _rope(self, t, cos, sin, P):
        return ttnn.add(ttnn.multiply(t, cos), ttnn.multiply(self._mm(t, P), sin))

    def _cos_sin(self, pos: int, D: int):
        c = self.cfg
        inv = 1.0 / (c.rope_theta ** (torch.arange(0, c.rope_dim, 2, dtype=torch.float32) / c.rope_dim))
        ang = torch.tensor(float(pos)) * inv
        cos, sin = torch.ones(D), torch.zeros(D)
        cos[: c.rope_dim] = torch.cat([ang.cos(), ang.cos()])
        sin[: c.rope_dim] = torch.cat([ang.sin(), ang.sin()])
        return self._bvec(cos), self._bvec(sin)

    # ------------------------------------------------------------------ weights
    def _dense(self, *names):
        """BFP8 [1,1,in,sum(out)] from one or more [out, in] projections (column concat is exact: tile-aligned)."""
        if len(names) == 1:
            return self._dev(self.src.dense_tile(names[0]), 1.0625)
        parts = [ttnn.to_torch(self.src.dense_tile(n)).float() for n in names]
        x = torch.cat(parts, -1)
        return self._up(x, ttnn.bfloat8_b, count=True)

    def _vec1p(self, name, shape=None):
        v = 1.0 + self.src.t(name).reshape(-1)
        return self._up(v.reshape(shape or (1, 1, 1, -1)), count=True)

    def _hc(self, p: str, combine: bool = True):
        """hyper-connection weights split per branch b: Rn_b @ down_b, lo @ up_b, Rn_b @ inj_b (padded to 32 cols);
        the norm weight carries the 1/HC of the branch mean / silu(down/HC) / sigmoid(inject/HC)."""
        H, HC = self.H, self.HC
        w = {"norm": self._up(((1.0 + self.src.t(p + "hc_norm.weight")) / HC).reshape(1, HC, 1, H), count=True)}
        dn = ttnn.to_torch(self.src.dense_tile(p + "input_mix_weight_down.weight")).float()     # [1,1,4H,lr]
        w["down"] = self._up(dn.reshape(1, HC, H, -1), ttnn.bfloat8_b, count=True)
        up = ttnn.to_torch(self.src.dense_tile(p + "input_mix_weight_up.weight")).float()       # [1,1,lr,4H]
        w["up"] = self._up(up.reshape(up.shape[-2], HC, H).permute(1, 0, 2)[None], ttnn.bfloat8_b, count=True)
        if combine:
            inj = self.src.t(p + "block_inject_weight.weight").T                                 # [4H, 4]
            x = torch.zeros(HC * H, 32)
            x[:, :HC] = inj
            w["inj"] = self._up(x.reshape(1, HC, H, 32), ttnn.bfloat16, count=True)
        return w

    def _load(self, verbose):
        c, w, src = self.cfg, self.w, self.src
        t0 = time.time()
        for L in range(c.n_layers):
            p = f"layers.{L}."
            w[p + "hca"] = self._hc(p + "attn_hyper_connection.")
            w[p + "hcm"] = self._hc(p + "mlp_hyper_connection.")
            if c.is_attention(L):
                a = p + "self_attn."
                w[a + "q"] = self._dense(a + "q_proj.weight")                                   # [2048, 8192]
                w[a + "kv"] = self._dense(a + "k_proj.weight", a + "v_proj.weight")             # [2048, 1024]
                w[a + "o"] = self._dense(a + "o_proj.weight")
                w[a + "idx"] = self._dense(a + "indexer.index_qk_proj.weight")                  # [2048, 640]
                w[a + "q_norm"] = self._vec1p(a + "q_norm.weight")
                w[a + "k_norm"] = self._vec1p(a + "k_norm.weight")
                w[a + "iq_norm"] = self._vec1p(a + "indexer.q_layernorm.weight")
                w[a + "ik_norm"] = self._vec1p(a + "indexer.k_layernorm.weight")
            else:
                g = p + "linear_attn."
                w[g + "qkv"] = self._dense(g + "in_proj_qkv.weight")                            # [2048, 8192]
                w[g + "z"] = self._dense(g + "in_proj_z.weight")                                # [2048, 4096]
                w[g + "ab"] = self._dense(g + "in_proj_a.weight", g + "in_proj_b.weight")       # [2048, 64]
                w[g + "out"] = self._dense(g + "out_proj.weight")                               # [4096, 2048]
                conv = src.t(g + "conv1d.weight")[:, 0, :]                                       # [8192, 4]
                for k in range(conv.shape[1]):
                    w[g + f"conv{k}"] = self._up(conv[:, k].reshape(1, 1, 1, -1), count=True)
                w[g + "neg_a"] = self._up((-src.t(g + "A_log").exp()).reshape(1, 1, 1, -1), count=True)
                w[g + "dt"] = self._up(src.t(g + "dt_bias").reshape(1, 1, 1, -1), count=True)
                w[g + "norm"] = self._up(src.t(g + "norm.weight").reshape(1, 1, 1, -1), count=True)
            m = p + "mlp."
            r = torch.zeros(self.H, c.n_exp + 32)
            r[:, : c.n_exp] = src.t(m + "gate.weight").T
            r[:, c.n_exp] = src.t(m + "shared_expert_gate.weight").reshape(-1)
            w[m + "router"] = self._up(r.reshape(1, 1, self.H, -1), count=True)
            for kind, per in (("gate_up", 0.5625), ("down", 0.5625)):
                parts = [self._dev(src.expert_group(L, kind, g), per) for g in range(c.n_exp // GROUP + 1)]
                w[m + kind] = ttnn.concat(parts, dim=1, memory_config=DRAM)                   # [1,257,in,out]
                for q in parts:
                    ttnn.deallocate(q)
            if verbose and (L % 8 == 7 or L == c.n_layers - 1):
                print(f"  weights: layer {L} {self.bytes / 2**30:.2f} GiB {time.time() - t0:.0f} s", flush=True)
        w["mixer"] = self._hc("hyper_connection_mixer.", combine=False)
        w["lm_head"] = self._dense("lm_head.weight")                                            # [2048, 248320]

    # ------------------------------------------------------------------ state
    def reset(self):
        self.pos = 0
        self.gdn_S, self.gdn_hist, self.kv, self.ikraw, self.bk = {}, {}, {}, {}, {}
        self.ple_state: PLEState | None = None
        self.selected = {}

    def _R_from_host(self, v: torch.Tensor):
        rm = ttnn.from_torch(v.float().reshape(1, self.HC, 1, self.H).contiguous(), dtype=ttnn.float32, layout=RM,
                             device=self.dev, memory_config=DRAM)
        return ttnn.to_layout(ttnn.pad(rm, [(0, 0), (0, 0), (0, 31), (0, 0)], 0.0), TILE)

    def _R_to_host(self, R) -> torch.Tensor:
        return ttnn.to_torch(R).float()[0, :, 0].reshape(-1)

    # ------------------------------------------------------------------ blocks
    def hc_read(self, R, w):
        Rn = self._norm(R, w["norm"])                                                       # Rn / HC
        lo = ttnn.silu(ttnn.sum(self._mm(Rn, w["down"], hc=True), dim=1, keepdim=True))             # [1,1,32,256]
        g = ttnn.sigmoid(self._mm(ttnn.repeat(lo, ttnn.Shape([1, self.HC, 1, 1])), w["up"], hc=True))   # [1,4,32,2048]
        return ttnn.sum(ttnn.multiply(g, Rn), dim=1, keepdim=True), Rn

    def hc_write(self, R, Rn, y, w):
        cc = ttnn.sum(self._mm(Rn, w["inj"], hc=True), dim=1, keepdim=True)                         # [1,1,32,32], cols 0..3
        coef = ttnn.multiply(ttnn.sigmoid(cc), 2.0)
        coef = ttnn.slice(ttnn.permute(coef, (0, 3, 2, 1)), [0, 0, 0, 0], [1, self.HC, 32, 1])   # [1,4,32,1]
        out = ttnn.add(R, ttnn.multiply(ttnn.repeat(y, ttnn.Shape([1, self.HC, 1, 1])), coef))
        return ttnn.where(self._row0_4, out, self._zero_4)

    def gdn(self, L, x):
        c, w = self.cfg, self.w
        p = f"layers.{L}.linear_attn."
        nk, nv, dk, dv = c.lin_nk, c.lin_nv, c.lin_dk, c.lin_dv
        qkv = self._mm(x, w[p + "qkv"])                                                     # [1,1,32,8192]
        hist = self.gdn_hist.get(L)
        if hist is None:
            z = ttnn.multiply(qkv, 0.0)
            hist = [z] * (c.conv_k - 1)
        conv = ttnn.multiply(qkv, w[p + f"conv{c.conv_k - 1}"])
        for k in range(c.conv_k - 1):
            conv = ttnn.add(conv, ttnn.multiply(hist[k], w[p + f"conv{k}"]))
        self.gdn_hist[L] = hist[1:] + [qkv]
        conv = ttnn.silu(conv)
        rep = nv // nk                                                                      # value head h -> key h // 2
        q = self._pad32(ttnn.repeat_interleave(self._heads(conv, nk, dk, 0, rm=True), rep, dim=2))
        k = self._pad32(ttnn.repeat_interleave(self._heads(conv, nk, dk, nk * dk, rm=True), rep, dim=2))
        v = self._heads(conv, nv, dv, 2 * nk * dk)
        ab = self._mm(x, w[p + "ab"])                                                       # [1,1,32,64]: a | b
        a_ = self._heads(ab, 1, nv, 0)
        beta = ttnn.sigmoid(self._heads(ab, 1, nv, nv))
        g = ttnn.multiply(ttnn.softplus(ttnn.add(a_, w[p + "dt"])), w[p + "neg_a"])        # log decay
        g = ttnn.to_layout(ttnn.reshape(ttnn.slice(ttnn.to_layout(g, RM), [0, 0, 0, 0], [1, 1, 1, nv]), [1, 1, nv]),
                           TILE)
        beta = ttnn.to_layout(ttnn.reshape(ttnn.slice(ttnn.to_layout(beta, RM), [0, 0, 0, 0], [1, 1, 1, nv]),
                                           [1, 1, nv]), TILE)
        o, S = self._delta(q, k, v, beta, g, scale=None, initial_state=self.gdn_S.get(L), device=self.dev,
                           high_precision=True)
        self.gdn_S[L] = ttnn.to_memory_config(S, DRAM)
        o = ttnn.reshape(o, [1, 1, nv, dv])
        o = self._norm(o, w[p + "norm"])
        zt = self._heads(self._mm(x, w[p + "z"]), nv, dv)
        y = ttnn.multiply(o, ttnn.sigmoid(zt))                                              # output_gate_type sigmoid
        return self._mm(self._flat(y, nv, dv), w[p + "out"])

    def attn(self, L, x, cs):
        c, w = self.cfg, self.w
        p = f"layers.{L}.self_attn."
        NQ, NKV, D = c.n_head, c.n_kv, c.head_dim
        cos, sin, cos_i, sin_i = cs
        P = self.pos + 1
        if P > self.max_ctx:
            raise RuntimeError(f"context {P} > max_ctx {self.max_ctx}")
        qg = self._mm(x, w[p + "q"])                                                        # [1,1,32,8192]
        rm = ttnn.reshape(ttnn.slice(ttnn.to_layout(qg, RM), [0, 0, 0, 0], [1, 1, 1, NQ * 2 * D]), [1, 1, NQ, 2 * D])
        q = self._pad32(ttnn.slice(rm, [0, 0, 0, 0], [1, 1, NQ, D]))
        gate = self._pad32(ttnn.slice(rm, [0, 0, 0, D], [1, 1, NQ, 2 * D]))
        q = self._rope(self._norm(q, w[p + "q_norm"]), cos, sin, self.rope_P)
        kvf = self._mm(x, w[p + "kv"])                                                      # [1,1,32,1024]: k | v
        k = self._heads(kvf, NKV, D)
        v = self._heads(ttnn.typecast(kvf, ttnn.bfloat16), NKV, D, NKV * D, rm=True)        # RM bf16 [1,1,2,256]
        k = ttnn.typecast(self._rope(self._norm(k, w[p + "k_norm"]), cos, sin, self.rope_P), ttnn.bfloat16)
        k = ttnn.reshape(ttnn.slice(ttnn.to_layout(k, RM), [0, 0, 0, 0], [1, 1, NKV, D]), [1, NKV, 1, D])
        v = ttnn.reshape(v, [1, NKV, 1, D])
        Kc, Vc = self.kv.get(L, (None, None))
        Kc = k if Kc is None else ttnn.concat([Kc, k], dim=2)                               # RM bf16 [1,2,P,256]
        Vc = v if Vc is None else ttnn.concat([Vc, v], dim=2)
        self.kv[L] = (Kc, Vc)
        mask = self._qsa_mask(L, x, P, cos_i, sin_i)                                        # [1,1,1,Ppad] or None
        Kt, Vt = self._pad32(Kc), self._pad32(Vc)
        Ppad = Kt.shape[2]
        if mask is None and Ppad > P:
            m = torch.zeros(Ppad)
            m[P:] = -1e30
            mask = self._bvec(m, ttnn.bfloat16)
        qh = ttnn.reshape(ttnn.slice(ttnn.to_layout(q, RM), [0, 0, 0, 0], [1, 1, NQ, D]), [1, NKV, NQ // NKV, D])
        qh = self._pad32(qh)
        sc = ttnn.multiply(self._mm(qh, ttnn.transpose(Kt, -2, -1)), 1.0 / math.sqrt(D))  # [1,2,32,Ppad]
        if mask is not None:
            sc = ttnn.add(sc, mask)
        pr = ttnn.softmax(sc, dim=-1)
        o = self._mm(pr, Vt)                                                                # [1,2,32,256]
        o = ttnn.reshape(ttnn.slice(ttnn.to_layout(o, RM), [0, 0, 0, 0], [1, NKV, NQ // NKV, D]), [1, 1, NQ, D])
        o = ttnn.multiply(self._pad32(o), ttnn.sigmoid(gate))
        return self._mm(self._flat(o, NQ, D), w[p + "o"])

    def _qsa_mask(self, L, x, P, cos_i, sin_i):
        """indexer: keep raw keys, pool each completed 4-token block on the card; past the budget pick blocks."""
        c, w = self.cfg, self.w
        p = f"layers.{L}.self_attn."
        G, Di, NI = c.compress, c.idx_dim, c.idx_heads
        budget = c.idx_budget // G
        iqk = self._mm(x, w[p + "idx"])                                                     # [1,1,32,640]
        raw = self.ikraw.setdefault(L, [])
        raw.append(ttnn.slice(iqk, [0, 0, 0, NI * Di], [1, 1, 32, (NI + 1) * Di]))         # row 0 = raw key
        if P % G == 0:                                                                       # block P/G - 1 complete
            b = P // G - 1
            pooled = raw[0]
            for r in raw[1:]:
                pooled = ttnn.add(pooled, r)
            pooled = self._norm(ttnn.multiply(pooled, 1.0 / G), w[p + "ik_norm"])
            bc, bs = self._cos_sin(b * G, Di)
            bkey = self._rope(pooled, bc, bs, self.rope_P128)
            row = ttnn.slice(ttnn.to_layout(bkey, RM), [0, 0, 0, 0], [1, 1, 1, Di])
            self.bk[L] = row if L not in self.bk else ttnn.concat([self.bk[L], row], dim=2)   # RM [1,1,nb,128]
            self.ikraw[L] = []
        complete = P // G
        if complete <= budget:
            return None
        iq = self._heads(iqk, NI, Di)                                                       # [1,1,32(4),128]
        iq = self._rope(self._norm(iq, w[p + "iq_norm"]), cos_i, sin_i, self.rope_P128)
        bk = self._pad32(self.bk[L])
        sc = ttnn.to_torch(self._mm(iq, ttnn.transpose(bk, -2, -1))).float()[0, 0, :NI, :complete]
        sc = torch.relu(sc).sum(0) / math.sqrt(Di)
        chosen = sc.sort(descending=True, stable=True).indices[:budget]
        Ppad = (P + 31) // 32 * 32
        m = torch.full((Ppad,), -1e30)
        for blk in chosen.tolist():
            m[blk * G: (blk + 1) * G] = 0.0
        m[complete * G: P] = 0.0
        self.selected[L] = int((m == 0).sum())
        return self._bvec(m, ttnn.bfloat16)

    def moe(self, L, x):
        m = f"layers.{L}.mlp."
        lg = ttnn.matmul(x, self.w[m + "router"], dtype=ttnn.float32, compute_kernel_config=self.ck)   # fp32 [32, 288]
        if self.router_obs is not None:
            self.router_obs(L, self._row(lg, self.cfg.n_exp))
        self.moe_k.route(lg, self.ctl, 1)
        x16 = ttnn.typecast(x, ttnn.bfloat16)
        self.moe_k.experts(x16, self.w[m + "gate_up"], self.w[m + "down"], self.ctl, self.y_moe)
        return self.y_moe

    def ple(self, R, token):
        Rh = self._R_to_host(R)[None]
        d, self.ple_state = self.host.ple(Rh, [token], self.ple_state)
        return ttnn.add(R, self._R_from_host(d[0]))

    # ------------------------------------------------------------------ one token
    def step(self, token: int, observe=None, inject=None, logits: bool = True):
        """Run one token; returns host fp32 logits [V] (or the argmax when logits=False).
        observe(L, R_host) sees the residual after each layer; inject(L) may return a host [4H] residual to load
        before layer L (isolated-layer checks)."""
        c, w = self.cfg, self.w
        e = self.src.rows("embed_tokens.weight", [token])[0]
        R = self._R_from_host(e.repeat(self.HC))
        cs = (*self._cos_sin(self.pos, c.head_dim), *self._cos_sin(self.pos, c.idx_dim))
        for L in range(c.n_layers):
            if inject is not None:
                r = inject(L)
                if r is not None:
                    R = self._R_from_host(r)
            if L == c.ple_layer:
                R = self.ple(R, token)
            p = f"layers.{L}."
            x, Rn = self.hc_read(R, w[p + "hca"])
            y = self.attn(L, x, cs) if c.is_attention(L) else self.gdn(L, x)
            R = self.hc_write(R, Rn, y, w[p + "hca"])
            x, Rn = self.hc_read(R, w[p + "hcm"])
            R = self.hc_write(R, Rn, self.moe(L, x), w[p + "hcm"])
            if observe is not None:
                observe(L, self._R_to_host(R))
        self.R_final = R
        self.pos += 1
        h, _ = self.hc_read(R, w["mixer"])
        lg = self._mm(h, w["lm_head"])
        if not logits:
            rm = ttnn.slice(ttnn.to_layout(lg, RM), [0, 0, 0, 0], [1, 1, 1, lg.shape[-1]])
            return int(ttnn.to_torch(ttnn.argmax(rm, dim=-1)).reshape(-1)[0])
        return self._row(lg, c.vocab)
