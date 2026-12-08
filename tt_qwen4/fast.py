"""Qwen4-35B-A3B on one p100a, traced: a T-row pass over persistent state, then commit(n).

Design from tt-qwen3.6-35b-a3b-p100a tt_qwen36/q36/model.py (same author): a pass reads T consecutive tokens at
positions pos..pos+T-1 through all 40 layers and the LM head without moving the recurrent state; commit(n) keeps the
first n rows (GDN state + conv history, PLE conv history, position). Pass and commit are each one trace. Qwen4 parts on
top of it (formulas: ref/model.py):
  - hyper-connections: the residual is one fp32 [1,4,32,2048] tensor (4 branches x 32 rows), read/write as in
    tt_qwen4/model.py; rows >= T are zeroed after every write.
  - PLE (layer 1) on the card: the host only looks up the n-gram table rows of the T tokens (known before the pass)
    and writes them with the embedding rows into one input buffer; key / value projections, gate, the dilated causal
    conv (taps t-9, t-6, t-3, t over a 9-row history) run on the card.
  - attention: K/V rows written by the kvw row writer into preallocated [2,1,S,256] bf16 caches, paged SDPA-decode
    with 2T users (row r, KV head h), cur_pos = pos + r: causal. The QSA indexer's raw keys go to a [1,1,S,128] bf16
    cache every pass. While every row's complete 4-token blocks fit the 2,048-token budget (pos + T <= 2,051) QSA is
    dense and the pass is traced. Past that the same code runs untraced: block keys are pooled from the raw-key cache
    on the card, the block scores read to the host, the top 512 blocks chosen (stable order, as the reference) and the
    attention done as masked matmul + softmax on the card.
  - GDN: the chunk form of the gated delta rule over the T rows (ops path of q36/model.py, see its docstring), with
    Qwen4's sigmoid output gate.
Host per pass: one write of embedding + n-gram rows, one of the RoPE rows, one of the positions; one argmax read.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import ttnn

from ref.model import PLEState
from ref.weights import MTP_LAYER

from .kkv import KvWrite
from .model import DRAM, RM, TILE, Qwen4Card

NB = 32          # KV page size


class Qwen4Fast(Qwen4Card):
    def __init__(self, dev, src, T: int = 1, max_ctx: int = 32768, n_layers: int | None = None, verbose: bool = True,
                 mtp: bool = False):
        self.T = T
        self.mtp_on = mtp                     # load the MTP block (layer 40, tools/convert.py) and its pass (seg_mtp)
        assert 1 <= T <= 23, "T rows per pass: 1..23 (PLE conv: 9 history rows + T rows in one 32-row tile)"
        self.always_qsa = False               # prompt reader (sibling): every pass through the on-card QSA path
        self.force_qsa = False
        # soft | ck (step 5: fp32 mask over the bucket, HiFi4 softmax) | sdpa | track L, only each row's selected keys
        # packed (kqsa.py): gather (ck numerics over the packed keys) | gsdpa (paged SDPA decode over them)
        self.qsa_att = os.environ.get("Q4_QSA_ATT", "gather")          # ck = the step-5 path
        self.qsa_gmin = int(os.environ.get("Q4_QSA_GMIN", "8192"))   # gather / gsdpa only for buckets >= this (ck below)
        self.qsa_probe = False               # untraced checks: count the on-card QSA selection (host read)
        self.qsa_dev = os.environ.get("Q4_QSA", "card") == "card"                 # host: the step-4 untraced path
        fz = os.environ.get("Q4_FUSED", "gdn,hcw,fold,bsum,hcr")                  # see _alloc; _hc needs it at load
        self.fz = set() if fz == "0" else set(fz.split(","))
        super().__init__(dev, src, n_layers=n_layers, max_ctx=max_ctx, verbose=verbose)
        self.S = max_ctx
        self._alloc()
        self.traces = None
        self.reset()

    # ------------------------------------------------------------------ weights (fused layouts)
    def _load(self, verbose):
        c, w, src = self.cfg, self.w, self.src
        t0 = time.time()
        H, HC = self.H, self.HC
        for L in list(range(c.n_layers)) + ([MTP_LAYER] if self.mtp_on else []):
            p = f"layers.{L}."
            w[p + "hca"] = self._hc(p + "attn_hyper_connection.")
            w[p + "hcm"] = self._hc(p + "mlp_hyper_connection.")
            if L == MTP_LAYER or c.is_attention(L):
                a = p + "self_attn."
                # q|gate (8192) | k (512) | v (512) | indexer q (512) + raw key (128)  = 9856 columns
                w[a + "in"] = self._dense(a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight",
                                          a + "indexer.index_qk_proj.weight")
                w[a + "o"] = self._dense(a + "o_proj.weight")
                for n, t in (("q_norm", "q_norm"), ("k_norm", "k_norm"), ("iq_norm", "indexer.q_layernorm"),
                             ("ik_norm", "indexer.k_layernorm")):
                    w[a + n] = self._vec1p(a + t + ".weight")
            else:
                g = p + "linear_attn."
                # qkv (8192) | z (4096) | a (32) | b (32) = 12352 columns
                w[g + "in"] = self._dense(g + "in_proj_qkv.weight", g + "in_proj_z.weight", g + "in_proj_a.weight",
                                          g + "in_proj_b.weight")
                w[g + "out"] = self._dense(g + "out_proj.weight")
                conv = src.t(g + "conv1d.weight")[:, 0, :]
                for k in range(conv.shape[1]):
                    w[g + f"conv{k}"] = self._up(conv[:, k].reshape(1, 1, 1, -1), count=True)
                w[g + "neg_a"] = self._up((-src.t(g + "A_log").exp()).reshape(1, 1, 1, -1), count=True)
                w[g + "dt"] = self._up(src.t(g + "dt_bias").reshape(1, 1, 1, -1), count=True)
                w[g + "norm"] = self._up(src.t(g + "norm.weight").reshape(1, 1, 1, -1), count=True)
            if L == c.ple_layer:
                e = p + "ple."
                kp = ttnn.to_torch(src.dense_tile(e + "key_proj.weight")).float()             # [1,1,2048,4H]
                w[e + "key"] = self._up(kp.reshape(kp.shape[-2], HC, H).permute(1, 0, 2)[None], ttnn.bfloat8_b,
                                        count=True)                                            # [1,4,2048,H]
                w[e + "val"] = self._dense(e + "value_proj.weight")                             # [1,1,2048,H]
                for n in ("norm_key", "norm_query", "norm_conv"):
                    w[e + n] = self._up((1.0 + src.t(e + n + ".weight")).reshape(1, HC, 1, H), count=True)
                cw = src.t(e + "conv1d.weight")[:, 0, :]                                         # [4H, 4]
                for k in range(cw.shape[1]):
                    w[e + f"conv{k}"] = self._up(cw[:, k].reshape(1, HC, 1, H), count=True)
            m = p + "mlp."
            r = torch.zeros(H, c.n_exp + 32)
            r[:, : c.n_exp] = src.t(m + "gate.weight").T
            r[:, c.n_exp] = src.t(m + "shared_expert_gate.weight").reshape(-1)
            w[m + "router"] = self._up(r.reshape(1, 1, H, -1), count=True)
            from .layout import GROUP
            for kind in ("gate_up", "down"):
                parts = [self._dev(src.expert_group(L, kind, gi), 0.5625) for gi in range(c.n_exp // GROUP + 1)]
                w[m + kind] = ttnn.concat(parts, dim=1, memory_config=DRAM)
                for q in parts:
                    ttnn.deallocate(q)
                dcs = [src.expert_group_dc(L, kind, gi) for gi in range(c.n_exp // GROUP + 1)] \
                    if hasattr(src, "expert_group_dc") else [None]
                if dcs[0] is not None:                      # step 7 a15k tensor: q above + scale / offset (Bfp8_b)
                    if kind == "down" and dcs[0].shape[-2] == 16:    # a15k64: 2 experts per tile (kmoe.pack_down_dc)
                        from .kmoe import pack_down_dc
                        dch = pack_down_dc(torch.cat([ttnn.to_torch(d).float() for d in dcs], 1))
                        w[m + kind + "_dc"] = self._up(dch, ttnn.bfloat8_b, count=True)
                    else:
                        parts = [self._dev(d, 1.0625) for d in dcs]
                        w[m + kind + "_dc"] = ttnn.concat(parts, dim=1, memory_config=DRAM)
                        for q in parts:
                            ttnn.deallocate(q)
            if verbose and (L % 8 == 7 or L == c.n_layers - 1):
                print(f"  weights: layer {L} {self.bytes / 2**30:.2f} GiB {time.time() - t0:.0f} s", flush=True)
        w["mixer"] = self._hc("hyper_connection_mixer.", combine=False)
        w["lm_head"] = self._dense("lm_head.weight")
        if self.mtp_on:                       # MTP block extras (ref/model.py Reference.mtp)
            w["mtp.fc_e"] = self._dense("mtp.fc_embedding.weight")
            w["mtp.fc_h"] = self._dense("mtp.fc_hidden.weight")
            w["mtp.pre_e"] = self._vec1p("mtp.pre_fc_norm_embedding.weight")
            w["mtp.pre_h"] = self._vec1p("mtp.pre_fc_norm_hidden.weight", (1, HC, 1, H))      # RMS per branch
            w["mtp.mixer"] = self._hc("mtp.hyper_connection_mixer.", combine=False)

    def _hc(self, p: str, combine: bool = True):
        if "hcr" in self.fz:
            return self._hc_fused(p, combine)
        return self._hc_ops(p, combine)

    def _hc_fused(self, p: str, combine: bool):
        """Q4_FUSED token hcr (khc.HcRead): the norm weight folded into the down (+ inject) weights, bf16
        dnw [1,4,H,lr(+32)]; up BFP8 as the ops path; wfull [1,4,32,H] fp32 = the norm weight with rows repeated."""
        from .khc import HcRead
        H, HC = self.H, self.HC
        wn = (1.0 + self.src.t(p + "hc_norm.weight")).reshape(HC, H) / HC
        dn = ttnn.to_torch(self.src.dense_tile(p + "input_mix_weight_down.weight")).float().reshape(HC, H, -1)
        lr = dn.shape[-1]
        if combine:
            x = torch.zeros(HC, H, lr + 32)
            x[..., :lr] = dn
            x[..., lr: lr + HC] = self.src.t(p + "block_inject_weight.weight").T.reshape(HC, H, HC)
            dn = x
        dnw, wfull = HcRead.weights(dn, wn)
        up = ttnn.to_torch(self.src.dense_tile(p + "input_mix_weight_up.weight")).float()
        return {"dnw": self._up(dnw, ttnn.bfloat16, count=True), "wfull": self._up(wfull, count=True),
                "up": self._up(up.reshape(up.shape[-2], HC, H).permute(1, 0, 2)[None], ttnn.bfloat8_b, count=True)}

    def _hc_ops(self, p: str, combine: bool = True):
        """as Qwen4Card._hc, but the inject weights ride in the down matmul: dninj [1,4,H,lr+32] bf16 (BFP8 down values
        are exact in bf16), columns lr..lr+3 = Rn_b @ inj_b, so the HC write needs no matmul of its own."""
        if not combine or "fold" not in self.fz:
            return super()._hc(p, combine)
        w = super()._hc(p, combine=False)
        H, HC = self.H, self.HC
        dn = ttnn.to_torch(w["down"]).float()                                                 # [1,4,H,lr]
        inj = self.src.t(p + "block_inject_weight.weight").T.reshape(HC, H, HC)              # [4, H, 4] (b, k, j)
        x = torch.zeros(1, HC, H, dn.shape[-1] + 32)
        x[..., : dn.shape[-1]] = dn
        x[0, :, :, dn.shape[-1]: dn.shape[-1] + HC] = inj
        ttnn.deallocate(w["down"])
        self.bytes -= dn.numel() * 1.0625
        w["down"] = self._up(x, ttnn.bfloat16, count=True)
        w["lr"] = dn.shape[-1]
        return w

    def _bsum(self, t):
        """sum over the 4 branches (dim 1) as slices + adds: 43 us vs 121 us for ttnn.sum at [1,4,32,2048]"""
        if "bsum" not in self.fz:
            return ttnn.sum(t, dim=1, keepdim=True)
        W = t.shape[-1]
        s = [ttnn.slice(t, [0, b, 0, 0], [1, b + 1, 32, W]) for b in range(self.HC)]
        return ttnn.add(ttnn.add(s[0], s[1]), ttnn.add(s[2], s[3]))

    def hc_read(self, R, w):
        if "dnw" in w:                                                                      # Q4_FUSED hcr
            x, cc = self.hr[w["dnw"].shape[-1] // 32](R, w["dnw"], w["up"], w["wfull"])
            return x, (None, cc)
        Rn = self._norm(R, w["norm"])                                                       # Rn / HC
        d = self._bsum(self._mm(Rn, w["down"], hc=True))                                    # [1,1,32,lr(+32)]
        lr = w.get("lr", d.shape[-1])
        lo = ttnn.silu(ttnn.slice(d, [0, 0, 0, 0], [1, 1, 32, lr]) if "lr" in w else d)
        g = ttnn.sigmoid(self._mm(ttnn.repeat(lo, ttnn.Shape([1, self.HC, 1, 1])), w["up"], hc=True))
        cc = ttnn.slice(d, [0, 0, 0, lr], [1, 1, 32, lr + 32]) if "lr" in w else None
        return self._bsum(ttnn.multiply(g, Rn)), (Rn, cc)

    # ------------------------------------------------------------------ buffers
    def _alloc(self):
        c, T, z, S = self.cfg, self.T, torch.zeros, self.S
        H, HC = self.H, self.HC
        self.attn_layers = [L for L in range(c.n_layers) if c.is_attention(L)]
        self.gdn_layers = [L for L in range(c.n_layers) if not c.is_attention(L)]
        NV, DK = c.lin_nv, c.lin_dk
        self.QKV = 2 * c.lin_nk * DK + NV * c.lin_dv
        # persistent state
        kv_layers = self.attn_layers + ([MTP_LAYER] if self.mtp_on else [])     # MTP: its own cache, cell c at c
        self.kc = {L: self._up(z(c.n_kv, 1, S, c.head_dim), ttnn.bfloat16) for L in kv_layers}
        self.vc = {L: self._up(z(c.n_kv, 1, S, c.head_dim), ttnn.bfloat16) for L in kv_layers}
        self.ik = {L: self._up(z(1, 1, S, c.idx_dim), ttnn.bfloat16) for L in kv_layers}
        self.Sg = {L: self._up(z(1, NV, DK, c.lin_dv)) for L in self.gdn_layers}
        self.hist3 = {L: self._up(z(1, 1, 32, self.QKV)) for L in self.gdn_layers}
        self.hist9 = self._up(z(1, HC, 32, H))                       # PLE conv history, rows 0..8
        self._zS, self._zh, self._z9 = self._up(z(1, NV, DK, c.lin_dv)), self._up(z(1, 1, 32, self.QKV)), \
            self._up(z(1, HC, 32, H))
        # constants
        e = torch.eye(32)
        sh = lambda k: torch.diag(torch.ones(32 - k), -k)                                   # row r <- row r - k
        up = lambda k: torch.diag(torch.ones(32 - k), k)                                    # row r <- row r + k
        self.c_sh3 = self._up(sh(3).reshape(1, 1, 32, 32))
        self.c_up = [self._up(up(k).reshape(1, 1, 32, 32)) for k in range(4)]
        self.c_sh9 = self._up(sh(9).expand(1, HC, 32, 32).contiguous())
        self.c_up9 = [self._up(up(3 * k).expand(1, HC, 32, 32).contiguous()) for k in range(4)]
        tril = torch.tril(torch.ones(32, 32))
        self.c_cumsum = self._up(tril.reshape(1, 1, 32, 32))
        self.c_tril = self._up(tril.expand(1, NV, 32, 32).contiguous())
        self.c_stril = self._up((tril - e).expand(1, NV, 32, 32).contiguous())
        self.c_eye = self._up(e.expand(1, NV, 32, 32).contiguous())
        self.sdpa_cfg = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8, 8), exp_approx_mode=False,
                                               q_chunk_size=0, k_chunk_size=128)
        if self.mtp_on:                       # MTP state (shared with a sibling)
            self.hid = self._up(z(1, HC, 32, H))                     # main pass final residual rows (pre-mixer)
            self.Rm_out = self._up(z(1, HC, 32, H))                  # MTP output residual rows (chained drafts)
            self.selA = self._up(z(1, 1, 32, 32), layout=RM)
            self.selB = self._up(z(1, 1, 32, 32), layout=RM)
        # commit inputs
        self.esel = self._up(z(1, 1, 32, 32), layout=RM)
        self.msel = self._up(z(1, 1, 32, NV), layout=RM)
        self.csel = self._up(z(1, 1, 32, 32), layout=RM)
        self.csel9 = self._up(z(1, HC, 32, 32), layout=RM)
        self.keep = {}
        # C2 fused programs, Q4_FUSED = comma list (default gdn,hcw; 0 = the ttnn op path everywhere):
        # gdn = tt_qwen4/kgdn.py (conv, core, commit), hcw = tt_qwen4/khc.py (HC write); C2b: fold = inject weights
        # in the HC down matmul (bf16 [4,H,lr+32]), bsum = branch sums as slices + adds instead of ttnn.sum
        # track E: hcr = the fused HC read (tt_qwen4/khc.py HcRead: 3 programs; drop the token for the ops path,
        # which then uses fold / bsum)
        self.fused = "gdn" in self.fz
        if "hcr" in self.fz:                          # fused HC read: one program set per down width (+/- inject)
            from .khc import HcRead
            lr = self.w["layers.0.hca"]["up"].shape[-2]
            self.hr = {dn: HcRead(self.dev, dn, self.H, lr, eps=c.eps) for dn in (lr // 32, lr // 32 + 1)}
        if self.fused:
            from .kgdn import GdnCommit36, GdnConv36
            self.kconv, self.kcommit = GdnConv36(self.dev), GdnCommit36(self.dev)
            self.kg_y = self._up(z(1, 1, 32, NV * c.lin_dv))
            self.kg_conv = self._up(z(1, 1, 32, self.QKV))
            self.kg_kn = {L: self._up(z(1, NV, 32, DK)) for L in self.gdn_layers}
            self.kg_U = {L: self._up(z(1, NV, 32, DK)) for L in self.gdn_layers}
            self.kg_g = {L: self._up(z(1, NV, 32, 32)) for L in self.gdn_layers}
            self.kg_E = {L: self._up(z(1, 1, 32, self.QKV)) for L in self.gdn_layers}
            rd = lambda k: ttnn.to_torch(self.w[k]).float().flatten()[:NV].tolist()
            self.kg_dt = {L: rd(f"layers.{L}.linear_attn.dt") for L in self.gdn_layers}
            self.kg_a = {L: rd(f"layers.{L}.linear_attn.neg_a") for L in self.gdn_layers}
        # sparse QSA (untraced): block-position RoPE tables and the pooling matrix
        G, Di = c.compress, c.idx_dim
        nb = S // G
        inv = 1.0 / (c.rope_theta ** (torch.arange(0, c.rope_dim, 2, dtype=torch.float32) / c.rope_dim))
        ang = (torch.arange(nb, dtype=torch.float32) * G)[:, None] * inv[None]
        cb, sb = torch.ones(nb, Di), torch.zeros(nb, Di)
        cb[:, : c.rope_dim] = torch.cat([ang.cos(), ang.cos()], -1)
        sb[:, : c.rope_dim] = torch.cat([ang.sin(), ang.sin()], -1)
        self.bcos, self.bsin = self._up(cb.reshape(1, 1, nb, Di)), self._up(sb.reshape(1, 1, nb, Di))
        self.pool = self._up((torch.eye(Di).repeat(G, 1) / G).reshape(1, 1, G * Di, Di))
        self.sparse = False
        # on-card QSA (traced): position / block index rows, the tie order of equal block scores (lower index first,
        # as the reference's stable sort; scores are >= 0 and ReLU zeros tie exactly), row summation over NI heads
        self.q_iota = self._up(torch.arange(S, dtype=torch.float32).reshape(1, 1, 1, S))
        self.q_biota = self._up(torch.arange(nb, dtype=torch.float32).reshape(1, 1, 1, nb))
        self.q_tie = self._up(((nb - torch.arange(nb, dtype=torch.float64)) * 1e-12).float().reshape(1, 1, 1, nb))
        # QSA length buckets (Q4_QSA_BUCKETS): a pass at pos..pos+T-1 attends over the first Sb cells only, Sb = the
        # smallest bucket >= pos + T (one traced flavour per bucket; the last bucket is always S)
        bk = os.environ.get("Q4_QSA_BUCKETS", "")
        bk = [int(x) for x in bk.split(",") if x] or [4096 << i for i in range(12) if 4096 << i < S]   # doubling
        self.buckets = sorted({b for b in bk if b < S and b % (32 * G) == 0} | {S})
        cut = lambda t, n: t if n == t.shape[-1] else ttnn.slice(t, [0, 0, 0, 0], [1, 1, 1, n])
        self.qb = {b: (self.bcos if b == S else ttnn.slice(self.bcos, [0, 0, 0, 0], [1, 1, b // G, Di]),
                       self.bsin if b == S else ttnn.slice(self.bsin, [0, 0, 0, 0], [1, 1, b // G, Di]),
                       cut(self.q_iota, b), cut(self.q_biota, b // G), cut(self.q_tie, b // G)) for b in self.buckets}
        self.qsa_sb = S
        self._sb_force = None
        # block selection: bisect (default; threshold bisection, counts by matmul) | topk (ttnn.topk, 16.7 ms at 8,192
        # blocks); count vectors per bucket
        self.qsa_sel = os.environ.get("Q4_QSA_SEL", "kernel")   # kernel (round 2: in the gather kernel) | bisect | topk
        self.q_ones = {b: self._up(torch.ones(1, 1, b // G, 1)) for b in self.buckets}
        self.q_zcol = self._up(torch.zeros(1, 1, 32, 1))
        # track L (Q4_QSA_ATT=gather): attention over the gathered keys of each row (tt_qwen4/kqsa.py); one packed
        # K / V scratch for the largest pass (23 rows), shared by the model and its reader sibling
        if self.qsa_att in ("gather", "gsdpa"):
            from .kqsa import gather_rows
            self.SG = gather_rows(c.idx_budget)
            self.NU = 2 * 23
            self.qg_kc = self._up(z(self.NU, 1, self.SG, c.head_dim), ttnn.bfloat16)      # (self.kg = GDN core)
            self.qg_vc = self._up(z(self.NU, 1, self.SG, c.head_dim), ttnn.bfloat16)
            self.q_giota = self._up(torch.arange(self.SG, dtype=torch.float32).reshape(1, 1, 1, self.SG))
        self._alloc_pass()

    def _alloc_pass(self):
        """buffers and programs that depend on the row count T (a sibling allocates its own)"""
        c, T, z, S = self.cfg, self.T, torch.zeros, self.S
        H, HC = self.H, self.HC
        rows = torch.zeros(1, HC, 32, H)
        rows[:, :, :T] = 1
        self._row0_4 = self._up(rows)                                # hc_write keeps rows < T
        nblk = S // NB
        pt = torch.stack([torch.arange(nblk, dtype=torch.int32) + (u % 2) * nblk for u in range(2 * T)])
        self.ptab = self._up(pt, ttnn.int32, RM)
        self.kvw = KvWrite(self.dev, T, c.n_kv, c.head_dim, S)
        self.ikw = KvWrite(self.dev, T, 1, c.idx_dim, S, ncaches=1)
        from .kmoe import Moe
        # more rows: 4 output tiles per B core, 32-tile A chunks (Qwen3.6 q36 prompt passes)
        self.moe_k = Moe(self.dev, picks_T=T) if T <= 4 else Moe(self.dev, nc_a=64, nq=4, chunk=32, kc=16, picks_T=T)
        self.ctl = {L: self.moe_k.new_ctl() for L in list(range(c.n_layers)) + ([MTP_LAYER] if self.mtp_on else [])}
        self.nvalid = self.moe_k.new_nvalid()
        if self.mtp_on:
            self.emb_m = self._up(z(1, 1, T, H), layout=RM)
            self.ropes_m = self._up(z(1, 1, T, 2 * (c.head_dim + c.idx_dim)), layout=RM)
            self.cur_m = self._up(torch.zeros(2 * T, dtype=torch.int32), ttnn.int32, RM)
            self.nvalid_m = self.moe_k.new_nvalid()
            self._nv_m = None
        self._nv = T
        # pass inputs (written by the host before every pass)
        self.inp = self._up(z(1, 1, T, 2 * H), layout=RM)                                   # embedding | n-gram rows
        self.ropes = self._up(z(1, 1, T, 2 * (c.head_dim + c.idx_dim)), layout=RM)          # cos | sin | cos_i | sin_i
        self.cur = self._up(torch.zeros(2 * T, dtype=torch.int32), ttnn.int32, RM)
        self.qcols = self._up(z(1, 1, 32, 32), layout=RM)            # QSA rows: visible, tail start, complete blocks
        ssum = torch.zeros(1, 1, 32, (T * c.idx_heads + 31) // 32 * 32)
        for r in range(T):
            ssum[0, 0, r, r * c.idx_heads:(r + 1) * c.idx_heads] = 1.0
        self.q_ssum = self._up(ssum)
        if self.qsa_att in ("gather", "gsdpa"):
            from .kqsa import QsaGather
            assert 2 * T <= self.NU, "gather scratch too small for this sibling"
            npg = self.SG // NB
            self.ptab_g = self._up(torch.stack([torch.arange(npg, dtype=torch.int32) + u * npg
                                                for u in range(2 * T)]), ttnn.int32, RM)
            self.qg_k = QsaGather(self.dev, T, c.n_kv, c.head_dim, S, self.SG)
        self.keep = {}
        # the PLE conv rows the commit reads: a fixed buffer, so the commit trace reads what either pass flavour wrote
        # (the fused GDN path keeps its rows in fixed buffers too; the Q4_FUSED=0 GDN ops path supports one flavour)
        self.ple_E = self._up(z(1, HC, 32, H))
        if "hcw" in self.fz:
            from .khc import HcWrite
            self.hw = HcWrite(self.dev, T, H)
        if self.fused:
            from .kgdn import GdnCore36
            self.kg = GdnCore36(self.dev, T)
        self.traces = None

    def sibling(self, T: int) -> "Qwen4Fast":
        """a T-row prompt reader sharing the weights and all state (K/V, GDN, PLE, MTP) with this model; same pass
        flavours as the model (dense paged SDPA up to the QSA budget, then the on-card QSA bucket flavours)."""
        sib = Qwen4Fast.__new__(Qwen4Fast)
        sib.__dict__.update(self.__dict__)
        sib.T = T
        sib.always_qsa = False                # dense paged SDPA in the dense range, QSA buckets past it
        sib.pre, sib.pcache = None, None
        sib._alloc_pass()
        return sib

    def reset(self):
        if not hasattr(self, "Sg"):
            return super().reset()
        for L in self.gdn_layers:
            ttnn.copy(self._zS, self.Sg[L])
            ttnn.copy(self._zh, self.hist3[L])
        ttnn.copy(self._z9, self.hist9)
        self.pos, self.tokens = 0, []
        self.ple_state = None

    # ------------------------------------------------------------------ helpers
    def _mmf(self, a, b, **kw):
        return ttnn.matmul(a, b, dtype=ttnn.float32, compute_kernel_config=self.ck, **kw)

    def _mm_sel(self, sel, b):
        """sel (0/1 matrix) @ b with ~16-bit mantissa (two bf16 halves of b)"""
        hi = ttnn.typecast(ttnn.typecast(b, ttnn.bfloat16), ttnn.float32)
        return ttnn.add(self._mmf(sel, hi), self._mmf(sel, ttnn.subtract(b, hi)))

    def _write(self, dst, t: torch.Tensor, dtype=ttnn.float32):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(t.contiguous(), dtype=dtype, layout=RM), dst)

    # ------------------------------------------------------------------ layer pieces
    def gdn_t(self, L, x):
        c, w = self.cfg, self.w
        p = f"layers.{L}.linear_attn."
        NK, NV, DK = c.lin_nk, c.lin_nv, c.lin_dk
        QKV, T = self.QKV, self.T
        pin = self._mm(x, w[p + "in"])                                                     # [1,1,32,12352]
        if self.fused:
            E = self.kg_E[L]
            self.kconv(pin, self.hist3[L], [w[p + f"conv{t}"] for t in range(4)], self.kg_conv, E)
            self.kg(self.kg_conv, self.Sg[L], pin, w[p + "norm"], self.kg_y, self.kg_kn[L], self.kg_U[L], pin,
                    self.kg_dt[L], self.kg_a[L], self.kg_g[L], z_off=QKV // 32, ab_off=(QKV + NV * c.lin_dv) // 32)
            self.keep[L] = (E, self.kg_kn[L], self.kg_U[L], self.kg_g[L])
            return self._mm(self.kg_y, w[p + "out"])
        qkv = ttnn.slice(pin, [0, 0, 0, 0], [1, 1, 32, QKV])
        E = ttnn.add(self.hist3[L], self._mm_sel(self.c_sh3, qkv))                         # rows 0..2: history
        conv = None
        for t in range(4):
            cv = ttnn.multiply(self._mm_sel(self.c_up[t], E), w[p + f"conv{t}"])
            conv = cv if conv is None else ttnn.add(conv, cv)
        conv = ttnn.silu(conv)
        hd = ttnn.permute(ttnn.reshape(conv, [1, 32, QKV // DK, DK]), (0, 2, 1, 3))          # [1,64,32,128]
        q = ttnn.repeat_interleave(ttnn.slice(hd, [0, 0, 0, 0], [1, NK, 32, DK]), NV // NK, dim=1)
        k = ttnn.repeat_interleave(ttnn.slice(hd, [0, NK, 0, 0], [1, 2 * NK, 32, DK]), NV // NK, dim=1)
        v = ttnn.slice(hd, [0, 2 * NK, 0, 0], [1, 2 * NK + NV, 32, DK])
        q = ttnn.multiply(ttnn.rms_norm(q, epsilon=1e-6 / DK, compute_kernel_config=self.ck), 1.0 / DK)
        k = ttnn.multiply(ttnn.rms_norm(k, epsilon=1e-6 / DK, compute_kernel_config=self.ck), DK ** -0.5)
        o0 = QKV + NV * c.lin_dv
        a = ttnn.slice(pin, [0, 0, 0, o0], [1, 1, 32, o0 + NV])
        beta = ttnn.sigmoid(ttnn.slice(pin, [0, 0, 0, o0 + NV], [1, 1, 32, o0 + 2 * NV]))
        g = ttnn.multiply(ttnn.softplus(ttnn.add(a, w[p + "dt"])), w[p + "neg_a"])        # [1,1,32,32] log decay
        gam = self._mm_sel(self.c_cumsum, g)
        gcol = ttnn.permute(gam, (0, 3, 2, 1))                                             # [1,32h,32r,1]
        grow = ttnn.permute(gam, (0, 3, 1, 2))                                             # [1,32h,1,32r]
        dlog = ttnn.subtract(ttnn.repeat(gcol, ttnn.Shape([1, 1, 1, 32])), grow)
        D = ttnn.multiply(ttnn.exp(ttnn.minimum(dlog, 0.0)), self.c_tril)
        bcol = ttnn.permute(beta, (0, 3, 2, 1))
        Gcol = ttnn.exp(gcol)
        S0 = self.Sg[L]
        VB = ttnn.multiply(ttnn.subtract(v, ttnn.multiply(self._mmf(k, S0), Gcol)), bcol)
        if T == 1:                                                                          # U = (I + A)^-1 VB
            U = VB
        else:
            A = ttnn.multiply(ttnn.multiply(self._mmf(k, k, transpose_b=True), D), self.c_stril)
            A = ttnn.multiply(A, bcol)
            inv = self._mmf(ttnn.subtract(self.c_eye, A), ttnn.add(self.c_eye, self._mmf(A, A)))
            U = self._mmf(inv, VB)
        O = ttnn.add(ttnn.multiply(self._mmf(q, S0), Gcol),
                     self._mmf(ttnn.multiply(self._mmf(q, k, transpose_b=True), D), U))
        O = ttnn.multiply(ttnn.rms_norm(O, epsilon=c.eps, compute_kernel_config=self.ck), w[p + "norm"])
        zt = ttnn.permute(ttnn.reshape(ttnn.slice(pin, [0, 0, 0, QKV], [1, 1, 32, o0]), [1, 32, NV, c.lin_dv]),
                          (0, 2, 1, 3))
        y = ttnn.multiply(O, ttnn.sigmoid(zt))                                             # output_gate_type sigmoid
        y = ttnn.reshape(ttnn.permute(y, (0, 2, 1, 3)), [1, 1, 32, NV * c.lin_dv])
        self.keep[L] = (E, k, U, gam)
        return self._mm(y, w[p + "out"])

    def attn_t(self, L, x, rope, cur=None, sparse=None):
        c, w, T = self.cfg, self.w, self.T
        cur = self.cur if cur is None else cur
        sparse = self.sparse if sparse is None else sparse
        p = f"layers.{L}.self_attn."
        NQ, NKV, D, Di, NI = c.n_head, c.n_kv, c.head_dim, c.idx_dim, c.idx_heads
        cos, sin, cosq, sinq, cosi, sini = rope
        prm = ttnn.to_layout(self._mm(x, w[p + "in"]), RM)                                  # [1,1,32,9856]
        rm = ttnn.reshape(ttnn.slice(prm, [0, 0, 0, 0], [1, 1, T, 2 * NQ * D]), [1, 1, NQ * T, 2 * D])
        q = ttnn.to_layout(ttnn.slice(rm, [0, 0, 0, 0], [1, 1, NQ * T, D]), TILE)          # rows (r, head)
        gate = ttnn.to_layout(ttnn.slice(rm, [0, 0, 0, D], [1, 1, NQ * T, 2 * D]), TILE)
        q = self._rope(self._norm(q, w[p + "q_norm"]), cosq, sinq, self.rope_P)
        o1 = 2 * NQ * D
        kv = ttnn.reshape(ttnn.slice(prm, [0, 0, 0, o1], [1, 1, T, o1 + 2 * NKV * D]), [1, T, 2 * NKV, D])
        k = ttnn.to_layout(ttnn.slice(kv, [0, 0, 0, 0], [1, T, NKV, D]), TILE)
        v = ttnn.typecast(ttnn.slice(kv, [0, 0, NKV, 0], [1, T, 2 * NKV, D]), ttnn.bfloat16)
        k = self._rope(self._norm(k, w[p + "k_norm"]), cos, sin, self.rope_P)
        k = ttnn.slice(ttnn.to_layout(ttnn.typecast(k, ttnn.bfloat16), RM), [0, 0, 0, 0], [1, T, NKV, D])
        self.kvw([self.kc[L], self.vc[L]], [k, v], cur)
        o2 = o1 + 2 * NKV * D
        ikr = ttnn.reshape(ttnn.slice(prm, [0, 0, 0, o2 + NI * Di], [1, 1, T, o2 + (NI + 1) * Di]), [1, T, 1, Di])
        self.ikw([self.ik[L]], [ttnn.typecast(ikr, ttnn.bfloat16)], cur)
        qr = ttnn.slice(ttnn.to_layout(ttnn.typecast(q, ttnn.bfloat16), RM), [0, 0, 0, 0], [1, 1, NQ * T, D])
        if sparse:
            iq = ttnn.reshape(ttnn.slice(prm, [0, 0, 0, o2], [1, 1, T, o2 + NI * Di]), [1, 1, T * NI, Di])
            iq = self._rope(self._norm(self._pad32(iq), w[p + "iq_norm"]), cosi, sini, self.rope_P128)
            o = self._attn_qsa(L, qr, iq) if self.qsa_dev else self._attn_sparse(L, qr, iq)
        else:
            qh = ttnn.to_layout(ttnn.reshape(qr, [1, NKV * T, NQ // NKV, D]), TILE)          # user = 2r + kv head
            nblk = self.S // NB
            kp = ttnn.reshape(self.kc[L], [NKV * nblk, 1, NB, D])
            vp = ttnn.reshape(self.vc[L], [NKV * nblk, 1, NB, D])
            o = ttnn.transformer.paged_scaled_dot_product_attention_decode(
                qh, kp, vp, self.ptab, cur_pos_tensor=cur, scale=1.0 / math.sqrt(D),
                program_config=self.sdpa_cfg, memory_config=DRAM)                           # [1,2T,8,256]
            o = ttnn.reshape(ttnn.slice(ttnn.to_layout(o, RM), [0, 0, 0, 0], [1, NKV * T, NQ // NKV, D]),
                             [1, 1, NQ * T, D])
        o = ttnn.multiply(ttnn.to_layout(o, TILE), ttnn.sigmoid(gate))
        o = ttnn.slice(ttnn.to_layout(o, RM), [0, 0, 0, 0], [1, 1, NQ * T, D])
        return self._mm(self._pad32(ttnn.reshape(o, [1, 1, T, NQ * D])), w[p + "o"])

    def _attn_qsa(self, L, qr, iq):
        """QSA on the card, static shapes (traceable at any position): block keys pooled from the whole raw-key cache,
        block scores of every row, the top-`budget` complete blocks per row by a threshold (k-th largest score from
        ttnn.topk; equal scores ordered by block index through q_tie), plus the incomplete tail, causal; then masked
        attention over the whole cache (fp32 scores). Rows with complete blocks <= budget come out dense. Same
        selection rule as _attn_sparse / the reference. qr: RM bf16 [1,1,NQ*T,D] rows (r, head); iq: TILE
        [1,1,pad(T*NI),Di] roped. Returns RM [1,1,NQ*T,D]."""
        c, T, w, S = self.cfg, self.T, self.w, self.qsa_sb                                  # S: this pass's bucket
        self._tick("other")
        p = f"layers.{L}.self_attn."
        NQ, NKV, D, Di, NI, G = c.n_head, c.n_kv, c.head_dim, c.idx_dim, c.idx_heads, c.compress
        nb = S // G
        k = min(c.idx_budget // G, nb)
        rep = NQ // NKV
        bcos, bsin, q_iota, q_biota, q_tie = self.qb[S]
        ik = self.ik[L] if S == self.S else ttnn.slice(self.ik[L], [0, 0, 0, 0], [1, 1, S, Di])
        raw = ttnn.to_layout(ttnn.reshape(ttnn.to_layout(ik, RM), [1, 1, nb, G * Di]), TILE)
        pooled = self._norm(self._mmf(ttnn.typecast(raw, ttnn.float32), self.pool), w[p + "ik_norm"])
        bk = self._rope(pooled, bcos, bsin, self.rope_P128)                                   # [1,1,nb,Di]
        self._tick("pool")
        sc = ttnn.relu(self._mmf(iq, bk, transpose_b=True))                                   # rows (r, head)
        sc = ttnn.multiply(self._mm_sel(self.q_ssum, sc), 1.0 / math.sqrt(Di))                # [1,1,32,nb]
        qc = ttnn.to_layout(self.qcols, TILE)
        col = lambda j: ttnn.slice(qc, [0, 0, 0, j], [1, 1, 32, j + 1])                      # [1,1,32,1]
        vis, tail, cb = col(0), col(1), col(2)
        if self.qsa_att in ("gather", "gsdpa") and S >= self.qsa_gmin and self.qsa_sel == "kernel":
            self._tick("score")                # round 2: top-k selection inside the gather kernel
            return self._attn_gather(L, qr, None, vis, tail, k, sc=sc, cb=cb)
        if self.qsa_sel == "fixed":            # timing only (track L round 2): the first min(cb, k) blocks, no search
            bm = ttnn.lt(q_biota, ttnn.minimum(cb, float(k)))
            self._tick("topk")
        elif self.qsa_sel in ("bisect", "kernel"):                 # kernel: bisect below qsa_gmin (ck path)
            sc = ttnn.where(ttnn.lt(q_biota, cb), sc, -1.0)
            self._tick("score")
            bm = self._select_bisect(sc, k, q_biota, self.q_ones[S])
            self._tick("topk")
        else:
            sc = ttnn.where(ttnn.lt(q_biota, cb), ttnn.add(sc, q_tie), -1.0)
            self._tick("score")
            vals, _ = ttnn.topk(sc, k, dim=-1, largest=True, sorted=True)
            thr = ttnn.slice(vals, [0, 0, 0, k - 1], [1, 1, 32, k])
            self._tick("topk")
            bm = ttnn.ge(sc, thr)                                                              # [1,1,32,nb]
        if self.qsa_att in ("gather", "gsdpa") and S >= self.qsa_gmin:
            if self.qsa_sel == "topk":       # topk's threshold can be -1 (invalid blocks) when cb < k
                bm = ttnn.multiply(bm, ttnn.lt(q_biota, cb))
            return self._attn_gather(L, qr, bm, vis, tail, k)
        pm = ttnn.repeat_interleave(bm, G, dim=3)                                              # [1,1,32,S]
        ok = ttnn.multiply(ttnn.maximum(pm, ttnn.ge(q_iota, tail)), ttnn.lt(q_iota, vis))
        self._tick("select")
        if self.qsa_probe:                     # untraced checks only: positions the last row attends to
            self.selected[L] = int((ttnn.to_torch(ok).float()[0, 0, T - 1] > 0).sum())
        va = self.qsa_att                      # attention variant (Part C isolation): soft | ck | pre | sdpa
        va = "ck" if va in ("gather", "gsdpa") else va                                       # buckets < qsa_gmin
        mdt = ttnn.float32 if va in ("ck", "pre") else ttnn.bfloat16
        madd = ttnn.typecast(ttnn.multiply(ttnn.subtract(ok, 1.0), 1e9), mdt)
        mrow = ttnn.to_layout(ttnn.slice(ttnn.to_layout(madd, RM), [0, 0, 0, 0], [1, 1, T, S]), RM)
        mk = self._pad32(ttnn.repeat_interleave(mrow, rep, dim=2))                             # rows (r, j)
        q5 = ttnn.permute(ttnn.reshape(qr, [1, T, NKV, rep * D]), (0, 2, 1, 3))               # [1,2,T,8*256]
        qg = self._pad32(ttnn.reshape(q5, [1, NKV, T * rep, D]))                              # rows (r, j)
        self._tick("mask")
        K = ttnn.reshape(self.kc[L], [1, NKV, self.S, D])
        V = ttnn.reshape(self.vc[L], [1, NKV, self.S, D])
        if S < self.S:
            K = ttnn.slice(K, [0, 0, 0, 0], [1, NKV, S, D])
            V = ttnn.slice(V, [0, 0, 0, 0], [1, NKV, S, D])
        if va == "pre":                        # eager only: attend over the written prefix
            Pp = (self.pos + T + 31) // 32 * 32
            K = ttnn.slice(K, [0, 0, 0, 0], [1, NKV, Pp, D])
            V = ttnn.slice(V, [0, 0, 0, 0], [1, NKV, Pp, D])
            mk = ttnn.slice(mk, [0, 0, 0, 0], [1, 1, mk.shape[2], Pp])
        if va == "sdpa":
            o = ttnn.transformer.scaled_dot_product_attention(
                qg, K, V, attn_mask=mk, is_causal=False, scale=1.0 / math.sqrt(D), compute_kernel_config=self.ck,
                program_config=ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(8, 8), exp_approx_mode=False,
                                                      q_chunk_size=32, k_chunk_size=256))
            o = ttnn.reshape(ttnn.slice(ttnn.to_layout(o, RM), [0, 0, 0, 0], [1, NKV, T * rep, D]),
                             [1, NKV, T, rep * D])
            return ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), [1, 1, NQ * T, D])
        self._tick("kvslice")
        s = ttnn.matmul(qg, K, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=self.ck)
        self._tick("qk")
        s = ttnn.add(ttnn.multiply(s, 1.0 / math.sqrt(D)), mk, dtype=ttnn.float32) if va != "soft" else \
            ttnn.add(ttnn.multiply(s, 1.0 / math.sqrt(D)), mk)
        self._tick("addmask")
        sm = ttnn.softmax(s, dim=-1, compute_kernel_config=self.ck) if va != "soft" else ttnn.softmax(s, dim=-1)
        self._tick("softmax")
        if va == "ck" and self.qsa_probe:
            self.sdt = str(s.dtype)
        o = ttnn.matmul(sm, V, dtype=ttnn.float32, compute_kernel_config=self.ck)
        self._tick("pv")
        o = ttnn.reshape(ttnn.slice(ttnn.to_layout(o, RM), [0, 0, 0, 0], [1, NKV, T * rep, D]), [1, NKV, T, rep * D])
        return ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), [1, 1, NQ * T, D])

    def _attn_gather(self, L, qr, bm, vis, tail, k, sc=None, cb=None):
        """track L: attention over each row's selected blocks + tail only (Q4_QSA_ATT=gather). QsaGather packs the
        keys / values of row r, KV head h into user NKV*r + h of the qg_kc / qg_vc scratch; the dense path's paged SDPA then
        reads n_r = 4 * selected + (vis - tail) keys per user (cur_pos = n_r - 1). Same block mask as the masked
        path, so the same keys (in index order); cost independent of the bucket. Returns RM [1,1,NQ*T,D]."""
        c, T = self.cfg, self.T
        NQ, NKV, D = c.n_head, c.n_kv, c.head_dim
        S = self.qsa_sb
        if sc is not None:                     # round 2: exact top-k (stable, index ties) inside the kernel
            self.qg_k(ttnn.to_layout(sc, RM), self.qcols, self.kc[L], self.vc[L], self.qg_kc, self.qg_vc, K=k)
            nsel = ttnn.minimum(cb, float(k))
        else:
            self.qg_k(ttnn.to_layout(ttnn.typecast(bm, ttnn.bfloat16), RM), self.qcols, self.kc[L], self.vc[L],
                      self.qg_kc, self.qg_vc)
            nsel = ttnn.minimum(self._mmf(bm, self.q_ones[S]), float(self.SG // 4 - 1))       # [1,1,32,1] exact
        self._tick("gather")
        n = ttnn.add(ttnn.multiply(nsel, 4.0), ttnn.subtract(vis, tail))
        if self.qsa_probe:
            self.selected[L] = int(ttnn.to_torch(n).float().reshape(-1)[T - 1])
        if self.qsa_att == "gather":           # fp32 scores / mask / HiFi4 softmax over the packed keys
            from .kqsa import packed_attention
            o = packed_attention(qr, self.qg_kc, self.qg_vc, n, self.q_giota, self.ck, NKV, T, 1.0 / math.sqrt(D))
            self._tick("att")
            return o
        cur = ttnn.repeat_interleave(ttnn.transpose(n, -2, -1), NKV, dim=3)                     # [1,1,1,64] users
        cur = ttnn.to_layout(ttnn.typecast(ttnn.subtract(cur, 1.0), ttnn.int32), RM)
        cur = ttnn.reshape(ttnn.slice(cur, [0, 0, 0, 0], [1, 1, 1, NKV * T]), [NKV * T])
        qh = ttnn.to_layout(ttnn.reshape(qr, [1, NKV * T, NQ // NKV, D]), TILE)
        npg = self.SG // NB
        kp = ttnn.reshape(self.qg_kc, [self.NU * npg, 1, NB, D])
        vp = ttnn.reshape(self.qg_vc, [self.NU * npg, 1, NB, D])
        o = ttnn.transformer.paged_scaled_dot_product_attention_decode(
            qh, kp, vp, self.ptab_g, cur_pos_tensor=cur, scale=1.0 / math.sqrt(D),
            program_config=self.sdpa_cfg, memory_config=DRAM)                                   # [1,2T,8,256]
        self._tick("sdpa")
        return ttnn.reshape(ttnn.slice(ttnn.to_layout(o, RM), [0, 0, 0, 0], [1, NKV * T, NQ // NKV, D]),
                            [1, 1, NQ * T, D])

    def _select_bisect(self, P, k, biota, ones):
        """top-k block mask per row without a sort, same rule as the reference's stable descending sort: P [1,1,32,nb]
        fp32 block scores (>= 0 valid, -1 invalid). Phase A (>= k positive scores): bisect the k-th largest value
        (22 halvings of [0, max], resolution max * 2.4e-7, i.e. fp32 level; exactly equal non-zero scores at the
        threshold are all kept). Phase B (< k positive scores: exact-zero ReLU ties, or a dense row): all positives plus
        the lowest-index zero blocks up to k (bisection over the block index). Counts are matmuls with a ones column
        (exact, fp32 accumulation). Returns a 0/1 mask [1,1,32,nb]."""
        cnt = lambda m: self._mmf(m, ones)                                                    # [1,1,32,1]
        nb = P.shape[-1]
        pos = ttnn.gt(P, 0.0)
        npos = cnt(pos)
        lo, hi = self.q_zcol, ttnn.max(P, dim=-1, keepdim=True)
        for _ in range(22):
            mid = ttnn.multiply(ttnn.add(lo, hi), 0.5)
            good = ttnn.ge(cnt(ttnn.ge(P, mid)), float(k))
            lo, hi = ttnn.where(good, mid, lo), ttnn.where(good, hi, mid)
        sel_a = ttnn.ge(P, lo)
        z = ttnn.eq(P, 0.0)
        need = ttnn.multiply(ttnn.subtract(npos, float(k)), -1.0)                             # zero blocks to add
        lo_t, hi_t = self.q_zcol, ttnn.add(self.q_zcol, float(nb))
        for _ in range(int(math.ceil(math.log2(nb))) + 3):
            mid = ttnn.multiply(ttnn.add(lo_t, hi_t), 0.5)
            good = ttnn.le(cnt(ttnn.multiply(z, ttnn.lt(biota, mid))), need)
            lo_t, hi_t = ttnn.where(good, mid, lo_t), ttnn.where(good, hi_t, mid)
        sel_b = ttnn.add(pos, ttnn.multiply(z, ttnn.lt(biota, lo_t)))
        return ttnn.where(ttnn.ge(npos, float(k)), sel_a, sel_b)

    def _tick(self, name):
        """stage timing of _attn_qsa (eager only): self._qt = {} enables it (device sync per stage)"""
        qt = getattr(self, "_qt", None)
        if qt is None:
            return
        ttnn.synchronize_device(self.dev)
        now = time.perf_counter()
        qt[name] = qt.get(name, 0.0) + (now - qt.get("_t", now)) * 1000
        qt["_t"] = now

    def _attn_sparse(self, L, qr, iq):
        """untraced, past the QSA budget: block keys from the raw-key cache, top-512 blocks per row on the host,
        masked attention over the cache prefix. qr: RM bf16 [1,1,NQ*T,D] rows (r, head); iq: [1,1,32,Di] rows
        (r, indexer head) roped. Returns RM [1,1,NQ*T,D] rows (r, head)."""
        c, T, w = self.cfg, self.T, self.w
        p = f"layers.{L}.self_attn."
        NQ, NKV, D, Di, NI, G = c.n_head, c.n_kv, c.head_dim, c.idx_dim, c.idx_heads, c.compress
        budget = c.idx_budget // G
        Pend = self.pos + T
        Ppad = (Pend + 31) // 32 * 32
        nb = Pend // G                                                    # blocks complete for the last row
        nbp = (nb + 31) // 32 * 32
        raw = ttnn.slice(self.ik[L], [0, 0, 0, 0], [1, 1, nbp * G, Di])
        raw = ttnn.to_layout(ttnn.reshape(ttnn.to_layout(raw, RM), [1, 1, nbp, G * Di]), TILE)
        pooled = self._norm(self._mmf(ttnn.typecast(raw, ttnn.float32), self.pool), w[p + "ik_norm"])
        bc = ttnn.slice(self.bcos, [0, 0, 0, 0], [1, 1, nbp, Di])
        bs = ttnn.slice(self.bsin, [0, 0, 0, 0], [1, 1, nbp, Di])
        bk = self._rope(pooled, bc, bs, self.rope_P128)                                       # [1,1,nbp,128]
        sc = ttnn.to_torch(self._mmf(iq, bk, transpose_b=True)).float()[0, 0, : T * NI, :nb]
        sc = torch.relu(sc).reshape(T, NI, nb).sum(1) / math.sqrt(Di)
        m = torch.full((T, Ppad), -1e30)
        for r in range(T):
            vis = self.pos + r + 1
            complete = vis // G
            if complete <= budget:
                m[r, :vis] = 0.0
                continue
            for blk in sc[r, :complete].sort(descending=True, stable=True).indices[:budget].tolist():
                m[r, blk * G: (blk + 1) * G] = 0.0
            m[r, complete * G: vis] = 0.0
        self.selected[L] = int((m[T - 1] == 0).sum())
        rep = NQ // NKV
        mk = torch.zeros(1, 1, 32, Ppad)
        mk[0, 0, : T * rep] = m.repeat_interleave(rep, 0)                                     # rows (r, head in group)
        mask = self._up(mk, ttnn.bfloat16)
        q5 = ttnn.permute(ttnn.reshape(qr, [1, T, NKV, rep * D]), (0, 2, 1, 3))               # [1,2,T,8*256]
        qg = self._pad32(ttnn.reshape(q5, [1, NKV, T * rep, D]))                              # rows (r, j)
        K = ttnn.slice(ttnn.reshape(self.kc[L], [1, NKV, self.S, D]), [0, 0, 0, 0], [1, NKV, Ppad, D])
        V = ttnn.slice(ttnn.reshape(self.vc[L], [1, NKV, self.S, D]), [0, 0, 0, 0], [1, NKV, Ppad, D])
        s = ttnn.add(ttnn.multiply(self._mm(qg, ttnn.transpose(K, -2, -1)), 1.0 / math.sqrt(D)), mask)
        o = self._mm(ttnn.softmax(s, dim=-1), V)                                              # [1,2,32,256]
        o = ttnn.reshape(ttnn.slice(ttnn.to_layout(o, RM), [0, 0, 0, 0], [1, NKV, T * rep, D]), [1, NKV, T, rep * D])
        return ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), [1, 1, NQ * T, D])

    def ple_t(self, R, ng):
        """R [1,4,32,H] fp32; ng [1,1,32,H] n-gram rows (fp32 TILE). Returns R + PLE(R)."""
        c, w, HC, H = self.cfg, self.w, self.HC, self.H
        e = f"layers.{c.ple_layer}.ple."
        ng4 = ttnn.repeat(ng, ttnn.Shape([1, HC, 1, 1]))
        key = self._norm(self._mm(ng4, w[e + "key"]), w[e + "norm_key"])                    # [1,4,32,H]
        val = self._mm(ng, w[e + "val"])                                                    # [1,1,32,H]
        qry = self._norm(R, w[e + "norm_query"])
        gate = ttnn.multiply(ttnn.sum(ttnn.multiply(key, qry), dim=-1, keepdim=True), 1.0 / math.sqrt(H))
        gate = ttnn.multiply(ttnn.sqrt(ttnn.maximum(ttnn.abs(gate), 1e-6)), ttnn.sign(gate))   # [1,4,32,1]
        gv = ttnn.multiply(ttnn.repeat(val, ttnn.Shape([1, HC, 1, 1])), ttnn.sigmoid(gate))
        nrm = self._norm(gv, w[e + "norm_conv"])
        E = ttnn.add(self.hist9, self._mm_sel(self.c_sh9, nrm))                              # rows 0..8: history
        conv = None
        for k in range(4):
            cv = ttnn.multiply(self._mm_sel(self.c_up9[k], E), w[e + f"conv{k}"])
            conv = cv if conv is None else ttnn.add(conv, cv)
        ttnn.copy(E, self.ple_E)
        self.keep["ple"] = self.ple_E
        return ttnn.add(R, ttnn.add(gv, ttnn.silu(conv)))

    def hc_write(self, R, Rn_cc, y, w):
        Rn, cc = Rn_cc                                                                      # cc [1,1,32,32], cols 0..3
        if cc is None:                                                                      # inject not folded
            cc = self._bsum(self._mm(Rn, w["inj"], hc=True))
        if "hcw" not in self.fz:
            coef = ttnn.multiply(ttnn.sigmoid(cc), 2.0)
            coef = ttnn.slice(ttnn.permute(coef, (0, 3, 2, 1)), [0, 0, 0, 0], [1, self.HC, 32, 1])
            out = ttnn.add(R, ttnn.multiply(ttnn.repeat(y, ttnn.Shape([1, self.HC, 1, 1])), coef))
            return ttnn.where(self._row0_4, out, self._zero_4)
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, self.HC, 32, self.H]), ttnn.float32, TILE, self.dev, DRAM)
        self.hw(R, y, cc, out)
        return out

    def moe_t(self, L, x, nvalid=None):
        m = f"layers.{L}.mlp."
        lg = ttnn.matmul(x, self.w[m + "router"], dtype=ttnn.float32, compute_kernel_config=self.ck)
        if self.router_obs is not None:
            self.router_obs(L, self._row(lg, self.cfg.n_exp))
        self.moe_k.route_rows(lg, self.ctl[L], self.nvalid if nvalid is None else nvalid)
        self.moe_k.experts(ttnn.typecast(x, ttnn.bfloat16), self.w[m + "gate_up"], self.w[m + "down"], self.ctl[L],
                           self.y_moe, gu_dc=self.w.get(m + "gate_up_dc"), dn_dc=self.w.get(m + "down_dc"))
        return self.y_moe

    # ------------------------------------------------------------------ segments (device ops only)
    def seg_pass(self, observe=None):
        c, w, T, H, HC = self.cfg, self.w, self.T, self.H, self.HC
        D, Di, NQ, NI = c.head_dim, c.idx_dim, c.n_head, c.idx_heads
        inp = self._pad32(self.inp)                                                         # [1,1,32,2H]
        emb = ttnn.slice(inp, [0, 0, 0, 0], [1, 1, 32, H])
        ng = ttnn.slice(inp, [0, 0, 0, H], [1, 1, 32, 2 * H])
        R = ttnn.repeat(emb, ttnn.Shape([1, HC, 1, 1]))
        rope = self._rope_set(self.ropes)
        for L in range(c.n_layers):
            if L == c.ple_layer:
                R = self.ple_t(R, ng)
            p = f"layers.{L}."
            x, Rn = self.hc_read(R, w[p + "hca"])
            y = self.attn_t(L, x, rope) if c.is_attention(L) else self.gdn_t(L, x)
            R = self.hc_write(R, Rn, y, w[p + "hca"])
            x, Rn = self.hc_read(R, w[p + "hcm"])
            R = self.hc_write(R, Rn, self.moe_t(L, x), w[p + "hcm"])
            if observe is not None:
                observe(L, R)
        if self.mtp_on:
            ttnn.copy(R, self.hid)
        h, _ = self.hc_read(R, w["mixer"])
        lg = self._mm(h, w["lm_head"])
        rm = ttnn.slice(ttnn.to_layout(lg, RM), [0, 0, 0, 0], [1, 1, T, lg.shape[-1]])
        return {"logits": rm, "argmax": ttnn.argmax(rm, dim=-1)}

    def _rope_set(self, ro):
        """RM [1,1,T,2(D+Di)] cos | sin | cos_i | sin_i -> the attention's rope tensors"""
        c, T = self.cfg, self.T
        D, Di, NQ, NI = c.head_dim, c.idx_dim, c.n_head, c.idx_heads
        part = lambda a, b: ttnn.slice(ro, [0, 0, 0, a], [1, 1, T, b])
        cos_rm, sin_rm = part(0, D), part(D, 2 * D)
        cosi_rm, sini_rm = part(2 * D, 2 * D + Di), part(2 * D + Di, 2 * D + 2 * Di)
        cos, sin = ttnn.reshape(ttnn.to_layout(cos_rm, TILE), [1, T, 1, D]), \
            ttnn.reshape(ttnn.to_layout(sin_rm, TILE), [1, T, 1, D])
        cosq = ttnn.to_layout(ttnn.repeat_interleave(cos_rm, NQ, dim=2), TILE)
        sinq = ttnn.to_layout(ttnn.repeat_interleave(sin_rm, NQ, dim=2), TILE)
        cosi = self._pad32(ttnn.repeat_interleave(cosi_rm, NI, dim=2))
        sini = self._pad32(ttnn.repeat_interleave(sini_rm, NI, dim=2))
        return (cos, sin, cosq, sinq, cosi, sini)

    def seg_mtp(self):
        """MTP rows (ref/model.py Reference.mtp): residual row r <- selA @ hid (main pass rows) + selB @ Rm_out
        (previous MTP output rows), embedding row r = emb_m (the next token), cell / rope position from cur_m."""
        w, HC, L = self.w, self.HC, MTP_LAYER
        sa = ttnn.repeat(ttnn.to_layout(self.selA, TILE), ttnn.Shape([1, HC, 1, 1]))
        sb = ttnn.repeat(ttnn.to_layout(self.selB, TILE), ttnn.Shape([1, HC, 1, 1]))
        Rin = ttnn.add(self._mm_sel(sa, self.hid), self._mm_sel(sb, self.Rm_out))             # [1,4,32,H]
        e = self._mm(self._norm(self._pad32(self.emb_m), w["mtp.pre_e"]), w["mtp.fc_e"])      # [1,1,32,H]
        x = self._mm(self._norm(Rin, w["mtp.pre_h"]), w["mtp.fc_h"])                           # [1,4,32,H]
        R = ttnn.where(self._row0_4, ttnn.add(x, ttnn.repeat(e, ttnn.Shape([1, HC, 1, 1]))), self._zero_4)
        p = f"layers.{L}."
        x, Rn = self.hc_read(R, w[p + "hca"])
        y = self.attn_t(L, x, self._rope_set(self.ropes_m), cur=self.cur_m, sparse=False)
        R = self.hc_write(R, Rn, y, w[p + "hca"])
        x, Rn = self.hc_read(R, w[p + "hcm"])
        R = self.hc_write(R, Rn, self.moe_t(L, x, self.nvalid_m), w[p + "hcm"])
        ttnn.copy(R, self.Rm_out)
        h, _ = self.hc_read(R, w["mtp.mixer"])
        lg = self._mm(h, w["lm_head"])
        rm = ttnn.slice(ttnn.to_layout(lg, RM), [0, 0, 0, 0], [1, 1, self.T, lg.shape[-1]])
        return {"logits": rm, "argmax": ttnn.argmax(rm, dim=-1)}

    def seg_commit(self):
        esel, msel, csel = (ttnn.to_layout(t, TILE) for t in (self.esel, self.msel, self.csel))
        for L in self.gdn_layers:
            E, k, U, gam = self.keep[L]
            if self.fused:                                     # gam = the gamma column tiles of the fused core
                self.kcommit(self.Sg[L], k, U, gam)
                ttnn.copy(self._mm_sel(csel, E), self.hist3[L])
                continue
            gr = ttnn.slice(self._mm_sel(esel, gam), [0, 0, 0, 0], [1, 1, 1, self.cfg.lin_nv])      # gamma_r
            dcol = ttnn.multiply(ttnn.exp(ttnn.minimum(ttnn.subtract(gr, gam), 0.0)), msel)
            dh = ttnn.permute(dcol, (0, 3, 2, 1))                                                  # [1,32,32,1]
            Sn = self._mmf(k, ttnn.multiply(U, dh), transpose_a=True)                              # [1,32,128,128]
            Gr = ttnn.permute(ttnn.exp(gr), (0, 3, 1, 2))
            ttnn.copy(ttnn.add(Sn, ttnn.multiply(self.Sg[L], Gr)), self.Sg[L])
            ttnn.copy(self._mm_sel(csel, E), self.hist3[L])
        ttnn.copy(self._mm_sel(ttnn.to_layout(self.csel9, TILE), self.keep["ple"]), self.hist9)
        return {}

    # ------------------------------------------------------------------ host side
    def _rope_rows(self, pos0):
        c, T = self.cfg, self.T
        inv = 1.0 / (c.rope_theta ** (torch.arange(0, c.rope_dim, 2, dtype=torch.float32) / c.rope_dim))
        ang = torch.arange(pos0, pos0 + T, dtype=torch.float32)[:, None] * inv[None]
        out = []
        for Dd in (c.head_dim, c.idx_dim):
            cos, sin = torch.ones(T, Dd), torch.zeros(T, Dd)
            cos[:, : c.rope_dim] = torch.cat([ang.cos(), ang.cos()], -1)
            sin[:, : c.rope_dim] = torch.cat([ang.sin(), ang.sin()], -1)
            out += [cos, sin]
        return torch.cat(out, -1).reshape(1, 1, T, -1)

    def _inputs(self, tokens):
        c, T = self.cfg, self.T
        emb = self.src.rows("embed_tokens.weight", tokens)                                    # [T, H]
        prev = [c.eos] * (c.ngram - 1) if self.ple_state is None else self.ple_state.tokens
        ng = self.host.ngram_embed(self.host.ngram_ids(tokens, prev))                         # [T, H]
        self._write(self.inp, torch.cat([emb, ng], -1).reshape(1, 1, T, -1))
        self._write(self.ropes, self._rope_rows(self.pos))
        lim = self.S - 1
        self._write(self.cur, torch.tensor([min(self.pos + u // 2, lim) for u in range(2 * T)], dtype=torch.int32),
                    ttnn.int32)
        if self.qsa_dev:
            G = c.compress
            qc = torch.zeros(1, 1, 32, 32)
            vis = torch.tensor([min(self.pos + r + 1, self.S) if r < T else 1 for r in range(32)], dtype=torch.float32)
            qc[0, 0, :, 0] = vis
            qc[0, 0, :, 1] = (vis // G) * G
            qc[0, 0, :, 2] = vis // G
            self._write(self.qcols, qc)

    def _run(self, name, fn):
        if self.traces is None or name not in self.traces:
            return fn()
        tid, out = self.traces[name]
        ttnn.execute_trace(self.dev, tid, cq_id=0, blocking=False)
        return out

    def verify(self, tokens: list, logits: bool = False, n_valid: int | None = None, observe=None):
        """T tokens at pos.. (no state change until commit). Returns per-row argmax (and fp32 logits [T, V])."""
        T, c = self.T, self.cfg
        tokens = list(tokens)
        assert len(tokens) == T
        if self.pos + T > self.S:
            raise RuntimeError(f"context {self.pos + T} > max_ctx {self.S}")
        nv = T if n_valid is None else n_valid
        if nv != self._nv:
            self._write(self.nvalid, torch.full((1, 1, 1, 8), int(nv), dtype=torch.int32), ttnn.uint32)
            self._nv = nv
        self._inputs(tokens)
        self.sparse = self.always_qsa or self.force_qsa or \
            (self.pos + T) // c.compress > c.idx_budget // c.compress
        self.qsa_sb = self._sb_force or next(b for b in self.buckets if b >= self.pos + T)
        if observe is not None:
            f = self.seg_pass(observe=lambda L, R: observe(L, ttnn.to_torch(R).float()[0, :, :T].permute(1, 0, 2)
                                                           .reshape(T, -1)))
        else:
            f = self._run(f"pass_q{self.qsa_sb}" if self.sparse else "pass", self.seg_pass)
        am = ttnn.to_torch(f["argmax"]).reshape(-1)[:T].long().tolist()
        lg = ttnn.to_torch(f["logits"]).float().reshape(T, -1)[:, : c.vocab] if logits else None
        self._v_tokens = tokens
        return (am, lg) if logits else am

    def commit(self, n: int):
        T, c = self.T, self.cfg
        assert 1 <= n <= T
        es = torch.zeros(1, 1, 32, 32)
        es[0, 0, 0, n - 1] = 1
        ms = torch.zeros(1, 1, 32, c.lin_nv)
        ms[0, 0, :n] = 1
        cs = torch.zeros(1, 1, 32, 32)
        for j in range(3):
            cs[0, 0, j, n + j] = 1
        c9 = torch.zeros(1, self.HC, 32, 32)
        for j in range(9):
            c9[0, :, j, n + j] = 1
        self._write(self.esel, es)
        self._write(self.msel, ms)
        self._write(self.csel, cs)
        self._write(self.csel9, c9)
        if self.fused:
            self.kcommit.write_sel(n)
        self._run("commit", self.seg_commit)
        prev = [c.eos] * (c.ngram - 1) if self.ple_state is None else self.ple_state.tokens
        self.ple_state = PLEState(tokens=(list(prev) + self._v_tokens[:n])[-(c.ngram - 1):], conv=None)
        self.pos += n
        self.tokens.extend(self._v_tokens[:n])

    def mtp_pass(self, src: str, tokens: list, pos0: int, head_rows=(), src_row: int = 0, logits: bool = False):
        """MTP cells pos0.. (Qwen3.6 q36 Q36Pass.mtp_pass). src 'main': row r <- the last main pass's row r;
        'mtp': row 0 <- the previous MTP pass's output row src_row. tokens: the next token per row (padded with the
        last). Only rows <= max(head_rows) run the MoE (rows below the head row only fill the MTP K/V).
        Returns the draft argmax of head_rows (and the fp32 logits [T, V] when logits)."""
        T, c = self.T, self.cfg
        sa, sb = torch.zeros(1, 1, 32, 32), torch.zeros(1, 1, 32, 32)
        if src == "main":
            for r in range(T):
                sa[0, 0, r, r] = 1
        else:
            sb[0, 0, 0, src_row] = 1
        self._write(self.selA, sa)
        self._write(self.selB, sb)
        toks = list(tokens) + [tokens[-1]] * (T - len(tokens))
        self._write(self.emb_m, self.src.rows("embed_tokens.weight", toks).reshape(1, 1, T, -1))
        self._write(self.ropes_m, self._rope_rows(pos0))
        lim = self.S - 1
        self._write(self.cur_m, torch.tensor([min(pos0 + u // 2, lim) for u in range(2 * T)], dtype=torch.int32),
                    ttnn.int32)
        nv = max(head_rows) + 1 if head_rows else 1
        if nv != self._nv_m:
            self._write(self.nvalid_m, torch.full((1, 1, 1, 8), int(nv), dtype=torch.int32), ttnn.uint32)
            self._nv_m = nv
        out = self._run("mtp", self.seg_mtp)
        if not head_rows:
            return []
        am = ttnn.to_torch(out["argmax"]).reshape(-1)[:T].long().tolist()
        d = [am[r] for r in head_rows]
        if logits:
            return d, ttnn.to_torch(out["logits"]).float().reshape(T, -1)[:, : c.vocab]
        return d

    def step(self, token: int, observe=None, inject=None, logits: bool = True):
        """one token (T must be 1): the step-3 Qwen4Card interface (inject unsupported)."""
        assert self.T == 1 and inject is None
        out = self.verify([token], logits=logits, observe=observe)
        self.commit(1)
        return out[1][0] if logits else out[0]

    # ------------------------------------------------------------------ capture
    def warm(self):
        """one eager pass of every flavour + commit + MTP pass: compiles every program and makes every lazy device
        allocation (must run for this model AND its siblings before any trace capture)"""
        T, force = self.T, self.force_qsa
        self.reset()
        if not self.always_qsa:
            self.force_qsa = False
            self.verify([198] * T)
            self.commit(T)
        if self.qsa_dev:
            self.force_qsa = True
            for b in self.buckets:                     # every bucket flavour compiles its own shapes
                self._sb_force = b
                self.verify([198] * T)
                self.commit(T)
            self._sb_force = None
        self.force_qsa = force
        if self.mtp_on:
            self.mtp_pass("main", [198] * T, 0, head_rows=(0,))
        self.reset()

    def capture(self, warm: bool = True):
        """capture the pass (dense and / or on-card QSA flavour), the commit and the MTP pass; state reset after."""
        assert self.traces is None
        if warm:
            self.warm()
        segs = []
        if not self.always_qsa:
            segs.append(("pass", False, self.seg_pass, None))
        if self.qsa_dev:
            segs += [(f"pass_q{b}", True, self.seg_pass, b) for b in self.buckets]
        segs.append(("commit", False, self.seg_commit, None))
        if self.mtp_on:
            segs.append(("mtp", False, self.seg_mtp, None))
        tr = {}
        for name, sp, fn, b in segs:
            self.sparse = sp
            self.qsa_sb = b or self.S
            tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            out = fn()
            ttnn.end_trace_capture(self.dev, tid, cq_id=0)
            tr[name] = (tid, out)
        self.sparse = False
        self.traces = tr
        self.reset()
