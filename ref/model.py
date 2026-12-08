"""Float32 CPU reference of Qwen4-35B-A3B (text), from the BF16 checkpoint.

Structure: the Qwen3.6 body (40 layers, [GDN x3, attention] x10, 256 experts top-8 + gated shared expert) plus the
Qwen4 parts from the Flash-Next reference (tt-qwen3.8-flash-next-p100a/tt_qwen38/ref/model.py), with every formula
re-checked against upstream transformers 5.26.0 `models/qwen4_moe/modeling_qwen4_moe.py`:
  - 4-branch hyper-connections (`*_hyper_connection`, final `hyper_connection_mixer`), residual R is [T, 4 * 2048];
  - PLE: hashed 2-/3-gram embedding injected before decoder layer 1 (`ple_layer_ids` [2] is 1-based: upstream
    builds it for layer_idx where layer_idx + 1 in ple_layer_ids);
  - QSA: sparse attention over the top `indexer_budget / compress` key blocks; dense while they all fit;
  - GDN output gate is sigmoid (`output_gate_type`), attention output gate sigmoid (as in Qwen3.6).
HF storage conventions: Qwen4MoeTextRMSNorm stores w and applies (1 + w); the GDN gated norm stores the plain weight;
GDN value head h reads key head h // (nv / nk) (repeat_interleave); RoPE is rotate-half on the first 64 of 256 dims
(text-only interleaved M-RoPE with equal T/H/W positions reduces to this), theta 1e7.

Whole-sequence forward, one layer at a time, with a State so a later call continues the sequence (decode).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .weights import MTP_LAYER, Weights


@dataclass
class Config:
    n_layers: int
    hidden: int
    vocab: int
    n_head: int
    n_kv: int
    head_dim: int
    rope_dim: int
    rope_theta: float
    eps: float
    n_exp: int
    top_k: int
    hc: int
    layer_types: list
    lin_nk: int
    lin_nv: int
    lin_dk: int
    lin_dv: int
    conv_k: int
    idx_heads: int
    idx_dim: int
    idx_budget: int
    compress: int
    ple_layer: int          # 0-based decoder layer that owns the PLE block
    ngram: int
    heads_per_ngram: int
    ple_dim: int
    ple_conv_k: int
    eos: int
    ngram_mult: list
    ngram_vocab: list
    ngram_offsets: list

    @classmethod
    def from_dict(cls, c: dict) -> "Config":
        ple_ids = c["ple_layer_ids"]
        assert len(ple_ids) == 1, ple_ids
        ple_layer = ple_ids[0] - 1
        n_heads = (c["ngram_size"] - 1) * c["heads_per_ngram"]
        vocab, offs, tot = [], [], 0
        for h in range(n_heads):                         # ple_layer_index 0: global head index = h
            size = _nth_prime_after(c["ngram_vocab_size_base"] - 1, h + 1)
            vocab.append(size)
            offs.append(tot)
            tot += size
        eos = c["eos_token_id"]
        eos = eos[0] if isinstance(eos, list) else eos
        return cls(
            n_layers=c["num_hidden_layers"], hidden=c["hidden_size"], vocab=c["vocab_size"],
            n_head=c["num_attention_heads"], n_kv=c["num_key_value_heads"], head_dim=c["head_dim"],
            rope_dim=int(c["head_dim"] * c["rope_parameters"]["partial_rotary_factor"]),
            rope_theta=float(c["rope_parameters"]["rope_theta"]), eps=c["rms_norm_eps"],
            n_exp=c["num_experts"], top_k=c["num_experts_per_tok"], hc=c["hc_count"], layer_types=c["layer_types"],
            lin_nk=c["linear_num_key_heads"], lin_nv=c["linear_num_value_heads"], lin_dk=c["linear_key_head_dim"],
            lin_dv=c["linear_value_head_dim"], conv_k=c["linear_conv_kernel_dim"],
            idx_heads=c["indexer_n_heads"], idx_dim=c["indexer_head_dim"], idx_budget=c["indexer_budget"],
            compress=c["indexer_compress_ratio"], ple_layer=ple_layer, ngram=c["ngram_size"],
            heads_per_ngram=c["heads_per_ngram"], ple_dim=c["ple_embed_dim"], ple_conv_k=c["ple_conv_kernel_size"],
            eos=eos, ngram_mult=_layer_multipliers(c["vocab_size"], c["ngram_size"], 0, c.get("seed", 1234)),
            ngram_vocab=vocab, ngram_offsets=offs,
        )

    def is_attention(self, L: int) -> bool:
        return self.layer_types[L] == "full_attention"


# ------------------------------------------------------------------ n-gram hashing constants (upstream algorithm)
_M64 = (1 << 64) - 1


def _splitmix64(v: int) -> int:
    v = (v + 0x9E3779B97F4A7C15) & _M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _M64
    return (v ^ (v >> 31)) & _M64


def _layer_multipliers(unigram_vocab: int, n: int, ple_index: int, seed: int) -> list:
    half = max(1, (((1 << 63) - 1) // max(unigram_vocab, 1)) // 2)
    base = seed + 10007 * ple_index
    return [2 * (_splitmix64((base + 0x9E3779B97F4A7C15 * (i + 1)) & _M64) % half) + 1 for i in range(n)]


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


# ------------------------------------------------------------------ state
@dataclass
class GDNState:
    conv: torch.Tensor      # [conv_k - 1, 8192] previous qkv rows (pre-conv)
    S: torch.Tensor         # [nv, dk, dv]


@dataclass
class AttnState:
    k: torch.Tensor         # [P, n_kv, head_dim] (normed, rotated)
    v: torch.Tensor         # [P, n_kv, head_dim]
    idx_k: torch.Tensor     # [P, idx_dim] raw indexer keys


@dataclass
class PLEState:
    tokens: list            # the last (ngram - 1) token ids
    conv: torch.Tensor      # [(ple_conv_k - 1) * ngram, 4H] previous normalized gated rows


@dataclass
class State:
    pos: int = 0
    layers: dict = field(default_factory=dict)
    ple: PLEState | None = None


# ------------------------------------------------------------------ helpers
def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def norm1p(x: torch.Tensor, w: torch.Tensor, eps: float, group: int | None = None) -> torch.Tensor:
    """Qwen4MoeTextRMSNorm: RMS over the last dim (or each `group`-wide slice), times (1 + w)."""
    if group is not None:
        s = x.shape
        x = rms(x.reshape(*s[:-1], s[-1] // group, group), eps).reshape(s)
    else:
        x = rms(x, eps)
    return x * (1.0 + w)


def rope(x: torch.Tensor, pos: torch.Tensor, rot: int, theta: float) -> torch.Tensor:
    """x [T, heads, D]: rotate-half RoPE on the first `rot` dims at positions pos [T]."""
    inv = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot))     # as upstream (float32)
    ang = pos.to(torch.float32)[:, None] * inv[None, :]                              # [T, rot/2]
    cos, sin = ang.cos(), ang.sin()
    shape = [x.shape[0]] + [1] * (x.ndim - 2) + [rot // 2]
    cos, sin = cos.view(shape), sin.view(shape)
    x0, x1, rest = x[..., : rot // 2], x[..., rot // 2: rot], x[..., rot:]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin, rest], dim=-1)


def l2n(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


# ------------------------------------------------------------------ the model
class Reference:
    def __init__(self, W: Weights | None = None, threads: int = 8):
        self.W = W or Weights()
        self.cfg = Config.from_dict(self.W.cfg)
        self.pool = ThreadPoolExecutor(threads)
        self.trace: dict = {}
        self._lm = None

    def t(self, name: str) -> torch.Tensor:
        return self.W.t(name)

    def experts(self, L: int, ids) -> dict:
        jobs = {e: self.pool.submit(self.W.expert, L, e) for e in ids}
        return {e: j.result() for e, j in jobs.items()}

    # ---- hyper-connections (Qwen4MoeTextGatedResidual)
    def hc_read(self, R: torch.Tensor, p: str, combine: bool = True):
        """R [T, 4H] -> x [T, H] (and the injection weights [T, 4] when combine)."""
        c = self.cfg
        Rn = norm1p(R, self.t(p + "hc_norm.weight"), c.eps, c.hidden)
        mw = F.silu(Rn @ self.t(p + "input_mix_weight_down.weight").T / c.hc)
        mw = torch.sigmoid(mw @ self.t(p + "input_mix_weight_up.weight").T).view(-1, c.hc, c.hidden)
        x = (mw * Rn.view(-1, c.hc, c.hidden)).mean(1)
        if not combine:
            return x, None
        inj = 2 * torch.sigmoid(Rn @ self.t(p + "block_inject_weight.weight").T / c.hc)
        return x, inj

    def hc_write(self, R: torch.Tensor, inj: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        return (R.view(-1, c.hc, c.hidden) + inj[:, :, None] * y[:, None, :]).reshape(R.shape)

    # ---- GDN
    def gdn(self, L: int, x: torch.Tensor, st: GDNState | None):
        c = self.cfg
        p = f"layers.{L}.linear_attn."
        nk, nv, dk, dv = c.lin_nk, c.lin_nv, c.lin_dk, c.lin_dv
        Tn = x.shape[0]
        qkv = x @ self.t(p + "in_proj_qkv.weight").T                                 # [T, 8192]
        hist = torch.zeros(c.conv_k - 1, qkv.shape[1]) if st is None else st.conv
        full = torch.cat([hist, qkv], 0)
        w = self.t(p + "conv1d.weight")[:, 0, :]                                    # [C, 4], tap 3 = newest
        conv = F.silu(sum(full[k: k + Tn] * w[:, k] for k in range(c.conv_k)))
        q = conv[:, : nk * dk].view(Tn, nk, dk)
        k = conv[:, nk * dk: 2 * nk * dk].view(Tn, nk, dk)
        v = conv[:, 2 * nk * dk:].view(Tn, nv, dv)
        rep = nv // nk
        q = l2n(q).repeat_interleave(rep, 1) / math.sqrt(dk)
        k = l2n(k).repeat_interleave(rep, 1)
        beta = torch.sigmoid(x @ self.t(p + "in_proj_b.weight").T)
        a = x @ self.t(p + "in_proj_a.weight").T
        g = -self.t(p + "A_log").exp() * F.softplus(a + self.t(p + "dt_bias"))       # [T, nv]
        decay = g.exp()
        S = torch.zeros(nv, dk, dv) if st is None else st.S.clone()
        out = torch.empty(Tn, nv, dv)
        for t in range(Tn):
            S = S * decay[t][:, None, None]
            mem = torch.einsum("hk,hkv->hv", k[t], S)
            delta = (v[t] - mem) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            out[t] = torch.einsum("hk,hkv->hv", q[t], S)
        z = (x @ self.t(p + "in_proj_z.weight").T).view(Tn, nv, dv)
        y = rms(out, c.eps) * self.t(p + "norm.weight") * torch.sigmoid(z)           # output_gate_type sigmoid
        y = y.reshape(Tn, nv * dv) @ self.t(p + "out_proj.weight").T
        return y, GDNState(conv=full[-(c.conv_k - 1):].clone(), S=S)

    # ---- attention with the QSA indexer
    def attn(self, L: int, x: torch.Tensor, st: AttnState | None, pos0: int):
        c = self.cfg
        p = f"layers.{L}.self_attn."
        Tn, D, Rd = x.shape[0], c.head_dim, c.rope_dim
        pos = torch.arange(pos0, pos0 + Tn)
        qg = (x @ self.t(p + "q_proj.weight").T).view(Tn, c.n_head, 2 * D)
        q, gate = qg[..., :D], qg[..., D:].reshape(Tn, c.n_head * D)
        q = rope(norm1p(q, self.t(p + "q_norm.weight"), c.eps), pos, Rd, c.rope_theta)
        k = (x @ self.t(p + "k_proj.weight").T).view(Tn, c.n_kv, D)
        k = rope(norm1p(k, self.t(p + "k_norm.weight"), c.eps), pos, Rd, c.rope_theta)
        v = (x @ self.t(p + "v_proj.weight").T).view(Tn, c.n_kv, D)
        iqk = x @ self.t(p + "indexer.index_qk_proj.weight").T
        iq = iqk[:, : c.idx_heads * c.idx_dim].view(Tn, c.idx_heads, c.idx_dim)
        ik = iqk[:, c.idx_heads * c.idx_dim:]                                        # [T, idx_dim] raw
        if st is not None:
            k, v, ik = torch.cat([st.k, k]), torch.cat([st.v, v]), torch.cat([st.idx_k, ik])
        P = k.shape[0]
        mask = self.qsa_mask(L, iq, ik, pos0, P)
        rep = c.n_head // c.n_kv
        kr, vr = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)            # [P, n_head, D]
        sc = torch.einsum("thd,phd->htp", q, kr) / math.sqrt(D)
        sc = sc.masked_fill(~mask[None], float("-inf"))
        o = torch.einsum("htp,phd->thd", torch.softmax(sc, -1), vr).reshape(Tn, c.n_head * D)
        y = (o * torch.sigmoid(gate)) @ self.t(p + "o_proj.weight").T
        return y, AttnState(k=k, v=v, idx_k=ik), mask

    def qsa_mask(self, L: int, iq: torch.Tensor, ik: torch.Tensor, pos0: int, P: int) -> torch.Tensor:
        """[T, P] bool: the selected complete key blocks plus the incomplete tail; dense while all blocks fit."""
        c = self.cfg
        p = f"layers.{L}.self_attn.indexer."
        Tn, G = iq.shape[0], c.compress
        budget = c.idx_budget // G
        mask = torch.zeros(Tn, P, dtype=torch.bool)
        bk = iq_r = None
        for t in range(Tn):
            vis = pos0 + t + 1
            complete = vis // G
            if complete <= budget:
                mask[t, :vis] = True
                continue
            if bk is None:
                iq_r = rope(norm1p(iq, self.t(p + "q_layernorm.weight"), c.eps), torch.arange(pos0, pos0 + Tn),
                            c.rope_dim, c.rope_theta)
                nb = P // G
                pooled = ik[: nb * G].view(nb, G, c.idx_dim).mean(1)
                bk = rope(norm1p(pooled, self.t(p + "k_layernorm.weight"), c.eps)[:, None, :],
                          torch.arange(nb) * G, c.rope_dim, c.rope_theta)[:, 0]          # [blocks, idx_dim]
            sc = torch.relu(iq_r[t] @ bk[:complete].T).sum(0) / math.sqrt(c.idx_dim)
            # ties (ReLU makes many scores exactly 0) go to the lowest block index: upstream's deterministic mode
            # (stable descending sort); its default torch.topk breaks ties arbitrarily
            for b in sc.sort(descending=True, stable=True).indices[:budget].tolist():
                mask[t, b * G: (b + 1) * G] = True
            mask[t, complete * G: vis] = True
        return mask

    # ---- MoE
    def moe(self, L: int, x: torch.Tensor):
        c = self.cfg
        p = f"layers.{L}.mlp."
        logits = x @ self.t(p + "gate.weight").T
        self.trace.setdefault("router", {})[L] = logits.clone()
        wts, ids = torch.softmax(logits, -1).topk(c.top_k, -1)
        wts = wts / wts.sum(-1, keepdim=True)
        ex = self.experts(L, sorted(set(ids.flatten().tolist())))
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for j in range(c.top_k):
                g, u, d = ex[int(ids[t, j])]
                out[t] += wts[t, j] * ((F.silu(g @ x[t]) * (u @ x[t])) @ d.T)
        sp = p + "shared_expert."
        sh = (F.silu(x @ self.t(sp + "gate_proj.weight").T) * (x @ self.t(sp + "up_proj.weight").T)) \
            @ self.t(sp + "down_proj.weight").T
        sh = sh * torch.sigmoid(x @ self.t(p + "shared_expert_gate.weight").T)
        return out + sh, (ids, wts)

    # ---- PLE
    def ngram_ids(self, tokens: list, prev: list) -> np.ndarray:
        """[T, 16] row ids of the hashed 2-/3-gram heads into the concatenated n-gram table."""
        c = self.cfg
        n = c.ngram
        hist = np.array(list(prev) + list(tokens), dtype=np.int64)
        H = len(hist)
        posn = np.arange(H)
        eos_pos = np.where(hist == c.eos, posn, -1)
        prev_eos = np.concatenate([[-1], np.maximum.accumulate(eos_pos)[:-1]])
        in_seg = posn - (prev_eos + 1)
        shifted = [hist]
        for s in range(1, n):
            src = np.clip(posn - s, 0, None)
            shifted.append(np.where((in_seg >= s) & (posn - s >= 0), hist[src], c.eos))
        mult = np.array(c.ngram_mult, dtype=np.int64)
        vocab = np.array(c.ngram_vocab, dtype=np.int64)
        offs = np.array(c.ngram_offsets, dtype=np.int64)
        blocks = []
        with np.errstate(over="ignore"):
            for g in range(2, n + 1):
                a = (g - 2) * c.heads_per_ngram
                mixed = shifted[0] * mult[0]
                for s in range(1, g):
                    mixed = np.bitwise_xor(mixed, shifted[s] * mult[s])
                ids = np.remainder(mixed[:, None], vocab[None, a: a + c.heads_per_ngram])
                blocks.append(ids + offs[None, a: a + c.heads_per_ngram])
        return np.concatenate(blocks, 1)[len(prev):]

    def ngram_embed(self, ids: np.ndarray) -> torch.Tensor:
        """[T, 16] ids -> [T, 2048]; override to read a converted table."""
        return self.W.ngram_rows(ids.ravel(), self.cfg.ple_layer).view(ids.shape[0], -1)

    def ple(self, R: torch.Tensor, tokens: list, st: PLEState | None):
        c = self.cfg
        p = f"layers.{c.ple_layer}.ple."
        H, hc = c.hidden, c.hc
        prev = [c.eos] * (c.ngram - 1) if st is None else st.tokens
        emb = self.ngram_embed(self.ngram_ids(tokens, prev))                         # [T, 2048]
        key = norm1p(emb @ self.t(p + "key_proj.weight").T, self.t(p + "norm_key.weight"), c.eps, H)
        val = emb @ self.t(p + "value_proj.weight").T                                # [T, H]
        qry = norm1p(R, self.t(p + "norm_query.weight"), c.eps, H)
        gate = (key.view(-1, hc, H) * qry.view(-1, hc, H)).sum(-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val[:, None, :]).reshape(-1, hc * H)
        nrm = norm1p(gv, self.t(p + "norm_conv.weight"), c.eps, H)
        dil = c.ngram
        hl = (c.ple_conv_k - 1) * dil
        hist = torch.zeros(hl, hc * H) if st is None else st.conv
        full = torch.cat([hist, nrm], 0)
        w = self.t(p + "conv1d.weight")[:, 0, :]                                    # [4H, 4]
        Tn = len(tokens)
        conv = sum(full[k * dil: k * dil + Tn] * w[:, k] for k in range(c.ple_conv_k))
        out = gv + F.silu(conv)
        new = PLEState(tokens=(list(prev) + list(tokens))[-(c.ngram - 1):], conv=full[-hl:].clone())
        return out, new

    # ---- one decoder layer
    def layer(self, L: int, R: torch.Tensor, tokens: list, st: State, new: State) -> torch.Tensor:
        c = self.cfg
        if L == c.ple_layer:
            d, new.ple = self.ple(R, tokens, st.ple)
            R = R + d
        x, inj = self.hc_read(R, f"layers.{L}.attn_hyper_connection.")
        if c.is_attention(L):
            y, new.layers[L], mask = self.attn(L, x, st.layers.get(L), st.pos)
            self.trace["selected"][L] = mask.sum(-1).tolist()
        else:
            y, new.layers[L] = self.gdn(L, x, st.layers.get(L))
        R = self.hc_write(R, inj, y)
        x, inj = self.hc_read(R, f"layers.{L}.mlp_hyper_connection.")
        y, (ids, _) = self.moe(L, x)
        self.trace["routing"][L] = ids.tolist()
        return self.hc_write(R, inj, y)

    @torch.no_grad()
    def forward(self, tokens: list, state: State | None = None, keep_inputs: bool = False, logits: str = "last",
                upto: int | None = None):
        """tokens appended at state.pos. Returns (logits [T or 1, V], new State, final R).
        keep_inputs: trace['input'][L] = R entering layer L (and trace['input'][n_layers] = final R).
        upto: stop after that many layers (no logits)."""
        c = self.cfg
        st = state or State()
        new = State(pos=st.pos + len(tokens), layers=dict(st.layers), ple=st.ple)
        R = self.W.rows("embed_tokens.weight", tokens).repeat(1, c.hc)
        self.trace = {"routing": {}, "selected": {}, "input": {}, "router": {}}
        n = c.n_layers if upto is None else upto
        for L in range(n):
            if keep_inputs:
                self.trace["input"][L] = R.clone()
            R = self.layer(L, R, tokens, st, new)
        if keep_inputs:
            self.trace["input"][n] = R.clone()
        if n < c.n_layers or logits == "none":
            return None, new, R
        h, _ = self.hc_read(R if logits == "all" else R[-1:], "hyper_connection_mixer.", combine=False)
        return h @ self.lm_head().T, new, R

    # ---- MTP block (checkpoint mtp.*; its decoder layer is addressed as layers.40, see ref/weights.py)
    @torch.no_grad()
    def mtp(self, R: torch.Tensor, next_tokens: list, st: AttnState | None, pos0: int, hidden_norm: str = "branch"):
        """MTP cells pos0.. : row r = (main final residual R[r] [4H] at position pos0+r, before the output mixer;
        embedding of the token at pos0+r+1) -> logits for the token at pos0+r+2; rope position / KV slot pos0+r.
        Upstream transformers drops mtp.* on load; the block follows the Qwen3.8 Flash-Next port (same tensor set):
        x_b = fc_hidden(norm(R)_b) + fc_embedding(norm(e)) on every branch b, one attention layer and one MoE layer
        with hyper-connections, then the MTP output mixer and the shared LM head. hidden_norm: RMS per branch
        ("branch", like every hc_norm; default) or over all 4H ("joint", as Flash-Next): greedy draft agreement with
        the main model on chat / prose 113/178, 128/161 (branch) vs 110, 125 (joint), logs/mtp_ref.json."""
        c, L = self.cfg, MTP_LAYER
        Tn = R.shape[0]
        e = norm1p(self.W.rows("embed_tokens.weight", next_tokens), self.t("mtp.pre_fc_norm_embedding.weight"), c.eps)
        hn = norm1p(R, self.t("mtp.pre_fc_norm_hidden.weight"), c.eps, c.hidden if hidden_norm == "branch" else None)
        x = hn.view(Tn, c.hc, c.hidden) @ self.t("mtp.fc_hidden.weight").T
        x = x + (e @ self.t("mtp.fc_embedding.weight").T)[:, None, :]
        R = x.reshape(Tn, c.hc * c.hidden)
        x, inj = self.hc_read(R, f"layers.{L}.attn_hyper_connection.")
        y, new, _ = self.attn(L, x, st, pos0)
        R = self.hc_write(R, inj, y)
        x, inj = self.hc_read(R, f"layers.{L}.mlp_hyper_connection.")
        y, _ = self.moe(L, x)
        R = self.hc_write(R, inj, y)
        h, _ = self.hc_read(R, "mtp.hyper_connection_mixer.", combine=False)
        return h @ self.lm_head().T, new, R

    def lm_head(self) -> torch.Tensor:
        if self._lm is None:
            self._lm = self.t("lm_head.weight")                                     # [V, H], 2.0 GB fp32
        return self._lm
