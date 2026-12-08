"""Weight sources for the card model AND for the float32 reference run on the same (quantized) values.

A source serves:
  t(name)                 float32 torch tensor in the HF layout ([out, in] for projections), exactly the values the
                          card holds (BFP8 / BFP4 dequantized, BF16 widened)
  rows(name, ids)         rows of the token embedding
  expert(L, e)            (gate [512, 2048], up [512, 2048], down [2048, 512]) float32
  ngram_rows(ids, layer)  n-gram table rows [N, 128] float32
  dense_tile(name)        host ttnn tensor [1, 1, in, out] (bfloat8_b TILE) for the card
  expert_group(L, kind, g) host ttnn tensor [1, 16 or 1, in, out] (bfloat4_b TILE); kind gate_up | down
So `ref.model.Reference(source)` is the float32 reference on the converted weights (the per-layer PCC gate).

ConvertedSource: the output of tools/convert.py. RandomSource: deterministic random weights at the real shapes, for
card checks before / without the checkpoint (quantized with ttnn exactly like the converter).
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import zlib

import numpy as np
import torch

from .layout import GROUP, classify

_SH = re.compile(r"layers\.(\d+)\.mlp\.shared_expert\.(gate|up|down)_proj\.weight")


def _ttnn():
    import ttnn
    return ttnn


def _tile(x: torch.Tensor, prec: str):
    ttnn = _ttnn()
    dt = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[prec]
    return ttnn.from_torch(x.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT)


def _host(t) -> torch.Tensor:
    return _ttnn().to_torch(t).float()


class _GroupCache:
    """dequantized expert groups of one layer at a time (the reference walks layer by layer)."""

    def __init__(self, load, load_dc=None):
        self.load, self.load_dc, self.L, self.d = load, load_dc, None, {}

    def get(self, L, kind, g) -> torch.Tensor:
        if L != self.L:
            self.L, self.d = L, {}
        if (kind, g) not in self.d:
            v = _host(self.load(L, kind, g))
            dc = self.load_dc(L, kind, g) if self.load_dc else None
            if dc is not None:                                     # step 7 a15k: q * d + c (tt_qwen4/a15k.py)
                from .a15k import dequant
                v = dequant(v, _host(dc))
            self.d[(kind, g)] = v
        return self.d[(kind, g)]


class _Base:
    cfg: dict
    n_experts: int

    def _expert_from_groups(self, L, e):
        g, i = divmod(e, GROUP)
        gu = self._gc.get(L, "gate_up", g)[0, i]                  # [2048, 1024] = [in, gate | up]
        dn = self._gc.get(L, "down", g)[0, i]                     # [512, 2048]
        F = gu.shape[1] // 2
        return gu[:, :F].T.contiguous(), gu[:, F:].T.contiguous(), dn.T.contiguous()

    def _shared(self, L, which):
        g = self.n_experts // GROUP
        if which == "down":
            return self._gc.get(L, "down", g)[0, 0].T.contiguous()
        gu = self._gc.get(L, "gate_up", g)[0, 0]
        F = gu.shape[1] // 2
        return (gu[:, :F] if which == "gate" else gu[:, F:]).T.contiguous()

    def expert(self, L, e):
        return self._expert_from_groups(L, e)

    def expert_group_dc(self, L, kind, g):
        """step 7 a15k: the Bfp8_b scale / offset tensor of an a15k expert group, None for bfp4 groups"""
        return None


# ------------------------------------------------------------------ converted files (tools/convert.py output)
class ConvertedSource(_Base):
    def __init__(self, root, ngram_format: str | None = None):
        from safetensors import safe_open
        self.root = pathlib.Path(root)
        self.man = json.load(open(self.root / "manifest.json"))["files"]
        self.cfg = json.load(open(self.root / "config.json"))["text_config"]
        self.n_experts = self.cfg["num_experts"]
        self.small = safe_open(str(self.root / "small.safetensors"), framework="pt")
        self.embed = safe_open(str(self.root / "embed.safetensors"), framework="pt")
        mp = self.root / "mtp_small.safetensors"                    # MTP block (layer 40), when converted
        self.mtp_small = safe_open(str(mp), framework="pt") if mp.exists() else None
        self._gc = _GroupCache(self.expert_group, self.expert_group_dc)
        # int4 by default (measured in the port: KL 0.0118 vs the BF16 table, int8 0.0052 at twice the size)
        self.ngram_format = ngram_format or os.environ.get("Q4_NGRAM", "int4")
        self._table = None

    def has(self, name):
        return name in self.small.keys() or f"dense/{name}.tensorbin" in self.man or bool(_SH.fullmatch(name)) \
            or (self.mtp_small is not None and name in self.mtp_small.keys())

    def dense_tile(self, name):
        return _ttnn().load_tensor(str(self.root / f"dense/{name}.tensorbin"))

    def expert_group(self, L, kind, g):
        return _ttnn().load_tensor(str(self.root / f"experts/layers.{L}.{kind}.g{g:02d}.tensorbin"))

    def expert_group_dc(self, L, kind, g):
        p = self.root / f"experts/layers.{L}.{kind}.g{g:02d}.dc.tensorbin"
        return _ttnn().load_tensor(str(p)) if p.exists() else None

    def t(self, name) -> torch.Tensor:
        m = _SH.fullmatch(name)
        if m:
            return self._shared(int(m.group(1)), m.group(2))
        if name in self.small.keys():
            return self.small.get_tensor(name).float()
        if self.mtp_small is not None and name in self.mtp_small.keys():
            return self.mtp_small.get_tensor(name).float()
        x = _host(self.dense_tile(name))
        return x.reshape(x.shape[-2], x.shape[-1]).T.contiguous()

    def rows(self, name, ids):
        assert name == "embed_tokens.weight"
        sl = self.embed.get_slice(name)
        return torch.stack([sl[int(i): int(i) + 1][0] for i in ids]).float()

    def ngram_rows(self, ids, layer=1):
        from .ngram import Table, table_path
        if self._table is None:
            self._table = Table(table_path(self.root, self.ngram_format), self.ngram_format)
        return torch.from_numpy(self._table.rows(ids))


# ------------------------------------------------------------------ random weights at the real shapes
def shapes(cfg: dict, n_layers: int) -> dict[str, tuple]:
    H, hc, lr = cfg["hidden_size"], cfg["hc_count"], cfg["hc_lowrank"]
    nk, nv, dk, dv = (cfg["linear_num_key_heads"], cfg["linear_num_value_heads"], cfg["linear_key_head_dim"],
                      cfg["linear_value_head_dim"])
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    ih, ikv, idim = cfg["indexer_n_heads"], cfg["indexer_kv_heads"], cfg["indexer_head_dim"]
    E, F, Fs = cfg["num_experts"], cfg["moe_intermediate_size"], cfg["shared_expert_intermediate_size"]
    s = {"embed_tokens.weight": (cfg["vocab_size"], H), "lm_head.weight": (cfg["vocab_size"], H),
         "hyper_connection_mixer.hc_norm.weight": (hc * H,),
         "hyper_connection_mixer.input_mix_weight_down.weight": (lr, hc * H),
         "hyper_connection_mixer.input_mix_weight_up.weight": (hc * H, lr)}
    ple = [i - 1 for i in cfg["ple_layer_ids"]]
    for L in range(n_layers):
        p = f"layers.{L}."
        for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
            s[p + hcn + ".hc_norm.weight"] = (hc * H,)
            s[p + hcn + ".input_mix_weight_down.weight"] = (lr, hc * H)
            s[p + hcn + ".input_mix_weight_up.weight"] = (hc * H, lr)
            s[p + hcn + ".block_inject_weight.weight"] = (hc, hc * H)
        if cfg["layer_types"][L] == "linear_attention":
            a = p + "linear_attn."
            C = 2 * nk * dk + nv * dv
            s.update({a + "in_proj_qkv.weight": (C, H), a + "in_proj_z.weight": (nv * dv, H),
                      a + "in_proj_a.weight": (nv, H), a + "in_proj_b.weight": (nv, H),
                      a + "out_proj.weight": (H, nv * dv), a + "conv1d.weight": (C, 1, cfg["linear_conv_kernel_dim"]),
                      a + "dt_bias": (nv,), a + "A_log": (nv,), a + "norm.weight": (dv,)})
        else:
            a = p + "self_attn."
            s.update({a + "q_proj.weight": (2 * nh * hd, H), a + "k_proj.weight": (nkv * hd, H),
                      a + "v_proj.weight": (nkv * hd, H), a + "o_proj.weight": (H, nh * hd),
                      a + "q_norm.weight": (hd,), a + "k_norm.weight": (hd,),
                      a + "indexer.index_qk_proj.weight": ((ih + ikv) * idim, H),
                      a + "indexer.q_layernorm.weight": (idim,), a + "indexer.k_layernorm.weight": (idim,)})
        m = p + "mlp."
        s.update({m + "gate.weight": (E, H), m + "shared_expert_gate.weight": (1, H),
                  m + "shared_expert.gate_proj.weight": (Fs, H), m + "shared_expert.up_proj.weight": (Fs, H),
                  m + "shared_expert.down_proj.weight": (H, Fs)})
        if L in ple:
            q = p + "ple."
            pd = cfg["ple_embed_dim"]
            s.update({q + "key_proj.weight": (hc * H, pd), q + "value_proj.weight": (H, pd),
                      q + "norm_key.weight": (hc * H,), q + "norm_query.weight": (hc * H,),
                      q + "norm_conv.weight": (hc * H,), q + "conv1d.weight": (hc * H, 1, cfg["ple_conv_kernel_size"])})
    return s


def _gen(name: str, shape) -> torch.Tensor:
    g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    if name.endswith("A_log"):
        return torch.empty(shape).uniform_(-1, 1, generator=g)
    if len(shape) == 1 or "norm" in name or name.endswith("dt_bias"):
        return torch.randn(shape, generator=g) * 0.1
    if "conv1d" in name:
        return torch.randn(shape, generator=g) * 0.5
    if name == "embed_tokens.weight":
        return torch.randn(shape, generator=g)
    return torch.randn(shape, generator=g) / shape[-1] ** 0.5


class RandomSource(_Base):
    """deterministic random weights for `n_layers` layers; values quantized like the converter."""

    def __init__(self, cfg: dict, n_layers: int):
        self.cfg = cfg
        self.n_experts = cfg["num_experts"]
        self.shapes = shapes(cfg, n_layers)
        self._cache: dict[str, torch.Tensor] = {}
        self._gc = _GroupCache(self.expert_group)

    def has(self, name):
        return name in self.shapes

    def _raw(self, name):
        return _gen(name, self.shapes[name])

    def dense_tile(self, name):
        w = self._raw(name)
        return _tile(w.T.reshape(1, 1, w.shape[1], w.shape[0]), "bfp8")

    def expert_group(self, L, kind, g):
        F, H = self.cfg["moe_intermediate_size"], self.cfg["hidden_size"]
        if g < self.n_experts // GROUP:
            mats = []
            for e in range(GROUP * g, GROUP * g + GROUP):
                base = f"layers.{L}.mlp.experts.{e}."
                if kind == "gate_up":
                    mats.append(torch.cat([_gen(base + "gate_proj.weight", (F, H)),
                                           _gen(base + "up_proj.weight", (F, H))], 0).T)
                else:
                    mats.append(_gen(base + "down_proj.weight", (H, F)).T)
            x = torch.stack(mats)[None]
        else:
            sh = f"layers.{L}.mlp.shared_expert."
            if kind == "gate_up":
                x = torch.cat([self._raw(sh + "gate_proj.weight"), self._raw(sh + "up_proj.weight")], 0).T[None, None]
            else:
                x = self._raw(sh + "down_proj.weight").T[None, None]
        return _tile(x, "bfp4")

    def t(self, name) -> torch.Tensor:
        if name in self._cache:
            return self._cache[name]
        m = _SH.fullmatch(name)
        if m:
            return self._shared(int(m.group(1)), m.group(2))
        kind = classify(name)
        if kind == "dense":
            x = _host(self.dense_tile(name))
            v = x.reshape(x.shape[-2], x.shape[-1]).T.contiguous()
        else:                                                        # small / embed: BF16 values
            v = self._raw(name).bfloat16().float()
        if name in ("embed_tokens.weight", "lm_head.weight") or kind == "dense":
            self._cache[name] = v
        return v

    def rows(self, name, ids):
        return self.t(name)[torch.as_tensor(list(ids))]

    def ngram_rows(self, ids, layer=1):
        i = torch.from_numpy(np.asarray(ids, dtype=np.int64)).double()[:, None]
        v = torch.sin(i * 1e-3 * torch.arange(1, 129, dtype=torch.float64) + i * 0.37).float()
        return v.bfloat16().float()


def weights_dir() -> pathlib.Path:
    """the converted weights (tools/convert.py output), per Q4_WEIGHTS_SOURCE (tt_qwen4/wsource.py); without it
    Q4_WEIGHTS, ~/models/q4-p100a-w or /models/q4-p100a-w, else a local download + conversion"""
    from .wsource import resolve
    return resolve()
