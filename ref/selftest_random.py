"""Formula check of ref/model.py against upstream `qwen4_moe` modules with RANDOM weights at the real shapes.

Needs only config.json (runs before the checkpoint is complete). Checks decoder layers 0-3 (GDN, GDN+PLE, GDN,
attention+QSA), the final mixer, a QSA run past the 2,048-token budget, and that prefill-then-decode through the
reference State equals one longer prefill.

  .venv/bin/python -m ref.selftest_random [--long 2200]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from .check_upstream import build_layer, rel, upstream_config
from .model import Reference
from .weights import Weights

torch.set_grad_enabled(False)


def ngram_row_fn(ids: np.ndarray) -> torch.Tensor:
    """deterministic stand-in rows for the n-gram table."""
    i = torch.from_numpy(np.asarray(ids, dtype=np.int64)).double()[:, None]
    return (torch.sin(i * 1e-3 * torch.arange(1, 129, dtype=torch.float64) + i * 0.37)).float()


class DictWeights:
    """Weights-like view of upstream modules' random parameters (names relative to the text model)."""

    def __init__(self, real: Weights):
        self.cfg = real.cfg
        self.sd: dict[str, torch.Tensor] = {}

    def add(self, prefix: str, mod: torch.nn.Module):
        for n, p in mod.named_parameters():
            self.sd[prefix + n] = p.detach()

    def t(self, name):
        return self.sd[name]

    def rows(self, name, ids):
        return self.sd[name][torch.as_tensor(ids)]

    def expert(self, L, e):
        gu = self.sd[f"layers.{L}.mlp.experts.gate_up_proj"][e]
        I = gu.shape[0] // 2
        return gu[:I], gu[I:], self.sd[f"layers.{L}.mlp.experts.down_proj"][e]

    def ngram_rows(self, ids, layer=1):
        return ngram_row_fn(ids)


def randomize(mod: torch.nn.Module, gen: torch.Generator):
    for n, p in mod.named_parameters():
        if "ngram_embedding" in n:
            continue
        if n.endswith("A_log"):
            p.copy_(torch.empty_like(p).uniform_(-1, 1, generator=gen))
        elif p.ndim == 1 or "norm" in n or "dt_bias" in n:
            p.copy_(torch.randn(p.shape, generator=gen) * 0.1)
        else:
            fan_in = p.shape[-1]
            p.copy_(torch.randn(p.shape, generator=gen) / fan_in ** 0.5)


class Lazy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, ids):
        return ngram_row_fn(ids.reshape(-1).numpy()).view(*ids.shape, -1)


def masks(cfg, T):
    emb = torch.zeros(1, T, cfg.hidden_size)
    rot = M.Qwen4MoeTextRotaryEmbedding(cfg)
    pe = rot(emb, torch.arange(T).view(1, 1, -1).expand(3, 1, -1))
    am = create_compression_mask(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None)
    cm = create_recurrent_attention_mask(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None)
    return pe, am, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--long", type=int, default=2200)
    a = ap.parse_args()
    real = Weights()
    cfg = upstream_config(real)
    gen = torch.Generator().manual_seed(0)
    DW = DictWeights(real)
    n_layers = 4
    mods = []
    for L in range(n_layers):
        m = build_layer(cfg, L, Lazy())
        randomize(m, gen)
        DW.add(f"layers.{L}.", m)
        mods.append(m)
    mix = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False).float()
    randomize(mix, gen)
    DW.add("hyper_connection_mixer.", mix)
    V = 4096                                           # small stand-in vocab for embed / LM head
    DW.sd["embed_tokens.weight"] = torch.randn(V, cfg.hidden_size, generator=gen)
    DW.sd["lm_head.weight"] = torch.randn(V, cfg.hidden_size, generator=gen) / cfg.hidden_size ** 0.5

    ref = Reference(DW)
    ref.cfg.n_layers = n_layers
    rng = np.random.default_rng(1)

    def run(T, label, layers=range(n_layers)):
        tokens = rng.integers(0, V, T).tolist()
        tokens[T // 2] = ref.cfg.eos % V if ref.cfg.eos < V else tokens[T // 2]
        t0 = time.time()
        ref.forward(tokens, keep_inputs=True, upto=max(layers) + 1)
        pe, am, cm = masks(cfg, T)
        ids = torch.tensor([tokens])
        worst = 0.0
        for L in layers:
            y = mods[L](ref.trace["input"][L][None], position_embeddings=pe, attention_mask=am, conv_mask=cm,
                        cache=None, ple_input_ids=ids)[0]
            e = rel(ref.trace["input"][L + 1], y)
            worst = max(worst, e)
            print(f"[{label}] layer {L} {cfg.layer_types[L]:18s}{'+ple' if mods[L].ple is not None else '    '} "
                  f"max rel err {e:.2e}", flush=True)
        if label == "short":
            h = mix(ref.trace["input"][n_layers][None])[0]
            h2, _ = ref.hc_read(ref.trace["input"][n_layers], "hyper_connection_mixer.", combine=False)
            e = rel(h2, h)
            worst = max(worst, e)
            print(f"[{label}] final mixer max rel err {e:.2e}")
        print(f"[{label}] worst {worst:.2e} ({time.time() - t0:.0f} s)", flush=True)
        return tokens

    tokens = run(a.tokens, "short")

    # decode continuation through State == one longer prefill
    lg_full, _, _ = ref.forward(tokens)
    _, st, _ = ref.forward(tokens[:-3])
    for tok in tokens[-3:]:
        lg, st, _ = ref.forward([tok], st)
    print(f"[decode] prefill+3 decode steps vs one prefill: logits max rel err {rel(lg, lg_full):.2e}")

    if a.long:
        ref.cfg.n_layers = n_layers
        tokens = run(a.long, "long", layers=[3])
        print("[long] QSA selected keys at last 3 rows:", [r[-3:] for r in ref.trace["selected"].values()])


if __name__ == "__main__":
    main()
