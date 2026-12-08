"""Layer-by-layer check of ref/model.py against upstream transformers `qwen4_moe` modules on the real BF16 weights.

For each chosen decoder layer L, both implementations get the same input (the reference's own residual entering L)
and their outputs are compared (max |a - b| / max |b|). The upstream layer is built alone, in float32, with its
weights loaded from the checkpoint (experts fused to gate_up_proj like transformers' conversion); the n-gram table
is served lazily from the mmap'd shards. `--final` also checks the final mixer + LM head on the last row.

  .venv/bin/python -m ref.check_upstream --layers 0,1,2,3,39 --final --tokens 64
  .venv/bin/python -m ref.check_upstream --layers 3 --tokens 2200       # QSA past the 2,048-token budget
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as M
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from .model import Reference
from .weights import Weights

torch.set_grad_enabled(False)


class LazyNgram(nn.Module):
    """Stands in for the 41 GB nn.Embedding: gathers rows from the mmap'd shards."""

    def __init__(self, W: Weights, layer: int):
        super().__init__()
        self.W, self.layer = W, layer
        self.weight = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.W.ngram_rows(ids.reshape(-1).numpy(), self.layer).view(*ids.shape, -1)


def build_layer(cfg, L: int, lazy: nn.Module) -> nn.Module:
    """Upstream decoder layer L in float32; the PLE n-gram nn.Embedding (82 GB in fp32) is never allocated:
    `lazy` is built in its place."""
    orig = nn.Embedding
    nn.Embedding = lambda *a, **k: lazy
    try:
        return M.Qwen4MoeTextDecoderLayer(cfg, L).float().eval()
    finally:
        nn.Embedding = orig


def deterministic_qsa():
    """Upstream QSA in its deterministic mode (stable sort: score ties go to the lowest block), as the reference.
    By default upstream uses torch.topk, which breaks the frequent exact-0 ties arbitrarily."""
    orig = M.select_topk_indices
    if getattr(orig, "_det", False):
        return
    f = lambda scores, budget, deterministic=False: orig(scores, budget, True)
    f._det = True
    M.select_topk_indices = f


def upstream_config(W: Weights) -> Qwen4MoeTextConfig:
    deterministic_qsa()
    cfg = Qwen4MoeTextConfig(**W.cfg)
    cfg._attn_implementation = "eager"
    return cfg


def load_module(mod: nn.Module, W: Weights, prefix: str, L: int | None = None):
    """Fill every parameter of `mod` from the checkpoint (names under `prefix`)."""
    sd = {}
    for name, p in mod.named_parameters():
        if "ngram_embedding" in name:
            continue
        if name == "mlp.experts.gate_up_proj":
            ex = [W.expert(L, e) for e in range(p.shape[0])]
            sd[name] = torch.stack([torch.cat([g, u]) for g, u, _ in ex])
            sd["mlp.experts.down_proj"] = torch.stack([d for _, _, d in ex])
            continue
        if name == "mlp.experts.down_proj":
            continue
        t = W.t(prefix + name)
        sd[name] = t.view(p.shape)
    for name, b in mod.named_buffers():                   # n-gram hash buffers (int64) from the checkpoint too
        if W.has(prefix + name):
            f = W._full(prefix + name)
            sd[name] = torch.from_numpy(W._file(f).raw(f)[0]).view(b.shape)
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    missing = [m for m in missing if "ngram_embedding" not in m]
    assert not missing and not unexpected, (missing, unexpected)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,1,2,3")
    ap.add_argument("--tokens", type=int, default=64, help="prompt length (repeated text tokens)")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--out", default=None, help="append a JSON line with the results")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",") if x != ""]

    W = Weights()
    ref = Reference(W)
    cfg = upstream_config(W)
    rng = np.random.default_rng(0)
    tokens = rng.integers(1000, 150000, a.tokens).tolist()
    tokens[a.tokens // 2] = ref.cfg.eos                       # exercise the n-gram EOS segment reset
    upto = ref.cfg.n_layers if a.final else max(layers) + 1
    t0 = time.time()
    logits, _, Rfin = ref.forward(tokens, keep_inputs=True, upto=upto, logits="last")
    print(f"reference forward {upto} layers, {a.tokens} tokens: {time.time() - t0:.0f} s", flush=True)

    T = len(tokens)
    ids = torch.tensor([tokens])
    emb = torch.zeros(1, T, cfg.hidden_size)
    rot = M.Qwen4MoeTextRotaryEmbedding(cfg)
    pos = torch.arange(T).view(1, 1, -1).expand(3, 1, -1)
    pe = rot(emb, pos)
    amask = create_compression_mask(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None)
    cmask = create_recurrent_attention_mask(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None)

    results = {"tokens": T, "layers": {}}
    for L in layers:
        t0 = time.time()
        mod = build_layer(cfg, L, LazyNgram(W, L))
        load_module(mod, W, f"layers.{L}.", L)
        x = ref.trace["input"][L][None]
        y = mod(x, position_embeddings=pe, attention_mask=amask, conv_mask=cmask, cache=None, ple_input_ids=ids)[0]
        e = rel(ref.trace["input"][L + 1], y)
        kind = cfg.layer_types[L] + ("+ple" if mod.ple is not None else "")
        results["layers"][L] = {"kind": kind, "max_rel_err": e}
        print(f"layer {L:2d} {kind:22s} max rel err {e:.2e}  ({time.time() - t0:.0f} s)", flush=True)
        del mod

    if a.final:
        mix = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False).float()
        load_module(mix, W, "hyper_connection_mixer.")
        h = mix(Rfin[-1:][None])[0]
        up = h @ W.t("lm_head.weight").T
        e = rel(logits, up)
        results["final_logits_max_rel_err"] = e
        results["argmax_equal"] = bool(logits.argmax() == up.argmax())
        print(f"final mixer + LM head: max rel err {e:.2e}, argmax equal {results['argmax_equal']}")
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
