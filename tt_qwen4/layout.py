"""Which checkpoint tensor gets which precision (shared by tools/convert.py and the weight sources)."""
from __future__ import annotations

import re

GROUP = 16          # routed experts per tensorbin; group 16 = the shared expert
from ref.weights import MTP_LAYER, MTP_PREFIX  # noqa: F401  (mtp.layers.0.* is stored and addressed as layers.40.*)
DENSE_PATTERNS = [
    r"layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)\.weight",
    r"layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)\.weight",
    r"layers\.\d+\.(attn|mlp)_hyper_connection\.input_mix_weight_(down|up)\.weight",
    r"(mtp\.)?hyper_connection_mixer\.input_mix_weight_(down|up)\.weight",
    r"mtp\.fc_(embedding|hidden)\.weight",
    r"layers\.\d+\.ple\.(key|value)_proj\.weight",
    r"lm_head\.weight",
]


def to_virtual(key: str) -> str:
    """checkpoint MTP key -> the name used everywhere else (mtp.layers.0.X -> layers.40.X; other mtp.* unchanged)"""
    return f"layers.{MTP_LAYER}." + key[len(MTP_PREFIX):] if key.startswith(MTP_PREFIX) else key


def is_mtp(name: str) -> bool:
    return name.startswith("mtp.") or name.startswith(f"layers.{MTP_LAYER}.")


def classify(name: str) -> str:
    """skip | ngram | experts | embed | dense (BFP8) | small (BF16)"""
    if ".mtp" in name:
        return "skip"
    if ".ple_embedding." in name and ".ngram_embedding." not in name:
        return "skip"       # int64 hash buffers (multipliers, head sizes/offsets): recomputed, checked equal to upstream
    if ".ngram_embedding." in name:
        return "ngram"
    if ".mlp.experts." in name or ".mlp.shared_expert." in name:
        return "experts"
    if name == "embed_tokens.weight":
        return "embed"
    if any(re.fullmatch(p, name) for p in DENSE_PATTERNS):
        return "dense"
    return "small"
