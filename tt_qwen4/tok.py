"""Qwen4 tokenizer and chat encoding (CPU only).

Tokenizer: the checkpoint's tiktoken BPE (tiktoken.model, 248,044 base tokens + 276 special slots = 248,320), the same
pre-tokenizer pattern and special-token table as the checkpoint's tokenization_qwen4.py, without transformers.
Chat encoding: the checkpoint's own encoding_qwen4.py (tt_qwen4/third_party, Apache-2.0, unmodified): messages are
rendered as segments and each segment tokenized on its own, with control tokens recognized only in protocol
scaffolding (never in user / tool data). Tokenizing a rendered string instead would not give the same ids
(README-tokenizer.md), so there is no jinja template here.
"""
from __future__ import annotations

import json
import os
import pathlib
from functools import lru_cache

PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
       r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
       r"|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+"
       r"|\s+(?!\S)"
       r"|\s+")
N_RESERVED = 276
IM_END, ENDOFTEXT = 248046, 248044
EOS = {IM_END, ENDOFTEXT}
EFFORTS = ("xhigh", "high", "low", "off")


def tokenizer_dir() -> pathlib.Path:
    """tiktoken.model + tokenizer_config.json: the converted weights directory (tools/convert.py copies them), else
    the BF16 checkpoint"""
    for d in (os.environ.get("Q4_WEIGHTS"), os.environ.get("Q4_BF16_DIR"), "~/models/q4-p100a-w",
              "~/models/Qwen4-35B-A3B", "/models/q4-p100a-w"):
        if d and (pathlib.Path(d).expanduser() / "tiktoken.model").exists():
            return pathlib.Path(d).expanduser()
    raise FileNotFoundError("tiktoken.model not found (set Q4_WEIGHTS to the converted weights directory)")


class Qwen4Tokenizer:
    def __init__(self, root: pathlib.Path | str | None = None):
        import base64

        import tiktoken
        root = pathlib.Path(root) if root else tokenizer_dir()
        ranks = {}                    # "base64(token) rank" per line (tiktoken's load_tiktoken_bpe, without blobfile)
        for line in (root / "tiktoken.model").read_bytes().splitlines():
            if line:
                tk, r = line.split()
                ranks[base64.b64decode(tk)] = int(r)
        known = {int(k): v["content"] for k, v in
                 json.load(open(root / "tokenizer_config.json"))["added_tokens_decoder"].items()}
        n0 = len(ranks)
        self.special = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(n0, n0 + N_RESERVED)}
        self.enc = tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=self.special)
        assert self.enc.n_vocab == 248320, self.enc.n_vocab
        self.eos = IM_END

    # encoding_qwen4.TokenizerProtocol
    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        return self.tokenize_segment(text, allow_special=parse_special)

    def decode(self, ids, **_) -> str:
        return self.enc.decode([ids] if isinstance(ids, int) else list(ids))


@lru_cache(maxsize=1)
def tokenizer() -> Qwen4Tokenizer:
    return Qwen4Tokenizer()


class Chat:
    """messages (+ tools) -> prompt ids through the checkpoint's Qwen4ChatEncoder. The generation prompt ends with
    `<think>` (the model decides whether to reason) or `<think></think>` when reasoning_effort is "off"."""

    def __init__(self, tok: Qwen4Tokenizer | None = None):
        from .third_party.encoding_qwen4 import Qwen4ChatEncoder
        self.tok = tok or tokenizer()
        self.enc = Qwen4ChatEncoder(self.tok)
        self.enc.strict_arguments = False

    def ids(self, messages, tools=None, effort: str = "high", prefill: str = "") -> list[int]:
        assert effort in EFFORTS, effort
        ids = self.enc.render_tokens(messages, tools or None, add_generation_prompt=True, reasoning_effort=effort)
        if prefill:
            ids += self.tok.tokenize_segment(prefill, allow_special=True)
        return ids

    def text(self, messages, tools=None, effort: str = "high") -> str:
        return self.enc.render_string(messages, tools or None, add_generation_prompt=True, reasoning_effort=effort)
