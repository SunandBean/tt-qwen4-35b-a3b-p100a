"""Float32 reference logits deep inside a long natural text (converted weights), for the long-context teacher-forced check
(tools/longcheck.py): the first n tokens of a document, logits of the last `tail` positions.
  (image, no card) python3 -m ref.long_ref --file /tt-metal/METALIUM_GUIDE.md --n 2048 --out /models/q4-p100a-eval/long2048.pt
The prefix runs in 1,024-token chunks through the reference State (chunked = one prefill to ~4e-7)."""
from __future__ import annotations

import argparse
import pathlib
import time

import torch

from .model import Reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="/tt-metal/METALIUM_GUIDE.md")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--tail", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--source", default="/models/q4-p100a-w")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    from tt_qwen4.tok import tokenizer
    from tt_qwen4.weights import ConvertedSource
    ids = tokenizer().encode(pathlib.Path(a.file).read_text())[: a.n]
    assert len(ids) == a.n, f"{a.file}: only {len(ids)} tokens"
    t0 = time.time()
    ref = Reference(ConvertedSource(a.source), threads=a.threads)
    st, i, head = None, 0, a.n - a.tail
    while i < head:
        j = min(i + a.chunk, head)
        _, st, _ = ref.forward(ids[i:j], state=st, logits="none")
        i = j
        print(f"prefix {i}/{head} {time.time() - t0:.0f} s", flush=True)
    lg, _, _ = ref.forward(ids[head:], state=st, logits="all")
    torch.save({"file": a.file, "n": a.n, "ids": ids, "tail_from": head, "logits": lg.float()}, a.out)
    print(f"done {a.out} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
