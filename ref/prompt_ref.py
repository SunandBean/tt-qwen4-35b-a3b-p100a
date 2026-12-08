"""Float32 reference logits for a tools/prefill_check.py prompt (converted weights): which card reader is right.
  (image, no card) python3 -m ref.prompt_ref --n 2000 --out /models/q4-p100a-eval/prefill2000.pt
Saves the last position's fp32 logits (+ top-10) and the logits of the last 24 positions."""
from __future__ import annotations

import argparse
import sys
import time

import torch

from .model import Reference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--source", default="/models/q4-p100a-w")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    sys.path.insert(0, "tools")
    from prefill_check import prompt
    from tt_qwen4.weights import ConvertedSource
    ids = prompt(a.n)
    t0 = time.time()
    ref = Reference(ConvertedSource(a.source), threads=a.threads)
    lg, _, _ = ref.forward(ids, logits="all")
    last = lg[-1].float()
    v, ix = last.topk(10)
    torch.save({"n": a.n, "ids": ids, "last": last, "tail": lg[-24:].float(),
                "top10": [(int(i), float(x)) for i, x in zip(ix, v)]}, a.out)
    print("top10", [(int(i), round(float(x), 3)) for i, x in zip(ix, v)], f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
