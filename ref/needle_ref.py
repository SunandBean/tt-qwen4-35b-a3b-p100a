"""Float32 reference (converted weights, or the BF16 checkpoint with --source bf16) for the needle prompt's first token and the GPU's 32 teacher-forced steps:
a third path next to the card (tools/gpu_tf.py) and llama.cpp Q4_K_XL (logs/ref_gpu/len<N>.json).
  (image, no card) python3 -m ref.needle_ref --n 2000 --out /models/q4-p100a-eval/needle_ref2000.pt
  (host, BF16 checkpoint) .venv/bin/python -m ref.needle_ref --source bf16 --n 2000 --out ~/models/q4-p100a-eval/needle_bf16_2000.pt
Saves {n, ids, gpu_tokens, logits [32, V]}: logits[k] predicts gpu_tokens[k] (k = 0: the first answer token)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import time

import torch

from .model import Reference

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--source", default="/models/q4-p100a-w")
    ap.add_argument("--gpu", default=str(ROOT / "logs/ref_gpu/len{}.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    from tt_qwen4.tok import Chat
    from .run_eval import source
    spec = importlib.util.spec_from_file_location("nl", ROOT / "tools/needle_logits.py")
    nl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nl)
    R = json.load(open(a.gpu.format(a.n)))
    ids = Chat().ids([{"role": "user", "content": nl.haystack(a.n, int(R["depth"]), str(R["key"])) + "\n\n" +
                       R["question"]}], effort="off")
    assert len(ids) == int(R["prompt_tokens"]), (len(ids), R["prompt_tokens"])
    gt = [int(s["ids"]) for s in R["steps"]]
    t0 = time.time()
    ref = Reference(source(a.source), threads=a.threads)
    st, i, head = None, 0, len(ids) - 1
    while i < head:
        j = min(i + a.chunk, head)
        _, st, _ = ref.forward(ids[i:j], state=st, logits="none")
        i = j
        print(f"prefix {i}/{head} {time.time() - t0:.0f} s", flush=True)
    lg, _, _ = ref.forward(ids[head:] + gt[:-1], state=st, logits="all")
    torch.save({"source": a.source, "n": a.n, "ids": ids, "gpu_tokens": gt, "logits": lg.float()}, a.out)
    print(f"done {a.out} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
