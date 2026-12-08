"""Dequantize the converted weights' tile files once, for the GPU float32 reference (ref/gpu_ref.py, DeqSource), which
runs on the host where there is no ttnn. Every dense/*.tensorbin and experts/*.tensorbin of the manifest (MTP layer 40
skipped) is read exactly as tt_qwen4.weights does (ttnn.load_tensor + to_torch().float()) and saved as <path>.pt next
to the same relative path: bf16 when that is exact (bfp8 / bfp4 values always are), else float32.
  (image, no card) python3 tools/dump_conv.py --src /models/q4-p100a-w --out /models/q4-p100a-deq
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch


def keep(x: torch.Tensor) -> torch.Tensor:
    b = x.to(torch.bfloat16)
    return b if torch.equal(b.float(), x) else x


def one(src: str, out: str, rel: str) -> tuple[str, str]:
    import ttnn
    dst = pathlib.Path(out) / (rel + ".pt")
    if dst.exists():
        return rel, "skip"
    x = ttnn.to_torch(ttnn.load_tensor(str(pathlib.Path(src) / rel))).float()
    y = keep(x)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    torch.save(y, tmp)
    os.replace(tmp, dst)
    return rel, str(y.dtype).replace("torch.", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/models/q4-p100a-w")
    ap.add_argument("--out", default="/models/q4-p100a-deq")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    man = json.load(open(pathlib.Path(a.src) / "manifest.json"))["files"]
    rels = [k for k in man if k.endswith(".tensorbin") and "layers.40." not in k]
    t0, n, kinds = time.time(), 0, {}
    torch.set_num_threads(2)
    with ProcessPoolExecutor(a.procs) as ex:
        for rel, kind in ex.map(one, [a.src] * len(rels), [a.out] * len(rels), rels, chunksize=4):
            n += 1
            kinds[kind] = kinds.get(kind, 0) + 1
            if n % 100 == 0 or n == len(rels):
                print(f"{n}/{len(rels)} {time.time() - t0:.0f} s {kinds}", flush=True)
    json.dump({"src": a.src, "files": rels}, open(pathlib.Path(a.out) / "deq.json", "w"))
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
