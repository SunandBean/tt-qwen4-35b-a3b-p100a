"""Float32 reference traces for the PCC recheck (step 4, part A): one prefill per sequence, saving for every fed
position the residual entering each layer (same layout as run_eval --residuals) and every layer's router logits.

  (container, no card) python3 -m ref.trace_run --source /models/q4-p100a-w --out /models/q4-p100a-eval/trace

Sequences: the greedy prompts + the converted reference's 16 greedy tokens (all but the last, as the gate feeds them)
and the teacher-forced texts named by --teacher (all but the last token).
Files: residuals_{name}.pt [P, layers, 4H] (input to layer L+1 at [:, L]), router_{name}.pt [P, layers, n_exp].
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch

from .model import Reference
from .run_eval import HERE, source


def sequences(conv_summary: pathlib.Path, teacher: list) -> dict:
    cases = json.load(open(HERE / "eval/cases.json"))
    gen = json.loads(conv_summary.read_text())["greedy"]
    seqs = {n: (list(ids) + gen[n])[:-1] for n, ids in cases["greedy"].items()}
    seqs.update({n: list(cases["teacher"][n])[:-1] for n in teacher})
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/models/q4-p100a-w")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conv-summary", default="/models/q4-p100a-eval/conv/summary.json")
    ap.add_argument("--teacher", default="chat,prose")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = Reference(source(a.source), threads=a.threads)
    n = ref.cfg.n_layers
    for name, toks in sequences(pathlib.Path(a.conv_summary), a.teacher.split(",")).items():
        t0 = time.time()
        ref.forward(toks, keep_inputs=True, logits="none")
        torch.save(torch.stack([ref.trace["input"][L + 1] for L in range(n)], 1).float(), out / f"residuals_{name}.pt")
        torch.save(torch.stack([ref.trace["router"][L] for L in range(n)], 1).float(), out / f"router_{name}.pt")
        print(f"{name}: {len(toks)} positions ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
