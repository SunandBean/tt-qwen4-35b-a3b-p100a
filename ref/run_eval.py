"""Float32 reference runs for the gate (eval/cases.json):
  greedy    each greedy prompt: prefill + 16 greedy tokens; optionally the per-layer residual of every position
            (prompt + generated, --residuals) for the card's per-layer PCC
  teacher   each teacher-forced text: log-softmax of every position's next-token logits, float16, for KL / top-1

  .venv/bin/python -m ref.run_eval --source bf16 --out ~/models/q4-p100a-eval/bf16          # BF16 checkpoint
  (container) python3 -m ref.run_eval --source /models/q4-p100a-w --out /models/q4-p100a-eval/conv --residuals
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from .model import Reference

HERE = pathlib.Path(__file__).resolve().parent.parent


def source(spec: str):
    if spec == "bf16":
        from .weights import Weights
        return Weights()
    from tt_qwen4.weights import ConvertedSource
    return ConvertedSource(spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="bf16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="greedy,teacher")
    ap.add_argument("--new", type=int, default=16)
    ap.add_argument("--residuals", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ngram", default=None, help="FMT:PATH: serve the n-gram rows from a converted table")
    a = ap.parse_args()
    out = pathlib.Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(HERE / "eval/cases.json"))
    W = source(a.source)
    if a.ngram:
        from tt_qwen4.ngram import Table
        fmt, path = a.ngram.split(":", 1)
        tab = Table(pathlib.Path(path).expanduser(), fmt)
        W.ngram_rows = lambda ids, layer=1: torch.from_numpy(tab.rows(ids))
    ref = Reference(W, threads=a.threads)
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    parts = a.parts.split(",")
    if "greedy" in parts:
        for name, ids in cases["greedy"].items():
            t0 = time.time()
            toks, res = list(ids), []
            lg, st, _ = ref.forward(toks, keep_inputs=a.residuals)
            if a.residuals:
                res.append(torch.stack([ref.trace["input"][L + 1] for L in range(ref.cfg.n_layers)], 1))
            for _ in range(a.new):
                nxt = int(lg[-1].argmax())
                toks.append(nxt)
                lg, st, _ = ref.forward([nxt], st, keep_inputs=a.residuals)
                if a.residuals:
                    res.append(torch.stack([ref.trace["input"][L + 1] for L in range(ref.cfg.n_layers)], 1))
            gen = toks[len(ids):]
            summary.setdefault("greedy", {})[name] = gen
            if a.residuals:      # [positions, layers, 4H]; the last generated token is never fed, so P = len(toks) - 1
                torch.save(torch.cat(res)[: len(toks) - 1].to(torch.float32), out / f"residuals_{name}.pt")
            print(f"greedy {name}: {gen} ({time.time() - t0:.0f} s)", flush=True)
            (out / "summary.json").write_text(json.dumps(summary))
    if "teacher" in parts:
        for name, ids in cases["teacher"].items():
            t0 = time.time()
            lg, _, _ = ref.forward(ids, logits="all")
            lp = torch.log_softmax(lg[:-1].double(), -1).float()                      # predicts ids[1:]
            np.save(out / f"teacher_{name}.npy", lp.numpy().astype(np.float16))
            nll = float(-lp[torch.arange(len(ids) - 1), torch.tensor(ids[1:])].mean())
            summary.setdefault("teacher_nll", {})[name] = nll
            print(f"teacher {name}: {len(ids) - 1} positions, nll {nll:.3f} ({time.time() - t0:.0f} s)", flush=True)
            (out / "summary.json").write_text(json.dumps(summary))


if __name__ == "__main__":
    main()
