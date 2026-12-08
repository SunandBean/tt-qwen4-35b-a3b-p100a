"""Card vs float32 reference with RANDOM weights at the real shapes (no checkpoint needed).

Both run the same quantized values (tt_qwen4.weights.RandomSource: BFP4 experts, BFP8 dense, BF16 small). Layers
0..n-1 of the real layer pattern (default 4: GDN, GDN + PLE, GDN, attention + QSA), the final mixer and the full
248,320-row LM head. Reports per-layer PCC of the residual (chained, and isolated: each layer fed the reference's input),
logits PCC and greedy agreement per position, decode ms/token.

  tools/card_run.sh python -m tt_qwen4.test_random --tokens 24 [--budget 16]   (--budget: QSA token budget override,
  so a short run exercises the sparse path)
  --fast T: the traced-pass model (tt_qwen4/fast.py) with T rows per pass; runs "chained" (passes of T rows, commit
  all) and "partial" (commit 1, 2, .., T rows in turn, the rest re-read: the speculative-decoding pattern);
  --trace captures the pass + commit traces first (no per-layer residuals then).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from ref.model import Reference


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--config", default=os.environ.get("Q4_CONFIG", "/models/Qwen4-35B-A3B/config.json"))
    ap.add_argument("--fast", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=0, help="--fast: max_ctx (default: tokens + 64 rounded, >= 4096)")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--pre", type=int, default=0, help="also read the tokens with a P-row prompt-reader sibling")
    ap.add_argument("--qsa", action="store_true", help="main passes through the on-card QSA path too")
    ap.add_argument("--out", default="logs/test_random.json")
    a = ap.parse_args()
    import ttnn
    from .model import Qwen4Card
    from .weights import RandomSource

    cfg = json.load(open(a.config))["text_config"]
    if a.budget:
        cfg = dict(cfg, indexer_budget=a.budget)
    src = RandomSource(cfg, a.layers)
    rng = np.random.default_rng(3)
    tokens = rng.integers(0, cfg["vocab_size"], a.tokens).tolist()
    tokens[a.tokens // 3] = cfg["eos_token_id"]

    t0 = time.time()
    ref = Reference(src, threads=1)
    ref.cfg.n_layers = a.layers
    lg_ref, _, _ = ref.forward(tokens, keep_inputs=True, logits="all")
    sel_ref = ref.trace["selected"]
    print(f"reference: {time.time() - t0:.0f} s", flush=True)

    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=512 * 1024 * 1024 if a.fast else 0)
    res = {"layers": a.layers, "tokens": a.tokens, "budget": cfg["indexer_budget"], "fast": a.fast, "trace": a.trace,
           "ctx": a.ctx, "qsa_att": os.environ.get("Q4_QSA_ATT", "ck")}
    try:
        if a.fast:
            fast_runs(a, dev, src, tokens, ref, lg_ref, sel_ref, res)
            return
        t0 = time.time()
        m = Qwen4Card(dev, src, n_layers=a.layers)
        res["load_s"] = time.time() - t0
        for mode in ("chained", "isolated"):
            m.reset()
            got = {L: [] for L in range(a.layers)}
            lgs, ts, sel = [], [], {}
            inj = (lambda L, t: ref.trace["input"][L][t]) if mode == "isolated" else None
            for t, tok in enumerate(tokens):
                t1 = time.time()
                lg = m.step(tok, observe=lambda L, R: got[L].append(R),
                            inject=(lambda L, t=t: inj(L, t)) if inj else None)
                ts.append(time.time() - t1)
                lgs.append(lg)
                for L, n in m.selected.items():
                    sel.setdefault(L, []).append(n)
            lgs = torch.stack(lgs)
            per = {L: pcc(torch.stack(got[L]), ref.trace["input"][L + 1]) for L in range(a.layers)}
            worst_pos = {L: min(pcc(got[L][t], ref.trace["input"][L + 1][t]) for t in range(len(tokens)))
                         for L in range(a.layers)}
            agree = int((lgs.argmax(-1) == lg_ref.argmax(-1)).sum())
            r = {"pcc_per_layer": per, "worst_position_pcc": worst_pos, "logits_pcc": pcc(lgs, lg_ref),
                 "greedy_agree": f"{agree}/{len(tokens)}", "ms_per_token": 1000 * float(np.median(ts[2:] or ts)),
                 "qsa_selected_card_last": {L: v[-1] for L, v in sel.items()},
                 "qsa_selected_ref_last": {L: v[-1] for L, v in sel_ref.items()}}
            res[mode] = r
            print(mode, json.dumps(r, indent=1), flush=True)
    finally:
        ttnn.close_device(dev)
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


def fast_runs(a, dev, src, tokens, ref, lg_ref, sel_ref, res):
    from .fast import Qwen4Fast
    T = a.fast
    t0 = time.time()
    m = Qwen4Fast(dev, src, T=T, max_ctx=a.ctx or max(4096, (len(tokens) + 64 + 1023) // 1024 * 1024),
                  n_layers=a.layers)
    res["load_s"] = time.time() - t0
    sib = m.sibling(a.pre) if a.pre else None
    m.force_qsa = a.qsa
    if a.trace:
        t0 = time.time()
        m.warm()
        if sib is not None:
            sib.warm()
        m.capture(warm=False)
        if sib is not None:
            sib.capture(warm=False)
        res["capture_s"] = time.time() - t0
    m.force_qsa = a.qsa
    m.qsa_probe = not a.trace
    if sib is not None:
        sib.qsa_probe = not a.trace
    for mode in ("chained", "partial") + (("prefill",) if sib is not None else ()):
        mm = sib if mode == "prefill" else m
        T = mm.T
        mm.reset()
        got = {L: [] for L in range(a.layers)}
        lgs, ts, sel, pos, i = [], [], {}, 0, 0
        while pos < len(tokens):
            chunk = tokens[pos: pos + T]
            nv = len(chunk)
            n = nv if mode != "partial" else min(nv, 1 + i % T)
            rows = {}
            obs = None if a.trace else (lambda L, R: rows.__setitem__(L, R))
            t1 = time.time()
            am, lg = mm.verify(chunk + [chunk[-1]] * (T - nv), logits=True, n_valid=nv, observe=obs)
            mm.commit(n)
            ts.append((time.time() - t1) / n)
            lgs.extend(lg[:n])
            for L, R in rows.items():
                got[L].extend(R[:n])
            for L, v in mm.selected.items():
                sel.setdefault(L, []).append(v)
            pos += n
            i += 1
        lgs = torch.stack(lgs)
        agree = int((lgs.argmax(-1) == lg_ref.argmax(-1)).sum())
        r = {"logits_pcc": pcc(lgs, lg_ref), "greedy_agree": f"{agree}/{len(tokens)}",
             "ms_per_token": 1000 * float(np.median(ts[2:] or ts)),
             "qsa_selected_card_last": {L: v[-1] for L, v in sel.items()},
             "qsa_selected_ref_last": {L: v[-1] for L, v in sel_ref.items()}}
        if got[0]:
            r["pcc_per_layer"] = {L: pcc(torch.stack(got[L]), ref.trace["input"][L + 1]) for L in range(a.layers)}
            r["worst_position_pcc"] = {L: min(pcc(got[L][t], ref.trace["input"][L + 1][t]) for t in range(len(tokens)))
                                       for L in range(a.layers)}
        res[mode] = r
        print(mode, json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
