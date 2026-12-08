"""Step-3 gate on the card with the converted weights (eval/cases.json; reference outputs from ref/run_eval.py).

  tools/card_run.sh python3 -m tt_qwen4.gate --weights /models/q4-p100a-w \
      --conv-ref /models/q4-p100a-eval/conv --bf16-ref /models/q4-p100a-eval/bf16

  greedy   each greedy prompt + the reference's 16 greedy tokens fed one by one: the card's argmax must equal the
           reference's next token at all 16 generated positions (= identical greedy output); per-layer PCC of the
           residual vs the float32 reference on the SAME converted weights (conv-ref residuals)
  teacher  KL(ref || card) and top-1 agreement over every position of the teacher-forced texts, vs the float32
           reference on the BF16 checkpoint (and on the converted weights when given)
  speed    plain greedy decode tok/s (argmax on the card, no logits readback)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent.parent


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conv-ref", default=None)
    ap.add_argument("--bf16-ref", default=None)
    ap.add_argument("--parts", default="greedy,teacher,speed")
    ap.add_argument("--speed-tokens", type=int, default=64)
    ap.add_argument("--isolated", action="store_true",
                    help="greedy part: feed every layer the reference's input residual (per-layer error only)")
    ap.add_argument("--fast", action="store_true", help="tt_qwen4/fast.py (one row per pass; no --isolated)")
    ap.add_argument("--trace", action="store_true", help="with --fast: capture the pass + commit traces first "
                                                       "(no per-layer residuals then)")
    ap.add_argument("--out", default="logs/gate.json")
    a = ap.parse_args()
    import ttnn
    from .model import Qwen4Card
    from .weights import ConvertedSource

    cases = json.load(open(HERE / "eval/cases.json"))
    refs = {k: pathlib.Path(v) for k, v in (("conv", a.conv_ref), ("bf16", a.bf16_ref)) if v}
    sums = {k: json.loads((p / "summary.json").read_text()) for k, p in refs.items()}
    src = ConvertedSource(a.weights)
    res = {"weights": a.weights}
    dev = ttnn.open_device(device_id=0, l1_small_size=32768,
                           trace_region_size=512 * 1024 * 1024 if a.fast else 0)
    try:
        t0 = time.time()
        if a.fast:
            from .fast import Qwen4Fast
            m = Qwen4Fast(dev, src, T=1)
        else:
            m = Qwen4Card(dev, src)
        res["load_s"] = time.time() - t0
        res["model"] = ("fast" + ("+trace" if a.trace else "")) if a.fast else "plain"
        if a.trace:
            t0 = time.time()
            m.capture()
            res["capture_s"] = time.time() - t0
            print("captured", res["capture_s"], flush=True)
        res["card_weight_gib"] = m.bytes / 2**30
        parts = a.parts.split(",")
        if "greedy" in parts:
            for name, ids in cases["greedy"].items():
                gen_ref = sums["conv"]["greedy"][name] if "conv" in sums else sums["bf16"]["greedy"][name]
                seq = list(ids) + gen_ref
                m.reset()
                got = {}
                argm = []
                rr = torch.load(refs["conv"] / f"residuals_{name}.pt") if a.isolated else None
                for t, tok in enumerate(seq[:-1]):
                    inj = (lambda L, t=t: rr[t, L - 1] if L > 0 else None) if a.isolated else None
                    obs = None if a.trace else (lambda L, R: got.setdefault(L, []).append(R.reshape(-1)))
                    lg = m.step(tok, observe=obs, inject=inj)
                    argm.append(int(lg.argmax()))
                card_gen = argm[len(ids) - 1:]
                r = {"mode": "isolated" if a.isolated else "chained", "ref_tokens": gen_ref, "card_argmax": card_gen,
                     "identical_16": card_gen == gen_ref}
                for k in ("conv", "bf16"):
                    if k in sums:
                        r[f"same_as_{k}_ref"] = card_gen == sums[k]["greedy"][name]
                if got and "conv" in refs and (refs["conv"] / f"residuals_{name}.pt").exists():
                    rr = torch.load(refs["conv"] / f"residuals_{name}.pt")           # [P, layers, 4H]
                    per = [pcc(torch.stack(got[L]), rr[:, L]) for L in range(m.cfg.n_layers)]
                    worst = [min(pcc(got[L][t], rr[t, L]) for t in range(rr.shape[0])) for L in range(m.cfg.n_layers)]
                    r["pcc_per_layer"] = per
                    r["pcc_min_layer"] = min(per)
                    r["pcc_worst_position"] = min(worst)
                    r["pcc_worst_position_per_layer"] = worst
                res.setdefault("greedy", {})[name] = r
                print(name, json.dumps({k: v for k, v in r.items() if k != "pcc_per_layer"}), flush=True)
        if "teacher" in parts:
            tot = {k: {"kl": 0.0, "top1": 0, "n": 0} for k in refs}
            for name, ids in cases["teacher"].items():
                m.reset()
                lps = []
                for tok in ids[:-1]:
                    lps.append(torch.log_softmax(m.step(tok).double(), -1))
                lp = torch.stack(lps)
                for k, p in refs.items():
                    f = p / f"teacher_{name}.npy"
                    if not f.exists():
                        continue
                    lr = torch.from_numpy(np.load(f).astype(np.float32)).double()
                    kl = (lr.exp() * (lr - lp)).sum(-1)
                    top1 = int((lr.argmax(-1) == lp.argmax(-1)).sum())
                    res.setdefault("teacher", {}).setdefault(name, {})[k] = {
                        "kl_mean": float(kl.mean()), "top1": f"{top1}/{len(ids) - 1}"}
                    tot[k]["kl"] += float(kl.sum())
                    tot[k]["top1"] += top1
                    tot[k]["n"] += len(ids) - 1
                print(name, json.dumps(res.get("teacher", {}).get(name)), flush=True)
            res["teacher_total"] = {k: {"kl_mean": v["kl"] / max(v["n"], 1), "top1": f'{v["top1"]}/{v["n"]}'}
                                    for k, v in tot.items()}
            print("teacher total", json.dumps(res["teacher_total"]), flush=True)
        if "speed" in parts:
            m.reset()
            ids = cases["greedy"]["colors"]
            for tok in ids[:-1]:
                m.step(tok, logits=False)
            tok = ids[-1]
            ts = []
            for _ in range(a.speed_tokens):
                ttnn.synchronize_device(dev)
                t1 = time.time()
                tok = m.step(tok, logits=False)
                ts.append(time.time() - t1)
            res["decode_ms_per_token_median"] = 1000 * float(np.median(ts[8:]))
            res["decode_tok_s"] = 1.0 / float(np.median(ts[8:]))
            print("speed", res["decode_tok_s"], "tok/s", flush=True)
    finally:
        ttnn.close_device(dev)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
