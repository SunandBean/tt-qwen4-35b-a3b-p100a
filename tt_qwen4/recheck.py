"""Step 4 parts A + B on the card: chained vs isolated per-layer PCC per position with the router logits (A1), fp32
activation variants (A2, Q4_FP32 = hc | all), the reference residual injected at one layer then chained (A3), and the
teacher-forced KL with the int8 n-gram table (B).

  tools/card_run.sh python3 -m tt_qwen4.recheck --weights /models/q4-p100a-w

Reference inputs (float32 reference on the converted weights, int4 n-gram table unless named):
  /models/q4-p100a-eval/trace     ref/trace_run.py: residuals_{name}.pt, router_{name}.pt (greedy + teacher slices)
  /models/q4-p100a-eval/{bf16,conv,conv-ngram-int8}   teacher_{name}.npy log-probs (ref/run_eval.py)
Writes /models/q4-p100a-eval/card4/{tag}_{name}.npz (pcc [P, layers], router [P, layers, n_exp]) and appends a summary
line per item to logs/recheck.jsonl; tools/recheck_report.py turns them into the RESULT.md tables.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from .gate import HERE, pcc
from ref.trace_run import sequences

E = pathlib.Path("/models/q4-p100a-eval")


def log(rec: dict, path: str):
    print(json.dumps(rec), flush=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def trace_run(m, seq, rr, inject_at):
    """Feed seq; per position and layer the PCC of the card residual vs the reference, and the card router logits.
    inject_at: None (chained), 'all' (isolated: every layer gets the reference input) or a layer index."""
    n = m.cfg.n_layers
    P = len(seq)
    pc = np.zeros((P, n), np.float32)
    st = np.zeros((n, 5))                         # sums of a, b, a*a, b*b, a*b over all positions: stacked PCC
    ro = np.zeros((P, n, m.cfg.n_exp), np.float32)
    m.reset()
    for t, tok in enumerate(seq):
        if inject_at is None:
            inj = None
        elif inject_at == "all":
            inj = lambda L, t=t: rr[t, L - 1] if L > 0 else None
        else:
            inj = lambda L, t=t: rr[t, L - 1] if L == inject_at else None

        def obs(L, R, t=t):
            pc[t, L] = pcc(R, rr[t, L])
            x, y = R.double(), rr[t, L].double()
            st[L] += [float(x.sum()), float(y.sum()), float(x @ x), float(y @ y), float(x @ y)]

        def robs(L, v, t=t):
            ro[t, L] = v.numpy()
        m.router_obs = robs
        m.step(tok, observe=obs, inject=inj, logits=False)
    m.router_obs = None
    N = P * rr.shape[-1]
    sa, sb, saa, sbb, sab = st.T
    layer = (sab - sa * sb / N) / np.sqrt((saa - sa * sa / N) * (sbb - sb * sb / N))
    return pc, ro, layer


def teacher(m, refs: dict, names=None):
    cases = json.load(open(HERE / "eval/cases.json"))["teacher"]
    tot = {k: [0.0, 0, 0] for k in refs}
    per = {}
    for name, ids in cases.items():
        if names and name not in names:
            continue
        m.reset()
        lp = torch.stack([torch.log_softmax(m.step(tok).double(), -1) for tok in ids[:-1]])
        for k, p in refs.items():
            if not (p / f"teacher_{name}.npy").exists():
                continue
            lr = torch.from_numpy(np.load(p / f"teacher_{name}.npy").astype(np.float32)).double()
            kl = (lr.exp() * (lr - lp)).sum(-1)
            t1 = int((lr.argmax(-1) == lp.argmax(-1)).sum())
            per.setdefault(name, {})[k] = [float(kl.mean()), t1, len(ids) - 1]
            tot[k][0] += float(kl.sum())
            tot[k][1] += t1
            tot[k][2] += len(ids) - 1
    return {k: {"kl_mean": v[0] / v[2], "top1": f"{v[1]}/{v[2]}"} for k, v in tot.items()}, per


def speed(m, dev, n=24):
    import ttnn
    m.reset()
    ids = json.load(open(HERE / "eval/cases.json"))["greedy"]["colors"]
    for tok in ids[:-1]:
        m.step(tok, logits=False)
    tok, ts = ids[-1], []
    for _ in range(n):
        ttnn.synchronize_device(dev)
        t1 = time.time()
        tok = m.step(tok, logits=False)
        ts.append(time.time() - t1)
    return 1000 * float(np.median(ts[6:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/models/q4-p100a-w")
    ap.add_argument("--plan", default="base:speed+chained+isolated+inj17,hc:chained+teacher+speed,"
                                      "int8:teacher,all:chained+teacher+speed")
    ap.add_argument("--seqs", default="colors,fib,chat,prose")
    ap.add_argument("--out", default="logs/recheck.jsonl")
    a = ap.parse_args()
    import ttnn
    from .model import Qwen4Card
    from .weights import ConvertedSource

    out = E / "card4"
    out.mkdir(exist_ok=True)
    seqs = sequences(E / "conv/summary.json", ["chat", "prose"])
    seqs = {k: v for k, v in seqs.items() if k in a.seqs.split(",")}
    src = ConvertedSource(a.weights)
    dev = ttnn.open_device(device_id=0, l1_small_size=32768)
    try:
        m = Qwen4Card(dev, src)
        for item in a.plan.split(","):
            tag, what = item.split(":")
            m.fp32 = {tag} if tag in ("hc", "all") else set()
            src.ngram_format, src._table = ("int8" if tag == "int8" else "int4"), None
            for w in what.split("+"):
                t0 = time.time()
                try:
                    item_run(m, dev, src, seqs, tag, w, out, a.out, t0)
                except Exception as ex:                 # keep the session going (e.g. an unsupported fp32 matmul)
                    log({"tag": tag, "mode": w, "error": repr(ex)[:500]}, a.out)
    finally:
        ttnn.close_device(dev)


def item_run(m, dev, src, seqs, tag, w, out, logf, t0):
    if w in ("chained", "isolated") or w.startswith("inj"):
        inj = {"chained": None, "isolated": "all"}.get(w) or (int(w[3:]) if w.startswith("inj") else None)
        for name, seq in seqs.items():
            rr = torch.load(E / f"trace/residuals_{name}.pt")
            pc, ro, layer = trace_run(m, seq, rr, inj)
            np.savez(out / f"{tag}_{w}_{name}.npz", pcc=pc, router=ro, pcc_layer=layer)
            log({"tag": tag, "mode": w, "seq": name, "P": len(seq),
                 "pcc_min_layer": float(layer.min()), "pcc_min_layer_at": int(layer.argmin()),
                 "pcc_worst_position": float(pc.min()), "s": round(time.time() - t0)}, logf)
    elif w == "teacher":
        refs = {"bf16": E / "bf16", "conv": E / "conv"}
        if tag == "int8":
            refs["conv_int8"] = E / "conv-ngram-int8"
        tot, per = teacher(m, refs)
        log({"tag": tag, "mode": "teacher", "total": tot, "per_case": per, "s": round(time.time() - t0)},
            logf)
    elif w == "speed":
        log({"tag": tag, "mode": "speed", "decode_ms": speed(m, dev)}, logf)


if __name__ == "__main__":
    main()
