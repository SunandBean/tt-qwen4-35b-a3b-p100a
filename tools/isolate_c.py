"""Part C bug isolation: the same 2k prompt read by several paths, last-row fp32 logits saved for each.

  tools/card_run.sh python3 tools/isolate_c.py --n 2000 --out logs/isolate_c.pt
Paths (traced first, eager after; eager runs never replay a trace afterwards):
  main4        4-row main passes, dense paged SDPA (traced)                 -- the step-4 validated path
  main4_qsa    4-row main passes forced through _attn_qsa (traced)         -- masked full-S attention alone
  pre23        23-row reader, _attn_qsa (traced)                            -- today's reader
  pre23_eager  23-row reader, _attn_qsa, eager                              -- trace vs eager
  pre23_host   23-row reader, _attn_sparse (host mask up to Ppad), eager    -- 23-row machinery without full-S
  pre23_dense  23-row reader, dense paged SDPA, eager                       -- 23-row machinery, main4's attention
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))


def unit(ttnn, dev):
    """wide masked softmax alone: fp32 scores [1,2,192,32768], 2,000 visible columns, vs torch"""
    torch.manual_seed(0)
    S, vis = 32768, 2000
    s = torch.randn(1, 2, 192, S) * 4
    m = torch.full((1, 1, 192, S), -1e9)
    m[..., :vis] = 0
    want = torch.softmax(s + m, -1)
    ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                          fp32_dest_acc_en=True, packer_l1_acc=True)
    up = lambda t, dt: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    for mdt in (ttnn.bfloat16, ttnn.float32):
        x = ttnn.add(up(s, ttnn.float32), up(m, mdt))
        for kw in ({}, {"compute_kernel_config": ck}):
            got = ttnn.to_torch(ttnn.softmax(x, dim=-1, **kw)).float()
            err = (got - want)[..., :vis].abs().max().item()
            print("unit", str(mdt), "add->", str(x.dtype), "ck" if kw else "default", "maxerr", round(err, 6),
                  "rowsum", round(got[..., :vis].sum(-1).mean().item(), 5), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--paths", default="main4,pre23_dense,pre23_ck,pre23_pre,pre23_sdpa")
    ap.add_argument("--out", default="logs/isolate_c.pt")
    ap.add_argument("--ref", default="/models/q4-p100a-eval/prefill2000.pt")
    ap.add_argument("--unit", type=int, default=1)
    a = ap.parse_args()
    import ttnn

    from prefill_check import prompt
    from tt_qwen4.engine import Qwen4Spec
    from tt_qwen4.tok import EOS
    from tt_qwen4.weights import ConvertedSource, weights_dir
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=1024 * 1024 * 1024)
    res, logits = {}, {}
    try:
        if a.unit:
            unit(ttnn, dev)
        m = Qwen4Spec(dev, ConvertedSource(weights_dir()), drafts=3, max_ctx=a.ctx)
        m.capture_all()
        m.keep_logits = True
        pre = m.pre
        m.selected = pre.selected = {}
        ids = prompt(a.n)
        if pathlib.Path(a.ref).exists():
            rf = torch.load(a.ref)
            assert rf["ids"] == ids
            logits["ref"] = rf["last"].float().reshape(-1)
        for name in a.paths.split(","):
            m.pre, m.force_qsa = (None, False) if name.startswith("main4") else (pre, False)
            if name == "main4_qsa":
                m.force_qsa = True
            if name.startswith("pre23_"):               # eager; pre23_<variant>: _attn_qsa variant (fast.py qsa_att)
                pre.traces = None
                pre.qsa_dev = name != "pre23_host"
                pre.always_qsa = name != "pre23_dense"
                v = name[6:]
                pre.qsa_att = v if v in ("soft", "ck", "pre", "sdpa") else "soft"
            t0 = time.time()
            toks, info = m.generate(ids, 1, eos=EOS, spec=False)
            lg = m.last_logits.float()
            v, ix = lg.topk(5)
            logits[name] = lg
            res[name] = {"s": round(time.time() - t0, 1), "top5": [(int(i), round(float(x), 3)) for i, x in zip(ix, v)]}
            if name != "main4" and "main4" in logits:
                for ref in ("main4", "pre23", "ref"):
                    if ref in logits and ref != name:
                        x, y = lg - lg.mean(), logits[ref] - logits[ref].mean()
                        res[name]["pcc_" + ref] = round(float((x @ y) / (x.norm() * y.norm())), 6)
            print(name, json.dumps(res[name]), flush=True)
            torch.save({"n": a.n, "ids": ids, "res": res, "logits": logits}, a.out)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
