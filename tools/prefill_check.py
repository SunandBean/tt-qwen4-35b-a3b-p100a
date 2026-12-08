"""Part C on the full model: prompt reading through the 23-row reader (on-card QSA, traced) at several lengths, then
greedy MTP decoding; at the `--match` lengths the same prompt is also read in 4-row main passes and the outputs
compared (first-token logits PCC / max diff, the card's top-2 margin, first differing generated token).

  tools/card_run.sh python3 tools/prefill_check.py --lens 50,2000,8000,32000 --match 2000,8000 --out logs/prefill.json
Prompts: the eval teacher texts (eval/cases.json) concatenated and repeated to length, then a question about it.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))


def prompt(n: int) -> list:
    c = json.load(open(HERE / "eval/cases.json"))
    base = c["teacher"]["prose"] + c["teacher"]["code"] + c["teacher"]["chat"] + c["teacher"]["math"]
    ids = (base * (n // len(base) + 1))[: n - 1]
    return ids + [198]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", default="50,2000,8000,32000")
    ap.add_argument("--match", default="2000,8000")
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--out", default="logs/prefill.json")
    a = ap.parse_args()
    import ttnn

    from tt_qwen4.engine import Qwen4Spec
    from tt_qwen4.tok import EOS
    from tt_qwen4.weights import ConvertedSource, weights_dir
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=int(os.environ.get("Q4_TRACE_MB", "2048")) * 1024 * 1024)
    res = {"lens": {}, "ctx": a.ctx}
    try:
        t0 = time.time()
        m = Qwen4Spec(dev, ConvertedSource(weights_dir()), drafts=3, max_ctx=a.ctx)
        res["load_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        m.capture_all()
        res["capture_s"] = round(time.time() - t0, 1)
        print("ready", json.dumps(res), flush=True)
        m.keep_logits = True
        m.generate(prompt(60), 8, eos=EOS)                                              # warm-up
        pre = m.pre
        for n in [int(x) for x in a.lens.split(",")]:
            ids = prompt(n)
            r = {}
            for mode in ("pre23", "main4") if str(n) in a.match.split(",") else ("pre23",):
                m.pre = pre if mode == "pre23" else None
                toks, info = m.generate(ids, a.new, eos=EOS)
                lg = m.last_logits.float()
                v, ix = lg.topk(3)
                r[mode] = {"prompt_s": round(info["prompt_s"], 2), "prompt_tok_s": round(n / info["prompt_s"], 1),
                           "decode_tok_s": round((len(toks) - 1) / info["decode_s"], 2) if len(toks) > 1 else None,
                           "accepted": sum(info["accepted"]), "drafted": sum(info["proposed"]), "tokens": toks,
                           "top3": [(int(i), round(float(x), 3)) for i, x in zip(ix, v)]}
                r[mode + "_logits"] = lg
                print(n, mode, json.dumps({k: v for k, v in r[mode].items() if k != "tokens"}), flush=True)
            if "main4" in r:
                x, y = r["pre23_logits"], r["main4_logits"]
                xa, ya = x - x.mean(), y - y.mean()
                ta, tb = r["pre23"]["tokens"], r["main4"]["tokens"]
                diff = next((i for i in range(min(len(ta), len(tb))) if ta[i] != tb[i]), None)
                r["match"] = {"first_token_logits_pcc": round(float((xa @ ya) / (xa.norm() * ya.norm())), 6),
                              "first_token_logits_maxdiff": round(float((x - y).abs().max()), 3),
                              "identical": ta == tb, "first_diff": diff}
                print(n, "match", json.dumps(r["match"]), flush=True)
            for k in [k for k in r if k.endswith("_logits")]:
                del r[k]
            res["lens"][n] = r
            json.dump(res, open(a.out, "w"), indent=1)
        m.pre = pre
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
