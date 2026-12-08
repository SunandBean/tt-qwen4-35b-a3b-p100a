"""In-model cost of the HC read / write per call: traced plain decode (T=1) with hc_read or hc_write run k times per
call (same inputs, last result used), recaptured per variant; cost per call = slope of ms/token over 81 (read) or
80 (write) calls. Isolated op timings overstate it (back-to-back programs in one trace hide part of each other's
setup). Runs with whatever Q4_FUSED is set.
  tools/card_run.sh timeout 900 python3 tools/hc_cost.py --variants read:1,read:3,write:3
"""
import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/models/q4-p100a-w")
    ap.add_argument("--variants", default="read:1,read:3,write:3")
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--out", default="logs/hc_cost.json")
    a = ap.parse_args()
    import ttnn
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.weights import ConvertedSource
    cases = json.load(open("/work/eval/cases.json"))
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=512 * 1024 * 1024)
    orig = {"read": Qwen4Fast.hc_read, "write": Qwen4Fast.hc_write}
    res = {"variants": {}}
    try:
        m = Qwen4Fast(dev, ConvertedSource(a.weights), T=1)
        res["fused"] = sorted(m.fz)
        for v in a.variants.split(","):
            kind, k = v.split(":")
            k = int(k)
            fn = orig[kind]
            setattr(Qwen4Fast, "hc_" + kind, (lambda fn, k: lambda self, *x: [fn(self, *x) for _ in range(k)][-1])(fn, k))
            if m.traces is not None:
                for tid, _ in m.traces.values():
                    ttnn.release_trace(dev, tid)
                m.traces = None
            m.capture()
            m.reset()
            ids = cases["greedy"]["colors"]
            for tok in ids[:-1]:
                m.step(tok, logits=False)
            tok, ts = ids[-1], []
            for _ in range(a.tokens):
                ttnn.synchronize_device(dev)
                t1 = time.time()
                tok = m.step(tok, logits=False)
                ts.append(time.time() - t1)
            ms = 1000 * float(np.median(ts[8:]))
            res["variants"][v] = ms
            print(v, json.dumps({"ms_per_token": round(ms, 3)}), flush=True)
            setattr(Qwen4Fast, "hc_" + kind, fn)
        V = res["variants"]
        for kind, n in (("read", 81), ("write", 80)):
            ks = sorted(int(v.split(":")[1]) for v in V if v.startswith(kind))
            base = V.get("read:1") if "read:1" in V else None
            if base is not None and len(ks) >= 1 and max(ks) > 1:
                kmax = max(ks)
                res[f"{kind}_us_per_call"] = 1000 * (V[f"{kind}:{kmax}"] - base) / ((kmax - 1) * n)
                print(kind, "us per call", round(res[f"{kind}_us_per_call"], 1), flush=True)
    finally:
        ttnn.close_device(dev)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
