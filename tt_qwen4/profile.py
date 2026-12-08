"""Profile the plain decode (one token per step): where the ~161 ms per token go.

  tools/card_run.sh python3 -m tt_qwen4.profile --weights /models/q4-p100a-w [--tokens 16]

Per region (embed, PLE, HC read / write, GDN, attention (+ its QSA indexer part), MoE, final mixer + LM head):
  total    wall time with a device sync before and after the region (sync'ed runs; sums to the sync'ed token time)
  host     time until the region's Python returns (op dispatch + host math + blocking reads)
  ops      ttnn calls issued (each launches >= 1 device program, except a few pure host/view ops)
  h2d/d2h  host <-> device transfers (from_torch / to_torch calls)
Also the un-synced token time (the real decode speed) for comparison.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np

HOST_ONLY = {"Shape", "CoreCoord", "CoreRange", "CoreRangeSet", "RuntimeArgs", "TensorAccessorArgs", "CBDescriptor",
             "CBFormatDescriptor", "KernelDescriptor", "ProgramDescriptor", "ReaderConfigDescriptor",
             "WriterConfigDescriptor", "ComputeConfigDescriptor", "WormholeComputeKernelConfig"}


class Counter:
    """proxy for the `ttnn` module inside tt_qwen4.model / kmoe: counts calls per current region."""

    def __init__(self, real):
        self._real, self.region, self.ops, self.h2d, self.d2h = real, "other", defaultdict(int), defaultdict(int), \
            defaultdict(int)

    def __getattr__(self, name):
        attr = getattr(self._real, name)
        if not callable(attr) or name in HOST_ONLY or name[0].isupper():
            return attr

        def wrapped(*a, **k):
            if name == "from_torch" and k.get("device") is not None:
                self.h2d[self.region] += 1
            elif name == "to_torch":
                self.d2h[self.region] += 1
            elif name not in ("from_torch",):
                self.ops[self.region] += 1
            return attr(*a, **k)
        return wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--warm", type=int, default=12)
    ap.add_argument("--out", default="logs/profile.json")
    a = ap.parse_args()
    import ttnn
    from . import kmoe, model as M
    from .weights import ConvertedSource

    cnt = Counter(ttnn)
    M.ttnn = cnt
    kmoe.ttnn = cnt
    dev = ttnn.open_device(device_id=0, l1_small_size=32768)
    res = {}
    try:
        m = M.Qwen4Card(dev, ConvertedSource(a.weights))
        import sys
        sys.modules[m._delta.__module__].ttnn = cnt      # tt-metal's GDN decode helper: count its ops too
        stats = defaultdict(lambda: [0.0, 0.0, 0])          # region -> [total, host, calls]
        state = {"on": False}

        def wrap(obj, meth, region):
            f = getattr(obj, meth)

            def g(*x, **k):
                if not state["on"]:
                    return f(*x, **k)
                prev = cnt.region
                ttnn.synchronize_device(dev)
                cnt.region = region
                t0 = time.perf_counter()
                out = f(*x, **k)
                t1 = time.perf_counter()
                ttnn.synchronize_device(dev)
                t2 = time.perf_counter()
                cnt.region = prev
                s = stats[region]
                s[0] += t2 - t0
                s[1] += t1 - t0
                s[2] += 1
                return out
            setattr(obj, meth, g)

        # attention's QSA indexer is timed inside attention: subtract later
        for meth, region in (("ple", "PLE (host n-gram + math)"), ("hc_read", "HC read"), ("hc_write", "HC write"),
                             ("gdn", "GDN"), ("attn", "attention (incl. QSA)"), ("_qsa_mask", "  QSA indexer part"),
                             ("moe", "MoE (route + experts)")):
            wrap(m, meth, region)
        src_rows = m.src.rows

        def rows(*x, **k):
            if not state["on"]:
                return src_rows(*x, **k)
            t0 = time.perf_counter()
            r = src_rows(*x, **k)
            s = stats["embed (host lookup)"]
            s[0] += time.perf_counter() - t0
            s[1] += time.perf_counter() - t0
            s[2] += 1
            return r
        m.src.rows = rows

        ids = [785, 2033, 6028, 7987, 315, 3100, 525, 2438, 11, 5983, 11, 321]
        tok = ids[0]
        for t in ids[1:] + ids[: max(0, a.warm - len(ids) + 1)]:      # warm-up: compile programs
            m.step(tok, logits=False)
            tok = t
        # un-synced speed
        ts = []
        for _ in range(a.tokens):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            tok = m.step(tok, logits=False)
            ts.append(time.perf_counter() - t0)
        res["unsynced_ms_per_token"] = 1000 * float(np.median(ts))
        # sync'ed per region
        for d in (cnt.ops, cnt.h2d, cnt.d2h):
            d.clear()
        state["on"] = True
        tt = []
        for _ in range(a.tokens):
            ttnn.synchronize_device(dev)
            cnt.region = "other (embed upload, rope tables, LM head, argmax)"
            t0 = time.perf_counter()
            tok = m.step(tok, logits=False)
            ttnn.synchronize_device(dev)
            tt.append(time.perf_counter() - t0)
        state["on"] = False
        n = a.tokens
        tot = 1000 * float(np.mean(tt))
        res["synced_ms_per_token"] = tot
        regions = {}
        acc = 0.0
        for r, (s_tot, s_host, calls) in stats.items():
            regions[r] = {"ms_per_token": 1000 * s_tot / n, "host_ms_per_token": 1000 * s_host / n,
                          "calls_per_token": calls / n, "ops_per_token": cnt.ops[r] / n,
                          "h2d_per_token": cnt.h2d[r] / n, "d2h_per_token": cnt.d2h[r] / n}
            if not r.startswith("  "):
                acc += 1000 * s_tot / n
        r = "other (embed upload, rope tables, LM head, argmax)"
        regions[r] = {"ms_per_token": tot - acc, "ops_per_token": cnt.ops[r] / n, "h2d_per_token": cnt.h2d[r] / n,
                      "d2h_per_token": cnt.d2h[r] / n}
        res["regions"] = regions
        res["ops_per_token"] = sum(cnt.ops.values()) / n
        res["h2d_per_token"] = sum(cnt.h2d.values()) / n
        res["d2h_per_token"] = sum(cnt.d2h.values()) / n
        # LM head alone and one big matmul for reference
        h = m.hc_read(m.R_final, m.w["mixer"])[0]
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(5):
            m._mm(h, m.w["lm_head"])
        ttnn.synchronize_device(dev)
        res["lm_head_ms"] = 1000 * (time.perf_counter() - t0) / 5
        print(json.dumps(res, indent=1), flush=True)
    finally:
        ttnn.close_device(dev)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
