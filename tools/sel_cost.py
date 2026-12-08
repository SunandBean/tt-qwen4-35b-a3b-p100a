"""Track L round 2: traced cost of the QSA block selection. Loads the engine (main T=4 + 23-row reader, MTP) at --ctx,
captures every flavour and times each trace replay (median of 5). Run once with Q4_QSA_SEL=bisect and once with
Q4_QSA_SEL=fixed (timing only: no search); the difference per bucket is what the bisection costs per pass.
  tools/card_run.sh bash -c "Q4_QSA_SEL=fixed python3 tools/sel_cost.py --ctx 131072 --out logs/sel_cost_fixed.json"
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, "/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--out", default="/work/logs/sel_cost.json")
    a = ap.parse_args()
    import ttnn
    from tt_qwen4.engine import Qwen4Spec
    from tt_qwen4.weights import ConvertedSource, weights_dir
    dev = ttnn.open_device(device_id=0, l1_small_size=32768,
                           trace_region_size=int(os.environ.get("Q4_TRACE_MB", "2048")) * 1024 * 1024)
    res = {"sel": os.environ.get("Q4_QSA_SEL", "kernel"), "att": os.environ.get("Q4_QSA_ATT", "gather"),
           "ctx": a.ctx, "trace_ms": {}}
    try:
        m = Qwen4Spec(dev, ConvertedSource(weights_dir()), drafts=3, max_ctx=a.ctx)
        t0 = time.time()
        m.capture_all()
        res["capture_s"] = round(time.time() - t0, 1)
        for nm, mm in (("main", m), ("pre", m.pre)):
            for name, (tid, _) in sorted(mm.traces.items()):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                ts = []
                for _ in range(5):
                    t1 = time.perf_counter()
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                    ts.append((time.perf_counter() - t1) * 1000)
                res["trace_ms"][f"{nm}_{name}"] = round(sorted(ts)[2], 2)
        print(json.dumps(res), flush=True)
    finally:
        ttnn.close_device(dev)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
