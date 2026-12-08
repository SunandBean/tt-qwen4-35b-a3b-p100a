"""Step 7 candidate (b) memory budget: after building the serving engine (Qwen4Spec, MTP, the reader, all traces
captured) at a given --ctx, how much card DRAM is still free? Measured by allocating 64 MiB DRAM tensors until the
allocator refuses (then 8 MiB), so it reports what a bigger weight set could still use.
  tools/card_run.sh python3 tools/dram_free.py --ctx 131072
"""
import argparse
import json
import sys

import torch

sys.path.insert(0, "/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[32768])
    ap.add_argument("--prefix-slots", type=int, default=1)
    ap.add_argument("--max-concurrent", type=int, default=1, help="allocate the scheduler's parking slots as the server does")
    ap.add_argument("--out", default="/work/logs/dram_free.json")
    a = ap.parse_args()
    import ttnn
    from tt_qwen4.engine import Qwen4Spec
    from tt_qwen4.weights import ConvertedSource, weights_dir
    out = []
    for ctx in a.ctx:
        dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=2048 * 1024 * 1024)
        held = []
        try:
            m = Qwen4Spec(dev, ConvertedSource(weights_dir()), drafts=3, max_ctx=ctx, prefix_slots=a.prefix_slots)
            if a.max_concurrent > 1:                              # as sessions.Scheduler: N active -> N slots
                from tt_qwen4.prefix import alloc_like, state_tensors
                gdn, kv = state_tensors(m)
                held += [alloc_like({**gdn, **kv}, dev, getattr(m, "slot_rows", 0)) for _ in range(a.max_concurrent)]
            m.capture_all()
            free = 0
            for mib in (64, 8):
                while True:
                    try:
                        held.append(ttnn.from_torch(torch.zeros(mib * 2 ** 19 // 1024, 1024, dtype=torch.bfloat16),
                                                    dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                                    memory_config=ttnn.DRAM_MEMORY_CONFIG))
                        free += mib
                    except Exception:
                        break
            res = {"ctx": ctx, "prefix_slots": a.prefix_slots, "max_concurrent": a.max_concurrent, "dram_free_mib": free}
        except Exception as e:                                    # does not fit: record and go on with the next ctx
            res = {"ctx": ctx, "fits": False, "error": str(e).splitlines()[0][:300] if str(e) else type(e).__name__}
        finally:
            held.clear()
            ttnn.close_device(dev)
        print(json.dumps(res), flush=True)
        out.append(res)
        json.dump(out, open(a.out, "w"))                          # after every ctx (a later one may hang the card)


if __name__ == "__main__":
    main()
