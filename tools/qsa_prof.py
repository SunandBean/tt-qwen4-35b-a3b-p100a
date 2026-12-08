"""Part C: stage times of one layer's _attn_qsa (eager, device sync per stage; fast.py _tick), T = 4 and 23, per bucket.
  tools/card_run.sh python3 tools/qsa_prof.py --out logs/qsa_prof.json
Track L: --atts ck,gather (needs Q4_QSA_ATT=gather in the env so the gather buffers exist), --pos, --ctx."""
import argparse
import json
import sys

import torch

sys.path.insert(0, "/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/work/logs/qsa_prof.json")
    ap.add_argument("--atts", default="ck")
    ap.add_argument("--pos", default="6000,30000")
    ap.add_argument("--ctx", type=int, default=32768)
    a = ap.parse_args()
    import ttnn
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.weights import ConvertedSource, weights_dir
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=64 * 1024 * 1024)
    res = {}
    try:
        m = Qwen4Fast(dev, ConvertedSource(weights_dir()), T=4, max_ctx=a.ctx, verbose=False)
        sib = m.sibling(23)
        c = m.cfg
        L = m.attn_layers[0]
        for mm, att, pos in [(mm, att, int(p)) for mm in (m, sib) for att in a.atts.split(",")
                             for p in a.pos.split(",")]:
            T = mm.T
            mm.qsa_att = att
            if True:
                mm.pos, mm.tokens, mm.ple_state = pos, [198] * pos, None
                mm._inputs([198] * T)
                mm.qsa_sb = next(b for b in mm.buckets if b >= pos + T)
                qr = ttnn.from_torch(torch.randn(1, 1, c.n_head * T, c.head_dim), dtype=ttnn.bfloat16,
                                     layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
                iq = ttnn.from_torch(torch.randn(1, 1, (T * c.idx_heads + 31) // 32 * 32, c.idx_dim),
                                     dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
                mm._attn_qsa(L, qr, iq)
                ttnn.synchronize_device(dev)
                mm._qt = {}
                for _ in range(3):
                    mm._qt["_t"] = None
                    mm._qt.pop("_t")
                    mm._attn_qsa(L, qr, iq)
                    mm._tick("end")
                qt = {k: round(v / 3, 2) for k, v in mm._qt.items() if not k.startswith("_") and k not in ("other",)}
                mm._qt = None
                key = f"{att}_T{T}_Sb{mm.qsa_sb}"
                res[key] = qt
                print(key, json.dumps(qt), flush=True)
    finally:
        ttnn.close_device(dev)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
