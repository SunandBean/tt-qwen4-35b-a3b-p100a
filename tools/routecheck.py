"""C3 follow-up to tools/statecheck.py: the K/V outliers at chat position 6 (from layer 19 on) - an expert-routing
swap carried forward, or a bug? Reads chat positions 0..7 on the T=4 model twice: two 4-row passes (as the spec / no-spec
prompt read) and one token per pass (as statecheck's comparison run). Prints, per layer, the positions whose top-8
expert sets differ, the router-logit gap (#8 - #9) there, and the per-position residual rel error after each layer.
  tools/card_run.sh python3 tools/routecheck.py
"""
import json
import sys

import torch

sys.path.insert(0, "/work")


def main():
    import ttnn
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.weights import ConvertedSource
    ids = json.load(open("/work/eval/cases.json"))["teacher"]["chat"][:8]
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=512 * 1024 * 1024)
    res = {}
    try:
        m = Qwen4Fast(dev, ConvertedSource("/models/q4-p100a-w"), T=4, verbose=False)
        T, NE = m.T, m.cfg.n_exp
        orig = m.moe_t
        cur = {}

        def moe(L, x, nvalid=None):
            lg = ttnn.matmul(x, m.w[f"layers.{L}.mlp.router"], dtype=ttnn.float32, compute_kernel_config=m.ck)
            cur.setdefault("router", {})[L] = ttnn.to_torch(lg).float()[0, 0, :T, :NE]
            return orig(L, x, nvalid)
        m.moe_t = moe
        runs = {}
        for mode in ("chunk", "single"):
            m.reset()
            rt, rs = {L: [] for L in range(40)}, {L: [] for L in range(40)}
            step = T if mode == "chunk" else 1
            for i in range(0, 8, step):
                cur.clear()
                win = ids[i:i + step] + [ids[i + step - 1]] * (T - step)
                m.verify(win, n_valid=step, observe=lambda L, R: rs[L].append(R[:step]))
                m.commit(step)
                for L in range(40):
                    rt[L].append(cur["router"][L][:step])
            runs[mode] = ({L: torch.cat(v) for L, v in rt.items()}, {L: torch.cat(v) for L, v in rs.items()})
        (ra, sa), (rb, sb) = runs["chunk"], runs["single"]
        out = []
        for L in range(40):
            ta, tb = ra[L].topk(8, -1).indices, rb[L].topk(8, -1).indices
            sw = [p for p in range(8) if set(ta[p].tolist()) != set(tb[p].tolist())]
            srt = rb[L].sort(-1, descending=True).values
            gaps = {p: round(float(srt[p, 7] - srt[p, 8]), 4) for p in sw}
            err = ((sa[L] - sb[L]).norm(dim=-1) / sb[L].norm(dim=-1)).tolist()
            out.append({"L": L, "swaps": gaps, "rel_err": [round(e, 4) for e in err]})
            print(json.dumps(out[-1]), flush=True)
        res["layers"] = out
    finally:
        ttnn.close_device(dev)
    with open("/work/logs/routecheck.json", "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
