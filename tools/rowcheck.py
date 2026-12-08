"""Part C bug hunt: the same prompt read by 4-row main passes and by the 23-row reader (dense paged SDPA in both, eager),
real weights. Records per layer and position the mixer input / output and the MoE input / output, then prints per layer:
rel error (reader vs main4) of each, per pass block of 23 positions, and the routing swaps (top-8 sets) with their gap.
A bug shows as an output error far above its input error in one op family; near-tie routing as swaps with gap ~1e-3.
  tools/card_run.sh python3 tools/rowcheck.py --n 230 --out logs/rowcheck.json
"""
import argparse
import json
import sys

import torch

sys.path.insert(0, "/work")
sys.path.insert(0, "/work/tools")


def rows(ttnn, t, T):
    x = ttnn.to_torch(t).float()
    return x.reshape(-1, x.shape[-1])[:T].clone() if x.shape[1] == 1 else x[0, :, :T].permute(1, 0, 2).reshape(T, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=230)
    ap.add_argument("--P", type=int, default=23)
    ap.add_argument("--out", default="/work/logs/rowcheck.json")
    a = ap.parse_args()
    import ttnn
    from prefill_check import prompt
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.weights import ConvertedSource
    ids = prompt(2000)[: a.n]
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=512 * 1024 * 1024)
    res = {"n": a.n, "P": a.P}
    try:
        m = Qwen4Fast(dev, ConvertedSource("/models/q4-p100a-w"), T=4, verbose=False)
        sib = m.sibling(a.P)
        sib.always_qsa = False
        NE = m.cfg.n_exp
        rec = {}

        def wrap(mm):
            om, oa, og = mm.moe_t, mm.attn_t, mm.gdn_t

            def moe(L, x, nvalid=None):
                T = mm.T
                lg = ttnn.matmul(x, mm.w[f"layers.{L}.mlp.router"], dtype=ttnn.float32, compute_kernel_config=mm.ck)
                rec.setdefault(("router", L), []).append(rows(ttnn, lg, T)[:, :NE])
                rec.setdefault(("moe_in", L), []).append(rows(ttnn, x, T))
                y = om(L, x, nvalid)
                rec.setdefault(("moe_out", L), []).append(rows(ttnn, y, T))
                return y

            def mix(f):
                def g(L, x, *args, **kw):
                    T = mm.T
                    rec.setdefault(("mix_in", L), []).append(rows(ttnn, x, T))
                    y = f(L, x, *args, **kw)
                    rec.setdefault(("mix_out", L), []).append(rows(ttnn, y, T))
                    return y
                return g
            mm.moe_t, mm.attn_t, mm.gdn_t = moe, mix(oa), mix(og)
        wrap(m)
        wrap(sib)
        runs = {}
        for name, mm in (("main4", m), ("pre", sib)):
            m.reset()
            mm.pos, mm.tokens, mm.ple_state = 0, [], None
            rec.clear()
            T, i, nvs = mm.T, 0, []
            while i < a.n:
                ch = ids[i:i + T]
                nv = len(ch)
                mm.verify(ch + [ch[-1]] * (T - nv), n_valid=nv)
                mm.commit(nv)
                nvs.append(nv)
                i += nv
            runs[name] = {k: torch.cat([r[:nv] for r, nv in zip(v, nvs)]) for k, v in rec.items()}
        A, B = runs["pre"], runs["main4"]
        P = a.P
        blk = lambda e: [round(float(e[j:j + P].median()), 4) for j in range(0, a.n, P)]
        out = []
        for L in range(m.cfg.n_layers):
            r = {"L": L}
            for k in ("mix_in", "mix_out", "moe_in", "moe_out"):
                x, y = A[(k, L)], B[(k, L)]
                e = (x - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-9)
                r[k] = blk(e)
                r[k + "_max"] = round(float(e.max()), 4)
            ta, tb = A[("router", L)].topk(8, -1).indices, B[("router", L)].topk(8, -1).indices
            srt = B[("router", L)].sort(-1, descending=True).values
            sw = [p for p in range(a.n) if set(ta[p].tolist()) != set(tb[p].tolist())]
            r["swaps"] = len(sw)
            r["swap_gaps"] = sorted(round(float(srt[p, 7] - srt[p, 8]), 4) for p in sw)[-5:]
            out.append(r)
            print(json.dumps(r), flush=True)
        res["layers"] = out
    finally:
        ttnn.close_device(dev)
    json.dump(res, open(a.out, "w"), indent=0)


if __name__ == "__main__":
    main()
