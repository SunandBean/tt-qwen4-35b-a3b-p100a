"""Does row r of a T-row pass depend on the other rows (content or n_valid)? Should not: spec decoding relies on it.
Untraced T=4 pass at position 4 of the colors prompt, three windows with the same row 0:
  A = colors[4:8] n_valid 4,  B = [colors[4], 198 x 3] n_valid 1,  C = [colors[4], 198 x 3] n_valid 4
Records row 0 of every block output (hc_read x, mixer y, MoE y, hc_write R) and prints the first block where row 0
differs between A/C (other rows' content) and B/C (n_valid).
  tools/card_run.sh bash -c 'Q4_FUSED=... python3 tools/rowdep.py'
"""
import json
import sys

import torch

sys.path.insert(0, "/work")


def main():
    import ttnn
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.weights import ConvertedSource
    ids = json.load(open("/work/eval/cases.json"))["greedy"]["colors"]
    gen = json.load(open("/models/q4-p100a-eval/conv/summary.json"))["greedy"]["colors"]
    seq = ids + gen
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=512 * 1024 * 1024)
    try:
        m = Qwen4Fast(dev, ConvertedSource("/models/q4-p100a-w"), T=4, verbose=False)
        print("fz", sorted(m.fz), flush=True)
        rec = []
        def row(t):                                                               # row 0 per batch
            x = ttnn.to_torch(t).float()
            return x.reshape(-1, x.shape[-2], x.shape[-1])[:, 0].clone()

        def wrap(name, fn, pick):
            def f(*a, **k):
                out = fn(*a, **k)
                rec.append((name, a[0] if name in ("gdn", "attn", "moe") else len(rec), row(pick(out))))
                return out
            return f
        m.gdn_t = wrap("gdn", m.gdn_t, lambda o: o)
        m.attn_t = wrap("attn", m.attn_t, lambda o: o)
        m.moe_t = wrap("moe", m.moe_t, lambda o: o)
        m.hc_read = wrap("hc_read", m.hc_read, lambda o: o[0])
        m.hc_write = wrap("hc_write", m.hc_write, lambda o: o)
        m.reset()
        m.verify(seq[:4])
        m.commit(4)
        runs = {}
        for key, win, nv in (("A", seq[4:8], 4), ("B", [seq[4]] + [198] * 3, 1), ("C", [seq[4]] + [198] * 3, 4)):
            rec.clear()
            _, lg = m.verify(win, logits=True, n_valid=nv)
            runs[key] = (list(rec), lg[0].clone())
        for x, y in (("A", "C"), ("B", "C")):
            ra, rb = runs[x][0], runs[y][0]
            first = None
            for i, ((n, L, a), (_, _, b)) in enumerate(zip(ra, rb)):
                d = float((a - b).abs().max())
                if d > 0 and first is None:
                    first = (i, n, L, d, float(a.abs().max()))
            dl = float((runs[x][1] - runs[y][1]).abs().max())
            print(f"{x} vs {y}: row-0 logits max diff {dl:.4g}; first differing block "
                  f"(call #, block, layer/idx, max diff, max |value|): {first}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
