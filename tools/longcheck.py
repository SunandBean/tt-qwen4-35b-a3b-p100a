"""Long-context accuracy (Part C close-out): teacher-forced KL / top-1 vs the float32 converted-weights reference on
positions deep inside a long natural text (ref/long_ref.py: the last 200 positions of the first 2,048 / 8,192 tokens
of a document), for the 23-row reader, the 4-row read and the one-row path (all traced). The short teacher texts (761
positions, the gate measure) run too, as the same-build baseline.
  tools/card_run.sh python3 tools/longcheck.py --refs /models/q4-p100a-eval/long2048.pt,/models/q4-p100a-eval/long8192.pt
"""
import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work")


def kl_top1(lgs: torch.Tensor, ref_logits: torch.Tensor):
    lp = torch.log_softmax(lgs.double(), -1)
    lr = torch.log_softmax(ref_logits.double(), -1)
    kl = (lr.exp() * (lr - lp)).sum(-1)
    return kl, int((lr.argmax(-1) == lp.argmax(-1)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default="/models/q4-p100a-eval/long2048.pt,/models/q4-p100a-eval/long8192.pt")
    ap.add_argument("--paths", default="pre23,main4,main1")
    ap.add_argument("--conv", default="/models/q4-p100a-eval/conv")
    ap.add_argument("--short", type=int, default=1, help="also the 761-position short teacher baseline")
    ap.add_argument("--out", default="/work/logs/longcheck.json")
    a = ap.parse_args()
    import ttnn
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.weights import ConvertedSource, weights_dir
    refs = [r for r in a.refs.split(",") if r and pathlib.Path(r).exists()]
    dev = ttnn.open_device(device_id=0, l1_small_size=32768,
                           trace_region_size=int(os.environ.get("Q4_TRACE_MB", "2048")) * 1024 * 1024)
    res = {"refs": refs, "short": {}, "long": {}}

    def save():
        json.dump(res, open(a.out, "w"), indent=1)
    try:
        m = Qwen4Fast(dev, ConvertedSource(weights_dir()), T=4, max_ctx=32768, verbose=False)
        sib = m.sibling(23)
        m.warm()
        sib.warm()
        m.capture(warm=False)
        sib.capture(warm=False)
        plans = {"pre23": (sib, 23), "main4": (m, 4), "main1": (m, 1)}

        def read(name, ids, keep_from):
            mm, step = plans[name]
            m.reset()
            mm.pos, mm.tokens, mm.ple_state = 0, [], None
            out, i = [], 0
            while i < len(ids):
                ch = ids[i:i + step]
                nv = len(ch)
                want = i + nv > keep_from
                r = mm.verify(ch + [ch[-1]] * (mm.T - nv), n_valid=nv, logits=want)
                if want:
                    out += [r[1][j].clone() for j in range(nv) if i + j >= keep_from]
                mm.commit(nv)
                i += nv
            return torch.stack(out)
        cases = json.load(open("/work/eval/cases.json"))["teacher"]
        for name in (a.paths.split(",") if a.short else []):
            tot = [0.0, 0, 0]
            for case, ids in cases.items():
                n = len(ids) - 1
                lg = read(name, ids[:n], 0)
                lr = torch.from_numpy(np.load(f"{a.conv}/teacher_{case}.npy").astype(np.float32))
                kl, t1 = kl_top1(lg, lr)
                tot[0] += float(kl.sum())
                tot[1] += t1
                tot[2] += n
            res["short"][name] = {"kl": round(tot[0] / tot[2], 5), "top1": f"{tot[1]}/{tot[2]}"}
            print("short", name, res["short"][name], flush=True)
            save()
        for rf in refs:
            R = torch.load(rf)
            ids, h, lr = R["ids"], R["tail_from"], R["logits"]
            for name in a.paths.split(","):
                t0 = time.time()
                lg = read(name, ids, h)
                kl, t1 = kl_top1(lg, lr)
                q = lambda x: round(float(x), 5)
                res["long"].setdefault(str(R["n"]), {})[name] = {
                    "positions": f"{h}..{R['n'] - 1}", "kl": q(kl.mean()), "kl_median": q(kl.median()),
                    "kl_max": q(kl.max()), "top1": f"{t1}/{len(kl)}",
                    "kl_by_50": [q(kl[j:j + 50].mean()) for j in range(0, len(kl), 50)], "s": round(time.time() - t0, 1)}
                print("long", R["n"], name, json.dumps(res["long"][str(R["n"])][name]), flush=True)
                save()
    finally:
        ttnn.close_device(dev)
        save()


if __name__ == "__main__":
    main()
