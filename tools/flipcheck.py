"""Which fused change moves the colors greedy logits (C2b flip at generated token 8)? Feeds the colors prompt + the
converted-weights reference's 16 greedy tokens (as gate.py greedy) and saves the card's logits at every generated
position; Q4_FUSED picks the build (fast.py), "plain" = tt_qwen4/model.py (step 3).
  tools/card_run.sh python3 tools/flipcheck.py ref            # reference logits from the stored residuals (host only)
  tools/card_run.sh bash -c 'Q4_FUSED=gdn python3 tools/flipcheck.py card gdn'
  python3 tools/flipcheck.py report                            # table (no ttnn needed)
"""
import json
import os
import sys

import torch

sys.path.insert(0, "/work")
OUT = "logs/flip"
CASE = "colors"
GEN = (8, 13)                                       # 1-based generated positions to report


def ref_logits():
    from ref.model import Reference
    from tt_qwen4.weights import ConvertedSource
    ref = Reference(ConvertedSource("/models/q4-p100a-w"), threads=8)
    R = torch.load(f"/models/q4-p100a-eval/trace/residuals_{CASE}.pt")[:, -1]
    h, _ = ref.hc_read(R, "hyper_connection_mixer.", combine=False)
    n = len(json.load(open("/work/eval/cases.json"))["greedy"][CASE])
    torch.save((h @ ref.lm_head().T)[n - 1:].float(), f"{OUT}/ref.pt")       # [16, V]: logits for gen 1..16


def card_logits(tag):
    import ttnn
    from tt_qwen4.weights import ConvertedSource
    ids = json.load(open("/work/eval/cases.json"))["greedy"][CASE]
    gen = json.load(open("/models/q4-p100a-eval/conv/summary.json"))["greedy"][CASE]
    seq = list(ids) + gen
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=512 * 1024 * 1024)
    try:
        src = ConvertedSource("/models/q4-p100a-w")
        if tag == "plain":
            from tt_qwen4.model import Qwen4Card
            m = Qwen4Card(dev, src, verbose=False)
        else:
            from tt_qwen4.fast import Qwen4Fast
            m = Qwen4Fast(dev, src, T=1, verbose=False)
            print("fz", sorted(m.fz), flush=True)
            if tag.endswith("trace"):
                m.capture()
        m.reset()
        lg = [m.step(t).float() for t in seq[:-1]]
        torch.save(torch.stack(lg[len(ids) - 1:]), f"{OUT}/{tag}.pt")
    finally:
        ttnn.close_device(dev)


def report():
    ref = torch.load(f"{OUT}/ref.pt")
    tags = [t for t in json.loads(os.environ.get("TAGS", "[]"))] or sorted(
        f[:-3] for f in os.listdir(OUT) if f.endswith(".pt") and f != "ref.pt")
    for g in GEN:
        r = ref[g - 1]
        top = r.topk(4)
        ids = top.indices.tolist()
        print(f"gen {g}: reference top-4 " + "  ".join(f"{i}:{v:.3f}" for i, v in zip(ids, top.values.tolist())))
        print(f"  {'build':22s} " + " ".join(f"{i:>8d}" for i in ids) + "   argmax  margin(ref#1 - best other)")
        for t in tags:
            c = torch.load(f"{OUT}/{t}.pt")[g - 1]
            o = c.clone()
            o[ids[0]] = -1e9
            print(f"  {t:22s} " + " ".join(f"{float(c[i]):8.3f}" for i in ids)
                  + f"   {int(c.argmax()):6d}  {float(c[ids[0]] - o.max()):+.3f}")
    print("all 16 positions: logits PCC vs reference, max |err|, mean |err| over the reference top-32")
    for t in tags:
        c = torch.load(f"{OUT}/{t}.pt")
        a, b = (c - c.mean(-1, keepdim=True)).double(), (ref - ref.mean(-1, keepdim=True)).double()
        pc = ((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))).min()
        idx = ref.topk(32, -1).indices
        e = (c.gather(-1, idx) - ref.gather(-1, idx)).abs()
        print(f"  {t:22s} min PCC {float(pc):.5f}  max {float(e.max()):.3f}  mean {float(e.mean()):.3f}"
              f"  argmax == ref: {int((c.argmax(-1) == ref.argmax(-1)).sum())}/16")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"ref": lambda: ref_logits(), "card": lambda: card_logits(sys.argv[2]), "report": report}[sys.argv[1]]()
