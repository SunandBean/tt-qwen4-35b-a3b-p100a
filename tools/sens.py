"""Step 7: score a weight-format plan on the GPU float32 reference (ref/gpu_ref.py), several prompts at once:
  - needle prompts (tools/needle_logits.py's haystack, 200-token question, effort off) at n:depth, first answer token:
    p(The), p(I), argmax ("found" = argmax The);
  - the 4 gate teacher texts (761 positions): KL vs the BF16 reference log-probs (/models/q4-p100a-eval/bf16) and
    top-1 agreement.
One JSON line per run in --out.
  .venv-gpu/bin/python -m tools.sens --label down_bf16 --plan down=bf16 [--source conv]
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--plan", default="")
    ap.add_argument("--source", default="conv")
    ap.add_argument("--needles", default="32000:10,32000:50,32000:90,64000:10,64000:50,64000:90")
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--perturb", type=float, default=0.0)
    ap.add_argument("--evals", default=str(pathlib.Path.home() / "models/q4-p100a-eval"))
    ap.add_argument("--out", default=str(ROOT / "logs/sens.jsonl"))
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from ref.gpu_ref import GPURef, deq_source, needle_ids
    if a.source == "bf16":
        from ref.weights import Weights
        W = Weights()
    else:
        W = deq_source(str(pathlib.Path.home() / "models/q4-p100a-w"), str(pathlib.Path.home() / "models/q4-p100a-deq"))
    seqs, keeps, meta = [], [], []
    for item in filter(None, a.needles.split(",")):
        n, d = (int(x) for x in item.split(":"))
        ids, _, key = needle_ids(n, str(ROOT / "logs/ref_gpu/len{}.json"), depth=d)
        seqs.append(ids); keeps.append(1); meta.append(("needle", item))
    cases = json.load(open(ROOT / "eval/cases.json"))
    if not a.no_teacher:
        for name, ids in cases["teacher"].items():
            seqs.append(ids[:-1]); keeps.append(len(ids) - 1); meta.append(("teacher", name))
    torch.set_default_device("cuda")
    ref = GPURef(W)
    ref.perturb = a.perturb
    ref.set_plan(a.plan)
    t0 = time.time()
    outs = ref.run_many(seqs, keeps, log=lambda s: print(s, flush=True) if s.startswith("layer 39") else None)
    torch.set_default_device("cpu")
    res = {"label": a.label, "plan": a.plan, "source": a.source, "perturb": a.perturb, "s": round(time.time() - t0),
           "needles": {}, "teacher": {}}
    kl_sum = top1 = npos = 0
    for (kind, name), lg in zip(meta, outs):
        lg = lg.double().cpu()
        if kind == "needle":
            p = torch.softmax(lg[0], -1)
            res["needles"][name] = {"The": round(float(p[760]), 4), "I": round(float(p[40]), 4), "top": int(p.argmax())}
        else:
            lp = torch.log_softmax(lg, -1)
            lr = torch.from_numpy(np.load(f"{a.evals}/bf16/teacher_{name}.npy").astype(np.float32)).double()
            kl = (lr.exp() * (lr - lp)).sum(-1)
            t1 = int((lr.argmax(-1) == lp.argmax(-1)).sum())
            res["teacher"][name] = {"kl": round(float(kl.mean()), 5), "top1": t1}
            kl_sum += float(kl.sum()); top1 += t1; npos += len(kl)
    nd = res["needles"]
    if nd:
        res["mean_I"] = round(sum(v["I"] for v in nd.values()) / len(nd), 4)
        res["mean_The"] = round(sum(v["The"] for v in nd.values()) / len(nd), 4)
        res["found"] = f'{sum(v["top"] == 760 for v in nd.values())}/{len(nd)}'
    if npos:
        res["teacher_kl_bf16"] = round(kl_sum / npos, 5)
        res["teacher_top1_bf16"] = f"{top1}/{npos}"
    print(json.dumps(res), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
