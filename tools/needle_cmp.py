"""Step 6: a float32 needle reference (ref/needle_ref.py) vs the GPU reference (logs/ref_gpu): first-token p(The) / p(I),
top-4, top-1 over 32 steps, KL over the GPU top-20.  .venv/bin/python -I tools/needle_cmp.py 2000 [needle_bf16_]"""
import json, os, sys, torch
n = sys.argv[1]
pre = sys.argv[2] if len(sys.argv) > 2 else "needle_ref"
R = torch.load(os.path.expanduser(f"~/models/q4-p100a-eval/{pre}{n}.pt"))
G = json.load(open(f"logs/ref_gpu/len{n}.json"))
lg = R["logits"].double()
kls, agree = [], 0
for k, s in enumerate(G["steps"]):
    tid = torch.tensor([int(t[1]) for t in s["top"]])
    pg = torch.softmax(torch.tensor([float(t[2]) for t in s["top"]], dtype=torch.float64), -1)
    pc = torch.softmax(lg[k][tid], -1)
    kls.append(float((pg * (pg.log() - pc.log())).sum()))
    agree += int(int(lg[k].argmax()) == int(s["ids"]))
p0 = torch.softmax(lg[0], -1)
v, i = p0.topk(4)
print(n, "ref p(The) %.3f p(I) %.3f" % (p0[760], p0[40]), "top4", [(int(t), round(float(x), 3)) for x, t in zip(v, i)],
      "top1 %d/32 kl_mean %.4f kl_max %.4f kl_first %.4f" % (agree, sum(kls) / 32, max(kls), kls[0]))
