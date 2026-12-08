"""Agreement of two needle-reference logit files (ref/needle_ref.py CPU vs ref/gpu_ref.py GPU): per row max |diff|,
KL, first-token p(The) / p(I).  .venv/bin/python -I tools/ref_agree.py A.pt B.pt"""
import sys

import torch

a, b = (torch.load(p, weights_only=False) for p in sys.argv[1:3])
assert a["ids"] == b["ids"], "different prompts"
la, lb = a["logits"].float(), b["logits"].float()
k = min(len(la), len(lb))
la, lb = la[:k], lb[:k]
d = (la - lb).abs().max(-1).values
kl = (torch.softmax(la, -1) * (torch.log_softmax(la, -1) - torch.log_softmax(lb, -1))).sum(-1)
pa, pb = torch.softmax(la[0], -1), torch.softmax(lb[0], -1)
print(f"rows {k}  max|dlogit| first {d[0]:.2e} max {d.max():.2e} mean {d.mean():.2e}  KL first {kl[0]:.2e} "
      f"max {kl.max():.2e}  p(The) {pa[760]:.4f} / {pb[760]:.4f}  p(I) {pa[40]:.4f} / {pb[40]:.4f}  "
      f"argmax agree {(la.argmax(-1) == lb.argmax(-1)).sum()}/{k}")
