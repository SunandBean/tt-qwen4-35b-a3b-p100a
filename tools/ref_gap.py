"""Top-2 logit gap of the float32 reference (converted weights) at every fed position of a greedy case, from the
stored final residuals (ref/trace_run.py). Needs ttnn (BFP8 unpack): tools/card_run.sh python3 tools/ref_gap.py colors"""
import json
import sys

import torch

sys.path.insert(0, "/work")
from ref.model import Reference                     # noqa: E402
from tt_qwen4.weights import ConvertedSource       # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "colors"
ref = Reference(ConvertedSource("/models/q4-p100a-w"), threads=8)
R = torch.load(f"/models/q4-p100a-eval/trace/residuals_{name}.pt")[:, -1]          # [P, 4H] final residual
h, _ = ref.hc_read(R, "hyper_connection_mixer.", combine=False)
lg = h @ ref.lm_head().T
top = lg.topk(2, -1)
n_prompt = len(json.load(open("/work/eval/cases.json"))["greedy"][name])
for t in range(n_prompt - 1, lg.shape[0]):
    print(f"gen {t - n_prompt + 2:2d}: top {top.indices[t, 0]:6d} {top.values[t, 0]:.4f}  2nd {top.indices[t, 1]:6d}"
          f"  gap {float(top.values[t, 0] - top.values[t, 1]):.4f}")
