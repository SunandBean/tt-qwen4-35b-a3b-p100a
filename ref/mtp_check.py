"""MTP block of the reference on the converted weights, over the teacher texts that have stored residual traces
(ref/trace_run.py: chat, prose). Cell c = (final residual at position c, token c+1) -> draft for token c+2; reports how
often the draft equals the main model's argmax at position c+1 (= greedy acceptance of a 1-token draft) and the text's
token, for both readings of pre_fc_norm_hidden (RMS over all 4H / per branch). Saves the draft logits.
No card needed (ttnn only unpacks BFP tiles):
  docker run ... python3 -m ref.mtp_check            (see tools/s4_mtp_ref.sh)
"""
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, "/work")
from tools.convert import _mock_cluster      # noqa: E402

EVAL = pathlib.Path("/models/q4-p100a-eval")


def main():
    _mock_cluster()
    from ref.model import Reference
    from tt_qwen4.weights import ConvertedSource
    ref = Reference(ConvertedSource("/models/q4-p100a-w"), threads=8)
    cases = json.load(open("/work/eval/cases.json"))["teacher"]
    out = EVAL / "mtp"
    out.mkdir(exist_ok=True)
    res = {}
    for name in ("chat", "prose"):
        ids = cases[name]
        R = torch.load(EVAL / f"trace/residuals_{name}.pt")[:, -1]                 # [P, 4H], P = len(ids) - 1
        main_top = torch.from_numpy(np.load(EVAL / f"conv/teacher_{name}.npy")).argmax(-1)   # [P]
        P = R.shape[0]
        for hn in ("joint", "branch"):
            lg, _, _ = ref.mtp(R[: P - 1], ids[1:P], None, 0, hidden_norm=hn)        # cells 0..P-2
            d = lg.argmax(-1)
            r = {"cells": P - 1, "eq_main": int((d == main_top[1:P]).sum()),
                 "eq_text": int((d == torch.tensor(ids[2:P + 1])).sum())}
            res[f"{name}/{hn}"] = r
            print(name, hn, json.dumps(r), flush=True)
            torch.save(lg.float(), out / f"draft_{name}_{hn}.pt")
    with open("/work/logs/mtp_ref.json", "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
