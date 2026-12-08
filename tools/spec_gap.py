"""Near-tie check for the spec runs (logs/spec.json): at the first generated position where two runs differ
(spec vs no-spec on the T=4 model, spec vs plain T=1), the float32 reference on the converted weights is run on the
shared prefix; prints the reference logits of both card tokens, the reference's own top-3 and the gap between the two.
Host only (ttnn unpacks BFP tiles on a mock cluster):  docker ... python3 tools/spec_gap.py   (tools/s4_spec_gap.sh)
"""
import json
import sys

import torch

sys.path.insert(0, "/work")
from tools.convert import _mock_cluster      # noqa: E402


def main():
    _mock_cluster()
    from ref.model import Reference
    from tt_qwen4.spec import prompts
    from tt_qwen4.weights import ConvertedSource
    L = [json.loads(x) for x in open("/work/logs/spec.json")]
    plain = [d for d in L if d["mode"] == "plain"][-1]["runs"]
    spec = [d for d in L if d["mode"] == "spec3"][-1]["runs"]
    ref = Reference(ConvertedSource("/models/q4-p100a-w"), threads=8)
    P = prompts()
    out = []
    for name, ids in P.items():
        s = spec[name]["tokens"]
        for other, o in (("nospec", spec[name + "/nospec"]["tokens"]), ("plainT1", plain[name]["tokens"])):
            k = next((i for i, (x, y) in enumerate(zip(s, o)) if x != y), None)
            if k is None:
                print(f"{name} spec vs {other}: identical over {min(len(s), len(o))}", flush=True)
                continue
            lg, _, _ = ref.forward(list(ids) + s[:k])
            lg = lg[-1]
            top = lg.topk(3)
            r = {"case": name, "vs": other, "gen": k, "spec_tok": s[k], "other_tok": o[k],
                 "ref_spec": round(float(lg[s[k]]), 3), "ref_other": round(float(lg[o[k]]), 3),
                 "gap": round(abs(float(lg[s[k]] - lg[o[k]])), 3),
                 "ref_top3": [(int(i), round(float(v), 3)) for i, v in zip(top.indices, top.values)]}
            out.append(r)
            print(json.dumps(r), flush=True)
    with open("/work/logs/spec_gap.json", "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
