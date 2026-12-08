"""Step 6: where does the card drift from the real model on long prompts? GPU reference (Aside: llama.cpp 845648f +
Unsloth UD-Q4_K_XL on an RTX 5070 Ti, dumped as logs/ref_gpu/len<N>.json): the part_d needle prompt
(depth 50 %, long question, thinking off) and 32 greedy steps with token ids and top-20 logprobs. Here: the same prompt
through the traced 23-row reader (max_ctx 131072, the long profile's buckets), then the GPU's 32 tokens teacher-forced;
per step the card's fp32 logits vs the GPU top-20 (renormalised on both sides): KL(gpu || card), top-1 agreement,
first-token p(The) / p(I) on the card's full softmax. Q4_QSA_ATT picks the path (gather default, ck = step 5).
  Q4_QSA_ATT=ck tools/card_run.sh python3 tools/gpu_tf.py --lens 2000,8000 --tag ck_a
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import torch

sys.path.insert(0, "/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", default="2000,8000,16000,24000,32000")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ref", default="/work/logs/ref_gpu/len{}.json")
    a = ap.parse_args()
    import ttnn
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.tok import Chat
    from tt_qwen4.weights import ConvertedSource, weights_dir
    spec = importlib.util.spec_from_file_location("nl", "/work/tools/needle_logits.py")
    nl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nl)
    chat = Chat()
    out = f"/work/logs/gpu_tf_{a.tag}.json"
    res = {"qsa_att": os.environ.get("Q4_QSA_ATT", "gather (default)"), "lens": {}}
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=2048 * 1024 * 1024)
    try:
        m = Qwen4Fast(dev, ConvertedSource(weights_dir()), T=4, max_ctx=131072, verbose=False)
        sib = m.sibling(23)
        sib.warm()
        sib.capture(warm=False)
        P = 23
        for n in [int(x) for x in a.lens.split(",")]:
            R = json.load(open(a.ref.format(n)))
            key = str(R["key"])
            ids = chat.ids([{"role": "user", "content": nl.haystack(n, int(R["depth"]), key) + "\n\n" + R["question"]}],
                           effort="off")
            assert len(ids) == int(R["prompt_tokens"]), (len(ids), R["prompt_tokens"])
            steps = R["steps"]
            gt = [int(s["ids"]) for s in steps]
            seq = ids + gt[:-1]                     # logits at len(ids)-1 .. predict gt[0..31]
            keep = len(ids) - 1
            t0 = time.time()
            m.reset()
            sib.pos, sib.tokens, sib.ple_state = 0, [], None
            lg, i = [], 0
            while i < len(seq):
                ch = seq[i:i + P]
                nv = len(ch)
                want = i + nv > keep
                r = sib.verify(ch + [ch[-1]] * (P - nv), n_valid=nv, logits=want)
                if want:
                    lg += [r[1][j].double() for j in range(nv) if i + j >= keep]
                sib.commit(nv)
                i += nv
            kls, agree = [], 0
            for k, s in enumerate(steps):
                top = [(int(t[1]), float(t[2])) for t in s["top"]]
                tid = torch.tensor([t for t, _ in top])
                pg = torch.softmax(torch.tensor([v for _, v in top], dtype=torch.float64), -1)
                pc = torch.softmax(lg[k][tid], -1)
                kls.append(float((pg * (pg.log() - pc.log())).sum()))
                agree += int(int(lg[k].argmax()) == gt[k])
            p0 = torch.softmax(lg[0], -1)
            g0 = {int(t[1]): round(float(torch.tensor(t[2]).exp()), 3) for t in steps[0]["top"]}
            r0 = {"prompt_tokens": len(ids), "s": round(time.time() - t0, 1),
                  "card_p_The": round(float(p0[760]), 3), "card_p_I": round(float(p0[40]), 3),
                  "gpu_p_The": g0.get(760), "gpu_p_I": g0.get(40),
                  "top1_agree": f"{agree}/{len(steps)}", "kl_mean": round(sum(kls) / len(kls), 4),
                  "kl_max": round(max(kls), 4), "kl_first": round(kls[0], 4),
                  "card_first": chat.tok.decode([int(lg[0].argmax())])}
            res["lens"][str(n)] = r0
            print("len", n, json.dumps(r0), flush=True)
            json.dump(res, open(out, "w"), indent=1)
    finally:
        ttnn.close_device(dev)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
