"""Step 6: why the ~64k needle (200-token question) refused with the gathered QSA attention but was found with the
step-5 `ck` path. Builds the exact chat prompt tools/part_d.py sends (same haystack, effort off), reads it through the
engine (long-profile shape) and saves the first-token fp32 logits (top-10) and the greedy reply. Run once per
Q4_QSA_ATT (gather / ck) and compare the saved logits:
  Q4_QSA_ATT=ck tools/card_run.sh python3 tools/needle_logits.py --tag ck
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, "/work")

WORDS = ("river mountain lantern copper garden window harbor meadow signal pocket violet canyon thunder ribbon "
         "marble orchard tunnel feather compass glacier").split()


def haystack(n_tokens: int, depth: int, key: str) -> str:        # same as tools/part_d.py
    rnd = random.Random(n_tokens * 100 + depth)
    sents = []
    for i in range(int(n_tokens / 18.4)):
        w = rnd.sample(WORDS, 4)
        sents.append(f"Note {i}: the {w[0]} near the {w[1]} kept its {w[2]} beside a {w[3]}.")
    sents.insert(len(sents) * depth // 100, f"The secret passkey is {key}. Remember it.")
    return " ".join(sents)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="64000", help="haystack target tokens; a list runs each on one engine")
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    import ttnn
    from tt_qwen4.engine import Qwen4Spec
    from tt_qwen4.tok import EOS, Chat
    from tt_qwen4.weights import ConvertedSource, weights_dir
    chat = Chat()
    q = "What is the secret passkey? Give the number first, then describe the notes above in about 150 words."
    ns = [int(x) for x in a.n.split(",")]
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=2048 * 1024 * 1024)
    allres = []
    try:
        m = Qwen4Spec(dev, ConvertedSource(weights_dir()), drafts=3, max_ctx=a.ctx, prefix_slots=1)
        m.capture_all()
        m.keep_logits = True
        for n in ns:
          key = str(10000 + (n * 7 + a.depth * 131) % 89999)
          ids = chat.ids([{"role": "user", "content": haystack(n, a.depth, key) + "\n\n" + q}], effort="off")
          res = {"tag": a.tag, "n": n, "qsa_att": os.environ.get("Q4_QSA_ATT", "(default)"), "prompt_tokens": len(ids),
                 "key": key}
          allres.append(res)
          t0 = time.time()
          toks, info = m.generate(ids, a.new, eos=EOS)
          lg = m.last_logits.float()
          lp = torch.log_softmax(lg.double(), -1)
          v, i = lp.topk(10)
          res.update({"prompt_s": round(info["prompt_s"], 1), "total_s": round(time.time() - t0, 1),
                      "top10_logprob": [[int(t), round(float(x), 3), chat.tok.decode([int(t)])] for x, t in zip(v, i)],
                      "found": key in chat.tok.decode(toks), "tokens": toks,
                      "text": chat.tok.decode([t for t in toks if t not in EOS])})
          sfx = a.tag if len(ns) == 1 else f"{a.tag}_{n}"
          torch.save(lg, f"/work/logs/needle_logits_{sfx}.pt")
          print(json.dumps(res)[:600], flush=True)
          json.dump(allres, open(f"/work/logs/needle_logits_{a.tag}.json", "w"), indent=1)
    finally:
        ttnn.close_device(dev)
        json.dump(allres if len(allres) != 1 else allres[0], open(f"/work/logs/needle_logits_{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
