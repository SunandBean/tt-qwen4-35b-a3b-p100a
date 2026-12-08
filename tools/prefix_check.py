"""Part D: prefix-cache exactness on the engine (no HTTP). A 3-turn chat with a long system prompt (agent-loop shape):
turns 2 and 3 resume from a snapshot of the earlier turns; then the cache is cleared and turns 2 and 3 are read cold.
Greedy tokens and the last prompt row's fp32 logits must be identical (snapshots sit at 23-aligned chunk ends, so a
resumed read runs exactly the chunks a cold read runs). Also reports hit tokens and prompt time cached vs cold.
  tools/card_run.sh python3 tools/prefix_check.py --out logs/prefix_check.json
"""
import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, "/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/work/logs/prefix_check.json")
    ap.add_argument("--new", type=int, default=48)
    a = ap.parse_args()
    import ttnn
    from tt_qwen4.engine import Qwen4Spec
    from tt_qwen4.tok import EOS, Chat
    from tt_qwen4.weights import ConvertedSource, weights_dir
    chat = Chat()
    doc = pathlib.Path("/tt-metal/METALIUM_GUIDE.md").read_text()[:9000]
    system = "You are a coding assistant for Tenstorrent hardware. Reference documentation follows.\n\n" + doc
    users = ["In two sentences: what is a Tensix core?", "And how do the data movement kernels talk to compute?",
             "Summarize both answers as three bullet points."]
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=2048 * 1024 * 1024)
    res = {"turns": []}
    try:
        m = Qwen4Spec(dev, ConvertedSource(weights_dir()), drafts=3, max_ctx=32768, prefix_slots=2)
        m.capture_all()
        m.keep_logits = True
        msgs = [{"role": "system", "content": system}]
        prompts = []
        for u in users:
            msgs.append({"role": "user", "content": u})
            ids = chat.ids(msgs, effort="off")
            t0 = time.time()
            toks, info = m.generate(ids, a.new, eos=EOS)
            prompts.append((ids, toks, m.last_logits.clone()))
            res["turns"].append({"prompt_tokens": len(ids), "cached": m.last_cached, "prompt_s": round(info["prompt_s"], 2),
                                 "total_s": round(time.time() - t0, 2)})
            print("warm", json.dumps(res["turns"][-1]), flush=True)
            msgs.append({"role": "assistant", "content": chat.tok.decode([t for t in toks if t not in EOS])})
        res["stats"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.pcache.stats.items()}
        for s in m.pcache.slots:
            s.key, s.b = None, 0
        m.pcache.live = []
        res["cold"] = []
        for i, (ids, toks, lg) in enumerate(prompts[1:], 1):
            for s in m.pcache.slots:                      # cold: nothing to resume from
                s.key, s.b = None, 0
            t0 = time.time()
            toks2, info = m.generate(ids, a.new, eos=EOS)
            r = {"turn": i + 1, "cached": m.last_cached, "prompt_s": round(info["prompt_s"], 2),
                 "tokens_identical": toks2 == toks,
                 "first_diff": next((j for j in range(min(len(toks), len(toks2))) if toks[j] != toks2[j]), None),
                 "last_logits_maxdiff": float((m.last_logits - lg).abs().max())}
            res["cold"].append(r)
            print("cold", json.dumps(r), flush=True)
        res["ok"] = all(r["tokens_identical"] and r["last_logits_maxdiff"] == 0 for r in res["cold"])
        print("ok", res["ok"], flush=True)
    finally:
        ttnn.close_device(dev)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
