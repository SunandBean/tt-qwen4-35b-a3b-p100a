"""Speed through the HTTP server: the step-4 chat / code / doc prompts (first 48 tokens of the teacher texts,
eval/cases.json) sent as token ids to /v1/completions (stream, greedy, 128 new tokens). Per prompt: TTFT (request ->
first streamed text), decode tok/s and draft acceptance (server timings), prompt tok/s.

    python3 tools/speed_http.py http://127.0.0.1:8011 LABEL logs/s5_speed.jsonl [--new 128] [--chat]
--chat: also one chat-completions request per prompt kind with a natural-language prompt (template path).
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import urllib.request

URL, LABEL, OUT = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
NEW = int(sys.argv[sys.argv.index("--new") + 1]) if "--new" in sys.argv else 128
HERE = pathlib.Path(__file__).resolve().parent.parent
C = json.load(open(HERE / "eval/cases.json"))
P = {"chat": C["teacher"]["chat"][:48], "code": C["teacher"]["code"][:48], "doc": C["teacher"]["prose"][:48]}
CHAT = {"chat": "My friend and I keep arguing about whether to take the train or fly from Seoul to Busan. Help us decide.",
        "code": "Write a Python function that merges overlapping intervals, with a short docstring and two tests.",
        "doc": "Write a short technical overview of how mixture-of-experts language models route tokens to experts."}


def stream(path, body):
    t0 = time.perf_counter()
    r = urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=1800)
    ttft, last = None, None
    for ln in r:
        ln = ln.decode()
        if not ln.startswith("data: ") or ln.strip() == "data: [DONE]":
            continue
        o = json.loads(ln[6:])
        ch = o.get("choices") or [{}]
        piece = ch[0].get("text") or (ch[0].get("delta") or {}).get("content") or \
            (ch[0].get("delta") or {}).get("reasoning_content")
        if piece and ttft is None:
            ttft = time.perf_counter() - t0
        if o.get("timings"):
            last = o
    t = last["timings"]
    return {"ttft_ms": round(1000 * ttft, 1) if ttft else None, "wall_s": round(time.perf_counter() - t0, 2),
            "prompt_n": t["prompt_n"], "cache_n": t.get("cache_n"), "prompt_tok_s": t["prompt_per_second"],
            "decode_n": t["predicted_n"], "decode_tok_s": t["predicted_per_second"],
            "draft_n": t["draft_n"], "accepted": t["draft_n_accepted"],
            "acceptance": round(t["draft_n_accepted"] / t["draft_n"], 3) if t["draft_n"] else None,
            "completion_tokens": last["usage"]["completion_tokens"]}


res = {"label": LABEL, "new": NEW, "runs": {}}
stream("/v1/completions", {"prompt": P["code"][:8], "max_tokens": 8, "temperature": 0, "stream": True})   # warm-up
for name, ids in P.items():
    r = stream("/v1/completions", {"prompt": ids, "max_tokens": NEW, "temperature": 0, "stream": True})
    res["runs"][name] = r
    print(LABEL, name, json.dumps(r), flush=True)
if "--chat" in sys.argv:
    for name, q in CHAT.items():
        r = stream("/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "max_tokens": NEW,
                                            "temperature": 0, "stream": True, "reasoning_effort": "none"})
        res["runs"]["chat_api/" + name] = r
        print(LABEL, "chat_api/" + name, json.dumps(r), flush=True)
with open(OUT, "a") as f:
    f.write(json.dumps(res) + "\n")
