"""Part D checks against a running server (standard library only):
    python3 tools/part_d.py http://127.0.0.1:8011 logs/part_d.json [--only users,needle] [--needle 8000:10,8000:50,...]
users:  3 chat requests (greedy, thinking off) solo, then 2 and 3 at once (time slicing; the server's max-concurrent
        decides how many run, the rest queue): every reply must equal its solo reply; wall time and aggregate tok/s.
needle: needle-in-a-haystack: a passkey sentence at a depth (%) inside varied filler of ~N tokens, then the question;
        reply must contain the passkey. Prompt tokens, prompt-reading time / tok/s from the server's timings.
"""
from __future__ import annotations

import json
import random
import sys
import threading
import time
import urllib.request

URL = sys.argv[1].rstrip("/")
OUT = sys.argv[2]
ARGS = sys.argv[3:]
ONLY = set(ARGS[ARGS.index("--only") + 1].split(",")) if "--only" in ARGS else {"users", "needle"}
NEEDLES = ARGS[ARGS.index("--needle") + 1] if "--needle" in ARGS else "8000:10,8000:50,8000:90,30000:50"
NEEDLE_NEW = int(ARGS[ARGS.index("--needle-new") + 1]) if "--needle-new" in ARGS else 16   # >16: also decode tok/s
MODEL = "qwen4-35b-a3b-p100a"
RES: dict = {}


def save():
    json.dump(RES, open(OUT, "w"), ensure_ascii=False, indent=1)


def chat(content, max_tokens=64, timeout=3600):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "reasoning_effort": "none"}
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=timeout)
    d = json.load(r)
    d["_wall"] = time.time() - t0
    return d


PROMPTS = ["Write a Python function that checks whether a string is a palindrome, with a docstring.",
           "Explain in four sentences why the sky is blue.",
           "List five practical tips for writing clear commit messages."]


def users():
    solo = []
    for p in PROMPTS:
        d = chat(p)
        solo.append(d)
        print("solo", round(d["_wall"], 1), d["usage"]["completion_tokens"], flush=True)
    RES["users"] = {"solo_s": [round(d["_wall"], 2) for d in solo],
                    "solo_tokens": [d["usage"]["completion_tokens"] for d in solo]}
    for n in (2, 3):
        out = [None] * n
        th = [threading.Thread(target=lambda i=i: out.__setitem__(i, chat(PROMPTS[i]))) for i in range(n)]
        t0 = time.time()
        for t in th:
            t.start()
        for t in th:
            t.join()
        wall = time.time() - t0
        same = [out[i]["choices"][0]["message"]["content"] == solo[i]["choices"][0]["message"]["content"]
                for i in range(n)]
        toks = sum(o["usage"]["completion_tokens"] for o in out)
        RES["users"][f"at_once_{n}"] = {"identical_to_solo": same, "wall_s": round(wall, 2),
                                        "per_request_s": [round(o["_wall"], 2) for o in out],
                                        "aggregate_tok_s": round(toks / wall, 2)}
        print(n, json.dumps(RES["users"][f"at_once_{n}"]), flush=True)
        save()


WORDS = ("river mountain lantern copper garden window harbor meadow signal pocket violet canyon thunder ribbon "
         "marble orchard tunnel feather compass glacier").split()


def haystack(n_tokens: int, depth: int, key: str) -> str:
    rnd = random.Random(n_tokens * 100 + depth)
    sents = []
    for i in range(int(n_tokens / 18.4)):      # ~18.4 tokens per sentence
        w = rnd.sample(WORDS, 4)
        sents.append(f"Note {i}: the {w[0]} near the {w[1]} kept its {w[2]} beside a {w[3]}.")
    sents.insert(len(sents) * depth // 100, f"The secret passkey is {key}. Remember it.")
    return " ".join(sents)


def needle():
    RES["needle"] = []
    for spec in NEEDLES.split(","):
        n, depth = (int(x) for x in spec.split(":"))
        key = str(10000 + (n * 7 + depth * 131) % 89999)
        q = ("What is the secret passkey? Reply with the number only." if NEEDLE_NEW <= 16 else
             "What is the secret passkey? Give the number first, then describe the notes above in about 150 words.")
        d = chat(haystack(n, depth, key) + "\n\n" + q, NEEDLE_NEW)
        t = d["choices"][0]["message"]["content"] or ""
        r = {"target_tokens": n, "depth": depth, "ok": key in t, "reply": t[:40], "completion_tokens": d["usage"]["completion_tokens"], "prompt_tokens": d["usage"]["prompt_tokens"],
             "wall_s": round(d["_wall"], 1), "timings": d.get("timings")}
        RES["needle"].append(r)
        print("needle", json.dumps(r), flush=True)
        save()


if "users" in ONLY:
    users()
if "needle" in ONLY:
    needle()
save()
print("done", flush=True)
