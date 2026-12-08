"""GSM8K, first 50 test questions (openai/gsm8k, MIT), against any OpenAI-compatible chat server.
Greedy, thinking off, max 512 new tokens; the answer is the number after the last '####' (else the last number).
usage: python3 bench/gsm8k.py --url http://127.0.0.1:8080 --label L --out F.json [--n 50]"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
import urllib.request

DATA = pathlib.Path(__file__).resolve().parent / "data" / "gsm8k-test-first50.json"
INSTR = "\nSolve the problem step by step. End with a final line of the form '#### <number>'."


def ask(url, q, max_tokens):
    body = {"model": "x", "stream": False, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": q + INSTR}],
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        return json.loads(r.read())


def extract(text):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not m:
        return None
    v = m[-1].replace(",", "").rstrip(".")
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args()
    qs = json.load(open(DATA))[: a.n]
    res, ok, t0 = [], 0, time.time()
    for q in qs:
        r = ask(a.url, q["question"], a.max_tokens)
        text = r["choices"][0]["message"]["content"]
        got = extract(text)
        good = got is not None and float(got) == float(q["answer"])
        ok += good
        res.append({"i": q["i"], "want": q["answer"], "got": got, "correct": good, "text": text,
                    "completion_tokens": (r.get("usage") or {}).get("completion_tokens")})
        print(f"{q['i']:2d} want {q['answer']:>8} got {str(got):>8} {'ok' if good else 'WRONG'}  ({ok}/{len(res)})", flush=True)
    out = {"label": a.label, "url": a.url, "n": len(res), "correct": ok, "seconds": round(time.time() - t0),
           "max_tokens": a.max_tokens, "instruction": INSTR, "results": res}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{a.label}: {ok}/{len(res)} in {out['seconds']} s")


if __name__ == "__main__":
    main()
