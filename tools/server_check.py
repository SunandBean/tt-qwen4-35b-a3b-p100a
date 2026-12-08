"""Part A checks against a running server (standard library only):

    python3 tools/server_check.py http://127.0.0.1:8011 logs/s5_check.json [--only a,b]

models, OpenAI chat (thinking off / effort low with reasoning), streamed chat, tool call with typed JSON arguments,
tool result round trip, Anthropic messages (plain, streamed, thinking), count_tokens, /v1/completions (plain and
streamed), /v1/responses, stop sequences, 4 Korean prompts (Hangul share, Han count), and one long prompt
(past QSA's 2,051-token dense range) for prompt-reading speed.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request

URL = sys.argv[1].rstrip("/")
OUT = sys.argv[2]
ONLY = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
MODEL = "qwen4-35b-a3b-p100a"
RES: dict = {}

KO = [("code", "파이썬으로 singly linked list를 뒤집는 함수를 짜고, 시간복잡도를 한 줄로 설명해줘."),
      ("math", "사과 12개를 3명이 똑같이 나누고, 각자 2개씩 먹었다면 남은 사과는 모두 몇 개인지 단계별로 설명해줘."),
      ("explain", "TCP와 UDP의 차이를 세 문장으로 설명해줘."),
      ("rewrite", "다음 문장을 더 정중한 존댓말로 바꿔줘: \"내일까지 보고서 보내.\"")]
WEATHER = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather and a forecast for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name"},
        "days": {"type": "integer", "description": "Forecast days, 1-7"},
        "units": {"type": "string", "enum": ["metric", "imperial"]}}, "required": ["city", "days"]}}}]


def post(path, body, headers=None, stream=False, timeout=1800):
    h = {"Content-Type": "application/json", **(headers or {})}
    r = urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), h), timeout=timeout)
    if not stream:
        return json.load(r)
    return [ln.decode() for ln in r]


def sse_json(lines):
    return [json.loads(ln[6:]) for ln in lines if ln.startswith("data: ") and ln.strip() != "data: [DONE]"]


def check(name):
    def deco(fn):
        if ONLY and name not in ONLY:
            return fn
        t0 = time.time()
        try:
            r = fn()
            r["ok"] = bool(r.get("ok", True))
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        r["seconds"] = round(time.time() - t0, 1)
        RES[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k not in ("text", "reasoning", "results")},
                               ensure_ascii=False)[:600], flush=True)
        json.dump(RES, open(OUT, "w"), ensure_ascii=False, indent=1)
        return fn
    return deco


def chat(messages, **kw):
    return post("/v1/chat/completions", {"model": MODEL, "messages": messages, **kw})


@check("models")
def _():
    m = json.load(urllib.request.urlopen(URL + "/v1/models", timeout=30))
    return {"ok": m["data"][0]["id"] == MODEL, "id": m["data"][0]["id"]}


@check("openai_off")
def _():
    d = chat([{"role": "user", "content": "What is the capital of France? One word."}], max_tokens=20,
             temperature=0, reasoning_effort="none")
    t = d["choices"][0]["message"]["content"] or ""
    return {"ok": "paris" in t.lower(), "text": t, "timings": d.get("timings")}


@check("openai_think_low")
def _():
    d = chat([{"role": "user", "content": "What is 17 * 23? Reply with the number."}], max_tokens=1024,
             temperature=0, reasoning_effort="low")
    m = d["choices"][0]["message"]
    return {"ok": "391" in (m.get("content") or ""), "text": m.get("content"),
            "reasoning_chars": len(m.get("reasoning_content") or ""), "finish": d["choices"][0]["finish_reason"],
            "timings": d.get("timings")}


@check("openai_stream")
def _():
    ev = sse_json(post("/v1/chat/completions", {"model": MODEL, "stream": True, "max_tokens": 80, "temperature": 0,
                                                "reasoning_effort": "none",
                                                "messages": [{"role": "user", "content": "Count from 1 to 10."}]},
                       stream=True))
    txt = "".join((e["choices"][0]["delta"].get("content") or "") for e in ev if e.get("choices"))
    fin = [e["choices"][0]["finish_reason"] for e in ev if e.get("choices") and e["choices"][0]["finish_reason"]]
    return {"ok": len(ev) > 5 and "10" in txt and fin == ["stop"], "chunks": len(ev), "text": txt, "finish": fin,
            "timings": ev[-1].get("timings")}


@check("tool_call")
def _():
    msgs = [{"role": "user", "content": "What's the weather in Seoul for the next 3 days? Use metric units."}]
    d = chat(msgs, tools=WEATHER, max_tokens=300, temperature=0, reasoning_effort="none")
    m = d["choices"][0]["message"]
    tc = (m.get("tool_calls") or [{}])[0]
    args = json.loads(tc.get("function", {}).get("arguments", "{}"))
    ok = (d["choices"][0]["finish_reason"] == "tool_calls" and tc["function"]["name"] == "get_weather"
          and isinstance(args.get("days"), int) and "seoul" in str(args.get("city", "")).lower())
    # round trip: tool result -> final answer
    msgs += [{"role": "assistant", "content": None, "tool_calls": [tc]},
             {"role": "tool", "tool_call_id": tc.get("id"), "content": json.dumps(
                 {"city": "Seoul", "forecast": [{"day": 1, "high_c": 4, "sky": "clear"},
                                                {"day": 2, "high_c": 2, "sky": "snow"},
                                                {"day": 3, "high_c": 5, "sky": "cloudy"}]})}]
    d2 = chat(msgs, tools=WEATHER, max_tokens=300, temperature=0, reasoning_effort="none")
    t2 = d2["choices"][0]["message"].get("content") or ""
    return {"ok": ok and "snow" in t2.lower(), "arguments": args, "answer": t2[:300], "timings": d.get("timings")}


@check("tool_stream")
def _():
    ev = sse_json(post("/v1/chat/completions", {"model": MODEL, "stream": True, "max_tokens": 300, "temperature": 0,
                                                "reasoning_effort": "none", "tools": WEATHER, "messages": [
                                                    {"role": "user", "content": "Weather in Busan, 2 days?"}]},
                       stream=True))
    calls = [c for e in ev if e.get("choices") for c in (e["choices"][0]["delta"].get("tool_calls") or [])]
    fin = [e["choices"][0]["finish_reason"] for e in ev if e.get("choices") and e["choices"][0]["finish_reason"]]
    args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    return {"ok": len(calls) == 1 and fin == ["tool_calls"] and isinstance(args.get("days"), int),
            "arguments": args}


@check("anthropic")
def _():
    d = post("/v1/messages", {"model": MODEL, "max_tokens": 100, "temperature": 0,
                              "system": "You are terse.",
                              "messages": [{"role": "user", "content": "Name three primary colors."}]},
             {"anthropic-version": "2023-06-01"})
    t = "".join(b.get("text", "") for b in d["content"] if b["type"] == "text")
    return {"ok": d["stop_reason"] == "end_turn" and "red" in t.lower(), "text": t, "usage": d.get("usage")}


@check("anthropic_stream_think")
def _():
    lines = post("/v1/messages", {"model": MODEL, "max_tokens": 1500, "temperature": 0, "stream": True,
                                  "thinking": {"type": "enabled", "budget_tokens": 1024},
                                  "messages": [{"role": "user", "content": "Is 221 prime? Answer yes or no."}]},
                 {"anthropic-version": "2023-06-01"}, stream=True)
    ev = sse_json(lines)
    kinds = [e["content_block"]["type"] for e in ev if e["type"] == "content_block_start"]
    text = "".join(e["delta"].get("text", "") for e in ev if e["type"] == "content_block_delta")
    stop = [e["delta"].get("stop_reason") for e in ev if e["type"] == "message_delta"]
    return {"ok": "text" in kinds and "no" in text.lower() and stop[-1:] == ["end_turn"], "blocks": kinds,
            "text": text[-200:], "stop": stop}


@check("anthropic_tool")
def _():
    tools = [{"name": "get_weather", "description": "Current weather for a city.",
              "input_schema": WEATHER[0]["function"]["parameters"]}]
    d = post("/v1/messages", {"model": MODEL, "max_tokens": 300, "temperature": 0, "tools": tools,
                              "messages": [{"role": "user", "content": "Weather in Tokyo for 5 days, metric?"}]},
             {"anthropic-version": "2023-06-01"})
    tu = [b for b in d["content"] if b["type"] == "tool_use"]
    return {"ok": d["stop_reason"] == "tool_use" and tu and tu[0]["input"].get("days") == 5,
            "input": tu[0]["input"] if tu else None}


@check("count_tokens")
def _():
    d = post("/v1/messages/count_tokens", {"model": MODEL, "messages": [{"role": "user", "content": "hello"}]})
    return {"ok": d["input_tokens"] > 3, "input_tokens": d["input_tokens"]}


@check("completions")
def _():
    d = post("/v1/completions", {"model": MODEL, "prompt": "def fibonacci(n):", "max_tokens": 40, "temperature": 0})
    ev = sse_json(post("/v1/completions", {"model": MODEL, "prompt": "The quick brown fox", "max_tokens": 12,
                                           "temperature": 0, "stream": True}, stream=True))
    t = d["choices"][0]["text"]
    return {"ok": len(t) > 10 and len(ev) > 3, "text": t, "stream_chunks": len(ev)}


@check("responses")
def _():
    d = post("/v1/responses", {"model": MODEL, "input": "Say hello in Korean.", "max_output_tokens": 60,
                               "reasoning": {"effort": "minimal"}, "temperature": 0})
    t = "".join(c.get("text", "") for o in d.get("output", []) if o.get("type") == "message"
                for c in o.get("content", []))
    return {"ok": bool(re.search(r"[가-힣]", t)), "text": t}


@check("stop_sequence")
def _():
    d = chat([{"role": "user", "content": "List the numbers 1 to 20, comma separated."}], max_tokens=100,
             temperature=0, reasoning_effort="none", stop=["12"])
    t = d["choices"][0]["message"]["content"] or ""
    return {"ok": "12" not in t and "11" in t and d["choices"][0]["finish_reason"] == "stop", "text": t}


@check("sampling")
def _():
    outs = [chat([{"role": "user", "content": "Write one sentence about the sea."}], max_tokens=40, temperature=0.8,
                 top_p=0.95, top_k=20, seed=s, reasoning_effort="none")["choices"][0]["message"]["content"]
            for s in (1, 2)]
    return {"ok": all(outs) and outs[0] != outs[1], "text": outs}


@check("korean")
def _():
    res = []
    for kind, p in KO:
        d = chat([{"role": "user", "content": p}], max_tokens=400, temperature=0, reasoning_effort="none")
        text = d["choices"][0]["message"]["content"] or ""
        prose = re.sub(r"```.*?```", "", text, flags=re.S)
        hg, han = len(re.findall(r"[가-힣]", prose)), len(re.findall(r"[一-鿿]", prose))
        lat = len(re.findall(r"[A-Za-z]", prose))
        res.append({"kind": kind, "text": text, "hangul": hg, "han": han, "latin": lat,
                    "hangul_share": round(hg / max(1, hg + han + lat), 3),
                    "finish": d["choices"][0]["finish_reason"], "timings": d.get("timings")})
    clean = sum(r["han"] == 0 and r["hangul_share"] >= 0.5 for r in res)
    return {"ok": clean == 4, "clean": clean, "shares": [r["hangul_share"] for r in res],
            "han": [r["han"] for r in res], "results": res}


@check("long_prompt")
def _():
    para = ("The p100a is a Blackhole card with 28 GB of memory. Mixture-of-experts models only read the experts "
            "the router picks, so a 35B model with 3B active parameters decodes quickly. ")
    words = (para * 70).split()
    secret = "The passkey is 48213."
    mid = len(words) // 2
    text = " ".join(words[:mid]) + " " + secret + " " + " ".join(words[mid:])
    d = chat([{"role": "user", "content": text + "\n\nWhat is the passkey? Reply with the number only."}],
             max_tokens=16, temperature=0, reasoning_effort="none")
    t = d["choices"][0]["message"]["content"] or ""
    return {"ok": "48213" in t, "text": t, "prompt_tokens": d["usage"]["prompt_tokens"], "timings": d.get("timings")}


print("ALL", sum(r["ok"] for r in RES.values()), "/", len(RES), flush=True)
