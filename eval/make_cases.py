"""Build eval/cases.json: the fixed token ids of the step-3 gate (2 greedy prompts, 4 teacher-forced texts).

    .venv/bin/python eval/make_cases.py [--tokenizer path/to/tokenizer.json]

Qwen4 uses the Qwen3.5 BPE vocabulary (README-tokenizer.md); ids are stored so card and reference read the same ones.
"""
from __future__ import annotations

import argparse
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

GREEDY = {
    "colors": "The three primary colors of light are",
    "fib": 'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
}

TEACHER = {
    "prose": (
        "Tides are caused mainly by the Moon's gravity pulling unevenly on the Earth. The side of the planet facing "
        "the Moon feels a slightly stronger pull than the centre, and the far side a slightly weaker one, so the "
        "oceans bulge outward in two places at once. As the Earth turns beneath these bulges, most coastlines see two "
        "high tides and two low tides each day, about fifty minutes later every day because the Moon is moving along "
        "its orbit. The Sun adds a smaller effect of its own. When the Sun, the Moon and the Earth line up, at new "
        "and full moon, the two pulls add together and produce spring tides with a large range; when they are at "
        "right angles the result is a neap tide, when the difference between high and low water is smallest."
    ),
    "code": (
        "import heapq\n\n\ndef dijkstra(graph, source):\n    \"\"\"Shortest distances from source in a graph given as "
        "{node: [(neighbour, weight), ...]}.\"\"\"\n    dist = {source: 0}\n    queue = [(0, source)]\n    done = set()\n"
        "    while queue:\n        d, node = heapq.heappop(queue)\n        if node in done:\n            continue\n"
        "        done.add(node)\n        for nxt, w in graph.get(node, []):\n            nd = d + w\n"
        "            if nd < dist.get(nxt, float(\"inf\")):\n                dist[nxt] = nd\n"
        "                heapq.heappush(queue, (nd, nxt))\n    return dist\n\n\nif __name__ == \"__main__\":\n"
        "    g = {\"a\": [(\"b\", 1), (\"c\", 4)], \"b\": [(\"c\", 2), (\"d\", 5)], \"c\": [(\"d\", 1)]}\n"
        "    print(dijkstra(g, \"a\"))\n"
    ),
    "chat": (
        "<|im_start|>user\nI am planning a three-day trip to Kyoto in late autumn. What should I see, and how should "
        "I split the days?<|im_end|>\n<|im_start|>assistant\nLate autumn is one of the best times to visit Kyoto, "
        "because the maple leaves turn red and gold. On the first day, start early at Fushimi Inari before the crowds "
        "arrive, then walk through the Higashiyama district to Kiyomizu-dera in the afternoon. On the second day, go "
        "west to Arashiyama: the bamboo grove in the morning, Tenryu-ji garden, and a boat ride on the Hozu river if "
        "the weather is clear. On the third day, visit Kinkaku-ji and Ryoan-ji in the north, then spend the evening in "
        "Gion. Book a table in advance, since autumn weekends are busy.<|im_end|>\n"
    ),
    "math": (
        "To solve the equation 3x + 7 = 22, first subtract 7 from both sides, which gives 3x = 15. Then divide both "
        "sides by 3, so x = 5. We can check the answer by substituting it back: 3 times 5 is 15, and 15 plus 7 is 22, "
        "as required. A second example: the sum of the first n odd numbers is n squared. For n = 4 the odd numbers are "
        "1, 3, 5 and 7, and 1 + 3 + 5 + 7 = 16, which is 4 squared. A short proof by induction: the statement holds "
        "for n = 1, and if the first n odd numbers add up to n^2, adding the next odd number 2n + 1 gives "
        "n^2 + 2n + 1 = (n + 1)^2."
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=str(pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-27B/"
                                               "snapshots/b7ca741b86de18df552fd2cc952861e04621a4bd/tokenizer.json"))
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    out = {"tokenizer": a.tokenizer, "greedy": {k: enc(v) for k, v in GREEDY.items()},
           "teacher": {k: enc(v) for k, v in TEACHER.items()}}
    n = sum(len(v) - 1 for v in out["teacher"].values())
    out["teacher_positions"] = n
    (HERE / "cases.json").write_text(json.dumps(out))
    print({k: len(v) for k, v in out["greedy"].items()}, {k: len(v) for k, v in out["teacher"].items()},
          "teacher-forced positions", n)


if __name__ == "__main__":
    main()
