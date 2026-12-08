"""MTP speculative greedy decoding on the traced fast build (port of Qwen3.6 q36/spec.py, greedy only).

Cell c = (main final residual at position c, token c+1) at MTP KV slot / rope position c -> draft for token c+2.
Round: window [x, d_1..d_k] (T = K + 1 rows) -> verify -> a = leading matches -> emit verify argmax rows 0..a ->
commit(a + 1) -> MTP catch-up pass over cells p..p+a (main rows 0..a; row a gives d_1) -> k - 1 chained MTP passes
(row 0 <- the previous MTP output row, token = the previous draft). Outputs equal plain greedy decoding by construction
(every emitted token is a verify-pass argmax); only the row count per pass differs.
Adaptive draft count (q36): each round picks k maximizing expected tokens / expected cost, Q4_SPEC_COST =
"base,row,chain" ms (verify pass, per extra row, per chained MTP pass).

  tools/card_run.sh python3 -m tt_qwen4.spec --weights /models/q4-p100a-w [--drafts 3] [--plain] [--check]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent.parent


class Spec:
    def __init__(self, m, drafts: int):
        self.m, self.K = m, drafts
        self.adapt = os.environ.get("Q4_SPEC_ADAPT", "1") == "1"
        self.cost = [float(x) for x in os.environ.get("Q4_SPEC_COST", "60,2,6").split(",")]
        self.acc_n = [0.0] * (drafts + 1)
        self.acc_a = [0.0] * (drafts + 1)

    def pick_k(self) -> int:
        """argmax_k (1 + sum_{j<=k} prod_{i<=j} a_i) / (base + k*row + (k-1)*chain); prior 0.5 per draft position"""
        if not self.adapt:
            return self.K
        base, row, chain = self.cost
        best, best_v, p, tok = 0, 1.0 / base, 1.0, 1.0
        for k in range(1, self.K + 1):
            p *= (self.acc_a[k] + 1.0) / (self.acc_n[k] + 2.0)
            tok += p
            v = tok / (base + k * row + (k - 1) * chain)
            if v > best_v:
                best, best_v = k, v
        return best

    def note(self, nprop: int, a: int):
        for j in range(1, self.K + 1):
            self.acc_n[j] *= 0.9
            self.acc_a[j] *= 0.9
        for j in range(1, nprop + 1):
            if a >= j - 1:
                self.acc_n[j] += 1.0
                self.acc_a[j] += float(a >= j)

    def chain(self, d0: list, cell0: int, src_row: int, k: int) -> list:
        drafts = list(d0)[:k]
        while 0 < len(drafts) < k:
            j = len(drafts)
            drafts += self.m.mtp_pass("mtp", [drafts[-1]], cell0 + j, head_rows=(0,), src_row=src_row if j == 1 else 0)
        return drafts[:k]

    def generate(self, ids: list, max_new: int, spec: bool = True, eos=()):
        """greedy; returns (tokens, stats). Prompt read in T-row passes (the MTP K/V filled alongside)."""
        m, T, K = self.m, self.m.T, self.K
        spec = spec and m.mtp_on
        m.reset()
        n, i, d, head_row = len(ids), 0, [], 0
        t0 = time.perf_counter()
        while i < n:
            chunk = ids[i:i + T]
            nv = len(chunk)
            outv = m.verify(chunk + [chunk[-1]] * (T - nv), n_valid=nv)
            m.commit(nv)
            if spec:
                last = i + nv >= n
                toks = [ids[c + 1] if c + 1 < n else outv[nv - 1] for c in range(i, i + nv)]
                d = m.mtp_pass("main", toks, i, head_rows=(nv - 1,) if last else ())
                head_row = nv - 1
            i += nv
        t1 = time.perf_counter()
        x, p, out = outv[nv - 1], n, []
        drafts = self.chain(d, p - 1, head_row, self.pick_k()) if spec else []
        acc, prop = [], []
        while True:
            out.append(x)
            if x in eos or len(out) >= max_new or p + T > m.S:
                break
            nprop = len(drafts)
            window = [x] + drafts + [x] * (K - nprop)
            outv = m.verify(window[:T], n_valid=1 + nprop)
            a = 0
            while a < nprop and window[a + 1] == outv[a]:
                a += 1
            emitted = outv[: a + 1]
            m.commit(a + 1)
            acc.append(a)
            prop.append(nprop)
            if spec:
                self.note(nprop, a)
            stop = False
            for t in emitted[:-1]:
                out.append(t)
                if t in eos or len(out) >= max_new:
                    stop = True
                    break
            if stop:
                break
            x = emitted[-1]
            if spec:
                k = self.pick_k()
                d0 = m.mtp_pass("main", emitted, p, head_rows=(a,) if k else ())
                drafts = self.chain(d0, p + a, a, k)
            p += a + 1
        t2 = time.perf_counter()
        return out[:max_new], {"prompt_tokens": n, "prompt_s": t1 - t0, "decode_s": t2 - t1, "new": len(out[:max_new]),
                               "rounds": len(acc), "accepted": sum(acc), "drafted": sum(prop),
                               "tok_s": (len(out[:max_new]) - 1) / (t2 - t1), "prompt_tok_s": n / (t1 - t0)}


def prompts() -> dict:
    """greedy prompts + 48-token chat / code / doc (prose) prompts cut from the teacher texts (eval/cases.json)"""
    c = json.load(open(HERE / "eval/cases.json"))
    p = dict(c["greedy"])
    for name, src in (("chat", "chat"), ("code", "code"), ("doc", "prose")):
        p[name] = c["teacher"][src][:48]
    return p


def mtp_check(m, ref_dir: pathlib.Path) -> dict:
    """card MTP drafts over the prose teacher text (card main residuals) vs the reference MTP drafts
    (ref/mtp_check.py, reference residuals) and vs the converted reference's main argmax"""
    import numpy as np
    ids = json.load(open(HERE / "eval/cases.json"))["teacher"]["prose"]
    T, n = m.T, len(ids) - 1                                   # positions 0..n-1 fed; cells 0..n-2
    m.reset()
    lgs = []
    for i in range(0, n, T):
        chunk = ids[i:min(i + T, n)]
        nv = len(chunk)
        m.verify(chunk + [chunk[-1]] * (T - nv), n_valid=nv)
        m.commit(nv)
        toks = [ids[c + 1] for c in range(i, i + nv)]
        _, lg = m.mtp_pass("main", toks, i, head_rows=tuple(range(nv)), logits=True)
        lgs.append(lg[:nv])
    card = torch.cat(lgs)[: n - 1]                             # cells 0..n-2
    ref = torch.load(ref_dir / "mtp/draft_prose_branch.pt")
    main = torch.from_numpy(np.load(ref_dir / "conv/teacher_prose.npy")).argmax(-1)[1:n]
    a, b = card - card.mean(-1, keepdim=True), ref - ref.mean(-1, keepdim=True)
    pc = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))
    r = {"cells": n - 1, "card_eq_ref_draft": int((card.argmax(-1) == ref.argmax(-1)).sum()),
         "card_eq_main": int((card.argmax(-1) == main).sum()), "ref_eq_main": int((ref.argmax(-1) == main).sum()),
         "logits_pcc_min": float(pc.min()), "logits_pcc_median": float(pc.median())}
    print("mtp_check", json.dumps(r), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/models/q4-p100a-w")
    ap.add_argument("--eval", default="/models/q4-p100a-eval")
    ap.add_argument("--drafts", type=int, default=3)
    ap.add_argument("--plain", action="store_true", help="T=1, no MTP: the plain greedy baseline")
    ap.add_argument("--check", action="store_true", help="also: card MTP drafts vs the reference (untraced)")
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--out", default="logs/spec.json")
    a = ap.parse_args()
    import ttnn
    from .fast import Qwen4Fast
    from .weights import ConvertedSource
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=512 * 1024 * 1024)
    res = {"mode": "plain" if a.plain else f"spec{a.drafts}", "fused": os.environ.get("Q4_FUSED", "default"),
           "cost": os.environ.get("Q4_SPEC_COST", "60,2,6")}
    try:
        T = 1 if a.plain else a.drafts + 1
        m = Qwen4Fast(dev, ConvertedSource(a.weights), T=T, mtp=not a.plain, verbose=False)
        if a.check and not a.plain:
            res["mtp_check"] = mtp_check(m, pathlib.Path(a.eval))
        m.capture()
        sp = Spec(m, 0 if a.plain else a.drafts)
        P = prompts()
        sp.generate(P["colors"], 8)                                                   # warm-up
        for name, ids in P.items():
            for mode in ((True,) if a.plain else (True, False)):                      # spec run: also T-row plain
                toks, st = sp.generate(ids, a.new, spec=mode)
                key = name + ("" if mode or a.plain else "/nospec")
                res.setdefault("runs", {})[key] = {"tokens": toks, **st}
                print(key, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()}),
                      flush=True)
        # per-pass costs for Q4_SPEC_COST: verify pass, MTP pass
        if not a.plain:
            m.reset()
            m.verify(P["colors"][:T])
            ts = {}
            for name, fn in (("verify", lambda: m.verify(P["colors"][:T])),
                             ("mtp", lambda: m.mtp_pass("mtp", [11], 3, head_rows=(0,)))):
                xs = []
                for _ in range(12):
                    ttnn.synchronize_device(dev)
                    t1 = time.perf_counter()
                    fn()
                    xs.append(time.perf_counter() - t1)
                ts[name] = 1000 * sorted(xs)[6]
            res["pass_ms"] = ts
            print("pass_ms", json.dumps(ts), flush=True)
    finally:
        ttnn.close_device(dev)
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
