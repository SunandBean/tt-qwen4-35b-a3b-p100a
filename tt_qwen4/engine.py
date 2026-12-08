"""Generation driver for the server: MTP speculative decoding on the traced fast build, exact sampling, prompt reading,
prefix cache (tt_qwen4/prefix.py) and time slicing (tt_qwen4/sessions.py). Port of Qwen3.6 q36/spec.py Q36Spec.

MTP cell c = (main final residual at c, token c+1) at rope position / KV slot c -> draft for token c+2.
Prompt: T-row chunks (verify + commit), each followed by one MTP pass over the chunk's cells; the last prompt cell's row
gives the first draft. Decode round: window [x, d_1..d_k] -> verify -> a = leading matches -> commit(a+1) -> one MTP
catch-up pass (rows 0..a, head row a) -> the remaining drafts one chained MTP pass each.
Greedy: every emitted token is a verify-pass argmax. Sampling (temperature > 0): exact speculative sampling with
deterministic (argmax) drafts: draft d is accepted with probability p(d), otherwise the token is drawn from p with d
removed (q36). Adaptive draft count: argmax_k expected tokens / expected ms, Q4_SPEC_COST = "base,row,chain" ms
(base = T=4 verify pass 47.5 + the catch-up MTP pass 4.4, run every round; row = 0, the pass is T=4 whatever k;
chain = one more MTP pass 4.4; step-4 measurements).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from .fast import Qwen4Fast


def _dist(lg, temperature, top_k, top_p):
    z = lg.double() / temperature
    if top_k and top_k < z.numel():
        kth = torch.topk(z, top_k).values[-1]
        z = torch.where(z < kth, torch.full_like(z, -float("inf")), z)
    pr = torch.softmax(z, -1)
    if top_p < 1.0:
        sp, si = torch.sort(pr, descending=True)
        keep = torch.cumsum(sp, 0) - sp < top_p
        mask = torch.zeros_like(pr, dtype=torch.bool)
        mask[si[keep]] = True
        pr = torch.where(mask, pr, torch.zeros_like(pr))
        pr = pr / pr.sum()
    return pr.numpy()


class Qwen4Spec(Qwen4Fast):
    def __init__(self, dev, src, drafts: int = 3, max_ctx: int = 32768, prefix_slots: int = 0, verbose: bool = False):
        super().__init__(dev, src, T=drafts + 1 if drafts else 4, max_ctx=max_ctx, mtp=drafts > 0, verbose=verbose)
        self.K = drafts
        self.s_max = max_ctx
        # past 32k context the prefix-cache / time-slicing slots keep only the first slot_rows KV rows (Q4_SLOT_ROWS)
        self.slot_rows = 0 if max_ctx <= 32768 else min(max_ctx, int(os.environ.get("Q4_SLOT_ROWS", "32768")))
        if self.slot_rows:
            from .kpage import PageCopy
            self.page_copy = PageCopy(dev)
        # prompt reader: a P-row sibling (shared weights and state, on-card QSA, traced at any position)
        P = int(os.environ.get("Q4_PREFILL", "23"))
        self.pre = self.sibling(P) if P > self.T else None
        self.adapt = os.environ.get("Q4_SPEC_ADAPT", "1") == "1" and drafts > 0
        self.cost = [float(x) for x in os.environ.get("Q4_SPEC_COST", "51.9,0,4.4").split(",")]
        self.acc_n = [0.0] * (drafts + 1)
        self.acc_a = [0.0] * (drafts + 1)
        self.spec_stats = {"rounds": 0, "accepted": 0, "drafted": 0}
        self.last_cached = 0
        self.keep_logits = False              # checks: keep the last prompt row's fp32 logits (self.last_logits)
        self.last_logits = None
        self.pcache = None
        if prefix_slots:
            from .prefix import PrefixCache
            self.pcache = PrefixCache(self, prefix_slots, (self.pre or self).T)

    # ------------------------------------------------------------------ server hooks
    def cached_prefix(self, ids) -> int:
        return 0 if self.pcache is None else self.pcache.lookup(ids)[1]

    def capture_all(self):
        """every eager warm-up first (this model and the prompt reader), then all traces back to back"""
        self.warm()
        if self.pre is not None:
            self.pre.warm()
        if self.slot_rows and self.pcache is not None and self.pcache.slots:     # compile the page copy before capture
            k = next(iter(self.kc))
            self.page_copy(self.kc[k], self.pcache.slots[0].bufs[f"k{k}"], 32)
        self.capture(warm=False)
        if self.pre is not None:
            self.pre.capture(warm=False)
        self.reset()

    # ------------------------------------------------------------------ adaptive draft count
    def pick_k(self) -> int:
        """argmax_k (1 + sum_{j<=k} prod_{i<=j} a_j) / (base + k*row + (k-1)*chain); prior 0.5 per position"""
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

    def note_acceptance(self, nprop: int, a: int):
        for j in range(1, self.K + 1):
            self.acc_n[j] *= 0.9
            self.acc_a[j] *= 0.9
        for j in range(1, nprop + 1):
            if a >= j - 1:
                self.acc_n[j] += 1.0
                self.acc_a[j] += float(a >= j)

    def _chain(self, d0: list, cell0: int, src_row: int, k: int) -> list:
        drafts = list(d0)[:k]
        while 0 < len(drafts) < k:
            j = len(drafts)
            drafts += self.mtp_pass("mtp", [drafts[-1]], cell0 + j, head_rows=(0,), src_row=src_row if j == 1 else 0)
        return drafts[:k]

    # ------------------------------------------------------------------ generation
    def generate(self, ids: list, max_new: int, eos=(), spec: bool = True, on_token=None, temperature: float = 0.0,
                 top_p: float = 1.0, top_k: int = 0, seed=None):
        res = {}
        for _ in self.steps(ids, max_new, eos, spec, on_token, temperature, top_p, top_k, seed, res):
            pass
        return res["out"]

    def steps(self, ids: list, max_new: int, eos=(), spec: bool = True, on_token=None, temperature: float = 0.0,
              top_p: float = 1.0, top_k: int = 0, seed=None, result=None):
        """generator: yields after every prompt chunk ("prompt") and every decode round ("round"); result["out"] =
        (tokens, info). on_token(t) returning True stops the request."""
        T, K = self.T, self.K
        spec = spec and K > 0 and self.mtp_on
        samp = temperature > 0
        rng = np.random.default_rng(seed)
        out, stop = [], {"flag": False}

        def emit(t):
            out.append(t)
            if on_token and on_token(t):
                stop["flag"] = True

        def draw(pr):
            return int(rng.choice(pr.size, p=pr))

        t0 = time.perf_counter()
        pm = self.pre if self.pre is not None else self          # prompt reader (shares the state buffers)
        P = pm.T
        n = len(ids)
        i = 0
        pc = self.pcache
        saves = set()
        if pc is not None:
            pc.stats["lookups"] += 1
            slot, b = pc.lookup(ids)
            if slot is not None:
                self.ple_state = pc.restore(slot)
                self.pos, self.tokens = b, list(ids[:b])
                i = b
                pc.stats["hits"] += 1
                pc.stats["hit_tokens"] += b
            else:
                self.reset()
            saves = pc.plan(ids, P)
            pc.live = []
        else:
            self.reset()
        if pm is not self:
            pm.pos, pm.tokens, pm.ple_state = self.pos, list(self.tokens), self.ple_state
        self.last_cached = cached0 = i
        d, head_row, outv, nv = [], 0, None, 0
        while i < n:
            chunk = ids[i:i + P]
            nv = len(chunk)
            last = i + nv >= n
            r = pm.verify(chunk + [chunk[-1]] * (P - nv), n_valid=nv, logits=last and (samp or self.keep_logits))
            if isinstance(r, tuple):
                outv = list(r[0])
                self.last_logits = r[1][nv - 1].clone()
                if samp:
                    outv[nv - 1] = draw(_dist(r[1][nv - 1], temperature, top_k, top_p))
            else:
                outv = r
            pm.commit(nv)
            if spec:
                toks = [ids[c + 1] if c + 1 < n else outv[nv - 1] for c in range(i, i + nv)]
                head = (nv - 1,) if last else ()
                d = pm.mtp_pass("main", toks, i, head_rows=head)
                if head:
                    head_row = nv - 1
            i += nv
            if pc is not None and i in saves and i < n:
                pc.save(ids, i, pm.ple_state)
            if i < n:
                yield "prompt"
        if pc is not None:
            pc.live = list(ids)
        if pm is not self:
            self.pos, self.tokens, self.ple_state = pm.pos, list(pm.tokens), pm.ple_state
        t1 = time.perf_counter()
        x = outv[nv - 1]
        p = n
        drafts = self._chain(d, p - 1, head_row, self.pick_k()) if spec else []
        acc_hist, prop_hist = [], []
        while True:
            emit(x)
            if stop["flag"] or x in eos or len(out) >= max_new or p + T > self.s_max:
                break
            nprop = len(drafts) if spec else 0
            window = [x] + drafts[:nprop] + [x] * (T - 1 - nprop)
            if samp:
                _, lg = self.verify(window, n_valid=1 + nprop, logits=True)
                a, final = 0, None
                while a < nprop:
                    pr = _dist(lg[a], temperature, top_k, top_p)
                    dd = window[a + 1]
                    if rng.random() < pr[dd]:
                        a += 1
                        continue
                    pr[dd] = 0.0
                    final = draw(pr / pr.sum())
                    break
                if final is None:
                    final = draw(_dist(lg[a], temperature, top_k, top_p))
                emitted = window[1:a + 1] + [final]
            else:
                outv = self.verify(window, n_valid=1 + nprop)
                a = 0
                while a < nprop and window[a + 1] == outv[a]:
                    a += 1
                emitted = outv[: a + 1]
            self.commit(a + 1)
            acc_hist.append(a)
            prop_hist.append(nprop)
            if spec:
                self.note_acceptance(nprop, a)
            for tkn in emitted[:-1]:
                emit(tkn)
                if stop["flag"] or tkn in eos or len(out) >= max_new:
                    break
            else:
                x = emitted[-1]
                if spec:
                    k = self.pick_k()
                    d0 = self.mtp_pass("main", emitted, p, head_rows=(a,) if k else ())
                    drafts = self._chain(d0, p + a, a, k)
                p += a + 1
                yield "round"
                continue
            break
        t2 = time.perf_counter()
        self.spec_stats["rounds"] += len(acc_hist)
        self.spec_stats["accepted"] += sum(acc_hist)
        self.spec_stats["drafted"] += sum(prop_hist)
        result["out"] = (out[:max_new], {"prompt_s": t1 - t0, "decode_s": t2 - t1, "rounds": len(acc_hist),
                                         "accepted": acc_hist, "proposed": prop_hist, "cached": cached0})
