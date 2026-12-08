"""Part C bug hunt, session C5: is the 23-row reader's drift a hand-off bug or the chunked-read precision step 4 accepted?

Eager section (real weights, dense paged attention everywhere, first N tokens of the 2k prompt). Reading plans:
  main1   T=4 model, one row per pass                 (calibration: chunked vs single rows, step 4 "precision")
  main4   T=4 model, 4 rows per pass                  (the reference read)
  pre23   23-row reader, 23 rows per pass
  pre4    23-row reader, 4 valid rows per pass        (23-row programs, main4's hand-off pattern)
  mixA    one reader pass (23), then main4             (reader -> main hand-off)
  mixB    main4 up to 23, then the reader               (main -> reader hand-off)
State is snapshotted at 92 (and 184): GDN S, conv history, PLE history, K / V / indexer keys of the cells so far; the
residual after every layer is observed per position. Everything is compared with main4 (rel error per layer).
Traced section: teacher-forced KL / top-1 vs the float32 reference on the converted weights (eval teacher texts, 761
positions; the step-3/4 gate measure) and over the last 24 positions of the 2k prompt (prefill2000.pt), for main1 /
main4 / pre23. If pre23 ~ main4 ~ main1 there, the reader has no bug.
  tools/card_run.sh python3 tools/handoff.py --out logs/handoff.json
"""
import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work")
sys.path.insert(0, "/work/tools")


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=184)
    ap.add_argument("--nmix", type=int, default=92)
    ap.add_argument("--parts", default="eager,traced")
    ap.add_argument("--ref", default="/models/q4-p100a-eval/prefill2000.pt")
    ap.add_argument("--conv", default="/models/q4-p100a-eval/conv")
    ap.add_argument("--out", default="/work/logs/handoff.json")
    a = ap.parse_args()
    import ttnn
    from prefill_check import prompt
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.weights import ConvertedSource
    ids2k = prompt(2000)
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=1024 * 1024 * 1024)
    res = {"n": a.n}

    def save():
        json.dump(res, open(a.out, "w"), indent=0)
    try:
        m = Qwen4Fast(dev, ConvertedSource("/models/q4-p100a-w"), T=4, verbose=False)
        sib = m.sibling(23)
        sib.always_qsa = False                       # dense paged attention below 2,051 (as main4)
        c = m.cfg

        def sync(dst, src):
            dst.pos, dst.tokens, dst.ple_state = src.pos, list(src.tokens), src.ple_state

        def run(plan, ids, snaps=(), keep_from=None, observe=None):
            """plan: [(model, rows per pass, end position)]; returns ({pos: logits}, {snap pos: state})"""
            m.reset()
            cur, i, lgs, st = m, 0, {}, {}
            for mm, step, end in plan:
                sync(mm, cur)
                while i < end:
                    nxt = min([s for s in snaps if s > i] + [end])
                    ch = ids[i:i + min(step, nxt - i)]
                    nv = len(ch)
                    want = keep_from is not None and i + nv > keep_from
                    obs = None
                    if observe is not None:
                        obs = lambda L, R, i=i, nv=nv: observe(L, i, R[:nv])
                    r = mm.verify(ch + [ch[-1]] * (mm.T - nv), n_valid=nv, logits=want, observe=obs)
                    if want:
                        for j in range(nv):
                            if i + j >= keep_from:
                                lgs[i + j] = r[1][j].clone()
                    mm.commit(nv)
                    i += nv
                    if i in snaps:
                        st[i] = snap(i)
                cur = mm
            sync(m, cur)
            return lgs, st

        def snap(p):
            pp = (p + 31) // 32 * 32
            s = {}
            for L in m.gdn_layers:
                s[("S", L)] = ttnn.to_torch(m.Sg[L]).float()
                s[("h3", L)] = ttnn.to_torch(m.hist3[L]).float()[0, 0, :3]
            s["h9"] = ttnn.to_torch(m.hist9).float()[0, :, :9]
            for L in m.attn_layers:
                for nm, t in (("k", m.kc[L]), ("v", m.vc[L]), ("i", m.ik[L])):
                    x = ttnn.to_torch(ttnn.slice(t, [0, 0, 0, 0], [t.shape[0], 1, pp, t.shape[3]])).float()
                    s[(nm, L)] = x[:, :, :p]
            return s

        def summ(sa, sb):
            out = {}
            for kind in ("S", "h3", "k", "v", "i"):
                ks = [k for k in sb if isinstance(k, tuple) and k[0] == kind]
                out[kind] = [round(rel(sa[k], sb[k]), 5) for k in ks]
            out["h9"] = round(rel(sa["h9"], sb["h9"]), 5)
            return out

        if "eager" in a.parts:
            ids = ids2k[: a.n]
            N, NM = a.n, a.nmix
            plans = {
                "main4": ([(m, 4, N)], (NM, N)),
                "main1": ([(m, 1, N)], (NM, N)),
                "pre23": ([(sib, 23, N)], (NM, N)),
                "pre4": ([(sib, 4, N)], (NM, N)),
                "mixA": ([(sib, 23, 23), (m, 4, NM)], (NM,)),
                "mixB": ([(m, 4, 23), (sib, 23, NM)], (NM,)),
            }
            base = None
            res["eager"] = {}
            for name, (plan, snaps) in plans.items():
                t0 = time.time()
                resid = {}
                lgs, st = run(plan, ids, snaps=snaps, keep_from=min(snaps) - 1,
                              observe=lambda L, i, R: resid.setdefault(L, {}).update(
                                  {i + j: R[j].clone() for j in range(R.shape[0])}))
                rec = {"lgs": lgs, "st": st, "resid": resid}
                if name == "main4":
                    base = rec
                    res["eager"][name] = {"s": round(time.time() - t0, 1)}
                    print(name, res["eager"][name], flush=True)
                    continue
                r = {"s": round(time.time() - t0, 1)}
                for p in snaps:
                    r[f"state@{p}"] = summ(st[p], base["st"][p])
                    x, y = lgs[p - 1], base["lgs"][p - 1]
                    xa, ya = x - x.mean(), y - y.mean()
                    r[f"logits@{p - 1}"] = {"pcc": round(float(xa @ ya / (xa.norm() * ya.norm())), 6),
                                            "rel": round(rel(x, y), 5), "top1": [int(x.argmax()), int(y.argmax())]}
                # residual rel error per layer (median over positions), per 23-position block
                np_ = max(snaps)
                blocks = list(range(0, np_, 23))
                rr = {}
                for L in (0, 1, 2, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
                    e = [rel(resid[L][p], base["resid"][L][p]) for p in range(np_)]
                    rr[L] = [round(float(np.median(e[b:b + 23])), 4) for b in blocks]
                r["resid_block_median"] = rr
                res["eager"][name] = r
                print(name, json.dumps(r), flush=True)
                save()
            base = None

        if "traced" in a.parts:
            t0 = time.time()
            m.warm()
            sib.warm()
            m.capture(warm=False)
            sib.capture(warm=False)
            res["capture_s"] = round(time.time() - t0, 1)
            cases = json.load(open("/work/eval/cases.json"))["teacher"]
            out = {}
            for name, plan_of in (("main4", lambda n: [(m, 4, n)]), ("pre23", lambda n: [(sib, 23, n)]),
                                  ("main1", lambda n: [(m, 1, n)])):
                r, tot = {}, {"kl": 0.0, "top1": 0, "n": 0}
                for case, ids in cases.items():
                    n = len(ids) - 1
                    lgs, _ = run(plan_of(n), ids[:n], keep_from=0)
                    lp = torch.log_softmax(torch.stack([lgs[p] for p in range(n)]).double(), -1)
                    lr = torch.from_numpy(np.load(f"{a.conv}/teacher_{case}.npy").astype(np.float32)).double()
                    kl = (lr.exp() * (lr - lp)).sum(-1)
                    t1 = int((lr.argmax(-1) == lp.argmax(-1)).sum())
                    r[case] = {"kl": round(float(kl.mean()), 5), "top1": f"{t1}/{n}"}
                    tot["kl"] += float(kl.sum())
                    tot["top1"] += t1
                    tot["n"] += n
                r["total"] = {"kl": round(tot["kl"] / tot["n"], 5), "top1": f'{tot["top1"]}/{tot["n"]}'}
                rf = torch.load(a.ref)
                lgs, _ = run(plan_of(2000), ids2k, keep_from=2000 - 24)
                lp = torch.log_softmax(torch.stack([lgs[p] for p in range(1976, 2000)]).double(), -1)
                lr = torch.log_softmax(rf["tail"].double(), -1)
                kl = (lr.exp() * (lr - lp)).sum(-1)
                r["p2k_tail24"] = {"kl": round(float(kl.mean()), 5), "kl_max": round(float(kl.max()), 4),
                                   "top1": f"{int((lr.argmax(-1) == lp.argmax(-1)).sum())}/24",
                                   "last_top1": int(lp[-1].argmax())}
                out[name] = r
                print("traced", name, json.dumps(r), flush=True)
                res["traced"] = out
                save()
    finally:
        ttnn.close_device(dev)
        save()


if __name__ == "__main__":
    main()
