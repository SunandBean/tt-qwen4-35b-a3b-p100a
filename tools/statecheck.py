"""C3 check: chat gen 3, spec vs one-row-per-pass, reference gap 0.745.
1. Replays the logged spec run exactly (same adaptive-draft history: warm-up colors 8, colors 128, fib 128, then chat)
   with every verify pass recorded; prints the card logits of the reference's candidates at chat gen 3 in the spec run.
2. Feeds the same tokens one per pass (n_valid 1, MTP catch-up per cell) on the same T=4 model: the no-spec logits at
   gen 3 and a snapshot of the committed state at the same position.
3. Compares the two states component by component: GDN S / conv history per layer, PLE history, K / V / indexer key
   per attention layer and position, MTP K / V per cell, PLE token history; relative error per row / layer.
   A wrong row, an off-by-one or a stale slot shows as an O(1) error at single positions; precision as ~1e-2 spread.
  tools/card_run.sh python3 tools/statecheck.py
"""
import json
import sys

import torch

sys.path.insert(0, "/work")
CAND = [1083, 264, 2336, 494, 3177]           # reference #1 / #2 at chat gen 3, gen-0 tokens


def main():
    import ttnn
    from ref.weights import MTP_LAYER
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.spec import Spec, prompts
    from tt_qwen4.weights import ConvertedSource
    logged = [json.loads(x) for x in open("/work/logs/spec.json") if '"spec3"' in x][-1]["runs"]
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=512 * 1024 * 1024)
    out = {}
    try:
        m = Qwen4Fast(dev, ConvertedSource("/models/q4-p100a-w"), T=4, mtp=True, verbose=False)
        m.capture()
        T = m.T
        sp = Spec(m, 3)
        P = prompts()
        sp.generate(P["colors"], 8)
        for name in ("colors", "fib"):
            toks, _ = sp.generate(P[name], 128)
            print(name, "replay == logged:", toks == logged[name]["tokens"], flush=True)
        calls = []
        orig = m.verify

        def rec(tokens, logits=False, n_valid=None, observe=None):
            am, lg = orig(tokens, logits=True, n_valid=n_valid)
            calls.append({"pos": m.pos, "nv": n_valid or T, "win": list(tokens), "am": am,
                          "cand": lg[:, CAND].clone(), "top": [(lg[r].topk(2).indices.tolist(),
                                                               [round(v, 3) for v in lg[r].topk(2).values.tolist()])
                                                              for r in range(T)]})
            return (am, lg) if logits else am
        m.verify = rec
        ids = P["chat"]
        n = len(ids)
        toks, st = sp.generate(ids, 12)
        print("chat replay == logged[:12]:", toks == logged["chat"]["tokens"][:12], toks, flush=True)

        def at(q):                                   # the last verify row that computed position q (predicts q+1)
            for c in reversed(calls):
                if c["pos"] <= q < c["pos"] + T and q - c["pos"] < c["nv"]:
                    r = q - c["pos"]
                    return {"pos": c["pos"], "row": r, "nv": c["nv"], "win": c["win"], "top": c["top"][r],
                            "cand": dict(zip(CAND, [round(v, 3) for v in c["cand"][r].tolist()]))}
        out["spec_gen3"] = at(n + 2)
        out["spec_gen0"] = at(n - 1)
        print("spec gen 3:", json.dumps(out["spec_gen3"]), flush=True)
        pos_a, seq = m.pos, list(m.tokens)

        def snap():
            g = lambda t: ttnn.to_torch(t).float()
            s = {f"S{L}": g(m.Sg[L]) for L in m.gdn_layers}
            s.update({f"h3_{L}": g(m.hist3[L])[0, 0, :3] for L in m.gdn_layers})
            s["h9"] = g(m.hist9)[0, :, :9]
            for L in list(m.kc):
                s[f"k{L}"] = g(m.kc[L])[:, 0, :pos_a]
                s[f"v{L}"] = g(m.vc[L])[:, 0, :pos_a]
                s[f"i{L}"] = g(m.ik[L])[0, 0, :pos_a]
            return s
        SA = snap()
        ple_a = list(m.ple_state.tokens)
        # one row per pass over the same tokens
        m.verify = orig
        m.reset()
        calls.clear()
        m.verify = rec
        for q in range(pos_a):
            m.verify([seq[q]] * T, n_valid=1)
            m.commit(1)
            if q + 1 < pos_a:
                m.mtp_pass("main", [seq[q + 1]], q, head_rows=())
        out["nospec_gen3"] = at(n + 2)
        print("one-row gen 3:", json.dumps(out["nospec_gen3"]), flush=True)
        SB = snap()
        out["ple_tokens_equal"] = ple_a == list(m.ple_state.tokens)
        out["pos"] = [pos_a, m.pos]
        rows = {}
        for k in SA:
            a, b = SA[k], SB[k]
            if k[0] in "kvi" and k[1:].isdigit():
                L = int(k[1:])
                lim = pos_a - T - 1 if L == MTP_LAYER else pos_a   # MTP: the last round's cells still hold chained drafts
                a, b = a[..., :lim, :], b[..., :lim, :]
                d = (a - b).norm(dim=-1) / (b.norm(dim=-1) + 1e-6)          # per head / position
                d = d.reshape(-1, d.shape[-1]).max(0).values                # per position
                rows[k] = {"max": round(float(d.max()), 4), "argmax_pos": int(d.argmax()),
                           "median": round(float(d.median()), 4), "p_first": round(float(d[:n].max()), 4)}
            else:
                rows[k] = {"rel": round(float((a - b).norm() / (b.norm() + 1e-6)), 4)}
        out["state"] = rows
        worst = sorted(((v.get("max", v.get("rel")), k) for k, v in rows.items()), reverse=True)[:8]
        print("state pos", out["pos"], "ple tokens equal", out["ple_tokens_equal"], flush=True)
        print("worst components (rel err):", worst, flush=True)
        for k in [k for k in rows if k[0] in "kvi" and k[1:].isdigit()]:
            print(" ", k, rows[k], flush=True)
        print("gdn S rel:", {k: v["rel"] for k, v in rows.items() if k.startswith("S")}, flush=True)
        print("hist rel:", {k: v["rel"] for k, v in rows.items() if k.startswith("h")}, flush=True)
    finally:
        ttnn.close_device(dev)
    with open("/work/logs/statecheck.json", "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
