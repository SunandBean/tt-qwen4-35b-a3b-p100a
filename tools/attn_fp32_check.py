"""Step 6: which QSA attention is closer to float32 at ~64k, gather (L) or ck (step 5)? On the 66,395-token needle
prompt (tools/needle_logits.py): read all but the last reader pass with the traced 23-row reader (gather default),
then run the last pass eagerly and, in each of the 10 attention layers, compute on the same inputs
  - the gathered attention output (what the pass uses),
  - the ck (masked, bucket-wide) output,
  - a host float64 attention over the same roped q, the same K / V cache rows and the same selected blocks + tail,
and report each one's error against float64 (rows = valid rows x 16 heads). Then the last pass again, eager, with
all layers on ck from the same state: the logit difference one pass makes (vs the KL 0.16 after the whole read).
  tools/card_run.sh python3 tools/attn_fp32_check.py
"""
import importlib.util
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, "/work")


def main():
    import ttnn
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.tok import Chat
    from tt_qwen4.weights import ConvertedSource, weights_dir
    spec = importlib.util.spec_from_file_location("nl", "/work/tools/needle_logits.py")
    nl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nl)
    chat = Chat()
    n, depth = 64000, 50
    key = str(10000 + (n * 7 + depth * 131) % 89999)
    q = "What is the secret passkey? Give the number first, then describe the notes above in about 150 words."
    ids = chat.ids([{"role": "user", "content": nl.haystack(n, depth, key) + "\n\n" + q}], effort="off")
    out = "/work/logs/attn_fp32_check.json"
    res = {"prompt_tokens": len(ids), "layers": {}}
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=2048 * 1024 * 1024)
    try:
        m = Qwen4Fast(dev, ConvertedSource(weights_dir()), T=4, max_ctx=131072, verbose=False)
        sib = m.sibling(23)
        assert sib.qsa_att == "gather", sib.qsa_att
        sib.warm()
        sib.capture(warm=False)
        P = 23
        last0 = (len(ids) - 1) // P * P
        t0 = time.time()
        m.reset()
        sib.pos, sib.tokens, sib.ple_state = 0, [], None
        for i in range(0, last0, P):
            sib.verify(ids[i:i + P])
            sib.commit(P)
        res["read_s"] = round(time.time() - t0, 1)
        ch = ids[last0:]
        nv = len(ch)
        res["last_pass"] = {"pos": sib.pos, "n_valid": nv}
        print("read", res["read_s"], "last pass at", sib.pos, nv, flush=True)

        orig_qsa, orig_g = sib._attn_qsa, sib._attn_gather
        cap = {}

        def gather_hook(L, qr, bm, vis, tail, k):
            cap.update(bm=ttnn.to_torch(bm).float()[0, 0], vis=ttnn.to_torch(vis).float()[0, 0, :, 0],
                       tail=ttnn.to_torch(tail).float()[0, 0, :, 0])
            return orig_g(L, qr, bm, vis, tail, k)

        def qsa_hook(L, qr, iq):
            c = sib.cfg
            NQ, NKV, D, G = c.n_head, c.n_kv, c.head_dim, c.compress
            o_g = orig_qsa(L, qr, iq)
            sib.qsa_att = "ck"
            o_c = orig_qsa(L, qr, iq)
            sib.qsa_att = "gather"
            T, rep = sib.T, NQ // NKV
            qh = ttnn.to_torch(qr).double().reshape(T, NQ, D)[:nv]
            og = ttnn.to_torch(o_g).double().reshape(T, NQ, D)[:nv]
            oc = ttnn.to_torch(o_c).double().reshape(T, NQ, D)[:nv]
            vis, tail, bm = cap["vis"], cap["tail"], cap["bm"]
            V0 = int(vis[nv - 1])
            K = ttnn.to_torch(sib.kc[L]).double().reshape(NKV, sib.S, D)[:, :V0]
            V = ttnn.to_torch(sib.vc[L]).double().reshape(NKV, sib.S, D)[:, :V0]
            ref = torch.zeros_like(og)
            j = torch.arange(V0)
            nsel = []
            for r in range(nv):
                blk = bm[r, : (V0 + G - 1) // G] > 0
                ok = (blk.repeat_interleave(G)[:V0] | (j >= tail[r])) & (j < vis[r])
                nsel.append(int(ok.sum()))
                for h in range(NQ):
                    kv = h // rep
                    s = (K[kv, ok] @ qh[r, h]) / math.sqrt(D)
                    ref[r, h] = torch.softmax(s, -1) @ V[kv, ok]

            def err(o):
                d = (o - ref).reshape(nv * NQ, D)
                rn = ref.reshape(nv * NQ, D).norm(dim=-1)
                rel = d.norm(dim=-1) / rn
                return {"rel_mean": float(rel.mean()), "rel_max": float(rel.max()), "abs_max": float(d.abs().max()),
                        "last_row_rel": float(rel.reshape(nv, NQ)[-1].mean())}
            res["layers"][str(L)] = {"gather": err(og), "ck": err(oc), "ck_vs_gather_rel": float(
                ((og - oc).reshape(-1, D).norm(dim=-1) / ref.reshape(-1, D).norm(dim=-1)).mean()),
                "keys_last_row": nsel[-1], "vis_last_row": V0}
            print("layer", L, json.dumps(res["layers"][str(L)]), flush=True)
            json.dump(res, open(out, "w"), indent=1)
            return o_g

        sib._attn_qsa, sib._attn_gather = qsa_hook, gather_hook
        pad = ch + [ch[-1]] * (P - nv)
        _, lg_g = sib.verify(pad, n_valid=nv, logits=True, observe=lambda L, R: None)
        sib._attn_qsa, sib._attn_gather = orig_qsa, orig_g
        sib.qsa_att = "ck"
        _, lg_c = sib.verify(pad, n_valid=nv, logits=True, observe=lambda L, R: None)
        sib.qsa_att = "gather"
        a, b = lg_g[nv - 1].double(), lg_c[nv - 1].double()
        la, lb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        res["last_pass_only"] = {"kl_ck_gather": float((lb.exp() * (lb - la)).sum()), "max_abs": float((a - b).abs().max()),
                                 "gather_top3": [[int(t), round(float(a[t]), 3)] for t in a.topk(3).indices],
                                 "ck_top3": [[int(t), round(float(b[t]), 3)] for t in b.topk(3).indices]}
        print("last_pass_only", json.dumps(res["last_pass_only"]), flush=True)
    finally:
        ttnn.close_device(dev)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
