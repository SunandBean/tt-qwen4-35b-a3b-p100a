"""Step 6 read-state probe, card side: read a needle prompt (tools/needle_logits.py's, e.g. the 66,395-token one)
with the traced 23-row reader (the engine's prompt path; Q4_QSA_ATT picks gather / ck), commit the last partial pass,
then save the card's state after the whole prompt for comparison with ref/gpu_ref.py --dump-state
(tools/state_cmp.py):
  attention layers: K / V cache rows [n_kv, N, 256] and raw indexer keys [N, 128] (bf16 as stored);
  GDN layers: the recurrent state S [32, 128, 128] (fp32) and the conv history rows (hist3, 32 rows, fp32).
  Q4_QSA_ATT=gather tools/card_run.sh python3 tools/state_dump.py --n 64000 --out /models/q4-p100a-eval/state_card_64000_gather.pt
"""
import argparse
import importlib.util
import os
import sys
import time

import torch

sys.path.insert(0, "/work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64000)
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ttnn
    from tt_qwen4.fast import Qwen4Fast
    from tt_qwen4.tok import Chat
    from tt_qwen4.weights import ConvertedSource, weights_dir
    spec = importlib.util.spec_from_file_location("nl", "/work/tools/needle_logits.py")
    nl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nl)
    key = str(10000 + (a.n * 7 + a.depth * 131) % 89999)
    q = "What is the secret passkey? Give the number first, then describe the notes above in about 150 words."
    ids = Chat().ids([{"role": "user", "content": nl.haystack(a.n, a.depth, key) + "\n\n" + q}], effort="off")
    N = len(ids)
    dev = ttnn.open_device(device_id=0, l1_small_size=32768, trace_region_size=2048 * 1024 * 1024)
    try:
        m = Qwen4Fast(dev, ConvertedSource(weights_dir()), T=4, max_ctx=a.ctx, verbose=False)
        sib = m.sibling(23)
        sib.warm()
        sib.capture(warm=False)
        P = 23
        t0 = time.time()
        m.reset()
        sib.pos, sib.tokens, sib.ple_state = 0, [], None
        full = (N // P) * P
        for i in range(0, full, P):
            sib.verify(ids[i:i + P])
            sib.commit(P)
        if full < N:
            ch = ids[full:]
            sib.verify(ch + [ch[-1]] * (P - len(ch)), n_valid=len(ch))
            sib.commit(len(ch))
        assert sib.pos == N, (sib.pos, N)
        read_s = time.time() - t0
        print(f"read {N} tokens in {read_s:.0f} s ({sib.qsa_att})", flush=True)
        c = sib.cfg
        st = {"n": a.n, "N": N, "ids": ids, "qsa_att": sib.qsa_att, "read_s": read_s, "attn": {}, "gdn": {}}
        for L in sib.attn_layers:
            st["attn"][L] = {
                "k": ttnn.to_torch(sib.kc[L]).reshape(c.n_kv, -1, c.head_dim)[:, :N].to(torch.bfloat16).clone(),
                "v": ttnn.to_torch(sib.vc[L]).reshape(c.n_kv, -1, c.head_dim)[:, :N].to(torch.bfloat16).clone(),
                "idx_k": ttnn.to_torch(sib.ik[L]).reshape(-1, c.idx_dim)[:N].to(torch.bfloat16).clone()}
        for L in sib.gdn_layers:
            st["gdn"][L] = {"S": ttnn.to_torch(sib.Sg[L]).float()[0].clone(),
                            "hist3": ttnn.to_torch(sib.hist3[L]).float()[0, 0].clone()}
        torch.save(st, a.out)
        print("saved", a.out, flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
