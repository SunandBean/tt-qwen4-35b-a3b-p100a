"""Step 7 track K prototype: one expert's matmuls on the card in the a15k format (q int -7..7 in native Bfp4_b tiles,
scale d and offset c per 32 along K, bf16), computed the staircase way: P[kt] = x_kt @ Q_kt (per-K-tile partials),
y = sum_kt d[kt] * P[kt] + S @ C (S[kt] = sum of x over K-tile kt). Compared with torch on the same numbers, and with
today's bfp4_b on the card, both vs the BF16 weights.
  tools/card_run.sh timeout 600 python -m tools.k_proto logs/k_expert.pt
"""
import json, sys
import torch
import ttnn
from ref.quant import a15k_parts, bfp

dev = ttnn.open_device(device_id=0, l1_small_size=32768)
g, u, d = torch.load(sys.argv[1])
mats = {"gate_up": torch.cat([g.T, u.T], 1).float(), "down": d.T.contiguous().float()}   # [K, N] card layout
TL = ttnn.TILE_LAYOUT
ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)
res = []
torch.manual_seed(1)
for name, W in mats.items():
    K, N = W.shape
    KT = K // 32
    q, dd, cc = a15k_parts(W)
    Wq = q * dd.repeat_interleave(32, 0) + cc.repeat_interleave(32, 0)           # torch emulation of a15k
    for T in (1, 4):
        x = torch.randn(T, K).bfloat16().float()
        y_ref = x.double() @ W.double()
        y_emu = x.double() @ Wq.double()
        # card, a15k
        xt = torch.zeros(KT, 32, 32); xt[:, :T, :] = x.reshape(T, KT, 32).permute(1, 0, 2)
        Qd = ttnn.from_torch(q.reshape(KT, 32, N), dtype=ttnn.bfloat4_b, layout=TL, device=dev)
        Xd = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=TL, device=dev)
        P = ttnn.matmul(Xd, Qd, dtype=ttnn.float32, compute_kernel_config=ck)                  # [KT, 32, N]
        Dd = ttnn.from_torch(dd.reshape(KT, 1, N), dtype=ttnn.bfloat16, layout=TL, device=dev)
        y1 = ttnn.sum(ttnn.multiply(P, Dd, dtype=ttnn.float32), dim=0)                       # [32, N]
        S = torch.zeros(32, KT); S[:T] = x.reshape(T, KT, 32).sum(-1)
        Sd = ttnn.from_torch(S, dtype=ttnn.float32, layout=TL, device=dev)
        Cd = ttnn.from_torch(cc, dtype=ttnn.bfloat16, layout=TL, device=dev)
        y2 = ttnn.matmul(Sd, Cd, dtype=ttnn.float32, compute_kernel_config=ck)
        y_card = (ttnn.to_torch(y1).reshape(-1, N)[:T] + ttnn.to_torch(y2)[:T]).double()
        # exactness of the int4 values in Bfp4_b
        q_back = ttnn.to_torch(Qd).float().reshape(K, N)
        # card, today's bfp4_b
        Wb = ttnn.from_torch(W.reshape(1, K, N), dtype=ttnn.bfloat4_b, layout=TL, device=dev)
        xb = torch.zeros(1, 32, K); xb[0, :T] = x
        yb = ttnn.to_torch(ttnn.matmul(ttnn.from_torch(xb, dtype=ttnn.bfloat16, layout=TL, device=dev), Wb,
                                       dtype=ttnn.float32, compute_kernel_config=ck)).reshape(32, N)[:T].double()
        rel = lambda a, b: float((a - b).norm() / b.norm())
        r = {"part": name, "T": T, "q_exact": bool(torch.equal(q_back, q)),
             "card_vs_emu": rel(y_card, y_emu), "emu_vs_bf16": rel(y_emu, y_ref),
             "a15k_card_vs_bf16": rel(y_card, y_ref), "bfp4_card_vs_bf16": rel(yb, y_ref),
             "bfp4_emu_vs_bf16": rel(x.double() @ bfp(W, 3).double(), y_ref)}
        print(json.dumps(r), flush=True); res.append(r)
json.dump(res, open("logs/k_proto.json", "w"))
ttnn.close_device(dev)
