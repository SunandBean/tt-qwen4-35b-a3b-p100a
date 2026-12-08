"""QSA block selection on the card (fast.py _select_bisect) vs the reference rule (stable descending sort of the valid
block scores, top-k, lower index first on ties), on synthetic rows: random positives, rows with many exact zeros, dense
rows (valid <= k), ragged valid counts; nb = 2,048 and 8,192, k = 512. Also times bisect vs ttnn.topk.
  tools/card_run.sh python3 tools/qsa_sel_test.py"""
import json
import math
import sys
import time

import torch

sys.path.insert(0, "/work")


def main():
    import ttnn
    from tt_qwen4.fast import Qwen4Fast
    dev = ttnn.open_device(device_id=0, l1_small_size=32768)
    up = lambda t: ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    m = Qwen4Fast.__new__(Qwen4Fast)
    m.dev = dev
    m.ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                            fp32_dest_acc_en=True, packer_l1_acc=True)
    m.q_zcol = up(torch.zeros(1, 1, 32, 1))
    k, res = 512, {}
    try:
        for nb in (2048, 8192):
            g = torch.Generator().manual_seed(nb)
            P = torch.relu(torch.randn(32, nb, generator=g)) * 3
            cb = torch.randint(k + 1, nb + 1, (32,), generator=g)
            cb[0:4] = torch.tensor([100, 512, 513, nb])                       # dense rows and the edges
            P[4:12] = torch.relu(torch.randn(8, nb, generator=g) - 2.5)        # mostly exact zeros (< k positives)
            P[12:14] = 0.0                                                     # all zero
            P[14] = torch.round(P[14] * 4) / 4                                 # many equal non-zero values
            for r in range(32):
                P[r, cb[r]:] = -1.0
            want = torch.zeros(32, nb)
            for r in range(32):
                c = int(cb[r])
                idx = P[r, :c].sort(descending=True, stable=True).indices[:k]
                want[r, idx] = 1
            biota = up(torch.arange(nb, dtype=torch.float32).reshape(1, 1, 1, nb))
            ones = up(torch.ones(1, 1, nb, 1))
            Pd = up(P.reshape(1, 1, 32, nb))
            got = ttnn.to_torch(m._select_bisect(Pd, k, biota, ones)).float().reshape(32, nb)[:, :nb]
            valid = torch.arange(nb)[None] < cb[:, None]
            diff = ((got > 0.5) != (want > 0.5)) & valid
            rows = {r: int(diff[r].sum()) for r in range(32) if diff[r].any()}
            cnt = (got * valid).sum(1)
            ts = {}
            for name, fn in (("bisect", lambda: m._select_bisect(Pd, k, biota, ones)),
                             ("topk", lambda: ttnn.topk(Pd, k, dim=-1, largest=True, sorted=True))):
                fn()
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                for _ in range(5):
                    fn()
                ttnn.synchronize_device(dev)
                ts[name] = round((time.perf_counter() - t0) / 5 * 1000, 2)
            res[nb] = {"rows_differing": rows, "selected_min_max": [int(cnt.min()), int(cnt.max())], "ms": ts}
            print(nb, json.dumps(res[nb]), flush=True)
    finally:
        ttnn.close_device(dev)
        json.dump(res, open("/work/logs/qsa_sel_test.json", "w"))


if __name__ == "__main__":
    main()
