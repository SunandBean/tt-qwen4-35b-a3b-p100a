"""Step 7 track K: device-profiler breakdown of the expert programs (a15k vs bfp4): per program run, the kernel
duration of each RISC (BRISC = reader, NCRISC = writer, TRISC0/1/2 = unpack / math / pack), max and median over cores.
  tools/card_run.sh timeout 900 python -m tools.k_prof [--T 1]
"""
import argparse, csv, glob, json, os, statistics
os.environ["TT_METAL_DEVICE_PROFILER"] = "1"
os.environ["TT_METAL_PROFILER_DIR"] = os.environ.get("K_PROFDIR", "/work/logs/kprof2")
import torch
import ttnn
from tt_qwen4.kmoe import Moe, H, F, NE

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=1)
ap.add_argument("--modes", default="pp,kk")
a = ap.parse_args()
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
torch.manual_seed(0)
E, TL, T = NE + 1, ttnn.TILE_LAYOUT, a.T
up = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=TL, device=dev)
gu = up(torch.randint(-7, 8, (1, E, H, 2 * F)).float(), ttnn.bfloat4_b)
dn = up(torch.randint(-7, 8, (1, E, F, H)).float(), ttnn.bfloat4_b)
gu_dc = up(torch.rand(1, E, 128, 2 * F) * 0.003, ttnn.bfloat8_b)
dn_dc = up(torch.rand(1, E, 32, H) * 0.003, ttnn.bfloat8_b)
os.environ["Q4_MOE_DBG"] = "K_PROF"
m = Moe(dev, picks_T=T) if T <= 4 else Moe(dev, nc_a=64, nq=4, chunk=32, kc=16, picks_T=T)
torch.manual_seed(100 + T)
lg = torch.full((1, 1, 32, 288), -30.0)
for r in range(T):
    lg[0, 0, r, torch.randperm(NE)[:8]] = torch.randn(8)
lg[0, 0, :T, 256] = torch.randn(T)
ctl, nv = m.new_ctl(), m.new_nvalid()
m.route_rows(up(lg, ttnn.float32), ctl, nv)
xh = torch.zeros(1, 1, 32, H); xh[0, 0, :T] = torch.randn(T, H) * 0.1
x = up(xh, ttnn.bfloat16)
y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, H]), ttnn.float32, TL, dev, ttnn.DRAM_MEMORY_CONFIG)
order = []
for mode in a.modes.split(","):
    kw = dict(gu_dc=gu_dc if mode[0] == "k" else None, dn_dc=dn_dc if mode[1] == "k" else None)
    for rep in range(3):
        m.experts(x, gu, dn, ctl, y, **kw)
        order += [f"{mode}:A", f"{mode}:B"]
    ttnn.synchronize_device(dev)
ttnn.ReadDeviceProfiler(dev)
ttnn.close_device(dev)
import sys
sys.exit(0)
