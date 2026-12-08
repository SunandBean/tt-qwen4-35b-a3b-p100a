"""Step 7: is an a15k conversion complete? Every layer 0-40, group 0-16, part gate_up / down needs q and .dc in the
manifest and on disk (with the right precision). Prints missing items, exit 1 if any.
  python3 tools/a15k_check.py ~/models/q4-p100a-w-a15k [PLAN]"""
import json, os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
d = pathlib.Path(os.path.expanduser(sys.argv[1]))
plan = sys.argv[2] if len(sys.argv) > 2 else "a15k"
m = json.load(open(d / "manifest.json"))["files"]
from tt_qwen4.a15k import plan as mkplan
fmt = mkplan(plan)
bad = []
for L in range(41):
    for g in range(17):
        for kind in ("gate_up", "down"):
            f = f"experts/layers.{L}.{kind}.g{g:02d}.tensorbin"
            want = [f] + ([f.replace(".tensorbin", ".dc.tensorbin")] if fmt(L, kind) != "bfp4" else [])
            for x in want:
                if x not in m or not (d / x).exists() or (d / x).stat().st_size != m[x]["bytes"]:
                    bad.append(x)
            if f in m and m[f].get("block", 32 if fmt(L, kind) != "bfp4" else None) != {"a15k": 32, "a15k64": 64}.get(fmt(L, kind)):
                bad.append(f + " (block)")
            if f in m and m[f]["precision"] != ("a15k-q" if fmt(L, kind) != "bfp4" else "bfp4"):
                bad.append(f + " (precision " + m[f]["precision"] + ")")
card = sum(v.get("card_bytes", 0) for v in m.values())
print(f"{len(bad)} missing / wrong; manifest {len(m)} files; card weights {card / 2**30:.2f} GiB")
for b in bad[:20]:
    print(" ", b)
sys.exit(1 if bad else 0)
