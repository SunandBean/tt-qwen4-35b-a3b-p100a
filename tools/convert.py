"""Convert Qwen/Qwen4-35B-A3B (BF16 safetensors) to the p100a card + host layout, streaming one tensor at a time.

    # card tensors need ttnn (host-side packing only, no card): run in the tt-metal 58648d4 image
    docker run ... python tools/convert.py --out /models/q4-p100a-w --parts small,dense,experts
    # the n-gram table is numpy only: host venv
    .venv/bin/python tools/convert.py --out ~/models/q4-p100a-w --parts ngram --ngram-format int4

Precisions (round to nearest, ttnn's own packing):
  experts   routed + shared, BFP4 (bfloat4_b) tiles. Routed: per layer 16 groups of 16 experts,
            gate_up [1,16,2048,1024] (columns gate | up) and down [1,16,512,2048]; shared: [1,1,2048,1024], [1,1,512,2048]
  dense     every other projection + LM head + HC low-rank mixers + PLE key/value, BFP8 (bfloat8_b) tiles, stored
            transposed [in, out] (the card matmul layout)
  small     norms, conv kernels, A_log, dt_bias, router, shared-expert gate, HC inject / norm weights: BF16 safetensors
            `small.safetensors`; the token embedding `embed.safetensors` (BF16, host-side lookup)
  ngram     the PLE n-gram table as one host file ngram.<fmt>.q4ng (not *.bin: tt-model staging drops those) of fixed-size row records (tt_qwen4/ngram.py), mmap'd at run time
Everything lands in --out with `manifest.json` (per file: kind, precision, shape, bytes, card bytes, sha256).
MTP: `mtp.layers.0.*` as layer 40 (`--layers 40`), its BF16 smalls in mtp_small.safetensors. Vision is skipped. Re-running skips files already in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from ref.weights import TEXT, Weights   # noqa: E402
from tt_qwen4.layout import GROUP, classify, is_mtp, to_virtual   # noqa: E402

BFP_BYTES = {"bfp8": 1088 / 1024, "bfp4": 576 / 1024}


def _mock_cluster():
    """ttnn's host-side BFP packing wants a cluster description; without a card use tt-metal's P100 descriptor
    (as tt-qwen3.6-35b-a3b-p100a/tools/convert_bfp8.py)."""
    if os.path.exists("/dev/tenstorrent") or os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        return
    rel = "tt_metal/third_party/tt-cluster-descriptors/blackhole/p100_cluster_desc/p100_cluster_desc.yaml"
    for root in (os.environ.get("TT_METAL_HOME", ""), "/tt-metal", "/opt/tt-metal"):
        if root and os.path.exists(os.path.join(root, rel)):
            os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = os.path.join(root, rel)
            return


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ what goes where: tt_qwen4/layout.py


def text_names(W: Weights) -> list[str]:
    out = []
    for k in W.where:
        if k.startswith(TEXT):
            out.append(k[len(TEXT):])
        elif k == "lm_head.weight":
            out.append(k)
        elif k.startswith("mtp."):
            out.append(to_virtual(k))                                 # MTP block: layers.40.* / mtp.*
    return sorted(out)


class Manifest:
    def __init__(self, out: pathlib.Path, revision: str):
        self.path = out / "manifest.json"
        self.m = json.load(open(self.path)) if self.path.exists() else {"revision": revision, "files": {}}

    def has(self, f: str, out: pathlib.Path) -> bool:
        return f in self.m["files"] and (out / f).exists()

    def add(self, f: str, out: pathlib.Path, **meta):
        """record one file; re-reads the manifest under a lock so concurrent converter processes (container +
        host n-gram) do not overwrite each other's entries (they did once)."""
        import fcntl
        meta["bytes"] = (out / f).stat().st_size
        meta["sha256"] = sha256(out / f)
        with open(self.path.with_suffix(".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if self.path.exists():
                self.m = json.load(open(self.path))
            self.m["files"][f] = meta
            tmp = self.path.with_suffix(".part")
            tmp.write_text(json.dumps(self.m, indent=1))
            os.replace(tmp, self.path)

    def adopt(self, f: str, out: pathlib.Path, **meta) -> bool:
        """a complete file from an earlier run (written atomically) that the manifest lacks: record it, no rework."""
        if f in self.m["files"] or not (out / f).exists():
            return False
        self.add(f, out, **meta)
        return True


def dump_tile(ttnn, x: torch.Tensor, dst: pathlib.Path, prec: str):
    dt = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[prec]
    t = ttnn.from_torch(x.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT)
    tmp = dst.with_name(dst.name.replace(".tensorbin", ".part.tensorbin"))
    ttnn.dump_tensor(str(tmp), t)
    os.replace(tmp, dst)


# ------------------------------------------------------------------ parts
def conv_small(W, out, man, names):
    from safetensors.torch import save_file
    for fname, sel, mtp in (("small.safetensors", "small", False), ("embed.safetensors", "embed", False),
                            ("mtp_small.safetensors", "small", True)):
        if man.has(fname, out):
            continue
        sel_names = [n for n in names if classify(n) == sel and is_mtp(n) == mtp]
        if man.adopt(fname, out, kind=sel, precision="bf16", tensors=len(sel_names), card_bytes=0):
            continue
        d = {}
        for n in sel_names:
            d[n] = torch.from_numpy(W.bf16(n).copy()).view(torch.bfloat16)
        save_file(d, str(out / (fname + ".part")))
        os.replace(out / (fname + ".part"), out / fname)
        man.add(fname, out, kind=sel, precision="bf16", tensors=len(d), card_bytes=0)
        print(f"{fname}: {len(d)} tensors", flush=True)


def conv_dense(ttnn, W, out, man, names, layers):
    t0 = time.time()
    for n in names:
        if classify(n) != "dense" or not _in_layers(n, layers):
            continue
        f = f"dense/{n}.tensorbin"
        if man.has(f, out):
            continue
        o, i = W.shape(n)
        if man.adopt(f, out, kind="dense", name=n, precision="bfp8", shape=[1, 1, i, o],
                     card_bytes=int(i * o * BFP_BYTES["bfp8"])):
            continue
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        w = W.t(n)                                                    # [out, in]
        x = w.T.reshape(1, 1, w.shape[1], w.shape[0])
        dump_tile(ttnn, x, out / f, "bfp8")
        man.add(f, out, kind="dense", name=n, precision="bfp8", shape=list(x.shape),
                card_bytes=int(x.numel() * BFP_BYTES["bfp8"]))
        print(f"{f} {list(x.shape)} {time.time() - t0:.0f} s", flush=True)


def conv_experts(ttnn, W, out, man, layers, expert_format="bfp4"):
    from tt_qwen4 import a15k
    fmt_of = a15k.plan(expert_format)
    if os.environ.get("Q4_CONV_THREADS"):                             # several converter processes side by side
        torch.set_num_threads(int(os.environ["Q4_CONV_THREADS"]))
    E = W.cfg["num_experts"]
    t0 = time.time()
    for L in layers:
        for g in range(E // GROUP + 1):
            for kind in ("gate_up", "down"):
                f = f"experts/layers.{L}.{kind}.g{g:02d}.tensorbin"
                fm = fmt_of(L, kind)
                if fm != "bfp4":
                    fdc = f.replace(".tensorbin", ".dc.tensorbin")
                    if man.has(f, out) and man.has(fdc, out):
                        continue
                elif man.has(f, out):
                    continue
                H, F = W.cfg["hidden_size"], W.cfg["moe_intermediate_size"]
                shp = [1, GROUP if g < E // GROUP else 1] + ([H, 2 * F] if kind == "gate_up" else [F, H])
                if fm == "bfp4" and man.adopt(f, out, kind="experts", layer=L, group=g, part=kind, precision="bfp4",
                                              shape=shp, card_bytes=int(np.prod(shp) * BFP_BYTES["bfp4"])):
                    continue
                (out / f).parent.mkdir(parents=True, exist_ok=True)
                if g < E // GROUP:
                    mats = []
                    for e in range(GROUP * g, GROUP * g + GROUP):
                        gt, ut, dt = W.expert(L, e)                  # [F,H], [F,H], [H,F]
                        mats.append(torch.cat([gt, ut], 0).T if kind == "gate_up" else dt.T)
                    x = torch.stack(mats)[None]
                else:                                                 # g = 16: the shared expert
                    sh = f"layers.{L}.mlp.shared_expert."
                    if kind == "gate_up":
                        x = torch.cat([W.t(sh + "gate_proj.weight"), W.t(sh + "up_proj.weight")], 0).T[None, None]
                    else:
                        x = W.t(sh + "down_proj.weight").T[None, None]
                if fm != "bfp4":                     # step 7: int4 q (Bfp4_b, exact) + d / c (Bfp8_b), tt_qwen4/a15k.py
                    held = lambda t: ttnn.to_torch(ttnn.from_torch(t.contiguous(), dtype=ttnn.bfloat8_b,
                                                                   layout=ttnn.TILE_LAYOUT)).float()
                    q, dc = a15k.quantize(x.float(), held, a15k.BLOCK[fm])
                    dump_tile(ttnn, q, out / f, "bfp4")
                    dump_tile(ttnn, dc, out / fdc, "bfp8")
                    man.add(f, out, kind="experts", layer=L, group=g, part=kind, precision="a15k-q", block=a15k.BLOCK[fm],
                            shape=list(q.shape), card_bytes=int(q.numel() * BFP_BYTES["bfp4"]))
                    man.add(fdc, out, kind="experts", layer=L, group=g, part=kind, precision="a15k-dc", block=a15k.BLOCK[fm],
                            shape=list(dc.shape), card_bytes=int(dc.numel() * BFP_BYTES["bfp8"]))
                    continue
                dump_tile(ttnn, x, out / f, "bfp4")
                man.add(f, out, kind="experts", layer=L, group=g, part=kind, precision="bfp4", shape=list(x.shape),
                        card_bytes=int(x.numel() * BFP_BYTES["bfp4"]))
        print(f"experts layer {L}: {time.time() - t0:.0f} s", flush=True)


def conv_ngram(W, out, man, fmt):
    from tt_qwen4.ngram import FORMATS, SUFFIX, encode
    if man.has(f"ngram.{fmt}.bin", out):                              # an older conversion (pre-rename name)
        return
    f = f"ngram.{fmt}.{SUFFIX}"
    if man.has(f, out):
        return
    if (out / f).exists():
        n = (out / f).stat().st_size // FORMATS[fmt]
        man.adopt(f, out, kind="ngram", precision=fmt, shape=[n, 128], record_bytes=FORMATS[fmt], card_bytes=0)
        return
    parts = W.ngram_parts
    t0 = time.time()
    rows = 0
    with open(out / (f + ".part"), "wb") as fh:
        for i in range(parts):
            x = W.numpy(W.ngram_name(i))                              # [1250028, 128] fp32, ~640 MB
            for a in range(0, len(x), 1 << 18):
                fh.write(encode(x[a: a + (1 << 18)], fmt).tobytes())
            rows += len(x)
            del x
            if i % 16 == 15:
                print(f"ngram {fmt}: shard {i + 1}/{parts} {time.time() - t0:.0f} s", flush=True)
    os.replace(out / (f + ".part"), out / f)
    man.add(f, out, kind="ngram", precision=fmt, shape=[rows, 128], record_bytes=FORMATS[fmt], card_bytes=0)


def _in_layers(n: str, layers) -> bool:
    m = re.match(r"layers\.(\d+)\.", n)
    return m is None or int(m.group(1)) in layers


def report(man: Manifest):
    tot = {}
    for meta in man.m["files"].values():
        k = meta["kind"]
        tot.setdefault(k, [0, 0])
        tot[k][0] += meta["bytes"]
        tot[k][1] += meta.get("card_bytes", 0)
    card = sum(v[1] for v in tot.values())
    for k, (b, c) in sorted(tot.items()):
        print(f"{k:8s} disk {b / 2**30:7.2f} GiB   card {c / 2**30:6.2f} GiB")
    print(f"card weights total {card / 2**30:.2f} GiB of 27.76 GiB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--bf16", default=None, help="BF16 checkpoint dir (default ~/models/Qwen4-35B-A3B or Q4_BF16_DIR)")
    ap.add_argument("--parts", default="small,dense,experts")
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--ngram-format", default="int4")
    ap.add_argument("--revision", default=None, help="checkpoint revision for the manifest (default: from the HF "
                    "download metadata of --bf16)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--expert-format", default="a15k64", help="expert plan (tt_qwen4/a15k.py): a15k64 (shipped: BFP4 "
                    "integers + BFP8 scale/offset per 64 inputs) | bfp4 (step 6) | a15k | e.g. gate_up=a15k,down:20-39=a15k")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W = Weights(a.bf16) if a.bf16 else Weights()
    meta = W.root / ".cache/huggingface/download/config.json.metadata"
    rev = a.revision or (meta.read_text().split()[0] if meta.exists() else "unknown")
    man = Manifest(out, rev)
    import shutil
    for f in ("config.json", "tiktoken.model", "tokenizer_config.json"):   # tt_qwen4/tok.py reads the last two here
        if (W.root / f).exists():
            shutil.copy(W.root / f, out / f)
    lo, _, hi = a.layers.partition("-")
    lo, hi = int(lo), int(hi or lo)
    layers = list(range(lo, hi + 1)) if lo <= hi else list(range(lo, hi - 1, -1))   # "hi-lo": descending
    parts = set(a.parts.split(",")) - {""}
    names = text_names(W)
    ttnn = None
    if parts & {"dense", "experts"}:
        _mock_cluster()
        import ttnn
    if "small" in parts:
        conv_small(W, out, man, names)
    if "dense" in parts:
        conv_dense(ttnn, W, out, man, names, layers)
    if "experts" in parts:
        conv_experts(ttnn, W, out, man, layers, a.expert_format)
    if "ngram" in parts:
        for fmt in a.ngram_format.split(","):
            conv_ngram(W, out, man, fmt)
    report(man)


if __name__ == "__main__":
    main()
