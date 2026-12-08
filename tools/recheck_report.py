"""Tables for the PCC recheck (step 4 part A) from tt_qwen4/recheck.py outputs (host, numpy only).

  python3 tools/recheck_report.py [--tags base,hc,all]
Routing: the card's top-8 experts (from its fp32 router logits) vs the reference's top-8 at the same position and
layer; "gap" = reference logit of its 8th expert minus its 9th (the margin at the top-k cut).
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import torch

E = pathlib.Path.home() / "models/q4-p100a-eval"
K = 8


def topk_sets(lg):
    return np.argsort(-lg, -1, kind="stable")[..., :K]


def mismatch(card, ref):
    """[P, L] number of reference top-8 experts missing from the card's top-8."""
    a, b = topk_sets(card), topk_sets(ref)
    return K - (a[..., :, None] == b[..., None, :]).any(-1).sum(-1)


def gap(ref):
    s = -np.sort(-ref, -1)
    return s[..., K - 1] - s[..., K]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="base,hc,all")
    ap.add_argument("--seqs", default="colors,fib,chat,prose")
    a = ap.parse_args()
    for name in a.seqs.split(","):
        ref = torch.load(E / f"trace/router_{name}.pt").numpy()            # [P, L, n_exp]
        g = gap(ref)
        old = E / f"conv/residuals_{name}.pt"
        if old.exists():
            r_new, r_old = torch.load(E / f"trace/residuals_{name}.pt"), torch.load(old)
            d = float(((r_new - r_old).norm(dim=-1) / r_old.norm(dim=-1)).max())
            print(f"[{name}] trace (prefill) vs stored step-by-step reference residuals: max rel err {d:.1e}")
        print(f"[{name}] P={ref.shape[0]}; reference gap at the cut: median {np.median(g):.3f}, "
              f"<0.01: {(g < 0.01).mean():.1%}, <0.05: {(g < 0.05).mean():.1%}")
        for tag in a.tags.split(","):
            for mode in ("isolated", "chained", "inj17"):
                f = E / f"card4/{tag}_{mode}_{name}.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                pc, lay, mm = z["pcc"], z["pcc_layer"], mismatch(z["router"], ref)
                lo = int(lay.argmin())
                print(f"  {tag:4s} {mode:8s} layer PCC min {lay.min():.5f} (L{lo}), L<=16 min {lay[:17].min():.5f}, "
                      f"worst position {pc.min():.4f}; routing: {(mm > 0).mean():.2%} of (pos, layer) differ, "
                      f"{mm.sum()} experts swapped")
                if mm.any():
                    print(f"      gap where routing differs: median {np.median(g[mm > 0]):.4f}, "
                          f"max {g[mm > 0].max():.4f}  (all: median {np.median(g):.3f})")
                # dips: positions where this layer's PCC falls below 0.999 in the isolated run
                if mode == "isolated":
                    prev = np.concatenate([np.ones((pc.shape[0], 1)), pc[:, :-1]], 1)
                    dip = (pc < 0.999) & (pc < prev - 0.0005)
                    if dip.any():
                        print(f"      isolated dips (<0.999 and below the layer before): {int(dip.sum())}, "
                              f"with a routing difference at that layer: {int((dip & (mm > 0)).sum())}, "
                              f"their median gap {np.median(g[dip]):.4f}")
                        for t, L in sorted(zip(*np.nonzero(dip)), key=lambda x: pc[x])[:6]:
                            print(f"        pos {t:3d} L{L:2d} pcc {pc[t, L]:.4f} swapped {mm[t, L]} gap {g[t, L]:.4f}")
                if mode == "chained":
                    first = [int(np.argmax(r > 0)) if r.any() else -1 for r in mm]
                    hit = [x for x in first if x >= 0]
                    print(f"      layer of the first routing difference per position: "
                          f"median {np.median(hit) if hit else -1}, none in {first.count(-1)}/{len(first)}; "
                          f"swaps per layer group 0-9/10-19/20-29/30-39: "
                          f"{[int(mm[:, i:i + 10].sum()) for i in (0, 10, 20, 30)]}")


if __name__ == "__main__":
    main()
