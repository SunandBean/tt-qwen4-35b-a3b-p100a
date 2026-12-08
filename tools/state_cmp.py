"""Step 6 read-state probe: the card's state after a long prompt (tools/state_dump.py) against the float32 GPU
reference's (ref/gpu_ref.py --dump-state DIR), per layer:
  attention layers: relative error of K, V and the raw indexer keys per position (norm over heads x dims), mean per
    position bin, next to the bf16 storage floor (the reference rounded to bf16);
  GDN layers: relative (Frobenius) error of the recurrent state S, and of the conv history.
  .venv/bin/python -I tools/state_cmp.py CARD.pt REFDIR [--bins 8] [--out logs/state_cmp.json]
"""
import argparse
import json
import pathlib

import torch


def rel_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a, b [N, ...]: per-row ||a - b|| / ||b||"""
    a, b = a.reshape(a.shape[0], -1).double(), b.reshape(b.shape[0], -1).double()
    return (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("card")
    ap.add_argument("refdir")
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    C = torch.load(a.card, weights_only=False)
    N = C["N"]
    edges = [0, 2048] + [round(N * (i + 1) / a.bins) for i in range(a.bins)]
    edges = sorted(set(e for e in edges if e <= N))
    res = {"card": a.card, "ref": a.refdir, "N": N, "qsa_att": C.get("qsa_att"), "bins": edges, "attn": {}, "gdn": {}}
    for L in sorted(C["attn"]):
        f = pathlib.Path(a.refdir) / f"layer{L:02d}.pt"
        if not f.exists():
            continue
        R = torch.load(f, weights_only=False)
        row = {}
        for name in ("k", "v", "idx_k"):
            card = C["attn"][L][name].float()
            ref = R[name][:N].float()
            if name != "idx_k":
                card = card.permute(1, 0, 2)                     # [N, n_kv, D] like the reference
            e = rel_rows(card, ref)
            floor = rel_rows(ref.to(torch.bfloat16).float(), ref)
            row[name] = {"bins": [round(float(e[s:t].mean()), 5) for s, t in zip(edges[:-1], edges[1:])],
                         "last64": round(float(e[-64:].mean()), 5), "floor": round(float(floor.mean()), 5)}
        res["attn"][L] = row
        print(f"L{L:02d} " + "  ".join(f"{n} {r['bins']} last64 {r['last64']} floor {r['floor']}"
                                       for n, r in row.items()), flush=True)
    for L in sorted(C["gdn"]):
        f = pathlib.Path(a.refdir) / f"layer{L:02d}.pt"
        if not f.exists():
            continue
        R = torch.load(f, weights_only=False)
        S, Sr = C["gdn"][L]["S"].double(), R["S"].double()
        e = float((S - Sr).norm() / Sr.norm())
        eT = float((S.transpose(-1, -2) - Sr).norm() / Sr.norm())
        per_head = ((S - Sr).flatten(1).norm(dim=-1) / Sr.flatten(1).norm(dim=-1)) if e <= eT else \
            ((S.transpose(-1, -2) - Sr).flatten(1).norm(dim=-1) / Sr.flatten(1).norm(dim=-1))
        h3, cr = C["gdn"][L]["hist3"].double(), R["conv"].double()        # ref conv [3, QKV], oldest first
        ce = min(float((h3[:3] - cr).norm() / cr.norm()), float((h3[:3].flip(0) - cr).norm() / cr.norm()))
        res["gdn"][L] = {"S_rel": round(min(e, eT), 5), "S_transposed": eT < e, "S_head_max": round(float(per_head.max()), 5),
                         "conv_rel": round(ce, 5)}
        print(f"L{L:02d} GDN {json.dumps(res['gdn'][L])}", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
