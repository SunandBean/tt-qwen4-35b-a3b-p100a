"""Float32 reference on the GPU, layer by layer over the whole prompt (step 6, the read-state probe).

ref/model.py's Reference, unchanged formulas, on cuda with TF32 off. Instead of every layer per chunk of tokens
(the CPU reference), it runs one layer over all tokens (chunks carry that layer's state), so only one layer's weights
are on the GPU; the residual R of every token stays there ([N, 4 * 2048] fp32: 2.2 GB at 66k, 4.1 GB at 125k).
Three things are re-written for speed, same rule:
  - QSA selection: all rows of a chunk at once; per row the top `budget` complete blocks by a stable descending sort
    (equal scores: lower index), blocks past the row's complete count at -inf; dense while they all fit;
  - attention: scores for 64 rows at a time over the visible keys, masked softmax as in Reference.attn;
  - MoE: tokens grouped per routed expert (index_add), same weights and gating.
Sources: the converted weights through tools/dump_conv.py's dequantized tiles (DeqSource; small tensors, embedding and
n-gram table from the converted files) or the BF16 checkpoint ("bf16", ref/weights.py).

  .venv-gpu/bin/python -m ref.gpu_ref --n 2000 --out ~/models/q4-p100a-eval/gpu_conv_2000.pt [--source bf16]
     [--dump-state DIR --dump-layers 3,7,19,39]
Saves {source, n, ids, gpu_tokens, logits [K, V]} like ref/needle_ref.py: logits[k] predicts gpu_tokens[k]
(k = 0: the first answer token). Without a GPU reference for that length (e.g. 120000) K = 1 and gpu_tokens = [].
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import re
import time

import torch
import torch.nn.functional as F

from .model import AttnState, Reference, State, norm1p, rope

ROOT = pathlib.Path(__file__).resolve().parent.parent
_SH = re.compile(r"layers\.(\d+)\.mlp\.shared_expert\.(gate|up|down)_proj\.weight")


# ------------------------------------------------------------------ converted weights without ttnn
class _DeqGroups:
    def __init__(self, deq: pathlib.Path):
        self.deq, self.L, self.d = deq, None, {}

    def get(self, L, kind, g) -> torch.Tensor:
        if L != self.L:
            self.L, self.d = L, {}
        if (kind, g) not in self.d:
            self.d[(kind, g)] = torch.load(self.deq / f"experts/layers.{L}.{kind}.g{g:02d}.tensorbin.pt").float()
        return self.d[(kind, g)]


def deq_source(root: str, deq: str):
    from tt_qwen4.weights import ConvertedSource

    class DeqSource(ConvertedSource):
        def __init__(self):
            super().__init__(root)
            self.deq = pathlib.Path(deq)
            self._gc = _DeqGroups(self.deq)

        def t(self, name):
            if _SH.fullmatch(name) or name in self.small.keys() or \
                    (self.mtp_small is not None and name in self.mtp_small.keys()):
                return super().t(name)
            x = torch.load(self.deq / f"dense/{name}.tensorbin.pt").float()
            return x.reshape(x.shape[-2], x.shape[-1]).T.contiguous()

        def group(self, L, kind, g):
            return torch.load(self.deq / f"experts/layers.{L}.{kind}.g{g:02d}.tensorbin.pt")

    return DeqSource()


# ------------------------------------------------------------------ the GPU reference
class GPURef(Reference):
    def __init__(self, W, sub: int = 64):
        super().__init__(W, threads=8)
        self.sub = sub
        self.cache: dict = {}
        self.ex = None
        self.perturb = 0.0
        self.plan = []                                   # [(part, lo, hi, fmt)]: later rules win; default "conv"
        self.W2 = None                                   # the BF16 checkpoint, for parts the plan re-quantizes

    # ---- step 7: per-(layer, part) weight formats (parts: gate_up, down, shared, dense, head)
    def set_plan(self, spec: str):
        """spec "gate_up:0-19=bf16,down=bfp8,shared=bf16": part[:lo-hi]=fmt, formats in ref/quant.py FORMATS."""
        from .quant import FORMATS
        self.plan = []
        for item in filter(None, spec.split(",")):
            lhs, fmt = item.split("=")
            part, _, rng = lhs.partition(":")
            lo, hi = (int(x) for x in rng.split("-")) if rng else (0, 10 ** 6)
            assert fmt in FORMATS or fmt == "conv", fmt
            self.plan.append((part, lo, hi, fmt))
        if self.plan and self.W2 is None:
            from .weights import Weights
            self.W2 = Weights()

    def fmt(self, L: int, part: str) -> str:
        f = "conv"
        for p, lo, hi, fm in self.plan:
            if p == part and lo <= L <= hi:
                f = fm
        return f

    def _requant(self, mat: torch.Tensor, fmt: str) -> torch.Tensor:
        """mat in checkpoint layout [out, in] -> the format applied in the stored (card) layout [in, out]."""
        from .quant import FORMATS
        return FORMATS[fmt](mat.T.contiguous().cuda()).T.contiguous()

    def t(self, name: str) -> torch.Tensor:
        if name not in self.cache:
            part, L = None, -1
            m = _SH.fullmatch(name)
            if m:
                part, L = "shared", int(m.group(1))
            elif name == "lm_head.weight":
                part = "head"
            elif name.startswith("layers.") and hasattr(self.W, "deq") and \
                    (self.W.deq / f"dense/{name}.tensorbin.pt").exists():
                part, L = "dense", int(name.split(".")[1])
            f = self.fmt(L, part) if part else "conv"
            with torch.device("cpu"):                    # weight sources build CPU tensors
                x = self.W.t(name).float() if f == "conv" else self.W2.t(name).float()
            x = x.cuda()
            if f != "conv":
                x = self._requant(x, f)
            self.cache[name] = x
        return self.cache[name]

    def begin_layer(self, L: int):
        self.cache = {k: v for k, v in self.cache.items() if not k.startswith("layers.")}
        self.ex = None
        torch.cuda.empty_cache()
        with torch.device("cpu"):
            self._load_experts(L)

    def _load_experts(self, L: int):
        c = self.cfg
        if hasattr(self.W, "group"):                     # converted: 16 groups of 16 routed experts, bf16 (exact)
            G = 16
            gu = [self.W.group(L, "gate_up", g)[0].cuda() for g in range(c.n_exp // G)]      # [16, H, 2F]
            dn = [self.W.group(L, "down", g)[0].cuda() for g in range(c.n_exp // G)]         # [16, F, H]
            self.ex = (torch.cat(gu), torch.cat(dn))
            fg, fd = self.fmt(L, "gate_up"), self.fmt(L, "down")
            if fg != "conv" or fd != "conv":
                from .quant import FORMATS
                jobs = {e: self.pool.submit(self.W2.expert, L, e) for e in range(c.n_exp)}
                gu, dn = self.ex
                if fg != "conv" and not FORMATS[fg].bf16_exact:
                    gu = gu.float()
                if fd != "conv" and not FORMATS[fd].bf16_exact:
                    dn = dn.float()
                for e in range(c.n_exp):
                    g, u, d = jobs[e].result()
                    if fg != "conv":
                        gu[e] = FORMATS[fg](torch.cat([g.T, u.T], 1).cuda()).to(gu.dtype)
                    if fd != "conv":
                        dn[e] = FORMATS[fd](d.T.contiguous().cuda()).to(dn.dtype)
                self.ex = (gu, dn)
        else:                                            # BF16 checkpoint: (g, u, d) = ([F, H], [F, H], [H, F])
            win, wout = [], []
            for e, (g, u, d) in self.experts(L, range(c.n_exp)).items():
                win.append(torch.cat([g.T, u.T], 1).to(torch.bfloat16))
                wout.append(d.T.contiguous().to(torch.bfloat16))
            self.ex = (torch.stack(win).cuda(), torch.stack(wout).cuda())

    def ngram_embed(self, ids):
        with torch.device("cpu"):
            x = super().ngram_embed(ids).float()
        return x.cuda()

    # ---- GDN: Reference.gdn, the per-token recurrence replayed as CUDA graphs of 64 steps (same ops, same order)
    def gdn(self, L: int, x: torch.Tensor, st):
        from .model import GDNState, l2n, rms
        c = self.cfg
        p = f"layers.{L}.linear_attn."
        nk, nv, dk, dv = c.lin_nk, c.lin_nv, c.lin_dk, c.lin_dv
        Tn = x.shape[0]
        qkv = x @ self.t(p + "in_proj_qkv.weight").T
        hist = torch.zeros(c.conv_k - 1, qkv.shape[1]) if st is None else st.conv
        full = torch.cat([hist, qkv], 0)
        w = self.t(p + "conv1d.weight")[:, 0, :]
        conv = F.silu(sum(full[k: k + Tn] * w[:, k] for k in range(c.conv_k)))
        q = conv[:, : nk * dk].view(Tn, nk, dk)
        k = conv[:, nk * dk: 2 * nk * dk].view(Tn, nk, dk)
        v = conv[:, 2 * nk * dk:].view(Tn, nv, dv)
        rep = nv // nk
        q = l2n(q).repeat_interleave(rep, 1) / math.sqrt(dk)
        k = l2n(k).repeat_interleave(rep, 1)
        beta = torch.sigmoid(x @ self.t(p + "in_proj_b.weight").T)
        a = x @ self.t(p + "in_proj_a.weight").T
        g = -self.t(p + "A_log").exp() * F.softplus(a + self.t(p + "dt_bias"))
        decay = g.exp()
        S = torch.zeros(nv, dk, dv) if st is None else st.S.clone()
        out = torch.empty(Tn, nv, dv)
        B = 64
        nfull = Tn // B * B
        if nfull:
            gr = self._gdn_graph(nv, dk, dv, B)
            gr["S"].copy_(S)
            for t0 in range(0, nfull, B):
                for name, src in (("q", q), ("k", k), ("v", v), ("beta", beta), ("dec", decay)):
                    gr[name].copy_(src[t0: t0 + B])
                gr["g"].replay()
                out[t0: t0 + B] = gr["out"]
            S = gr["S"].clone()
        for t in range(nfull, Tn):
            S = S * decay[t][:, None, None]
            mem = torch.einsum("hk,hkv->hv", k[t], S)
            delta = (v[t] - mem) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            out[t] = torch.einsum("hk,hkv->hv", q[t], S)
        z = (x @ self.t(p + "in_proj_z.weight").T).view(Tn, nv, dv)
        y = rms(out, c.eps) * self.t(p + "norm.weight") * torch.sigmoid(z)
        y = y.reshape(Tn, nv * dv) @ self.t(p + "out_proj.weight").T
        return y, GDNState(conv=full[-(c.conv_k - 1):].clone(), S=S)

    def _gdn_graph(self, nv, dk, dv, B):
        if getattr(self, "_gg", None) is not None:
            return self._gg
        gr = {"q": torch.zeros(B, nv, dk), "k": torch.zeros(B, nv, dk), "v": torch.zeros(B, nv, dv),
              "beta": torch.zeros(B, nv), "dec": torch.zeros(B, nv), "S": torch.zeros(nv, dk, dv),
              "out": torch.zeros(B, nv, dv)}

        def block():
            S = gr["S"]
            for t in range(B):
                S = S * gr["dec"][t][:, None, None]
                mem = torch.einsum("hk,hkv->hv", gr["k"][t], S)
                delta = (gr["v"][t] - mem) * gr["beta"][t][:, None]
                S = S + gr["k"][t][:, :, None] * delta[:, None, :]
                gr["out"][t] = torch.einsum("hk,hkv->hv", gr["q"][t], S)
            gr["S"].copy_(S)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            S0 = gr["S"].clone()
            block()
            gr["S"].copy_(S0)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            block()
        gr["g"] = g
        self._gg = gr
        return gr

    # ---- MoE, grouped per expert
    def moe(self, L: int, x: torch.Tensor):
        c = self.cfg
        p = f"layers.{L}.mlp."
        logits = x @ self.t(p + "gate.weight").T
        wts, ids = torch.softmax(logits, -1).topk(c.top_k, -1)
        wts = wts / wts.sum(-1, keepdim=True)
        win, wout = self.ex
        Fd = wout.shape[1]
        out = torch.zeros_like(x)
        for e in torch.unique(ids).tolist():
            rows, slot = (ids == e).nonzero(as_tuple=True)
            h = x[rows] @ win[e].float()
            a = F.silu(h[:, :Fd]) * h[:, Fd:]
            out.index_add_(0, rows, wts[rows, slot][:, None] * (a @ wout[e].float()))
        sp = p + "shared_expert."
        sh = (F.silu(x @ self.t(sp + "gate_proj.weight").T) * (x @ self.t(sp + "up_proj.weight").T)) \
            @ self.t(sp + "down_proj.weight").T
        sh = sh * torch.sigmoid(x @ self.t(p + "shared_expert_gate.weight").T)
        return out + sh, (ids, wts)

    # ---- attention: Reference.attn, scores 64 rows at a time, vectorized QSA selection
    def attn(self, L: int, x: torch.Tensor, st: AttnState | None, pos0: int):
        c = self.cfg
        p = f"layers.{L}.self_attn."
        Tn, D, Rd = x.shape[0], c.head_dim, c.rope_dim
        pos = torch.arange(pos0, pos0 + Tn)
        qg = (x @ self.t(p + "q_proj.weight").T).view(Tn, c.n_head, 2 * D)
        q, gate = qg[..., :D], qg[..., D:].reshape(Tn, c.n_head * D)
        q = rope(norm1p(q, self.t(p + "q_norm.weight"), c.eps), pos, Rd, c.rope_theta)
        k = (x @ self.t(p + "k_proj.weight").T).view(Tn, c.n_kv, D)
        k = rope(norm1p(k, self.t(p + "k_norm.weight"), c.eps), pos, Rd, c.rope_theta)
        v = (x @ self.t(p + "v_proj.weight").T).view(Tn, c.n_kv, D)
        iqk = x @ self.t(p + "indexer.index_qk_proj.weight").T
        iq = iqk[:, : c.idx_heads * c.idx_dim].view(Tn, c.idx_heads, c.idx_dim)
        ik = iqk[:, c.idx_heads * c.idx_dim:]
        if st is not None:
            k, v, ik = torch.cat([st.k, k]), torch.cat([st.v, v]), torch.cat([st.idx_k, ik])
        P = k.shape[0]
        G, budget = c.compress, c.idx_budget // c.compress
        ip = p + "indexer."
        iq_r = rope(norm1p(iq, self.t(ip + "q_layernorm.weight"), c.eps), pos, c.rope_dim, c.rope_theta)
        nb = P // G
        bk = None
        if (pos0 + Tn) // G > budget:
            pooled = ik[: nb * G].view(nb, G, c.idx_dim).mean(1)
            bk = rope(norm1p(pooled, self.t(ip + "k_layernorm.weight"), c.eps)[:, None, :],
                      torch.arange(nb) * G, c.rope_dim, c.rope_theta)[:, 0]               # [blocks, idx_dim]
        rep = c.n_head // c.n_kv
        o = torch.empty(Tn, c.n_head * D)
        nsel = torch.empty(Tn, 1)
        for s0 in range(0, Tn, self.sub):
            s1 = min(Tn, s0 + self.sub)
            vis_max = pos0 + s1
            mask = self.qsa_rows(iq_r[s0:s1], bk, pos0 + s0, s1 - s0, vis_max)           # [n, vis_max]
            kr = k[:vis_max].repeat_interleave(rep, 1)
            vr = v[:vis_max].repeat_interleave(rep, 1)
            sc = torch.einsum("thd,phd->htp", q[s0:s1], kr) / math.sqrt(D)
            sc = sc.masked_fill(~mask[None], float("-inf"))
            o[s0:s1] = torch.einsum("htp,phd->thd", torch.softmax(sc, -1), vr).reshape(s1 - s0, c.n_head * D)
            nsel[s0:s1, 0] = mask.sum(-1).float()
            del sc, kr, vr, mask
        y = (o * torch.sigmoid(gate)) @ self.t(p + "o_proj.weight").T
        return y, AttnState(k=k, v=v, idx_k=ik), nsel

    def qsa_rows(self, iq_r, bk, row0: int, n: int, width: int) -> torch.Tensor:
        """[n, width] bool for rows at positions row0..row0+n-1: Reference.qsa_mask's rule, all rows at once."""
        c = self.cfg
        G, budget = c.compress, c.idx_budget // c.compress
        vis = row0 + torch.arange(n) + 1                                                  # [n]
        cols = torch.arange(width)
        mask = cols[None, :] < vis[:, None]                                               # dense rows
        complete = vis // G
        sparse = complete > budget
        if not bool(sparse.any()):
            return mask
        nbw = int(complete.max())
        sc = torch.relu(torch.einsum("thd,bd->thb", iq_r, bk[:nbw])).sum(1) / math.sqrt(c.idx_dim)   # [n, nbw]
        sc = sc.masked_fill(torch.arange(nbw)[None, :] >= complete[:, None], float("-inf"))
        top = sc.sort(dim=-1, descending=True, stable=True).indices[:, :budget]
        blk = torch.zeros(n, nbw, dtype=torch.bool).scatter_(1, top, True)
        sel = blk.repeat_interleave(G, 1)
        if sel.shape[1] < width:
            sel = torch.cat([sel, torch.zeros(n, width - sel.shape[1], dtype=torch.bool)], 1)
        sel = sel[:, :width] | ((cols[None, :] >= (complete * G)[:, None]) & (cols[None, :] < vis[:, None]))
        return torch.where(sparse[:, None], sel, mask)

    # ---- the whole sequence, layer by layer
    @torch.no_grad()
    def run(self, tokens: list, keep: int = 1, chunk: int = 2048, dump: dict | None = None, log=print):
        """logits [keep, V] for the last `keep` rows; dump: {"layers": set, "states": {}} gets per-layer states
        (attention: k, v, idx_k [P, ...]; GDN: S, conv) moved to the CPU."""
        return self.run_many([tokens], [keep], chunk=chunk, dump=dump, log=log)[0]

    @torch.no_grad()
    def run_many(self, seqs: list, keeps: list, chunk: int = 2048, dump: dict | None = None, log=print):
        """several sequences, each layer's weights loaded once; residuals of all but the current sequence wait on
        the CPU (fp32, unchanged). Returns [logits [keep_i, V]]."""
        c = self.cfg
        t0 = time.time()
        Rs = []
        for tokens in seqs:
            with torch.device("cpu"):
                R = self.W.rows("embed_tokens.weight", tokens).float()
            R = R.cuda().repeat(1, c.hc)
            if self.perturb:                             # noise-floor test: relative N(0, eps) on the embedding rows
                g = torch.Generator(device="cuda").manual_seed(1)
                R = R * (1 + self.perturb * torch.randn(R.shape, generator=g, device="cuda"))
            Rs.append(R if len(seqs) == 1 else R.cpu())
        for L in range(c.n_layers):
            self.begin_layer(L)
            for si, tokens in enumerate(seqs):
                N = len(tokens)
                R = Rs[si].cuda()
                self.trace = {"routing": {}, "selected": {}, "input": {}, "router": {}}
                stL, ple = None, None
                for i in range(0, N, chunk):
                    j = min(N, i + chunk)
                    st = State(pos=i, layers={} if stL is None else {L: stL}, ple=ple)
                    new = State(pos=j, layers={}, ple=None)
                    R[i:j] = self.layer(L, R[i:j], tokens[i:j], st, new)
                    stL, ple = new.layers[L], new.ple
                if dump is not None and L in dump["layers"]:
                    dump["states"][L] = {k: getattr(stL, k).cpu() for k in
                                         (("k", "v", "idx_k") if c.is_attention(L) else ("S", "conv"))}
                del stL, ple
                Rs[si] = R if len(seqs) == 1 else R.cpu()
                del R
            log(f"layer {L} {time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB peak")
        self.cache = {k: v for k, v in self.cache.items() if not k.startswith("layers.")}
        self.ex = None
        torch.cuda.empty_cache()
        hs = []
        for si, keep in enumerate(keeps):
            N = len(seqs[si])
            h, _ = self.hc_read(Rs[si][N - keep:].cuda(), "hyper_connection_mixer.", combine=False)
            hs.append(h)
        del Rs
        torch.cuda.empty_cache()
        lm = self.t("lm_head.weight")
        return [(h @ lm.T) for h in hs]


def needle_ids(n: int, gpu_json: str, depth: int = 50):
    from tt_qwen4.tok import Chat
    spec = importlib.util.spec_from_file_location("nl", ROOT / "tools/needle_logits.py")
    nl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nl)
    p = pathlib.Path(gpu_json.format(n))
    if p.exists() and depth == 50:
        R = json.load(open(p))
        depth, key, question = int(R["depth"]), str(R["key"]), R["question"]
        gt = [int(s["ids"]) for s in R["steps"]]
    else:
        gt = []
        key = str(10000 + (n * 7 + depth * 131) % 89999)
        question = "What is the secret passkey? Give the number first, then describe the notes above in about 150 words."
    ids = Chat().ids([{"role": "user", "content": nl.haystack(n, depth, key) + "\n\n" + question}], effort="off")
    if p.exists() and depth == 50:
        assert len(ids) == int(R["prompt_tokens"]), (len(ids), R["prompt_tokens"])
    return ids, gt, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--source", default="conv", help="conv (converted weights, dequantized tiles) or bf16")
    ap.add_argument("--conv", default=str(pathlib.Path.home() / "models/q4-p100a-w"))
    ap.add_argument("--deq", default=str(pathlib.Path.home() / "models/q4-p100a-deq"))
    ap.add_argument("--gpu", default=str(ROOT / "logs/ref_gpu/len{}.json"))
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--sub", type=int, default=64)
    ap.add_argument("--dump-state", default=None, help="directory: per-layer states after the prompt (no GPU tokens)")
    ap.add_argument("--dump-layers", default="all", help="all, or a comma list")
    ap.add_argument("--plan", default="", help="per-part formats, e.g. gate_up:0-19=bf16,down=bfp8 (step 7)")
    ap.add_argument("--perturb", type=float, default=0.0, help="relative noise on the embedding (noise floor)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if a.source == "bf16":
        from .weights import Weights
        W = Weights()
    else:
        W = deq_source(a.conv, a.deq)
    ids, gt, key = needle_ids(a.n, a.gpu)
    toks = ids + gt[:-1] if gt and not a.dump_state else ids
    keep = len(toks) - len(ids) + 1
    dump = None
    if a.dump_state:
        lay = range(W.cfg["num_hidden_layers"]) if a.dump_layers == "all" else [int(x) for x in a.dump_layers.split(",")]
        dump = {"layers": set(lay), "states": {}}
    torch.set_default_device("cuda")
    ref = GPURef(W, sub=a.sub)
    ref.perturb = a.perturb
    ref.set_plan(a.plan)
    t0 = time.time()
    lg = ref.run(toks, keep=keep, chunk=a.chunk, dump=dump, log=lambda s: print(s, flush=True))
    torch.set_default_device("cpu")
    res = {"source": a.source, "n": a.n, "ids": ids, "gpu_tokens": gt if keep > 1 else gt[:1], "key": key,
           "logits": lg.float().cpu(), "s": time.time() - t0}
    torch.save(res, a.out)
    if dump is not None:
        d = pathlib.Path(a.dump_state)
        d.mkdir(parents=True, exist_ok=True)
        for L, s in dump["states"].items():
            torch.save(s, d / f"layer{L:02d}.pt")
    p = torch.softmax(res["logits"][0], -1)
    top = p.topk(4)
    print(f"done {a.out} {res['s']:.0f} s; first token p(The) {p[760]:.3f} p(I) {p[40]:.3f} top4 "
          f"{[(int(i), round(float(v), 3)) for v, i in zip(top.values, top.indices)]}", flush=True)


if __name__ == "__main__":
    main()
