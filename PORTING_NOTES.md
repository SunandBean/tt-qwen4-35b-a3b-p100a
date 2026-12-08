# Porting notes: Qwen4-35B-A3B on one p100a

Measured on one p100a (tt-metal `58648d4`), 2026-12-06/07; the speed and quality tables are from the final build
(fused HC read included).

## The model and the budget

Qwen4-35B-A3B (Apache-2.0, revision `849378c8`): 40 layers in the pattern `[gated delta net (GDN) x3, attention]
x 10`, hidden size 2048, an MoE block in every layer (256 routed experts, top 8, plus a gated shared expert; expert
FFN width 512), one MTP layer, vocabulary 248,320. The body is Qwen3.6-35B-A3B's. New in Qwen4:

- **Hyper-connections (HC)**: the residual stream is 4 branches of 2048; before each mixer / MLP a low-rank (256)
  mixer reads the branches into one input row ("HC read"), afterwards an inject matrix writes the output back into
  all 4 ("HC write"). The final mixer collapses them before the norm and LM head.
- **n-gram embedding ("PLE")** at decoder layer 1 (`ple_layer_ids` is 1-based): hashed 3-grams of the token ids
  index a table of 10,000,028 x 128 rows split into 128 shards (20B parameters, ~41 GB in BF16), 8 heads per
  n-gram, a dilated convolution over a 9-row history, then keys / values into the layer.
- **Qwen Sparse Attention (QSA)** in the 10 attention layers: an indexer (4 heads x 128, one key head, ReLU scores
  summed over heads) scores blocks of 4 pooled keys; past 2,051 tokens each query attends to its top 512 blocks
  (2,048 tokens) instead of everything.
- Sigmoid output gates in GDN and attention; a hybrid MTP layer.

The p100a has 27.76 GiB of usable DRAM. Conversion (`tools/convert.py`, round to nearest, ttnn's own packing):
routed + shared experts in a15k64 (4-bit integers with a BFP8 scale and offset per 64 inputs, 4.77 bits per weight;
section "Expert format" below), dense projections, LM head and the MTP layer in BFP8, norms / router / conv / small
tensors in BF16: **20.95 GiB on the card** (19.93 with plain BFP4 experts). The token embedding (0.97 GB BF16) and the n-gram table stay
on the host. The n-gram table is the one part that does not fit anywhere sensible as BF16, so it is quantized to
int4 with an fp16 scale per row (10.6 GB, memory-mapped; rel RMS err 0.117) or int8 (20.8 GB, 0.0065). With BF16
weights everywhere else the int8 table halves the table's own KL (0.0052 vs 0.0118); with plain BFP4 experts the
whole model ended at the same distance from BF16 either way (0.0599 vs 0.0613), so int4 is the default.

## What runs on the card

- **Passes**: every forward step is a pass over T rows (T = 4 for decode + MTP verification, T = 23 for reading
  prompts), captured as a trace and replayed; a separate commit trace advances the GDN state by the accepted rows.
  Design from the Qwen3.6 port (`fast.py`).
- **HC**: fp32 residual of 4 branches; the write is a fused kernel (`khc.py`, from the Flash-Next port) with the
  inject weights folded into the down matmul; the read is a fused kernel too (`khc.HcRead`; it was plain ttnn ops and the largest region, 19 ms/token).
  `Q4_FUSED` lists the fused kernels (default `gdn,hcw,fold,bsum,hcr`).
- **PLE**: the host looks up the n-gram rows (int4 table, mmap) and sends them with the embedding rows as one pass
  input; the convolution over the 9-row history, keys / values and gating run on the card.
- **GDN**: the Qwen3.6 fused kernels (causal conv, chunked delta-rule core with one value head per core, commit with
  exact fp32 state), output gate changed from SiLU to sigmoid.
- **Attention + QSA**: paged bf16 KV cache written by a KV-row kernel; dense paged SDPA up to 2,051 tokens; past it
  the indexer keys are pooled into blocks on the card, top-k selects 512 blocks and a masked fp32-accumulated
  attention runs over the selection (`Q4_QSA_ATT=ck`), traced per context-length bucket.
- **MoE**: router matmul in fp32, an on-card top-8 routing kernel (fixed-point softmax), two programs per layer that
  stream only the routed experts' BFP4 tiles (Qwen3.6 kernels, same widths).
- **MTP**: the model's MTP layer drafts up to 3 tokens per round, the main model verifies them in one 4-row pass;
  the draft count adapts per round to the measured acceptance. Greedy output equals plain decoding up to near-tie
  tokens (different row counts sum in a different order).
- **Server**: OpenAI / Anthropic HTTP layer, chat template (Qwen's own `encoding_qwen4.py`) and tool-call parsing
  from the Qwen3.6 port; prefix cache (state snapshots on the card) and time slicing for several requests.

## How it was checked

1. **Float32 reference** (`ref/`) against Hugging Face transformers 5.26.0 `qwen4_moe` on the real BF16 weights,
   layer by layer: max rel err <= 1.9e-7 (layers 0, 1, 2, 3, 7, 38, 39), final mixer + LM head exact, QSA at 2,200
   tokens 7.7e-8.
2. **Card vs reference on the same converted weights**: per-layer PCC with the reference's input to every layer
   (isolated) >= 0.9997; chained through 40 layers 0.995-0.996 (expert-routing near-ties: 19-29% of routing cells
   differ once small errors accumulate, with a median top-8 / top-9 gap of 0.025 logits). Greedy 16 tokens on 2
   prompts identical up to reference near-ties (top-3 within 0.16 logits).
3. **Teacher-forced KL / top-1** on 761 positions (prose, code, chat, math) against a float32 run of the original
   BF16 weights: **KL 0.0446, top-1 708/761 (93.0%)** (step-6 build with plain BFP4 experts: 0.0591, 702/761; the
   float32 reference with the same a15k64 weights: 0.0443). For scale (different evaluation set): tt-hous' RTN BFP4 / BFP8 Blackhole port publishes KL 0.0607.
4. **GSM8K**, first 50, greedy, thinking off, max 2,048 tokens, through the server: **49/50** (plain BFP4 experts 49/50; llama.cpp UD-Q4_K_XL
   on an RTX 5070 Ti: 50/50; Qwen3.6 on the p100a: 49/50).

## Speed (one user, greedy, HTTP, MTP on, short prompts)

Final build (a15k64 experts), 2026-12-08, idle host:

| | chat | code | doc |
|---|---:|---:|---:|
| decode tok/s, MTP (3 drafts, adaptive) | 37.4 | 47.5 | 39.3 |
| MTP acceptance | 0.40 | 0.62 | 0.42 |
| decode tok/s, `--spec 0` | 30.3 | 30.2 | 30.3 |
| first token, ms | 196 | 187 | 189 |

The step-6 build with plain BFP4 experts: 43.3 / 54.8 / 46.8 with MTP, 31.5 / 31.2 / 31.3 without.

How decode got there (ms per token, plain greedy): plain ttnn ops 161 (dispatch bound: ~5,900 ops at ~30 us) ->
traced 88.8 -> fused GDN + HC write kernels 57.5 -> inject folded into the HC down matmul, branch sums as slices
45.0 (22.2 tok/s). Profile of that build: HC read 19.0, GDN 8.8, MoE 6.2, HC write 4.6, attention 4.0, commit 2.7,
LM head 2.2. The fused HC read then took plain greedy decode to 30.8 ms (32.5 tok/s).

Prompt reading in 23-row passes (final build): ~320 tok/s at 2k, 252 at 8k, 211 at 32k, 194 at 48k, 187 at 64k,
161 at 125k (gathered sparse attention past 8,192 tokens). Decode after a 64k prompt: 19.3 tok/s, after 125k: 17.7.
QSA costs ~22 ms per attention layer per pass at 32k (pooling every block key, top-k over 8,192
blocks, S-wide masks), independent of the attention formula.

## Long context and the expert format (steps 6-7)

**A float32 reference on a GPU.** `ref/gpu_ref.py` runs the float32 reference one layer at a time over the whole
prompt on an RTX 5070 Ti, about 23x faster than the CPU reference (a 64k prompt in 4 min); it matches the CPU
reference to 7e-4 on dense prompts. Past 8k tokens the float32 model itself is chaotic: 1e-6 relative noise on the
input moves logits by ~2 and the first token of a passkey answer by ~0.15 (QSA block and MoE routing near-ties).

**What went wrong at long context was the 4-bit experts, not the card.** With plain BFP4 experts, passkey prompts past
~24k tokens drew a refusal ("I ...") as the first token far more often than the BF16 model does, and the float32
reference with the same converted weights did the same:

| p(refusal) on the first token | 24k | 48k | 64k | 125k |
|---|---|---|---|---|
| plain BFP4 weights, float32 | 0.053 | 0.330 | 0.112 | 0.828 |
| plain BFP4 weights, card | 0.103 | 0.338 | 0.315 | 0.722 |
| BF16, float32 | | | 0.013 | 0.003 |
| llama.cpp UD-Q4_K_XL | 0.001 | 0.001 | 0.008 | |

The card state after a 66k read differs from float32 by depth, not position (K / V 1.1-1.5 % at layer 3, 12-30 % from
layer 19, routing near-tie swaps carried forward), flat across the prompt. Of the two long-prompt attention paths
(gathered blocks vs a masked full read) neither is consistently closer to float32; the gathered one stays, for speed
(decode after 64k: 22.3 vs 5.6 tok/s).

**Sensitivity** (float32 GPU reference; teacher KL on 761 positions vs BF16, the stable metric; p(refusal) on
needles at 48k and 64k, noisy at ~0.1):

| change from plain BFP4 experts | teacher KL | top-1 | mean p(refusal) |
|---|---|---|---|
| none (plain BFP4) | 0.0599 | 700/761 | 0.221 |
| gate_up in BF16 | 0.0401 | 708/761 | 0.073 |
| down in BF16 | 0.0435 | 705/761 | 0.057 |
| experts of layers 0-19 in BF16 | 0.0408 | 717/761 | |
| experts of layers 20-39 in BF16 | 0.0363 | 712/761 | |
| shared experts in BF16 | 0.0483 | 711/761 | |
| dense (attention etc.) in BF16 | 0.0619 | 703/761 | |
| all experts in BFP8 | 0.0171 | 732/761 | 0.010 |
| all experts in BF16 | 0.0173 | 735/761 | 0.012 |

The loss sits in the expert weights, spread over all layers. BFP8 experts would fix it but do not fit (only ~7-23 %
of the expert bytes could move to BFP8 in the free card memory).

**Expert format.** Plain BFP4 shares one power-of-two exponent per 16 weights, so a block's step size is a power of
two and block maxima of 1.875x and above clip to 1.75x. a15k64 stores each weight as an integer -7..7 times a scale
plus an offset, one scale and one offset per 64 inputs of each output column (fitted by a grid search over the scale
and a least-squares refit). The integers go into ordinary Bfp4_b tiles: any integer -7..7 survives Bfp4_b exactly,
so the card's unpacker reads them unchanged. Scales and offsets are Bfp8_b tiles; the MoE kernels apply them per
K-tile to the matmul partial sums in decode and dequantize in L1 for prompt reading. Relative weight error 8.0e-3
(plain BFP4 12.7e-3).

| format | bits / weight | experts on the card | teacher KL | top-1 | mean p(refusal) |
|---|---|---|---|---|---|
| plain BFP4 | 4.5 | 17.4 GiB | 0.0599 | 700 | 0.221 |
| BFP4 with better rounding (GPTQ-style, best of several) | 4.5 | 17.4 GiB | 0.0598 | | |
| Q4_K-like, 16 levels (not card-native) | 4.5 | - | 0.0372 | 699 | 0.024 |
| a15k, scale + offset per 32 | 5.03 | 19.5 GiB | 0.0403 | 709 | 0.0006 |
| **a15k64 (shipped)** | 4.77 | 18.4 GiB | 0.0443 | 716 | 0.0007 |
| a15k64 on down only | 4.62 | 18.1 GiB | 0.0502 | 706 | 0.011 |

On the full needle set (32k / 64k / 125k x depth 10 / 50 / 90, float32): a15k64 9/9 found with mean p(refusal)
0.0006, plain BFP4 8/9 with 0.16, BF16 9/9 with 0.009. On the card: KL 0.0446, 708/761, needles at 48k, 64k and 125k
found at `--ctx 131072`.

a15k (per 32) scores a little better but needs ~2 GiB more card memory, which caps the context at 81,920 tokens (a
needle at 76k found there; 98,304 does not fit). a15k64 needs ~1 GiB more than plain BFP4 and keeps one weight set for
32k and 131k: 144 MiB stay free after warm-up at `--ctx 131072` (plain BFP4: 1,192), enough for a 130,772-token
prompt. At 32k the same gigabyte costs one of the step-6 default's two prefix slots:

| MiB free after warm-up at 32k (prefix slots, users) | (2, 2) | (1, 2) | (2, 1) | (1, 1) |
|---|---|---|---|---|
| plain BFP4 | 1,080 | 1,960 | 2,848 | 3,728 |
| a15k64 | does not fit | 912 | 1,792 | 2,680 |

Cost in speed (same host, bfp4 and a15k64 alternating): plain decode unchanged (31 tok/s); MTP decode ~10-13 %
slower (its 4-row verify passes run the MoE at +20 %); prompt reading ~7 % slower at 8k-32k. K's kernel timings per
MoE layer, a15k64 vs plain BFP4: 129 vs 112 us at 1 row, 338 vs 282 at 4 rows, 1,495 vs 1,084 at 32 rows.

## Dead ends and lessons

- **QSA ties.** The indexer score is a ReLU sum, so many blocks score exactly 0 and a 512-block budget cuts through
  ties; upstream's default `torch.topk` breaks them arbitrarily. Compare against upstream's deterministic (stable)
  mode, which the reference and the card implement (lowest block index wins).
- **Chained PCC in a top-8 MoE** slides by near-tie expert swaps (gaps ~0.001 logit). Isolated per-layer PCC is the
  port-error measure; chained PCC and teacher-forced KL measure drift. fp32 into every matmul (`Q4_FP32=all`) moved
  chained PCC by less than 0.001 either way.
- **Greedy identity over 16 tokens** meets near-ties: check the reference's top-3, not top-2, before calling a bug.
  Different reading paths (23-row, 4-row, one row) differ at the same rate; a first-token flip after a 2k prompt
  turned out to be a reference margin of 1.1 logits at a position every card path found hard.
- **HC read matmul**: an explicit matmul program config was refused (needs per_core_N == N); flattening the branches
  into columns costs 150 us of permutes each way; bf16 vs bfp8 and 288 vs 256 columns made no difference.
- **QSA attention variants**: plain ttnn softmax over 32,768-wide fp32 rows has 0.037 max error (row sums 0.996);
  HiFi4 with fp32 accumulation 0.0036.
- **Converter manifest**: two converter processes wrote the same manifest at once and lost 1,700 entries; it is
  locked now.
- **tt-model staging drops `*.bin`**: the n-gram table is `ngram.<fmt>.q4ng` (older conversions named `.bin` are
  still read).
