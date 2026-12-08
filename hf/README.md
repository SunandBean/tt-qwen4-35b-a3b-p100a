---
tags:
- blackhole
- p100a
- tenstorrent
- ttnn
- tt-metal
- tt-nn
- text-generation
- moe
- qwen4
pipeline_tag: text-generation
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE
base_model:
- sunandbean/qwen4-35b-a3b-p100a-weights
---

# qwen4-35b-a3b-p100a

Qwen4-35B-A3B, served from one Tenstorrent Blackhole p100a with an OpenAI- and Anthropic-compatible API.
Weights: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`849378c8`), converted to Tenstorrent
block-float tiles · Port: [SunandBean/tt-qwen4-35b-a3b-p100a](https://github.com/SunandBean/tt-qwen4-35b-a3b-p100a)

Runs on **p100a** (mesh 1×1). **Every transformer weight is on the card**: all 256 experts of all 40 layers (a15k64:
4-bit integers with a scale and offset per 64 inputs), the routing, the gated delta net and sparse-attention layers, the hyper-connection mixers, the LM head and the MTP
layer (BFP8), 20.95 GiB in all. The host tokenizes, looks up the embedding row and the n-gram embedding rows (a
memory-mapped int4 table, 10.6 GB) and runs the HTTP server.

**What this port adds**: Qwen4's new parts on Tenstorrent (4-branch hyper-connections, the 20B-parameter n-gram
embedding, Qwen Sparse Attention, sigmoid output gates), traced multi-row passes, MTP speculative decoding with an
adaptive draft count, a prefix cache and time slicing for several requests.
**What it builds on**: the author's earlier p100a ports of Qwen3.6-35B-A3B and Qwen3.8-Flash-Next (MoE, gated delta
net and KV kernels, the server), the ttnn op recipes of
[sjettTT/tt-qwen-3.8-flash-next](https://github.com/sjettTT/tt-qwen-3.8-flash-next), Lottolabs' routing math and
[tt-metal](https://github.com/tenstorrent/tt-metal), all Apache-2.0.

**37–50 tok/s decode for one user, KL 0.045 against the BF16 original, 49/50 on GSM8K-50.**

## Quickstart (container)

```bash
tt-model pull  sunandbean/qwen4-35b-a3b-p100a --with-weights
tt-model serve sunandbean/qwen4-35b-a3b-p100a
```

`pull --with-weights` downloads the converted weights, `weights/` of [sunandbean/qwen4-35b-a3b-p100a-weights](https://huggingface.co/sunandbean/qwen4-35b-a3b-p100a-weights) (3,175 files, ~34 GB: a15k64
experts = BFP4 integers with a BFP8 scale and offset per 64 inputs, BFP8 dense, int4 n-gram table). The first start checks every file against the sha256 list shipped in the
code (`tt_qwen4/weights_sha256.txt`), then compiles kernels; later starts take about 40 s. From fresh caches the
first start took 122 s to the ready line once the weights were in place; `tt-model serve` with a warm kernel
cache was ready in 48 s.

To convert the Qwen BF16 original yourself instead (`Q4_WEIGHTS_SOURCE=local`):
`tt-model serve sunandbean/qwen4-35b-a3b-p100a --profile convert --no-weights`. The first start then downloads
Qwen/Qwen4-35B-A3B at `849378c8` (~114 GB; 89 min here at ~20 MB/s) and converts it on the CPU (~16 min) into
tt-model's per-model cache. The result is byte-identical to the weights repo's `weights/` (checked against the same list).

The server listens on port 20000 (or the next free one) and logs `{"event": "ready", ...}` when it is ready
(`tt-model logs -f` shows the sha256 check and, with `--profile convert`, the download and conversion progress).

```bash
curl -s localhost:20000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b-p100a", "max_tokens": 300,
  "messages": [{"role": "user", "content": "Write a haiku about a small card running a big model."}]}'

curl -s localhost:20000/v1/messages -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -d '{
  "model": "qwen4-35b-a3b-p100a", "max_tokens": 300,
  "messages": [{"role": "user", "content": "Write a haiku about a small card running a big model."}]}'
```

Profiles (`tt-model serve --profile NAME`):

| profile | context | users at once |
|---|---|---|
| `default` | 32,768 tokens | 2 (time slicing, MTP on), prefix cache (one slot) |
| `long` | 131,072 tokens (one prefix slot; 163,840 does not fit) | 1 |
| `convert` | as `default`, weights converted locally (above) | 2 |

### Use it with Claude Code or other agents

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:20000 ANTHROPIC_AUTH_TOKEN=dummy claude
```

Tested: Claude Code over `/v1/messages` fixed a one-line bug in 3 turns (124 s; the second and third prompts came
from the prefix cache). Agents ask for thinking on every turn; append `--thinking off` to the serve arguments for
faster agent turns.

## Quickstart (Python)

Prerequisite: a tt-metal / ttnn environment at `58648d4` (ttnn is not on PyPI), e.g. tt-metal's
`tt-metalium-ubuntu-22.04-release-models` container.

```bash
hf download sunandbean/qwen4-35b-a3b-p100a --include "code/*" --local-dir qwen4-35b-a3b-p100a
cd qwen4-35b-a3b-p100a/code && pip install safetensors huggingface_hub tiktoken
python -m tt_qwen4.server --port 8000                  # gets the weights on first start (Q4_WEIGHTS_SOURCE)
```

| | |
|---|---|
| **API** | `POST /v1/chat/completions` (OpenAI; tools, `tool_choice`, streaming, `reasoning_content`, `reasoning_effort`), `POST /v1/completions`, `POST /v1/responses`, `POST /v1/messages` (Anthropic; tools, thinking blocks, streaming), `POST /v1/messages/count_tokens`, `GET /v1/models`, `GET /health`. Responses carry llama.cpp-style `timings`. |
| **Sampling** | `temperature` (0 = greedy), `top_p`, `top_k`, `seed`, `stop` / `stop_sequences`. |
| **Thinking** | Qwen4's efforts `xhigh` / `high` / `low` / `off` per request (`reasoning_effort`, or Anthropic `thinking`); `--effort` sets the default, `--thinking off` disables it for every request. |
| **Context** | `--ctx 32768` (default, with `--prefix-slots 1 --max-concurrent 2`); `--ctx 131072 --prefix-slots 1 --max-concurrent 1` (profile `long`). Each extra prefix slot or concurrent request takes ~0.9 GB of card memory at 32k: `--prefix-slots 2 --max-concurrent 1` also fits, 2 + 2 does not. |
| **Weights** | `Q4_WEIGHTS_SOURCE=hf` (default: `weights/` of the weights repo, checked against `tt_qwen4/weights_sha256.txt`), `local` (convert the BF16 original; `Q4_BF16_DIR` = an existing copy; profile `convert`), `dir` (`Q4_WEIGHTS` = a converted directory). `Q4_NGRAM=int8` for the larger n-gram table. |

## Performance

Measured 2026-12-08 on one idle p100a through the HTTP server, greedy, thinking off, MTP with up to 3 drafts
(adaptive), short prompts (~48 tokens), default profile.

| | chat | code | doc |
|---|---:|---:|---:|
| decode, one user (tok/s) | 37.4 | 47.5 | 39.3 |
| MTP draft acceptance | 0.40 | 0.62 | 0.42 |
| decode without MTP, `--spec 0` (tok/s) | 30.3 | 30.2 | 30.3 |
| first token (ms) | 196 | 187 | 189 |

Through the chat API (chat template applied): 44.8 / 49.6 / 50.2 tok/s.

| prompt length | 2k | 8k | 32k | 48k | 64k | 125k |
|---|---:|---:|---:|---:|---:|---:|
| prompt reading, 23-row passes (tok/s) | ~320 | 252 | 211 | 194 | 187 | 161 |
| decode right after (tok/s, MTP) | | | | 23.8 | 19.3 | 17.7 |

Long prompts (past 8,192 tokens) use a gathered sparse attention: only the selected key blocks are read. A 64k
prompt reads in 5.9 min, a 130k prompt in 13.5 min (profile `long`). Two users at once (time slicing): replies
identical to solo, 43 tok/s in total. Prefix cache: a 2.1k-token history resumes in 0.35 s instead of 5.4 s,
bit-exact. Needles found at 8k, 30k, 48k, 64k and 125k tokens.

The a15k64 experts cost ~13 % of MTP decode speed and ~7 % of prompt reading against plain BFP4 experts (same
host, alternating runs); plain decode is unchanged.

Start-up with converted weights and a warm kernel cache: 40 s to the ready line.

## Accuracy

Teacher-forced on 761 positions (prose, code, chat, math) against a float32 run of the original BF16
Qwen4-35B-A3B: **KL 0.0446, top-1 agreement 708/761 (93.0%)**; the step-6 build with plain BFP4 experts scored
0.0591, 702/761. GSM8K, first 50, greedy, thinking off, max 2,048 tokens: **49/50**. For scale, on their own
680-position set: tt-hous' RTN BFP4/BFP8 port for one 32 GB Blackhole chip reports KL 0.0607 (a different evaluation
set; not directly comparable).

**Expert format (a15k64).** Each expert weight is an integer -7..7 times a scale plus an offset, with one scale and
one offset per 64 inputs of each output column (in the spirit of llama.cpp's Q4_K). The integers are stored as
ordinary Bfp4_b tiles (any integer -7..7 survives Bfp4_b exactly, so the card's unpacker reads them as they are); the
scales and offsets are Bfp8_b tiles applied inside the MoE kernels. 4.77 bits per weight; 18.40 GiB of expert
weights on the card (plain BFP4: 17.37). Plain BFP4 shares one power-of-two exponent per 16 weights and clips block
maxima of 1.875x and above to 1.75x; its relative weight error is 12.7e-3 against 8.0e-3 for a15k64.

Long-context passkey prompts in float32 with the shipped weights, needles at depths 10 / 50 / 90 % of 32k / 64k /
125k tokens: 9/9 found, mean probability of a refusal as first token 0.0006 (plain BFP4: 8/9, 0.16; the BF16 model:
9/9, 0.009). On the card at `--ctx 131072`: needles at 48k, 64k and 125k found.

The float32 reference behind these numbers matches Hugging Face transformers' `qwen4_moe` to a max relative error of
1.9e-7 per layer on the real weights.

## Caveats

- **Single card only.** Mesh 1×1, no multi-chip scaling. Text only: the vision encoder is not ported.
- **Long prompts read more slowly** past 2,051 tokens (sparse attention): ~320 tok/s at 2k, 211 at 32k, 161 at
  125k (a 130k-token prompt takes 13.5 min).
- **Context and users share card memory.** 32k with one prefix slot and 2 users at once (default), or 131k with one
  user (`long`). Two prefix slots and two users at once do not fit with these weights.
- **Host memory**: the n-gram table is read through the page cache (10.6 GB int4); the first requests after a start
  fault its pages in from disk.
- **Disk**: ~34 GB for the converted weights; ~148 GB with the `convert` profile (the BF16 original plus the
  conversion).
- `tt-model serve` refuses while any other container holds `/dev/tenstorrent` (tt-model's busy-chip check), even an
  idle one; stop that service first.
- **Greedy is not bit-reproducible across paths.** Reading a prompt in 23-row passes, 4-row passes or from the
  prefix cache sums in different orders; a near-tie token can come out differently.

## Licensing

- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Apache-2.0.
- Converted weights: in [sunandbean/qwen4-35b-a3b-p100a-weights](https://huggingface.co/sunandbean/qwen4-35b-a3b-p100a-weights) (not in this repo), derived from the BF16 weights of
  Qwen/Qwen4-35B-A3B at revision `849378c8db0d4537b7c6731738147378729d8920` by `tools/convert.py`, Apache-2.0 (see
  `NOTICE`).
- Port code (`code/`): Apache-2.0, from [SunandBean/tt-qwen4-35b-a3b-p100a](https://github.com/SunandBean/tt-qwen4-35b-a3b-p100a).
- `code/tt_qwen4/third_party/encoding_qwen4.py`: Qwen's chat encoder, Apache-2.0, unchanged.
- `code/models/common`, `code/models/experimental/gated_attention_gated_deltanet`: from [tt-metal](https://github.com/tenstorrent/tt-metal) `58648d4`, Apache-2.0.
- `NOTICE` and `code/THIRD-PARTY.md` list every third-party source with its licence.
