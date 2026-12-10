# tt-qwen4-35b-a3b-p100a

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on one Tenstorrent Blackhole **p100a**, behind an OpenAI-
and Anthropic-compatible server. Model card, numbers and the container package:
[sunandbean/qwen4-35b-a3b-p100a](https://huggingface.co/sunandbean/qwen4-35b-a3b-p100a).

- Every transformer weight on the card: the 256-expert MoE in a15k64 (4-bit integers with a scale and offset
  per 64 inputs, 4.77 bits per weight), dense projections and LM head in BFP8, the MTP layer (20.95 GiB of the card's
  27.76 GiB). The 10M-row n-gram embedding (20B parameters) stays on the host as a
  memory-mapped int4 table (10.6 GB).
- Qwen4's new parts on Tenstorrent: 4-branch hyper-connections, the n-gram embedding at decoder layer 1, Qwen Sparse
  Attention (indexer + top-2,048-token selection), sigmoid output gates, MTP speculative decoding.
- **37–50 tok/s** decode for one user with MTP (30 tok/s without); first token in 115–200 ms; prefix cache; tool
  calls; streaming; thinking on/off and `reasoning_effort`.
- KL 0.0446 / top-1 93.0% against a float32 run of the BF16 original (761 positions); GSM8K-50 49/50.
- Works as a backend for Claude Code (`/v1/messages`) and OpenAI clients (`/v1/chat/completions`, `/v1/responses`).

## Run it

With [tt-model](https://github.com/tenstorrent/tt-model-manager) and Docker:

```bash
tt-model pull  sunandbean/qwen4-35b-a3b-p100a --with-weights
tt-model serve sunandbean/qwen4-35b-a3b-p100a
```

Or in a tt-metal `58648d4` environment (e.g. the `tt-metalium-ubuntu-22.04-release-models` container) with a p100a:

```bash
pip install -e .                       # safetensors, huggingface_hub, tiktoken, numpy
python -m tt_qwen4.server --port 8000
python examples/openai_chat.py http://127.0.0.1:8000
python examples/anthropic_messages.py http://127.0.0.1:8000
```

The first start gets the weights (below), then compiles kernels; later starts take about 40 s. Options:
`python -m tt_qwen4.server --help`.

### Weights

The card needs Qwen4-35B-A3B converted to Tenstorrent block-float tiles (`tools/convert.py`, ~34 GB).
`Q4_WEIGHTS_SOURCE` says where they come from (`tt_qwen4/wsource.py`):

| `Q4_WEIGHTS_SOURCE` | first start | disk |
|---|---|---|
| `hf` (default) | downloads `weights/` of the weights repo [sunandbean/qwen4-35b-a3b-p100a-weights](https://huggingface.co/sunandbean/qwen4-35b-a3b-p100a-weights) (~34 GB, converted by `tools/convert.py`) and checks every file against `tt_qwen4/weights_sha256.txt` | ~34 GB |
| `local` | downloads [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) at `849378c8` (BF16, ~114 GB) into the Hugging Face cache and converts it on the CPU (~16 min; the download took 89 min at ~20 MB/s), with progress lines; later starts reuse the conversion; byte-identical to `hf`. With tt-model: `serve --profile convert --no-weights` | ~148 GB |
| `dir` | uses `Q4_WEIGHTS=/path` (a `tools/convert.py --out` directory) | |

`Q4_BF16_DIR` points `local` at an existing BF16 copy; `Q4_CACHE` moves the converted directory;
`Q4_NGRAM=int8` uses the int8 n-gram table (20.8 GB, not measurably better with 4-bit experts). To convert by hand:
`python tools/convert.py --out DIR --parts small,dense,experts,ngram --layers 0-40` (the expert / dense parts need
ttnn, the card itself is not used), or `python -m tt_qwen4.wsource` to run the `local` path without opening the card.

| setting | how |
|---|---|
| context | `--ctx 32768` (default); `--ctx 131072 --prefix-slots 1 --max-concurrent 1` (profile `long`; 163,840 does not fit) |
| no thinking (agents) | `--thinking off`; default effort `--effort high` (`xhigh` / `high` / `low` / `off`) |
| plain decode | `--spec 0` (MTP off) |
| several users | `--max-concurrent 2` (time slicing, default), `--prefix-slots 1` (prefix cache snapshots, default). Each extra slot or user takes ~0.9 GB of card memory at 32k: `--prefix-slots 2 --max-concurrent 1` fits, 2 + 2 does not |

## Layout

| path | what |
|---|---|
| `tt_qwen4/server.py`, `api.py`, `chat.py`, `tok.py` | the server (`python -m tt_qwen4.server`): OpenAI / Anthropic endpoints, chat encoding, tool-call parsing, tokenizer |
| `tt_qwen4/engine.py`, `sessions.py`, `prefix.py` | MTP speculative decoding with adaptive draft count, time slicing, prefix cache |
| `tt_qwen4/fast.py`, `model.py` | the model on the card: traced multi-row passes, QSA, HC, PLE, MTP |
| `tt_qwen4/kmoe.py`, `kgdn.py`, `khc.py`, `kkv.py`, `kpage.py`, `kernels/` | MoE, gated delta net, hyper-connection (write and read), KV-writer and page-copy kernels |
| `tt_qwen4/weights.py`, `wsource.py`, `weights_sha256.txt`, `ngram.py` | converted-weight reader, weight sources and checksums, host n-gram table |
| `ref/` | float32 CPU reference, checked against transformers' `qwen4_moe` (max rel err <= 1.9e-7) |
| `tools/convert.py` | BF16 checkpoint to card tiles + the n-gram table |
| `tools/`, `eval/` | the measurement scripts behind the numbers in `PORTING_NOTES.md` (run inside the tt-metal `58648d4` image; the shell wrappers that ran them on the test machine are not included) |
| `tt-model.yaml` | the tt-model container package |
| `PORTING_NOTES.md` | how the port works and what was measured |

## License

Apache-2.0 (`LICENSE`, `NOTICE`). Third-party code and its licences: `THIRD-PARTY.md`. The Qwen4-35B-A3B weights
(Apache-2.0) are not part of this repository: the converted weights are in [sunandbean/qwen4-35b-a3b-p100a-weights](https://huggingface.co/sunandbean/qwen4-35b-a3b-p100a-weights), or
`local` converts the original from its publisher.

**How this was built:** This port was written and validated by AI coding agents (Claude Code). I directed the work and reviewed the results as an end user, not as a kernel engineer. Validation steps and measurements are in PORTING_NOTES.md and the blog series: https://sunbin.kim/series/
