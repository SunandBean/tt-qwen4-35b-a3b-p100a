# Third-party code and data

`tt_qwen4/` and `ref/` are this port (Apache-2.0) unless listed here. `tools/`, `eval/`, `examples/`,
`tt-model.yaml` and `pyproject.toml` are packaging and measurement scripts. Everything below came from somewhere else
and keeps its own licence.

| path | upstream | licence | licence text |
| --- | --- | --- | --- |
| `tt_qwen4/third_party/encoding_qwen4.py` | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `849378c8` `encoding_qwen4.py`, unchanged | Apache-2.0 | `LICENSE` |
| `tt_qwen4/kernels/route.cpp`, `route_rows.cpp` (exp table and polynomial only) | Lottolabs Qwen3.6-35B-A3B runtime `routing_math.hpp` / `topk_routing.cpp` | Apache-2.0 | `LICENSE` |
| `tt_qwen4/kgdn.py`, `kmoe.py`, `kkv.py`, `prefix.py`, `sessions.py`, `api.py`, `chat.py`, `kernels/{gdn_*,moe,kvw}` | tt-qwen3.6-35b-a3b-p100a (same author), adapted to Qwen4 | Apache-2.0 | `LICENSE` |
| `tt_qwen4/khc.py`, `kernels/hcw`, parts of `model.py` and `ref/model.py` (HC, n-gram embedding, QSA) | tt-qwen3.8-flash-next-p100a (same author), adapted to Qwen4 widths | Apache-2.0 | `LICENSE` |
| `code/models/common`, `code/models/experimental/gated_attention_gated_deltanet` (model repository / container image only; the latter's delta-rule ops are imported) | [tt-metal](https://github.com/tenstorrent/tt-metal) `58648d4` | Apache-2.0 | tt-metal's `LICENSE` in the image |
| `weights/` (weights repository sunandbean/qwen4-35b-a3b-p100a-weights only) | BF16 weights of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) `849378c8`, converted by `tools/convert.py` | Apache-2.0 | `LICENSE`, `NOTICE` |

Design and numerics credits without copied code (see `NOTICE`): sjettTT/tt-qwen-3.8-flash-next (Apache-2.0) for the
ttnn op recipes the GDN / attention / MoE / MTP device code grew from; Hugging Face transformers 5.26.0 (`qwen4_moe`,
Apache-2.0) as the reference the float32 model in `ref/` was checked against.

Runtime dependencies, installed, not vendored: ttnn / tt-metal `58648d4`, torch, numpy, safetensors,
huggingface_hub, tiktoken (MIT).
