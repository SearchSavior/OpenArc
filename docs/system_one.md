---
icon: lucide/list-checks
---

# Decision Models (System One)

Liquid AI's d1 models are **decision models**: named questions about a state (text, JSON, pictures, video, audio) go in, typed answers with calibrated probabilities come out, in one forward pass and with no generated tokens. OpenArc serves them on OpenVINO with its own pipeline, through the System One API.

| Model | Inputs | Built on |
| --- | --- | --- |
| [d1-2B](https://huggingface.co/LiquidAI/d1-2B) | text, JSON, pictures, video | LFM3-VL-2B |
| [d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) | text, JSON, pictures, video, audio clips, spoken questions | LFM3-Omni-2B |

Use them for any pipeline step that needs a decision: routing and triage, moderation, intent and topic classification, extraction from documents and forms, judging and reranking, visual inspection, call and voice-message routing. They are not chat models. The models are under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/d1-2B/blob/main/LICENSE).

## Export

The checkpoints load with their own model code, so the export runs once in an environment that code supports (transformers 5.20); serving needs none of it. `uv run --with` gives the export its own transformers without touching the project environment:

```
uv run --with "transformers==5.20.0" python -m src.engine.openvino.d1.export \
  --model LiquidAI/d1-2B \
  --output /mnt/models/d1-2B-int8 \
  --weight-format int8 \
  --trust-remote-code
```

| Flag | |
| --- | --- |
| `--model` | A Hub id (`LiquidAI/d1-2B`, `LiquidAI/d1-Omni-2B`) or a local checkpoint folder. |
| `--weight-format` | `fp16`, `int8` (default) or `int4`. int4 applies to the language model, with its LM head and the other parts at int8. |
| `--revision` | A branch, tag or commit of the checkpoint. |
| `--group-size`, `--ratio`, `--sym` | int4 settings: weights per scale (64), share of layers at int4 (1.0), symmetric instead of asymmetric. |
| `--fp32-trace` | Trace in fp32 instead of 16-bit: twice the memory. |

The folder holds one IR per part (`openvino_text_embeddings_model`, `openvino_language_model`, `openvino_vision_embeddings_model`, and for d1-Omni `openvino_audio_encoder_model`), the tokenizer, configs, `calibration.json`, the license, and `openarc_d1.json`, a record of the export. An export takes 2 to 4 minutes and peaks under 6 GB of memory.

## Serve

```
openarc add --model-name d1-2B --model-path /mnt/models/d1-2B-int8 --engine openvino --model-type d1 --device CPU
openarc load d1-2B
```

See [Configuration](configure.md#d1-system-one) for the model's call defaults (`system_one_config`).

**GPU** is untested. The graphs use only ops the GPU plugin implements, its PagedAttention included (token groups read both ways, and cache blocks shared within a call), and the engine sizes the cache as the device lays it out, but every number on this page is from CPU. Before serving on a GPU, run the attention and model checks there:

```
OPENARC_TEST_DEVICE=GPU pytest tests/unit/test_d1_paged_unit.py
OPENARC_TEST_DEVICE=GPU TEST_MODEL_PATH=/mnt/models pytest tests/integration/test_d1_integration.py
```

## The API

`POST /v1/systemone` takes the request of Liquid's hosted API (`/decisions/v1/systemone`) and of the llama.cpp server (`/v1/systemone`), and returns the same response.

```python
import requests

response = requests.post("http://localhost:8000/v1/systemone", json={
    "model": "d1-2B",
    "state": "I was charged twice and my parcel never arrived. Please refund one charge.",
    "questions": {
        "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
        "team": {"type": "choice", "instructions": "Which team should handle this?",
                 "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels",
                              "technical": "App or site faults"}},
        "topics": {"type": "choice", "multiple": True, "instructions": "Which topics does the message raise?",
                   "criteria": {"billing": "Payments and charges", "delivery": "Shipping and parcels",
                                "login": "Signing in to the account"}},
        "urgency": {"type": "score", "instructions": "How urgent is this ticket?", "criteria": ["low", "medium", "high"]},
    },
})
print(response.json())
```

```json
{"model": "d1-2B",
 "answers": {"refund": {"type": "noul", "noul": 0.997},
             "team": {"type": "choice", "choice": "billing", "confidence": 0.71,
                      "probabilities": {"billing": 0.71, "shipping": 0.24, "technical": 0.05}},
             "topics": {"type": "choice", "choices": ["billing", "delivery"],
                        "probabilities": {"billing": 0.95, "delivery": 0.97, "login": 0.0}},
             "urgency": {"type": "score", "score": 1.0, "confidence": 0.67,
                         "probabilities": {"0": 0.23, "1": 0.67, "2": 0.09},
                         "legend": {"0": "low", "1": "medium", "2": "high"}}},
 "usage": {"input_tokens": 189, "output_tokens": 0}}
```

### Request

| Field | |
| --- | --- |
| `model` | The loaded model's name. |
| `state` | A string, any JSON value, or `null` when the media are the whole state. |
| `questions` | Named questions, `{name: question}`, answered together. |
| `images` | Pictures: Base64 data URLs (`data:image/png;base64,...`) or `{"content_type", "base64"}` objects. JPEG, PNG, WebP. |
| `audio` | Clips (d1-Omni): data URLs or objects. WAV, MP3, FLAC, OGG. |
| `videos` | Videos: a file as a data URL (decoded with `ffmpeg`, which must be installed), or its frames: `{"frames": [pictures], "fps": 24}`. |
| `files` | llama.cpp's media list: pictures, clips or videos, by content type. |
| `score_readout`, `abstain_below`, `set_size` | Call options, below. Unset, the model's `system_one_config` applies. |

The media head the state in this order: `images`, `videos`, `audio`, then `files`. Remote URLs and paths are refused: send the contents.

### Question types

| `type` | Question | Answer |
| --- | --- | --- |
| `noul` | Yes or no. Optional `criteria`: `{"true": "what yes means", "false": "what no means"}`. | `noul`: P(yes) |
| `choice` | One of the options `criteria` names, `{name: description}` (a null description reads the name). | `choice`, `confidence`, `probabilities` |
| `choice` with `multiple: true` | Any of the options. | `choices` (P(yes) of 0.5 or more), `probabilities` (each option's own P(yes)) |
| `score` | One of 2 to 10 ordered levels, `criteria` lowest first. | `score` (the median level by default), `confidence`, `probabilities`, `legend` |
| `text`, `number`, `date` | A value read from the state; `number` takes an optional `unit`. | The value (a number with its `unit`, a date in ISO 8601), `text` as written, `span`, `found` |
| `number` with `range` | An estimate from `range: [low, high]`, `step` apart (at most 128 values). | `number` (the median), `interval` (p10, p90), `unit` |
| `box` | Where one object is in the one picture. | `box` (`top`, `bottom`, `left`, `right` as fractions of the picture), `found`, `confidence` |
| `boxes` | Every instance in the one picture: `max` reads at most that many (1 to 16, the default). | `boxes` (each `box`, `found`, `confidence`, by left edge then top), `count`, `at_least`, `presence` |

- **Missing values:** a value or box is missing when `found` is under 0.5; its value, `text` and `span` are then null. A found value that cannot be parsed keeps its span with a null value: values are read as written, never converted (`4 %` is 4 with unit `%`).
- **Spans** count Unicode code points of the state, end excluded. A JSON state is rendered with 2-space indentation, and a value read from it also has `path`, the [JSON Pointer](https://www.rfc-editor.org/rfc/rfc6901) of its string.
- **Pictures for boxes:** a request with a `box` or `boxes` question has exactly one picture.
- **Spoken questions** (d1-Omni): the instructions are a clip, `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`.
- `spans` is a hosted-API type the open models do not answer: it is refused with 422.

Calibrate any decision threshold on data from your own use.

### Options

| Option | |
| --- | --- |
| `score_readout` | A score's answer: `median` (default, the first level whose cumulative probability reaches one half), `mean` (the expected level, unrounded) or `argmax`. |
| `abstain_below` | A choice with an explicit "I don't know" option picks it when the best other option holds less than this share of the other options' probability. Off by default. |
| `set_size` | Questions read together after a state in one pass: the model's trained size (16) by default. Larger is faster and costs some accuracy on text. |

### Batch

`POST /v1/systemone/batch` answers many requests in one call, in shared passes:

```json
{"model": "d1-2B", "requests": [{"state": "...", "questions": {...}}, {"state": "...", "questions": {...}}]}
```

It returns `{"model", "responses": [{"answers", "usage"}, ...]}` in order. Separate calls that arrive while the model is busy are also answered together, each failing alone if its request is bad.

### Errors

| Status | When |
| --- | --- |
| 422 | The request does not fit the schema: an unknown type, a missing field, a range without low < high, a step that does not divide the range. |
| 400 | The model cannot answer it: no picture (or several) for a box question, `max` past 16, audio for d1-2B, an unreadable picture or clip, a state past the context. |
| 404 | The model is not loaded. |

## Performance

Measured with `python -m src.engine.openvino.d1.bench` on a 4-vCPU Xeon VM (AMX and AVX-512 bf16, 16 GB): the model card's speed columns, median of warm calls, one model a process. "Decisions" counts the answers whose decision (choice, level, value, count) matches d1's own fp32 PyTorch answers on the integration requests; "max diff" is the largest probability difference to them.

| Export | Disk | Peak memory | One question | 3 questions | 5K-token state | 384 px picture | Box | Boxes | 64 states in one call | 64 mixed-length states | Decisions | Max diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d1-2B fp16 | 4.1 GB | 8.0 GB | 235 ms | 449 ms | 13.3 s | 681 ms | 1.00 s | 1.68 s | 8.6 / s | 2.6 / s | 19/19 | 0.006 |
| d1-2B int8 | 2.0 GB | 5.5 GB | 208 ms | 468 ms | 14.6 s | 863 ms | 950 ms | 1.94 s | 8.2 / s | 2.5 / s | 19/19 | 0.007 |
| d1-2B int4 | 1.4 GB | 4.4 GB | 182 ms | 391 ms | 14.4 s | 820 ms | 961 ms | 2.26 s | 7.2 / s | 2.3 / s | 19/19 | 0.063 |
| d1-Omni-2B fp16 | 4.3 GB | 8.8 GB | 213 ms | 357 ms | 13.2 s | 745 ms | 833 ms | 1.69 s | 8.8 / s | 2.8 / s | 27/27 | 0.003 |
| d1-Omni-2B int8 | 2.1 GB | 6.1 GB | 215 ms | 477 ms | 13.9 s | 767 ms | 842 ms | 1.79 s | 8.1 / s | 2.4 / s | 27/27 | 0.020 |
| d1-Omni-2B int4 | 1.5 GB | 5.0 GB | 209 ms | 409 ms | 13.6 s | 761 ms | 914 ms | 1.82 s | 7.9 / s | 2.2 / s | 25/27 | 0.175 |

- **Use int8 or int4 on CPU.** Both keep d1-2B's decisions at half or a third of fp16's size and memory, and run as fast. On d1-Omni-2B, int4 flipped two near ties of fp32 (the model card ticket's team, billing 0.505 against shipping 0.478; a yes/no at 0.43, read 0.52) and moved one box edge by 0.07; int8 keeps every decision.
- **fp16 needs bf16 hardware on CPU.** With AMX or AVX-512 bf16 (as here) OpenVINO computes in bf16; without, fp16 weights expand to fp32 on first use and d1-Omni-2B peaks past 16 GB. Prefer fp16 on GPUs.
- **Packed passes**: on 64 states of 1 to 16 times a ticket's length, packing the rows instead of padding them to the longest runs 1.5 times as fast (int8: 1.7 to 2.5 states a second on d1-2B, 1.6 to 2.4 on d1-Omni-2B) and peaks 1.9 to 2.3 GB lower.
- **Time grows with tokens**, about 2 to 3 ms a token here: the 5K-token state is compute-bound on 4 cores. Calls on a shared VM vary by up to 2x between runs.

### Memory

Peak memory is mostly the weights, held twice: the IR file mapped from disk (page cache, which the system can drop under pressure) and the copy the plugin repacks for its kernels on first use. On d1-2B int8 that is 1.8 GB mapped and 1.6 GB repacked. On top, a pass needs memory for its activations, linear in its tokens (attention included, on PagedAttention): about 1 GB at 5K tokens.

After a call whose largest pass held more than 2048 tokens, the pipeline releases the plugin's intermediate buffers, which would otherwise stay sized for the largest pass ever run, and after any call past 512 tokens it trims glibc's free memory; smaller calls skip both, which would cost them 10 to 30 ms. On d1-2B int8, after a 5K-token state and 40 requests of other lengths, the process holds 2.4 GB besides the mapped file, against 3.7 GB without either (and 4.0 GB with the dense-mask attention this replaced).

## How it works

Each request is rendered as d1 renders it: the media's placeholder tokens, the state, then up to `set_size` questions packed after it, each ending at its answer slots. One stateless pass of the language model reads many rows, under d1's "set" attention: on the full-attention layers the state and every question read each other both ways and a question never sees another, while the sliding-window and convolution layers stay causal. Option answers are a softmax over their options' tokens at their slot, through the checkpoint's calibrated temperature; reads point at the state's tokens from a start and an end slot; boxes read a presence and four edge distributions. The prompt protocol and answer rules follow Liquid AI's d1 model code, which OpenArc's tests check against at pinned revisions.

### Batching

- **Calls.** Each model has one worker. It takes a call and every call already waiting (up to 64), checks each on its own (a bad call fails alone) and answers the others together. Calls that arrive during a run wait for the next.
- **Rows.** A request becomes one row per `set_size` questions, each holding the media, the state and its questions. A request with more questions than `set_size` reads its state once per row: d1's state reads its row's questions from the third layer on, so rows cannot share it without changing the answers.
- **Media.** A run encodes each picture, video and clip once, one at a time: batching pictures of one size through the vision encoder measured no faster on CPU.
- **Passes.** Rows are packed side by side into one sequence, with no padding, up to 4096 tokens a pass (past a few thousand, a larger pass only takes more memory); a request's rows share a pass unless they alone pass it, and a longer row runs alone. Each token carries its row and its place in it: the convolution layers stop at a row's start, the attention layouts below never cross rows, and positions restart at every row.

### Attention

The language model's attention layers run on OpenVINO's PagedAttention, the op OpenVINO GenAI serves LLMs with, so no layer builds a dense mask or a tokens x tokens score matrix: attention memory grows linearly with the tokens. PagedAttention reads causally; d1's set attention is built from two of its features, sequences that start after blocks another sequence of the same pass wrote, and token groups that read each other both ways. On the full-attention layers each row becomes a view of the whole row as one group (the state's outputs come from it) and a view per question that starts after the state's full blocks, rewrites the state's last partial block and reads the question as one group (the question's outputs come from it). The sliding-window layers read each row in order within the window. The engine builds these layouts per batch (`src/engine/openvino/d1/paged.py`); every pass writes the cache blocks it reads, so one small scratch cache serves every pass and layer.

An IR cannot hold PagedAttention itself (GenAI adds it when it loads a model, too): the export saves a stand-in op with the same inputs, `D1PagedAttention`, which the engine swaps for the real op before compiling. The cache's precision follows the inference precision (bf16 on CPUs with AMX or AVX-512 bf16, f32 otherwise).
