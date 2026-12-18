OpenArc uses a YAML based configuration system! Models are added to `config.yaml` with `openarc add`, which writes the config blocks documented below. Configuration options set here override hardcoded defaults, but can be overridden at request time. For example, if you are in openwebui but need higher `max_tokens` than what you set in the config, you can raise that value in openwebui and that value will override the config saved in `config.yaml` for that request.


## Config Blocks

There are a few different blocks in a models config that accept different parameters. Some will be common across implementations while others are specific. `openarc add` writes to these blocks; `openarc add --help` shows one help panel per key.

### load_config
- engine: ovgenai, openvino, optimum
- model_type: llm, vlm, whisper, kokoro, emb, rerank, qwen3_tts_*, diffusion; with `--engine openvino`, the
  checkpoint's own `config.json` `model_type` (see [the table below](#vlm-without-openvino-genai-engine-openvino))
- device: device for this model
- tool_call_parser: gemma4, qwen35, hermes
- max_model_len: openvino VLM engine only; see [max_model_len](#max_model_len)

### scheduler_config

These are knobs to directly control performance. you can read more in the documentation upstream [here](https://openvinotoolkit.github.io/openvino.genai/docs/category/optimization-techniques) 

- max_num_batched_tokens:
- num_kv_blocks:
- cache_size:
- num_linear_attention_blocks:
- cache_interval_multiplier:
- dynamic_split_fuse:
- enable_prefix_caching:
- use_cache_eviction:
- use_sparse_attention:

Openvino genai does a graph transformation in the pipeline, which adapts the model graph in place to choose a different codepath at runtime. The long load time on first load 

### runtime_config


runtime_config is an OpenArc entrypoint to the *properties* way of configuring openvino runtime. These settings allow users to tune the behavior of openivno runtime without needing to change application logic and are meant to be "portable", requring no code changes. Since OpenArc 

OpenArc does not validate these, and OpenVINO upstream does not provide a way to check the behvaior of these settings in all cases. They can help you access hardware features not available to all devices like `SCHEDULING_CORE_TYPE` for more recent Intel CPUs, debug numerical precision issues with `INFERENCE_PRECISION_HINT` or control `KV_CACHE_PRECISION`.

*properties* have the worst documentation in all of OpenVINO ecosystem, yet they are used everywhere in the openvino_notebooks, PRs and sometimes are even hardcoded depending on the needs of OpenVINO team. In that way, poking at these settings can drastically change performance but have less knobs than users of projects like `llama.cpp`, `vllm`, `sglang` are used to tinkering with. Additionally, some setting like `NUM_STREAMS` or ``


| Property | Values | Notes |
|---|---|---|
| `OFFLOAD_RATIO` | `0-100` | CPU offload |
| `ATTENTION_BACKEND` | `SDPA`, `PA` | |
| `KV_CACHE_PRECISION` | `u4`, `u8`, `f16`, `f32` | |
| `PERFORMANCE_HINT` | `LATENCY`, `THROUGHPUT` | |
| `EXECUTION_MODE_HINT` | `ACCURACY`, `PERFORMANCE` | |
| `INFERENCE_PRECISION_HINT` | `f16`, `f32` | |
| `MODEL_DISTRIBUTION_POLICY` | `TENSOR_PARALLEL`, `PIPELINE_PARALLEL` | |
| `ACTIVATIONS_SCALING_FACTOR` | | |
| `DYNAMIC_QUANTIZATION_GROUP_SIZE` | integer | |
| `ENABLE_HYPER_THREADING` | bool | defaults to true |
| `SCHEDULING_CORE_TYPE` | `ANY_CORE`, `ECORE_ONLY`, `PCORE_ONLY` | |
| `LOG_LEVEL` | `ERR`, `WARN`, `INFO`, `DEBUG`, `TRACE` | requires building openvino with DEBUG_CAPS=ON |


### sampler_config 

Request defaults for sampling, applied to `llm` and `vlm` models only. Anything set here can be overridden per request.

| Field | Default | Description |
|---|---|---|
| `temperature` | `1.0` | Sampling temperature; higher values increase randomness |
| `top_k` | `50` | Top-k sampling cutoff |
| `top_p` | `1.0` | Nucleus sampling probability cutoff |
| `repetition_penalty` | `1.0` | Penalty for repeating sequences of tokens |
| `frequency_penalty` | none | Penalty for repeated tokens |
| `presence_penalty` | none | Flat penalty for tokens which appeared at least once |
| `max_tokens` | `16384` | Maximum number of tokens to generate |
| `seed` | none | Fix the RNG seed; same prompt returns the same text |
| `chat_template_kwargs` | empty | Additional arguments to apply to the chat template (e.g. `enable_thinking: true`) |

## Example Configs

`openarc add` writes a model entry to `config.yaml`. Each help panel in `openarc add --help` is one config.yaml key: a flag is written to the key that backs it for the chosen `--model-type`, and a flag that does not apply to that model type is rejected. Only flags you actually pass are written, so everything else keeps its built-in default. Boolean options are plain flags (pass them to enable); options that take an object, like `--runtime-config` and `--chat-template-kwargs`, accept a JSON string.

### LLM

```
openarc add \
  --model-name qwen35-08b \
  --model-path /mnt/models/Qwen3.5-0.8B-int8-asym-ov \
  --engine ovgenai \
  --model-type llm \
  --device CPU \
  --tool-call-parser qwen35 \
  --runtime-config '{"PERFORMANCE_HINT": "LATENCY"}' \
  --max-num-batched-tokens 2048 \
  --temperature 0.7 \
  --top-k 40 \
  --top-p 0.95 \
  --repetition-penalty 1.05 \
  --max-tokens 1024 \
  --chat-template-kwargs '{"enable_thinking": true}'
```

### VLM

```
openarc add \
  --model-name qwen35-08b \
  --model-path /mnt/models/Qwen3.5-0.8B-int8-asym-ov \
  --engine ovgenai \
  --model-type vlm \
  --device CPU \
  --tool-call-parser qwen35 \
  --runtime-config '{"PERFORMANCE_HINT": "LATENCY"}' \
  --temperature 0.7 \
  --top-k 40 \
  --top-p 0.95 \
  --repetition-penalty 1.05 \
  --max-tokens 1024
```

#### VLM without OpenVINO GenAI (`--engine openvino`)

`--engine openvino` loads a vision-language model on OpenArc's own runtime instead of
`openvino_genai.VLMPipeline`. The model is registered by what it is: `--model-type` is the `model_type` its
`config.json` declares (`qwen3_5`, `gemma4`, ...), not `vlm`. It runs the optimum-intel export directly, and needs neither OpenVINO GenAI nor
transformers at runtime:

- **Preprocessing (CPU)** reads only the export's JSON files: `tokenizer.json` through the Hugging Face `tokenizers`
  library, the chat template through jinja2, and the image / video processor configs. Each model expands its
  media placeholders and computes pixels itself (numpy + PIL). Control tokens written inside message text, such as
  `<tool_call>` or `<|image_pad|>`, are encoded as plain text together with the text around them, as the model saw
  such text in training (this matches Qwen4's reference encoder id for id). Only the tokens the template writes keep
  their ids; this holds for the model's boundary tokens too, such as `<think>` sent to an Instruct model
  whose template never writes it.
- **Inference (device)** runs the vision IRs and a paged-attention language model. The runtime never sees grids, crops or
  placeholder tokens: it runs the encoder jobs it is given and writes their rows into the prompt.
- **Token ids** are fixed per model: each one has an enum of the literal ids OpenArc slices at (media
  placeholders, `<think>`, `<tool_call>`, Gemma 4 channels, Muse Glimmer headers, newlines). At load the checkpoint's
  `tokenizer.json` and `config.json` must agree with that enum, or the model is refused.
- **Output parsing** splits generated token ids into `reasoning_content`, `content` and `tool_calls` by comparing
  them with the enum, before anything is detokenized; the decoded text is never inspected. Only an isolated
  tool-call slice is decoded and read as JSON / XML. A template newline that is its own token next to a boundary is
  dropped by id; one the vocabulary fuses into a word (Qwen2's `".\n"`) stays in the text. The model selects
  the format, so `--tool-call-parser` is ignored.
  Tool calls are streamed whole, one delta per call, once the call's closing token arrives. A call cut off by
  `max_tokens` comes back as content.
- Requests carrying `input_ids` are used exactly as given (text only: media need messages).

Each supported model has one OpenArc definition (`ArcModelDesc`), selected by the registered `--model-type`. At load
the export is checked against it in three steps, and refused with what differs:

1. **Config:** `config.json` must declare that `model_type`, and its `architectures` the definition's class.
2. **Token ids:** `tokenizer.json` and `config.json` must hold the definition's token ids.
3. **Graphs:** the set of IR files, the language model's inputs, its cache state kinds (KV, conv, gated-delta, QSA
   index caches), the layout of its `position_ids`, the vision encoder's inputs and whether the language model
   routes experts must be the definition's. When they are another model's, the error says which.

| `--model-type` | Class in `config.json` | Releases | Images | Videos |
| --- | --- | --- | --- | --- |
| `qwen3_vl` | `Qwen3VLForConditionalGeneration` | Qwen3-VL | yes | yes |
| `qwen3_5` | `Qwen3_5ForConditionalGeneration` | Qwen3.5 | yes | yes |
| `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` | Qwen3.5 MoE | yes | yes |
| `qwen4` | `Qwen4ForConditionalGeneration` | Qwen4 | yes | yes |
| `qwen4_exp` | `Qwen4ExpForConditionalGeneration` | Qwen3.8-Flash-Next | yes | yes |
| `qwen4_moe` | `Qwen4MoeForConditionalGeneration` | Qwen4 MoE | yes | yes |
| `gemma4` | `Gemma4ForConditionalGeneration` | Gemma 4 E2B / E4B / 31B / 26B-A4B | yes | yes |
| `gemma4_unified` | `Gemma4UnifiedForConditionalGeneration` | Gemma 4 12B | yes | yes |
| `muse_glimmer` | `MuseGlimmerForConditionalGeneration` | Muse Glimmer | yes | yes |
| `minicpmv4_7` | `MiniCPMV4_7ForConditionalGeneration` | MiniCPM-V 4.7 | yes | yes |
| `lfm3_vl` | `Lfm3VlForConditionalGeneration` | LFM3-VL | yes | yes |
| `lfm3_omni` | `Lfm3OmniForConditionalGeneration` | LFM3-Omni | yes | yes (no audio in or out) |

Qwen4 MoE and Qwen3.8-Flash-Next export the same graphs; only their `config.json` tells them apart. Earlier MiniCPM
releases (V 2.6, o 2.6, V 4.5, V 4.6, OCR) are not supported.

```
openarc add \
  --model-name qwen35-08b-ov \
  --model-path /mnt/models/Qwen3.5-0.8B-int8-asym-ov \
  --engine openvino \
  --model-type qwen3_5 \
  --device GPU
```

- `--runtime-config` properties apply to every IR, for example `{"KV_CACHE_PRECISION": "u8"}`. On CPU, `u8` and `u4`
  caches take about a quarter and a sixth of the `f32` memory.
- `scheduler_config.max_num_batched_tokens` sets the prefill chunk size. The other scheduler keys (`cache_size`,
  `num_kv_blocks`, prefix caching, eviction, `max_num_seqs`) are ignored with a warning: this engine runs one request
  at a time and sizes its cache with `max_model_len`.

#### max_model_len

`max_model_len` is the most tokens one request may hold, prompt and generated tokens together, as in vLLM.

- The KV cache for `max_model_len` tokens is reserved once, when the model loads, and kept until it unloads.
  Requests never allocate cache memory.
- If that cache does not fit in the device's free memory (host `MemAvailable` on CPU, unallocated device memory on
  GPU, after the model is compiled), the load fails and the error names the longest length that would fit.
- A prompt with `max_model_len` tokens or more is refused with HTTP 400; the model stays loaded.
- `max_tokens` is capped at `max_model_len` minus the prompt. A request that sets no `max_tokens` may generate all of
  that.

| Value | Meaning |
| --- | --- |
| unset | The model's own limit: the smallest of `max_position_embeddings` and the other length keys in `config.json` (`text_config` for multimodal models), times a RoPE scaling `factor` that extends it. |
| `32768`, `32k`, `32K`, `1M` | That many tokens: lowercase suffixes are decimal (`32k` = 32000), uppercase binary (`32K` = 32768). At most the model's own limit; set `OPENARC_ALLOW_LONG_MAX_MODEL_LEN=1` to go past it. |
| `auto` or `-1` | The model's own limit, or the longest that fits in free memory. |

The model's own limit is usually far more than a desktop GPU holds (262144 tokens for Qwen3.5 and Qwen3-VL), so set
`max_model_len` or `auto` for those, or quantize the cache.

```
openarc add --model-name qwen3-vl-2b --model-path /mnt/models/Qwen3-VL-2B-ov \
  --engine openvino --model-type qwen3_vl --device GPU --max-model-len 32K
```

A video is sent as already-sampled frames:

```json
{"type": "video", "video": ["data:image/jpeg;base64,...", "data:image/jpeg;base64,..."], "fps": 2.0}
```

`fps` is the rate the frames were sampled at; it sets the timestamps the prompt carries (default 24, as in
transformers). `frames_indices` (the frames' positions in the source video) is optional.

Not supported on this engine yet:

- `response_format` with `json_object` / `json_schema` (rejected with HTTP 400)
- speculative decoding (a draft model is ignored)
- prefix caching

Tests: `tests/unit/test_openvino_vlm_hub_*` check preprocessing and output parsing on each supported checkpoint's
Hub JSON files (no weights, transformers or OpenVINO). `tests/integration/test_openvino_vlm_hf_processor_integration.py`
holds the prompt text, token ids and pixels to the latest transformers processors. `tests/tiny_vlm` runs tiny exports
end to end on CPU against the Hugging Face torch models; `tests/tiny_vlm/test_paged_runtime.py` checks the
paged-attention transformation, the cache layout and the load-time reservation on every tiny export, and
`test_paged_runtime_gpu.py` does the same on an Intel GPU (`pytest -m gpu`, skipped without one).

### Kokoro

OpenArc supports kokoro! Support in openvino has improved since I first implemented this model, so its possible we should look into review.

```
openarc add \
  --model-name kokoro-82m \
  --model-path /mnt/models/Kokoro-82M-ov \
  --engine ovgenai \
  --model-type kokoro \
  --device CPU \
  --voice af_sarah \
  --voice-blend af_heart:0.7,af_nicole:0.3 \
  --lang-code a \
  --speed 1.0 \
  --character-count-chunk 400 \
  --response-format wav
```

### Qwen3-ASR

Another great model for ASR task. THe below settings around chunking have model-specific audio chunking logic which adapt and improve on what Qwen-Team released at launch- we study the energy of audio to choose when to slice up to `max_chunk_sec`, so you rarely hit `30` seconds. Therefore `max_chunk_sec` is a unit of inference, and performance should be judged by how long it takes to process a window.

Reference Implementation lives at [SearchSavior/Qwen3-ASR-OpenVINO](https://github.com/SearchSavior/Qwen3-ASR-OpenVINO)

```
openarc add \
  --model-name qwen3-asr \
  --model-path /mnt/models/Qwen3-ASR-ov \
  --engine ovgenai \
  --model-type qwen3_asr \
  --device GPU.0 \
  --max-tokens 1024 \
  --max-chunk-sec 30.0 \
  --search-expand-sec 5.0 \
  --min-window-ms 100.0
```

### Whisper

Whisper has no config block; audio arrives per request, so only load-time options apply.

```
openarc add \
  --model-name whisper-large-v3 \
  --model-path /mnt/models/whisper-large-v3-int8-ov \
  --engine ovgenai \
  --model-type whisper \
  --device GPU.0 \
  --runtime-config '{"PERFORMANCE_HINT": "LATENCY"}'
```

### Qwen3-TTS

All 3 flavors of qwen3-tts are supported, with a rich set of configuration options. PRs to improve performance or other enhancements are welcome

Qwen3-TTS family models process audio and text in an interleaved way, leveraging the reasoning of the Qwen3-0.6b language model backbone to augment the latents produced up to that point; then, Qwen team trains a streaming audio codec decoder with multi-token prediction heads that spit audio into a tokenizer.

If you want to learn more or contribute improvements, check out my reference implementation [SearchSavior/Qwen3-TTS-OpenVINO](https://github.com/SearchSavior/Qwen3-TTS-OpenVINO).

#### Custom Voice

```
openarc add \
  --model-name qwen3-tts-custom \
  --model-path /mnt/models/Qwen3-TTS-CustomVoice-ov \
  --engine ovgenai \
  --model-type qwen3_tts_custom_voice \
  --device GPU.0 \
  --max-new-tokens 2048 \
  --do-sample \
  --top-k 50 \
  --top-p 1.0 \
  --temperature 0.9 \
  --repetition-penalty 1.05 \
  --non-streaming-mode \
  --subtalker-do-sample \
  --subtalker-top-k 50 \
  --subtalker-top-p 1.0 \
  --subtalker-temperature 0.9 \
  --stream \
  --stream-chunk-frames 300 \
  --stream-left-context 25 \
  --speaker chelsie \
  --instruct "Sound cheerful."
```

#### Voice Clone

Use `--model-type qwen3_tts_voice_clone` and add these flags to the shared set above:

```
  --ref-text "Transcript of the reference clip." \
  --instruct "Speak slowly."
```

Passing `--x-vector-only` skips ICL even when `--ref-text` is set.

#### Voice Design

Use `--model-type qwen3_tts_voice_design` and add:

```
  --voice-description "A red furry muppet with an orange nose."
```

### Diffusion

Text-to-image models (Stable Diffusion, SDXL) generate images through the `/v1/images/generations` endpoint. Request defaults set here are overridden per request. `strength` drives image-to-image and is rejected by the text-to-image route. Leave `--seed` unset and the server draws a random seed per request, so generations are non-deterministic; set `--seed` to make them reproducible.

```
openarc add \
  --model-name SD1.5 \
  --model-path /mnt/models/stable-diffusion-v1-5-fp16-ov \
  --engine ovgenai \
  --model-type diffusion \
  --device CPU \
  --guidance-scale 7.5 \
  --num-inference-steps 30 \
  --num-images-per-prompt 1 \
  --height 512 \
  --width 512 \
  --seed 42
```
