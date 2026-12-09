---
icon: lucide/code
---

# API Usage

Request-time parameters are supplied per request via `extra_body` on the OpenAI-compatible API. Values set here override the model's config block in `config.yaml` (see [Configuration](configure.md)); anything omitted falls back to the config block, then the built-in defaults.

## Qwen3-TTS

Qwen3-TTS has three modes, selected by `model_type` in `config.yaml` (`qwen3_tts_custom_voice`, `qwen3_tts_voice_design`, `qwen3_tts_voice_clone`). Inference parameters (speaker, voice description, reference audio, sampling settings) are supplied per-request via the API.

CPU and GPU device are supported.

When GPU is selected as device, part of the model still runs on CPU.

Supported languages: `english`, `chinese`, `japanese`, `korean`, `german`, `french`, `spanish`, `italian`, `portuguese`, `russian`, `beijing_dialect`, `sichuan_dialect`. Pass `None` to auto-detect. See `demos/qwen3_tts_example.py` for a full request example.

### Custom Voice

Pick a predefined speaker at inference time (`serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`):

```python
import os
from openai import OpenAI
from pathlib import Path

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key=os.environ["OPENARC_API_KEY"],
)

response = client.audio.speech.create(
    model="<model-name>",
    input="Hello, this is a test.",
    extra_body={
        "openarc_tts": {
            "qwen3_tts": {
                # --- content ---
                "input": "Hello, this is a test.",
                "speaker": "uncle_fu",       # serena, vivian, uncle_fu, ryan, aiden, ono_anna, sohee, eric, dylan
                "instruct": None,            # optional style instruction e.g. "Speak slowly and clearly."
                "language": "english",       # None to auto-detect
                # --- sampling ---
                "max_new_tokens": 2048,
                "do_sample": True,
                "top_k": 50,
                "top_p": 1.0,
                "temperature": 0.9,
                "repetition_penalty": 1.05,
                "non_streaming_mode": True,
                "subtalker_do_sample": True,
                "subtalker_top_k": 50,
                "subtalker_top_p": 1.0,
                "subtalker_temperature": 0.9,
                # --- streaming ---
                "stream": True,
                "stream_chunk_frames": 50,
                "stream_left_context": 25,
            }
        }
    },
)

Path("speech.wav").write_bytes(response.content)
```

### Voice Design

Describe the voice in free-form text at inference time:

```python
import os
from openai import OpenAI
from pathlib import Path

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key=os.environ["OPENARC_API_KEY"],
)

response = client.audio.speech.create(
    model="<model-name>",
    input="Hello, this is a test.",
    voice="alloy",
    extra_body={
        "openarc_tts": {
            "qwen3_tts": {
                # --- content ---
                "input": "Hello, this is a test.",
                "voice_description": "A calm, deep male voice with a slight British accent.",
                "language": "english",       # None to auto-detect
                # --- sampling ---
                "max_new_tokens": 2048,
                "do_sample": True,
                "top_k": 50,
                "top_p": 1.0,
                "temperature": 0.9,
                "repetition_penalty": 1.05,
                "subtalker_do_sample": True,
                "subtalker_top_k": 50,
                "subtalker_top_p": 1.0,
                "subtalker_temperature": 0.9,
                # --- streaming ---
                "stream": True,
                "stream_chunk_frames": 300,
                "stream_left_context": 25,
            }
        }
    },
)

Path("speech.wav").write_bytes(response.content)
```

### Voice Clone

Provide a reference WAV at inference time to clone a speaker:

```python
import base64
import os
from openai import OpenAI
from pathlib import Path

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key=os.environ["OPENARC_API_KEY"],
)

ref_audio_b64 = base64.b64encode(Path("reference.wav").read_bytes()).decode()

response = client.audio.speech.create(
    model="<model-name>",
    input="Hello, this is a test.",
    voice="alloy",
    extra_body={
        "openarc_tts": {
            "qwen3_tts": {
                # --- content ---
                "ref_audio_b64": ref_audio_b64,
                "ref_text": "Transcript of the reference audio.",  # optional, enables ICL
                "x_vector_only": False,      # True = x-vector only, skips ICL even if ref_text is set
                "instruct": None,            # optional style instruction
                "language": "english",       # None to auto-detect
                # --- sampling ---
                "max_new_tokens": 2048,
                "do_sample": True,
                "top_k": 50,
                "top_p": 1.0,
                "temperature": 0.9,
                "repetition_penalty": 1.05,
                "subtalker_do_sample": True,
                "subtalker_top_k": 50,
                "subtalker_top_p": 1.0,
                "subtalker_temperature": 0.9,
                # --- streaming ---
                "stream": True,
                "stream_chunk_frames": 300,
                "stream_left_context": 25,
            }
        }
    },
)

Path("speech.wav").write_bytes(response.content)
```

## Qwen3-ASR

Qwen3-ASR long-form transcription — supports Qwen3-ASR-0.6B. Audio is chunked automatically at silence boundaries up to `max_chunk_sec` (default `30s`). This is not a hard limit; chunking happens dynamically based on the energy of the audio.

Chunking can be configured on a per-request basis via `openarc_asr` in the request body for `/v1/audio/transcriptions`. Anything not set falls back to the model's `qwen3_asr_config` block in `config.yaml`, then the built-in defaults.

These `extra_body` options are OpenArc-specific, so third-party tools will not expose them; pass them yourself. Per-request tinkering works on both CPU and GPU. At this time NPU device is unsupported.

```python
import json
import os
from pathlib import Path
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key=os.environ["OPENARC_API_KEY"],
)

with Path("audio.wav").open("rb") as f:
    response = client.audio.transcriptions.create(
        model="<model-name>",
        file=f,
        response_format="verbose_json",
        # Optional. Values below are used as defaults if `openarc_asr` is not provided.
        extra_body={
            "openarc_asr": json.dumps({
                "qwen3_asr": {
                    "language": None,         # auto-detect, or e.g. "english"
                    "max_tokens": 1024,       # max tokens per chunk
                    "max_chunk_sec": 30.0,    # max audio chunk length in seconds
                    "search_expand_sec": 5.0, # silence-search window expansion
                    "min_window_ms": 100.0,   # minimum silence window in ms
                }
            })
        },
    )

print(response.text)
```

## Qwen4-MoE (images and video, pure OpenVINO)

Qwen4-MoE (`"model_type": "qwen4_moe"` in `config.json`) runs on its own engine, written in the OpenVINO Python API with
no OpenVINO GenAI dependency. At load time it builds the language model, the text and n-gram embeddings and the
three vision models (patch embedding, position table, ViT blocks + merger) as `ov.Model`s directly from the Hugging
Face safetensors. It then applies the paged-attention transformation and compiles the models. The language model runs
on a paged KV / linear-attention cache managed in Python. All input preprocessing (chat template, tokenizer, image
and video processors, M-RoPE positions, vision-tower side inputs) runs in Python with the model's own Hugging Face
processors.

The graphs are built to match what `optimum-cli export openvino` produces, so the CPU and GPU plugins select the same
kernels and graph passes as for `VLMPipeline` on an exported IR. Weight compression is requested through the
`WEIGHT_*` keys described below.

Load it as a VLM with `engine: openvino` and `model_path` pointing at the Hugging Face checkpoint. An `ovgenai`
VLM load of a qwen4_moe checkpoint is routed to this engine too.

```
openarc add \
  --model-name qwen4-moe \
  --model-path /mnt/models/Qwen4-MoE \
  --engine openvino \
  --model-type vlm \
  --device GPU \
  --tool-call-parser qwen35 \
  --cache-dir /mnt/cache/qwen4-moe \
  --runtime-config '{"WEIGHT_FORMAT": "int4", "WEIGHT_GROUP_SIZE": 128, "WEIGHT_SYM": true}' \
  --max-num-batched-tokens 2048
```

- `runtime_config` is passed to `compile_model`. These engine keys are removed from it first:
    - `WEIGHT_FORMAT` (`int8` or `int4`), `WEIGHT_GROUP_SIZE` (default 128), `WEIGHT_RATIO` (default 1.0) and
      `WEIGHT_SYM` request NNCF weight compression, with the settings `optimum-cli ... --weight-format` uses:
        - language model: `INT8_ASYM`, or `INT4_SYM`/`INT4_ASYM` with group size and ratio;
        - other models: `INT8_SYM`.
    - Compression needs `nncf`. Without `WEIGHT_FORMAT` the weights stay in the checkpoint's precision, as an fp16
      export does.
- `cache_dir` stores the built (and compressed) IR, so later loads skip the build, and also serves as the compiled-blob
  `CACHE_DIR`.
- `scheduler_config`:
    - `max_num_batched_tokens` is the prefill chunk size.
    - `enable_prefix_caching` (default on) reuses the cached prompt when the next request extends it, as in a
      multi-turn chat.
    - `num_kv_blocks` / `cache_size` (GB) cap the cache.
- Not supported: `draft_model_path` (MTP / speculative decoding) and `response_format` enforcement. Requests run one at
  a time.

Next to `text`, a user message accepts these content items. Media must be base64 data URLs:

```python
import base64
import os
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key=os.environ["OPENARC_API_KEY"])

def data_url(path, mime):
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()

response = client.chat.completions.create(
    model="qwen4-moe",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": data_url("cat.png", "image/png")}},
            # an encoded video, decoded with PyAV (pip install av) or OpenCV; "fps" optionally overrides the
            # container's frame rate
            {"type": "video_url", "video_url": {"url": data_url("clip.mp4", "video/mp4")}},
            # or a video as already-decoded frames, with the rate they were taken at
            {"type": "video", "video": [data_url(f"frame{i}.jpg", "image/jpeg") for i in range(8)], "fps": 2},
            {"type": "text", "text": "What does the cat do in the clip?"},
        ],
    }],
)
print(response.choices[0].message.content)
```

Images go through the checkpoint's image processor (`preprocessor_config.json`). Videos go through the Qwen3-VL video
processor (`video_preprocessor_config.json`, or its defaults), which samples the frames; each temporal group is
labelled in the prompt with its timestamp. Metrics include `preprocess (s)` and `vision_encode (s)`. An image or video
that cannot be decoded fails only that request with HTTP 400, and the model stays loaded.
