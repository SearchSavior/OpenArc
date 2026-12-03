---
icon: lucide/pen-tool
---

## Unlimited-SVG

[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT) redraws an image as an editable SVG. It is built on DeepSeek-OCR: a SAM + CLIP vision encoder that compresses a 2048 x 2048 view into 1057 tokens, and a DeepSeek-V2 mixture-of-experts decoder (64 experts, 6 active per token) that writes the SVG.

OpenArc serves it with its own OpenVINO export and runtime (`src/engine/openvino/unlimited_svg`), as model type `unlimited_svg` on the `openvino` engine, through `/v1/chat/completions`.

## Export

The export loads the checkpoint with its own remote code, which needs transformers 4.46.3. `uv run --with` provides it for the export without touching OpenArc's environment; serving the exported model needs none of it.

```
uv run --with "transformers==4.46.3" --with addict --with easydict --with einops \
    python -m src.engine.openvino.unlimited_svg.export \
    --model baidu/Unlimited-SVG \
    --output models/Unlimited-SVG-int8 \
    --weight-format int8 \
    --trust-remote-code
```

`--model` takes a Hub id or a local checkpoint folder. `--trust-remote-code` is required: the checkpoint's model code runs during the export.

| `--weight-format` | Language model | Vision, text embeddings |
|---|---|---|
| `int8` (recommended) | int8 asymmetric, per channel | int8 |
| `int4` | int4 asymmetric, group 64 (`--group-size`, `--ratio`, `--sym`) | int8 |
| `fp16` | fp16 | fp16 |

The MoE routers stay at full precision in every format, so quantization does not change which experts run. `int4` is smaller and faster, and on the images tested its SVGs were as good as `int8`'s. See [Performance](#performance).

The output folder holds three IRs and the files the runtime reads:

- `openvino_vision_embeddings_model.xml`: the padded 2048 x 2048 view in, the image's 1057 tokens out.
- `openvino_text_embeddings_model.xml`: token ids to embeddings.
- `openvino_language_model.xml`: the stateful MoE decoder (KV cache in the model's state).
- `tokenizer.json`, `config.json`, `LICENSE` and `openarc_unlimited_svg.json`, which records what was exported and the constants the runtime builds its inputs from.

The export needs about 9 GB of RAM above the downloaded checkpoint and takes a few minutes on CPU.

## Add and load

```
openarc add \
  --model-name unlimited-svg \
  --model-path models/Unlimited-SVG-int8 \
  --engine openvino \
  --model-type unlimited_svg \
  --device CPU \
  --temperature 0 \
  --max-tokens 30000

openarc load unlimited-svg
```

`sampler_config` applies to `unlimited_svg` as it does to `llm` and `vlm`. The model card's guidance:

- **Diagrams, charts, CAD, and other images whose geometry and text must be exact:** `temperature` 0 to 0.3. At 0, decoding is greedy and deterministic.
- **Photos and natural scenes:** `temperature` 0.5 to 0.8, to avoid repetitive loops.

A complex image can take more than 10,000 tokens. The model card uses `max_new_tokens=30000`. A request's `max_tokens` is capped at the model's 32768-token context, less the 1060-token prompt. A response cut short by `max_tokens` has `finish_reason: "length"`.

## Requests

Send one image in the last user message, as a base64 `data:` URL:

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="...")
image = base64.b64encode(open("logo.png", "rb").read()).decode()

response = client.chat.completions.create(
    model="unlimited-svg",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
            {"type": "text", "text": "<image> SVG:"},
        ],
    }],
    temperature=0,
)
svg = response.choices[0].message.content
```

The model was trained on one prompt, `<image> SVG:`, with no chat template. Wrapping it in a chat template makes the model lose the SVG: in testing it answered with no `<svg>` at all, or ran to the token limit. OpenArc therefore builds the prompt verbatim:

- Only the last user message is read. System messages and earlier turns are ignored.
- It must hold exactly one image. URLs other than a base64 `data:image/...` are rejected.
- If its text contains the `<image>` tag, that text is the prompt as written. Without the tag, the prompt is `<image>` followed by the text, or `<image> SVG:` when there is no text. An image with no text is enough.

The image is prepared as the model card does it: EXIF rotation applied, transparency composited onto white, the long side scaled to 2048 and centred on a grey square. There is no tiling.

A request the model cannot answer gets a 400, and the model stays loaded:

- no image, or more than one;
- an image that cannot be decoded;
- `tools`;
- a `response_format` other than `text`;
- `/v1/completions`.

Streaming and cancellation work as for VLMs: closing a streaming request stops its generation.

## Performance

Measured on a 4-core Xeon with AMX, where OpenVINO computes in bf16 by default, at 2048 x 2048:

| `--weight-format` | Size | Vision encoder | Prefill (1060 tokens) | Decode | Peak memory serving |
|---|---|---|---|---|---|
| `int8` | 3.2 GB | 12 to 13 s | about 2 s | about 23 tokens/s | 12.7 GB |
| `int4` | 2.1 GB | 12 to 15 s | about 2.5 s | about 28 tokens/s | 11.2 GB |
| `fp16` | 6.3 GB | 12 to 13 s | about 2 s | about 22 tokens/s | more than 16 GB |

Peak memory is the process's resident memory while it encodes an image, memory-mapped weights included. The vision encoder's activations account for about 3.5 GB of it.

The decoder's experts run as OpenVINO's fused MoE (GatherMatmul), so only the 6 routed experts are computed for each token.

On three test images (an icon, a bar chart and a diagram), the SVGs from every format render as close to the input as those of the reference PyTorch implementation in bf16. Greedy outputs are not token-identical to the reference: rounding in bf16 alone changes some coordinates.
