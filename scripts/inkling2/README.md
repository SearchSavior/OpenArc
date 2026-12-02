# Inkling 2 → OpenVINO

OpenVINO export of Inkling 2 (`thinkingmachines/Inkling-2-Mini`, transformers model type `inkling2_loop`)
through optimum-intel. optimum-intel has no Inkling support yet, so `optimum_inkling2.py` patches it in-process:
import it before calling the usual optimum-intel entry points.

| File | What it does |
| --- | --- |
| `optimum_inkling2.py` | Registers `inkling2_loop` / `inkling2_loop_text` with optimum-intel: export configs, dummy inputs, model patchers, stateful routing, and the `OVModelForVisualCausalLM` runtime class |
| `make_tiny_model.py` | Builds a randomly initialised tiny Inkling 2 Mini (26M params, mostly the 201k vocab) with the real tokenizer / processor |
| `export.py` | `main_export` wrapper (fp32 / fp16 / int8 / int4), plus OpenVINO tokenizer / detokenizer |
| `check_torch_forward.py` | Checks the traceable LM forward against transformers in PyTorch (prefill + cached decode) |
| `check_ov_parity.py` | Checks the exported IR, run with `OVModelForVisualCausalLM`, against transformers: vision features, prefill + stateful decode logits, greedy `generate`, for text and image prompts |

## Requirements

* transformers >= 5.25 (first release with `inkling2_loop`)
* optimum-intel 2.3.0. It pins `transformers<5.16`, so install it with `--no-deps` next to transformers 5.25.
  Its generic decoder export is broken on transformers 5.25 (the `past_key_values` → `cache` rename), but the
  Inkling path does not use it.
* openvino / openvino-tokenizers 2026.5, nncf, torch, torchvision (for the image processor), tiktoken, pillow

This was developed in a separate venv. The project's `uv.lock` pins transformers 5.0 / openvino 2026.3, and
`uv sync` was not run.

## Usage

```bash
python make_tiny_model.py --output tiny-inkling2-mini
python check_torch_forward.py --model tiny-inkling2-mini --prompt-len 40
python export.py --model tiny-inkling2-mini --output tiny-inkling2-mini-ov
python check_ov_parity.py --model tiny-inkling2-mini --ov-model tiny-inkling2-mini-ov
```

```python
import optimum_inkling2  # noqa: F401
from optimum.intel import OVModelForVisualCausalLM
model = OVModelForVisualCausalLM.from_pretrained("tiny-inkling2-mini-ov")
```

## Exported layout

```
openvino_language_model.xml           inputs_embeds, attention_mask, position_ids, beam_idx -> logits   (stateful)
openvino_text_embeddings_model.xml    input_ids -> inputs_embeds (token embedding + its RMSNorm)
openvino_vision_embeddings_model.xml  pixel_values, interp_indices, interp_weights, vision_position_ids
                                      -> last_hidden_state (one row per image placeholder token), one image per call
openvino_tokenizer.xml / openvino_detokenizer.xml
```

* **Loop**: the middle layers (`loop_layer_index_start:end`) run `loop_num_passes` times with shared weights. The
  passes are unrolled in the graph, and every pass of a looped layer has its own cache slot, as in transformers.
  That gives `num_hidden_layers + (passes - 1) * num_loop_layers` slots: 48 for Inkling-2-Mini, 10 for the tiny model.
* **State per slot**: a key / value cache plus 4 short-convolution states (key, value, post-attention, post-MLP) of
  `conv_kernel_size - 1` tokens. All of them become OpenVINO states (the "hybrid SSM" stateful path of
  optimum-intel), so the IR exposes only the standard VLM language model inputs.
* **Sliding-window layers** keep a full KV cache. The window is applied through the mask.
* **MoE** experts use optimum-intel's dense `ov_batched_mm` implementation, so the graph has no data-dependent expert loop.
* **Vision**: the bilinear position-embedding taps and the 2D rope positions are computed on the host with the same
  transformers helpers the model uses (`inkling2_vision_host_inputs`), so the graph has no Python logic on
  `image_grid_thw`.
* **Weight compression** (`--weight-format int8|int4`): the MoE router and the loop message gates (kept in fp32 by
  transformers) stay uncompressed. int4 uses `group_size_fallback="adjust"` because a few Inkling-2-Mini matmuls
  aren't multiples of 128 wide (relative-bias `d_rel=16`, vision patch embedding 1200).
* Not exported: the MTP (multi-token prediction) heads in `mtp.safetensors`.

## Verified (tiny model, CPU, `INFERENCE_PRECISION_HINT=f32`)

* fp32 IR vs transformers: vision features ≈5e-8, prefill and 4 stateful decode steps ≈5e-7 max abs logit diff.
  This holds for a text prompt longer than the sliding window and `rel_extent`, and for an image prompt.
  Greedy `generate` is identical, including a left-padded batch of 2.
* fp16 and int8 IRs: greedy `generate` identical. int4 exports and runs, but greedy tokens drift after a few steps.
  That is expected on a random tiny model whose logits are nearly uniform.
* The OpenVINO tokenizer matches the HF tokenizer.

CPUs with bf16 support default to bf16 inference precision. Pass `ov_config={"INFERENCE_PRECISION_HINT": "f32"}`
for exact comparisons.

## Known gaps

* **The released checkpoint can't be exported yet.** `thinkingmachines/Inkling-2-Mini` (and `unsloth/Inkling-2-Mini`)
  are ModelOpt NVFP4 / MXFP8 checkpoints (`quant_method: "modelopt"`). transformers has no `modelopt` quantizer.
  It warns and would load the packed tensors as plain weights, so `export.py` refuses such checkpoints. A
  dequantization step (NVFP4 / MXFP8 → bf16 safetensors) is needed first.
* OpenVINO GenAI's `VLMPipeline` does not know this architecture. Use the optimum-intel runtime class registered here.
* Not validated on GPU / NPU, and not on the full-size model (bf16 needs ~53 GB RAM to load for export).
