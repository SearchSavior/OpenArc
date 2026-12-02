# Inkling 2 → OpenVINO

OpenVINO export of Inkling 2 (`thinkingmachines/Inkling-2-Mini`, transformers model type `inkling2_loop`)
through optimum-intel. optimum-intel has no Inkling support yet, so `optimum_inkling2.py` patches it in-process:
import it before calling the usual optimum-intel entry points.

| File | What it does |
| --- | --- |
| `optimum_inkling2.py` | Registers `inkling2_loop` / `inkling2_loop_text` with optimum-intel: export configs, dummy inputs, model patchers, stateful routing, and the `OVModelForVisualCausalLM` runtime class |
| `make_tiny_model.py` | Builds a randomly initialised tiny Inkling 2 Mini (26M params, mostly the 201k vocab) with the real tokenizer / processor. `--quantized` writes it in the released NVFP4 / MXFP8 ModelOpt format |
| `export.py` | `main_export` wrapper (fp32 / fp16 / int8 / int4), plus OpenVINO tokenizer / detokenizer. Takes the released NVFP4 checkpoint directly |
| `remote_safetensors.py` | Reads single tensors (or their first experts) of a Hub safetensors file with HTTP range requests |
| `measure_int4_error.py` | Re-quantization error of int4 (several group sizes) on real experts of the release, fetched by range requests |
| `check_torch_forward.py` | Checks the traceable LM forward against transformers in PyTorch (prefill + cached decode) |
| `check_ov_parity.py` | Checks the exported IR, run with `OVModelForVisualCausalLM`, against transformers: vision features, prefill + stateful decode logits, greedy `generate`, for text and image prompts. `--lossy` for int8 / int4 exports (cosine similarity, top-1 agreement) |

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

Released NVFP4 checkpoint → int4 (and its tiny replica):

```bash
python export.py --model thinkingmachines/Inkling-2-Mini --output Inkling-2-Mini-int4-ov --weight-format int4

python make_tiny_model.py --output tiny-inkling2-mini-nvfp4 --quantized --logit-scale 40
python export.py --model tiny-inkling2-mini-nvfp4 --output tiny-nvfp4-int4-ov --weight-format int4
python check_ov_parity.py --model tiny-inkling2-mini-nvfp4 --ov-model tiny-nvfp4-int4-ov --lossy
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

## Released checkpoint: NVFP4 / MXFP8 → int4

`thinkingmachines/Inkling-2-Mini` is a ModelOpt checkpoint. Only the MoE experts are quantized: layers 0–19 are NVFP4,
layers 20–23 are MXFP8, and everything else is bf16 (some fp32).

* **NVFP4**: two E2M1 codes per byte (even column in the low nibble), one E4M3 scale per 16 columns, and a per-expert
  factor `amax / outer_scale_denominator` (denominator 2688 = 6 × 448). Block scales use the "four over six" rule.
* **MXFP8**: E4M3 values with one UE8M0 power-of-two scale per 32 columns.

transformers 5.25 dequantizes both formats while loading (`Inkling2LoopDequantizeExperts` in its conversion mapping).
The "Unknown quantization type, got modelopt" warning only means no quantized kernels are attached. The export
therefore traces a bf16 model, and `--weight-format int4` re-compresses it with NNCF. `optimum_inkling2` removes the
stale `modelopt` entry from the loaded config, because the OpenVINO PyTorch frontend fails on it.

**Re-quantization error** (`measure_int4_error.py`, relative Frobenius error vs the dequantized checkpoint, 4 experts
of layers 0, 10, 19 (NVFP4) and 20, 23 (MXFP8); NNCF round to nearest):

| | group 16 | 32 | 64 | 128 (default) |
| --- | --- | --- | --- | --- |
| int4 asym (default) | 7.3% | 8.4% | 9.4% | 10.4% |
| int4 sym | 8.9% | 9.4% | 10.1% | 10.8% |

int8 per-channel is 0.8%. The numbers are about the same for every layer and for both source formats, because an
NVFP4 / MXFP8 grid cannot be expressed on a uniform int4 grid. Use `--group-size 32` (or 64) to trade size for accuracy.

NNCF's `NVFP4` mode (e4m3 scales per 16 values) reproduces the NVFP4 experts almost exactly (0.02% error on layer 0,
which runs on the OpenVINO CPU plugin), but not the MXFP8 ones (10%). `export.py` does not offer it, because optimum-intel's
weight compression config does not expose that mode.

Memory: the export loads the dequantized model in bf16, so it needs about 53 GB of RAM plus tracing overhead.
`--weight-format fp32` loads it in fp32 (about 105 GB).

## Verified (tiny model, CPU, `INFERENCE_PRECISION_HINT=f32`)

* fp32 IR vs transformers: vision features ≈5e-8, prefill and 4 stateful decode steps ≈5e-7 max abs logit diff.
  This holds for a text prompt longer than the sliding window and `rel_extent`, and for an image prompt.
  Greedy `generate` is identical, including a left-padded batch of 2.
* fp16 and int8 IRs: greedy `generate` identical. int4 exports and runs, but greedy tokens drift after a few steps.
  That is expected on a random tiny model whose logits are nearly uniform.
* The OpenVINO tokenizer matches the HF tokenizer.
* Tiny replica of the released format (`make_tiny_model.py --quantized`): its tensor names and dtypes match the release's
  safetensors header pattern for pattern. transformers loads it with expert weights equal to an independent decoder
  of the format (max diff 0). Export to fp32 matches transformers (≈1e-5 on logits up to ~24, greedy identical). The
  int4 export reaches logit cosine 0.96–0.97, the same as int4 of the equivalent float model, so the loss comes
  from int4 rounding on a 64-wide random model, not from the NVFP4 handling. int8 reaches ≥ 0.998.

CPUs with bf16 support default to bf16 inference precision. Pass `ov_config={"INFERENCE_PRECISION_HINT": "f32"}`
for exact comparisons.

## Known gaps

* The full-size export has not been run: this environment has 15 GB of RAM. Its int4 quality is only estimated by the
  weight error table above; no end-to-end accuracy evaluation has been done.
* OpenVINO GenAI's `VLMPipeline` does not know this architecture. Use the optimum-intel runtime class registered here.
* Not validated on GPU / NPU.
