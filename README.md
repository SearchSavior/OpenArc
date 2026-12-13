![openarc_DOOM](assets/openarc_DOOM.png)

[![Discord](https://img.shields.io/discord/1341627368581628004?logo=Discord&logoColor=%23ffffff&label=Discord&link=https%3A%2F%2Fdiscord.gg%2FmaMY7QjG)](https://discord.gg/Bzz9hax9Jq)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Echo9Zulu-yellow)](https://huggingface.co/Echo9Zulu)
[![Devices](https://img.shields.io/badge/Devices-CPU%2FGPU%2FNPU-blue)](https://github.com/openvinotoolkit/openvino)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/SearchSavior/OpenArc)
[![Documentation](https://img.shields.io/badge/📖%20Documentation-blue)](https://searchsavior.github.io/OpenArc/)

> [!NOTE]
> OpenArc is under active development.

> [!NOTE]
> OpenArc currently requires nightly wheels to run the latest models. 
> ```
> uv pip install --pre -U openvino-genai --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly
> ```

**OpenArc** is an inference engine for Intel devices. 

Serve LLMs, VLMs, Whisper, Kokoro-TTS, Qwen-TTS, Qwen-ASR, embedding, reranker, and image generation models over OpenAI-compatible endpoints, powered by OpenVINO on your device. Local, private, open source AI. OpenArc enables you to host speech to text, text to speech and an LLM on the same server, at the same time. 

OpenArc is a community-driven effort to make acceleration from OpenVINO easier to access, deploy and leverage for our usecases.

If you are interested in using Intel devices for AI and machine learning, feel free to stop by our [Discord](https://discord.gg/y9hgrtjbcD), where we are tracking almost the whole stack, including development of llama.cpp SYCL backend. 

Thanks to everyone on Discord for their continued support!

> [!NOTE]
> Documentation lives [here](https://searchsavior.github.io/OpenArc/)


## Quickstart

- [Linux](https://searchsavior.github.io/OpenArc/install/#linux)
- [Windows](https://searchsavior.github.io/OpenArc/install/#windows)
- [Docker](https://searchsavior.github.io/OpenArc/install/#docker)

## Features
  - Fully async multi-engine, multi-task architecture
  - Model concurrency: load and infer multiple models at once
  - Speculative decoding support for LLMs | #57 by @meatposes
  - Speculative decoding support for VLMs | #199 by @WizardlyBump17
  - Streaming cancellation support for LLMs and VLMs
  - Containerization with Docker | #60 by @meatposes, #138/140 by @telnetdoogie
  - Multi-GPU pipeline parallel
  - CPU offload & hybrid device (`HETERO:`)
  - NPU device support
  - Support for `openvino_genai` `scheduler_config` | #156 by @droans
  - OpenAI compatible endpoints:
      - `/v1/models`
      - `/v1/completions`: `llm` only
      - `/v1/chat/completions`
      - `/v1/audio/transcriptions`: `whisper`, `qwen3_asr`
      - `/v1/audio/speech`: `kokoro`, `qwen3_tts`       
      - `/v1/embeddings`: `qwen3-embedding` | #33 by @mwrothbe
        - `encoding_format`: `float` or `base64`; `dimensions` shortens output; real token usage; truncates to model limit (capped 8192); OpenAI batches padded by default | #204/205 by @meatposes
      - `/v1/rerank`: `qwen3-reranker` | #39 by @mwrothbe
      - `/v1/images/generations` | #198 by @atrebek07
  - `jinja` templating with `AutoTokenizers`
  - OpenAI-compatible tool and reasoning parsing
  - Automatic unload on inference failure
  - `llama-bench` style benchmarking for `llm` w/automatic sqlite database
  - metrics on every request
    - `load_time`
    - `ttft`
    - `tpot`
    - `prefill_throughput`
    - `decode_throughput`
    - `decode_duration`
    - `input_token`
    - `new_input_tokens`
    - `prefix_cache_hit_tokens`
    - `new_token`
    - `total_token`
    - stream mode
  - More OpenVINO [examples](examples/)
  - OpenVINO implementation of [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
  - OpenVINO implementation of Qwen3-TTS and Qwen3-ASR
  

> [!NOTE] 
> Interested in contributing? Please discuss with us on discord or open an issue before submitting a PR!


## Acknowledgments

OpenArc stands on the shoulders of many other projects:

[Optimum-Intel](https://github.com/huggingface/optimum-intel)

[OpenVINO](https://github.com/openvinotoolkit/openvino)

[OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai)

[llama.cpp](https://github.com/ggml-org/llama.cpp)

[vLLM](https://github.com/vllm-project/vllm)

[Transformers](https://github.com/huggingface/transformers)

[FastAPI](https://github.com/fastapi/fastapi)

[click](https://github.com/pallets/click)

[rich-click](https://github.com/ewels/rich-click)

```
@article{zhou2024survey,
  title={A Survey on Efficient Inference for Large Language Models},
  author={Zhou, Zixuan and Ning, Xuefei and Hong, Ke and Fu, Tianyu and Xu, Jiaming and Li, Shiyao and Lou, Yuming and Wang, Luning and Yuan, Zhihang and Li, Xiuhong and Yan, Shengen and Dai, Guohao and Zhang, Xiao-Ping and Dong, Yuhan and Wang, Yu},
  journal={arXiv preprint arXiv:2404.14294},
  year={2024}
}
```
Thanks for your work!!










