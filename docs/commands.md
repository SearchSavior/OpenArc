---
icon: lucide/terminal
---

# Commands


After installation run ```openarc --help``` to see focused usage documentation inside the openarc command line tool.

This page contains example commands to help you choose models and configure OpenArc.

`openarc` is a standalone Go binary (source in `cli/`). It works on the OpenArc checkout it finds from the current directory or its own location, and talks to the server at the `server.host`/`server.port` in `config.yaml` (default `localhost:8000`). These environment variables change that:

| Variable | Purpose |
| --- | --- |
| `OPENARC_HOME` | The OpenArc checkout to use, when running `openarc` from elsewhere. |
| `OPENARC_CONFIG_FILE` | Config file to use instead of `config.yaml` in the checkout. |
| `OPENARC_BENCH_DB` | Benchmark database instead of `openarc_bench.db` in the checkout. |
| `OPENARC_PYTHON` | Interpreter `openarc serve start` runs the server with (default: the checkout's `.venv`). |
| `OPENARC_API_KEY` | Sent as a `Bearer` token on every request to the server. |

Edits made by `openarc add` and `openarc list --rm` keep the comments and `${VAR}` references in `config.yaml`; blank lines between sections are not kept.

=== "add"

    Writes a model entry to `config.yaml`. Flags are validated against the chosen `--model-type`; a flag that does not apply is rejected, and only flags you pass are written.

    ```
    openarc add \
      --model-name qwen35-08b \
      --model-path /mnt/models/Qwen3.5-0.8B-int8-asym-ov \
      --engine ovgenai \
      --model-type vlm \
      --device CPU
    ```

    `openarc add --help` shows one help panel per `config.yaml` key. See [Configuration](configure.md) for per-model-type examples and the full block reference.

=== "list"

    Reads model entries from `config.yaml`.

    Display all model entries:
    ```
    openarc list
    ```

    Display config metadata for a specific model:
    ```
    openarc list <model-name> --v
    ```

    Remove a model entry:
    ```
    openarc list <model-name> --rm
    ```

    Remove entries whose `model_path` no longer holds any `.bin`/`.xml` files (asks first):
    ```
    openarc list prune
    ```

=== "serve"

    Starts the server.

    ```
    openarc serve start # defaults to 0.0.0.0:8000
    ```
    Windows 11:

    To exclude _Request failed_ in Windows, you need to specify this address
    ```
    openarc serve start --host 127.0.0.1
    ```

    Configure host and port:

    ```
    openarc serve start \
      --host 127.0.0.1 \
      --port 8001
    ```

    `openarc serve start` runs `python -m src.server.launch` from the checkout using its `.venv` interpreter (override with `OPENARC_PYTHON`). Add `-v` (up to `-vvvv`) for more server logging.

    To load models on startup:

    ```
    openarc serve start \
      --load-models model1 model2
    ```

    To require API key authentication:

    ```
    openarc serve start --use-api-key
    ```

    When `--use-api-key` is passed, clients must authenticate with a `Bearer` token matching `OPENARC_API_KEY`. If the environment variable is not set, the server will not start. Without the flag, no authentication is required.

=== "load"

    `openarc load` reads a model's entry from `config.yaml` and loads it onto the OpenArc server.

    OpenArc uses the entry's metadata (engine, model_type, device) to make routing decisions internally; you are querying for correct inference code.

    ```
    openarc load <model-name>
    ```

    To load multiple models at once:

    ```
    openarc load \
      <model-name1> \
      <model-name2> \
      <model-name3>
    ```

    Be mindful of your resources; loading models can be resource intensive! On the first load, OpenVINO performs model compilation for the target `--device`.

    When `openarc load` fails, the CLI prints the server's error response to help you figure out why.

=== "status"

    Calls `/openarc/status` endpoint and returns a report. Shows loaded models.

    ```
    openarc status
    ```

=== "bench"

    Benchmark `llm` performance with pseudo-random input tokens.

    This approach follows [llama-bench](https://github.com/ggml-org/llama.cpp/blob/683fa6ba/tools/llama-bench/llama-bench.cpp#L1922), providing a baseline for the community to assess inference performance between `llama.cpp` backends and `openvino`.

    To support different `llm` tokenizers, we need to standardize how tokens are chosen for benchmark inference. `-p` sets how many pseudo-random tokens (default `512`) the server draws from the loaded model's vocabulary as input_ids. `vlm` models get a text prompt calibrated to the same token count instead. `-d` prepends that many extra random tokens as synthetic prior context.

    `-n` controls the maximum amount of tokens we allow the model to generate; this bypasses `eos` and sets a hard upper limit.

    Default values are:
    ```
    openarc bench \
      <model-name> \
      -p 512 \
      -n 128 \
      -r 5
    ```

    `-p` and `-n` take several values, comma-separated (`-p 16,32,64`) or repeated (`-p 16 -p 32`); every combination is run `-r` times.

    ![openarc bench](assets/openarc_bench_sample.png)

    `openarc bench` also records metrics in a sqlite database `openarc_bench.db` for easy analysis.

=== "tool"

    Utility scripts. They query OpenVINO through the running server, so start it first with `openarc serve start`.

    To see `openvino` properties your device supports:

    ```
    openarc tool device-props
    ```

    To see available devices:

    ```
    openarc tool device-detect
    ```

    ![device-detect](assets/cli_tool_device-detect.png)

    To count the ops in a model's OpenVINO IR, by model name or path (the path must be readable by the server):

    ```
    openarc tool inspect-ir <model-name> -s MatMul,PagedAttentionExtension
    ```
