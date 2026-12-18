"""
Add command - Add a model configuration to the config file.
"""
import json
from pathlib import Path
from typing import NoReturn

import click

# rich_click's package namespace falls through to click for unknown names, so
# the globals module is imported directly. Mutating its dict in place is what
# RichHelpConfiguration.load_from_globals() reads.
from rich_click.rich_click import OPTION_GROUPS as RICH_CLICK_OPTION_GROUPS

from ..main import cli, console
from ..modules.config_options import (
    ConfigOptionError,
    config_options,
    option_groups,
    resolve_config_values,
)
from ..utils import validate_model_path, resolve_tool_call_parser
from src.engine.openvino.model_type import ArcModelType, is_arc_model_type
from src.server.schemas.registration import ModelType


class MaxModelLenType(click.ParamType):
    """``--max-model-len``: tokens, ``32k`` / ``32K`` / ``1M``, or ``auto`` / ``-1``; written as given."""

    name = "max_model_len"

    def convert(self, value, param, ctx):
        if value is None:
            return None
        from src.engine.openvino.kv_cache import parse_max_model_len  # imports OpenVINO: only when used

        try:
            parse_max_model_len(value)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from None
        text = str(value).strip()
        return int(text) if text.lstrip("-").isdigit() else text


class ContextWindowType(click.ParamType):
    """``--context-window`` accepts a positive integer (tokens) or ``auto``.

    Opt-in: when omitted the load config carries no ``context_window``. ``auto``
    reads the model's real max_position_embeddings; a plain integer is advertised
    as-is (and warned if it exceeds that real limit).
    """

    name = "context_window"

    MSG = "must be a positive integer (tokens) or 'auto'"

    def convert(self, value, param, ctx):
        # Raise UsageError directly (not self.fail): ParamType.fail's signature
        # changed between click 8.2 and 8.4, UsageError(message) has not.
        def _fail(extra: str = "") -> NoReturn:
            raise click.UsageError(f"`{value}` {self.MSG} {extra}".strip())

        if value is None:
            return None
        if isinstance(value, bool):
            _fail()
        if isinstance(value, str):
            token = value.strip()
            if token.lower() == "auto":
                return "auto"
            try:
                tokens = int(token)
            except ValueError:
                _fail()
            if tokens <= 0:
                _fail(f"(was {tokens})")
            return tokens
        _fail()


@cli.command()
@click.option('--model-name', '--mn',
    required=True,
    help='Public facing name of the model.')
@click.option('--model-path', '--m',
    required=True,
    help='Path to OpenVINO IR converted model.')
@click.option('--engine', '--en',
    type=click.Choice(['ovgenai', 'openvino', 'optimum']),
    required=True,
    help='Engine used to load the model (ovgenai, openvino, optimum)')
@click.option('--model-type', '--mt',
    type=click.Choice([t.value for t in ModelType]),
    required=True,
    help='Model type: llm, vlm, whisper, qwen3_asr, kokoro, qwen3_tts_custom_voice, qwen3_tts_voice_design, '
    'qwen3_tts_voice_clone, emb, rerank, diffusion; with --engine openvino, the model\'s config.json model_type ('
    + ', '.join(t.value for t in ArcModelType) + ').')
@click.option('--device', '--d',
    required=True,
    help='Device(s) to load the model on.')
@click.option("--runtime-config", "--rtc",
    default=None,
    help='OpenVINO runtime configuration as JSON string (e.g., \'{"MODEL_DISTRIBUTION_POLICY": "PIPELINE_PARALLEL"}\').\nDocs: https://searchsavior.github.io/OpenArc/configure/#runtime_config')
@click.option('--cache-dir', '--cd',
    required=False,
    default=None,
    help='Directory for the OpenVINO model cache. Caching compiled model blobs here speeds up subsequent loads of this model. Relative paths are resolved against the config file, like --model-path.')
@click.option('--draft-model-path', '--dmp',
    required=False,
    default=None,
    help='Path to draft model for speculative decoding.')
@click.option('--draft-device', '--dd',
    required=False,
    default=None,
    help='Draft model device.')
@click.option('--num-assistant-tokens', '--nat',
    required=False,
    default=None,
    type=int,
    help='Number of tokens draft model generates per step.')
@click.option('--assistant-confidence-threshold', '--act',
    required=False,
    default=None,
    type=float,
    help='Confidence threshold for accepting draft tokens.')
@click.option('--tool-call-parser',
    type=click.Choice(['qwen35', 'hermes', 'gemma4', 'museglimmer']),
    required=False,
    default=None,
    help='Tool-call output format for this model (qwen35 XML, hermes JSON, gemma4 call syntax, or museglimmer Harmony atem). llm/vlm only; required for tool calling.')
@click.option('--max-model-len',
    type=MaxModelLenType(),
    required=False,
    default=None,
    help="openvino VLM engine: prompt + generated tokens of one request (vLLM's max_model_len). "
    "The KV cache for it is reserved once at load; the load fails if it does not fit in free device memory. "
    "Omit for the model's own limit from config.json; an integer or 32k / 32K / 1M; 'auto' (or -1) for the "
    "model's limit capped by free memory.")
@click.option('--context-window', '--cw',
    type=ContextWindowType(),
    required=False,
    default=None,
    help='Opt-in context window (tokens) advertised for this model in the /v1/models response '
    '(as the OpenAI-standard context_window field and as meta.n_ctx) so clients can size their '
    "conversation (e.g. for auto-compaction). Omit to leave it unset (nothing is advertised). "
    "Use 'auto' to advertise the model's own max_position_embeddings read from config.json, "
    "or a positive integer to advertise that value as-is; a pinned integer larger than the "
    "model's real max_position_embeddings triggers a loud warning on `openarc serve`/`openarc load`.")
@config_options
@click.pass_context
def add(ctx, model_path, model_name, engine, model_type, device, runtime_config, cache_dir, draft_model_path, draft_device, num_assistant_tokens, assistant_confidence_threshold, tool_call_parser, max_model_len, context_window, **config_values):
    """- Add a model configuration to the config file.

    \b
    Model defaults (--temperature, --max-tokens, --max-num-seqs, --guidance-scale,
    --num-inference-steps, ...) are
    generated from the pydantic contracts in src/server/schemas/modeling, so
    they never drift from the request schema. Each help panel below is one
    config.yaml key. A flag is written to the key that backs it for the chosen
    --model-type, and a flag that does not apply to that model type is
    rejected. Only flags you actually pass are written, so everything else
    keeps using the contract's own default.
    """

    # Validate model path
    if not validate_model_path(model_path):
        console.print(f"[red]Model file check failed! {model_path} does not contain openvino model files OR your chosen path is malformed. Verify chosen path is correct and acquired model files match source on the hub, or the destination of converted model.[/red]")
        ctx.exit(1)

    # Parse runtime_config if provided
    parsed_runtime_config = {}
    if runtime_config:
        try:
            parsed_runtime_config = json.loads(runtime_config)
            if not isinstance(parsed_runtime_config, dict):
                console.print(f"[red]Error: runtime_config must be a JSON object (dictionary), got {type(parsed_runtime_config).__name__}[/red]")
                console.print('[yellow]Example format: \'{"MODEL_DISTRIBUTION_POLICY": "PIPELINE_PARALLEL"}\'[/yellow]')
                ctx.exit(1)
        except json.JSONDecodeError as e:
            console.print(f"[red]Error parsing runtime_config JSON:[/red] {e}")
            console.print('[yellow]Example format: \'{"MODEL_DISTRIBUTION_POLICY": "PIPELINE_PARALLEL"}\'[/yellow]')
            ctx.exit(1)
    # llm/vlm always get a model cache: compiled blobs live alongside the IR.
    # An explicit CACHE_DIR in --runtime-config wins. Resolved to an absolute
    # path here because runtime_config values are passed to OpenVINO verbatim,
    # unlike model_path they are not resolved against the config file.
    if model_type in ("llm", "vlm") or is_arc_model_type(model_type):
        parsed_runtime_config.setdefault(
            "CACHE_DIR", str((Path(model_path) / "model_cache").resolve())
        )

    # Route the contract-flagged values into their blocks. Validation happens
    # against the contracts themselves, so a bad value is caught here rather
    # than at model load time.
    try:
        scheduler_config, blocks = resolve_config_values(model_type, config_values)
    except ConfigOptionError as e:
        console.print("[red]Error: invalid model configuration options:[/red]")
        console.print(e)
        ctx.exit(1)

    entry = {
        "load_config": {
            "model_name": model_name,
            "model_path": model_path,
            "model_type": model_type,
            "engine": engine,
            "device": device,
        }
    }

    # runtime_config / scheduler_config and the request-default blocks are all
    # siblings of load_config, matching the canonical config.yaml shape.
    if parsed_runtime_config:
        entry["runtime_config"] = parsed_runtime_config
    if scheduler_config:
        entry["scheduler_config"] = scheduler_config
    for block_name, payload in blocks.items():
        entry[block_name] = payload

    # Store the cache directory (resolved relative to the config file at load time)
    if cache_dir:
        entry["load_config"]["cache_dir"] = cache_dir

    # Add speculative decoding options if provided
    if draft_model_path:
        if not validate_model_path(draft_model_path):
            console.print(f"[red]Model file check failed! {draft_model_path} does not contain openvino model files OR your chosen path is malformed. Verify chosen path is correct and acquired model files match source on the hub, or the destination of converted model.[/red]")
            ctx.exit(1)
        entry["load_config"]["draft_model_path"] = draft_model_path
    if draft_device:
        entry["load_config"]["draft_device"] = draft_device
    if num_assistant_tokens is not None:
        entry["load_config"]["num_assistant_tokens"] = num_assistant_tokens
    if assistant_confidence_threshold is not None:
        entry["load_config"]["assistant_confidence_threshold"] = assistant_confidence_threshold

    if max_model_len is not None:
        entry["load_config"]["max_model_len"] = max_model_len

    if tool_call_parser:
        entry["load_config"]["tool_call_parser"] = tool_call_parser
    else:
        entry["load_config"]["tool_call_parser"] = resolve_tool_call_parser(model_path)

    if context_window is not None:
        entry["load_config"]["context_window"] = context_window

    ctx.obj.server_config.save_model_entry(model_name, entry)
    console.print(f"[green]Model configuration saved:[/green] {model_name}")
    console.print(f"[dim]Use 'openarc load {model_name}' to load this model.[/dim]")


# Hand-declared load_config flags, plus click's own --help. Everything else in
# the help comes from the contracts via option_groups().
_LOAD_OPTIONS = [
    "help",
    "model_name",
    "model_path",
    "engine",
    "model_type",
    "device",
    "runtime_config",
    "cache_dir",
    "draft_model_path",
    "draft_device",
    "num_assistant_tokens",
    "assistant_confidence_threshold",
    "tool_call_parser",
    "context_window",
]

# One help panel per config.yaml key, keyed by the command path rich_click
# matches against. This mutates rich_click's own groups, so there is no custom
# panel code to maintain.
RICH_CLICK_OPTION_GROUPS["*add"] = option_groups(_LOAD_OPTIONS)
