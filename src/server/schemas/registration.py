
from enum import Enum
from typing import Any, Dict, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from src.engine.openvino.model_type import VISION_LANGUAGE, ArcModelType
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import SchedulerConfigSchema


class ModelStatus(str, Enum):
    """loading status.

    Options:
    - LOADING: Model is currently being loaded in the background
    - LOADED: Model has been successfully loaded and is ready for inference
    - FAILED: Model loading failed
    """
    LOADING = "loading"
    LOADED = "loaded"
    FAILED = "failed"


#: Model types of the engines whose models are configured by hand (one value covers many checkpoints).
_ROUTED_MODEL_TYPES = {
    "LLM": "llm",
    "VLM": "vlm",
    "WHISPER": "whisper",
    "QWEN3_ASR": "qwen3_asr",
    "KOKORO": "kokoro",
    "QWEN3_TTS_CUSTOM_VOICE": "qwen3_tts_custom_voice",
    "QWEN3_TTS_VOICE_DESIGN": "qwen3_tts_voice_design",
    "QWEN3_TTS_VOICE_CLONE": "qwen3_tts_voice_clone",
    "EMB": "emb",
    "RERANK": "rerank",
    "DIFFUSION": "diffusion",
}

#: Internal routing to the correct inference pipeline.
#:
#: Options:
#: - llm: Text-to-text LLM models (ovgenai)
#: - vlm: Image-to-text VLM models (ovgenai)
#: - whisper: Whisper ASR models
#: - qwen3_asr: Qwen3 ASR models
#: - kokoro: Kokoro TTS models
#: - qwen3_tts_custom_voice / qwen3_tts_voice_design / qwen3_tts_voice_clone: Qwen3-TTS modes
#: - emb: Text-to-vector models
#: - rerank: Reranker models
#: - diffusion: Text-to-image diffusion models
#: - one value per model the openvino engine defines (``ArcModelType``: qwen3_vl, qwen3_5, gemma4, ...), equal to
#:   the export's ``config.json`` ``model_type``. The engine owns these definitions; they are listed here from it.
ModelType = Enum(
    "ModelType",
    {**_ROUTED_MODEL_TYPES, **{t.name: t.value for t in ArcModelType}},
    type=str,
    module=__name__,
)
ModelType.__doc__ = "Internal routing to the correct inference pipeline (see the comment above its definition)."


def is_vision_language(model_type: Any) -> bool:
    """Whether a model of ``model_type`` takes images: ``vlm`` (ovgenai) or a vision-language ``ArcModelType``."""
    value = str(getattr(model_type, "value", model_type))
    return value == "vlm" or value in VISION_LANGUAGE


class EngineType(str, Enum):
    """Engine used to load the model.

    Options:
    - optimum: Optimum-Intel engine
    - ovgenai: OpenVINO GenAI engine"""

    OV_OPTIMUM = "optimum"
    OV_GENAI = "ovgenai"
    OPENVINO = "openvino"


class ToolCallParser(str, Enum):
    """Tool-call output format the model was trained to emit, selected at load time.

    Options:
    - qwen35: Qwen3.5 XML format (<tool_call><function=NAME><parameter=KEY>...)
    - hermes: Hermes JSON format (<tool_call>{"name": ..., "arguments": {...}}</tool_call>)
    - gemma4: Gemma 4 call syntax (<|tool_call>call:NAME{KEY:VALUE, ...}<tool_call|>)
    - museglimmer: Muse-Glimmer Harmony 'to=' channels with atem XML payloads
      (<|start|>assistant to=NAME<|message|><atem:function_calls>...)"""

    HERMES_PARSER = "hermes"
    QWEN35_PARSER = "qwen35"
    GEMMA4_PARSER = "gemma4"
    MUSEGLIMMER_PARSER = "museglimmer"


class ModelLoadConfig(BaseModel):
    # Strict: an unrecognized key is a config error, not something to silently
    # drop. Typos in hand-written config.yaml fail loudly at load time.
    model_config = ConfigDict(extra="forbid")

    model_path: str = Field(
        description="""
        Top level path to directory containing OpenVINO IR converted model.

        OpenArc does not support runtime conversion and cannot pull from HF.""")
    model_name: str = Field(
        ...,
        description="""
        - Public facing name of the loaded model attached to a private model_id
        - Calling /v1/models will report loaded models by model_name.
        """
    )
    model_type: ModelType = Field(...)
    engine: EngineType = Field(...)
    device: str = Field(
        ...,
        description="""
        Device used to load the model.
        """
    )
    runtime_config: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional OpenVINO runtime properties.")
    cache_dir: Optional[str] = Field(
        default=None,
        description="""
        Optional directory for the OpenVINO model cache (CACHE_DIR property).

        When set, compiled model blobs are cached here so subsequent loads of
        this model skip recompilation. Relative paths are resolved against the
        config file's directory when the model is loaded, the same as
        model_path.""")

    draft_model_path: Optional[str] = Field(
        default=None,
        description="Path to draft model for speculative decoding. Enables 1.3-1.4x speedup."
    )
    draft_device: Optional[str] = Field(
        default="CPU",
        description="Device for draft model (CPU, GPU, GPU.0, GPU.1)"
    )
    num_assistant_tokens: Optional[int] = Field(
        default=None,
        description="Default num_assistant_tokens for speculative decoding with this model"
    )
    assistant_confidence_threshold: Optional[float] = Field(
        default=None,
        description="Default assistant_confidence_threshold for speculative decoding with this model"
    )
    scheduler_config: Optional[SchedulerConfigSchema] = Field(
        default=None,
        description="Optional OpenVINO scheduler properties.",
    )
    tool_call_parser: Optional[ToolCallParser] = Field(
        default=None,
        description="""
        Tool-call parser for this model, selected at load time (llm/vlm only).

        When unset, /chat/completions requests containing tools are rejected
        with 400.""",
    )
    max_model_len: Optional[Union[int, str]] = Field(
        default=None,
        description="""
        Model context length: prompt + generated tokens of one request (vLLM's
        ``max_model_len``). openvino VLM engine only; other engines ignore it.

        The KV cache for this many tokens is reserved once, when the model loads,
        and the load fails if it does not fit in free device memory (the error
        names the length that would). Requests never allocate: a prompt that does
        not fit is refused, and max_tokens is capped at what is left (all of it
        when the request sets none). Values:
        - unset: the model's own limit (smallest of max_position_embeddings and
          the other length keys in its config.json, times a RoPE scaling factor
          that extends it).
        - an integer, or ``"32k"`` (x1000) / ``"32K"`` (x1024) / ``"1M"``: at most
          the model's limit (set OPENARC_ALLOW_LONG_MAX_MODEL_LEN=1 to go past it).
        - ``"auto"`` or ``-1``: the model's limit, or the longest that fits in
          free memory.
        """,
    )
    context_window: Optional[Union[int, str]] = Field(
        default=None,
        description="""
        Opt-in context window (in tokens) advertised in /v1/models -- as the
        OpenAI-standard ``context_window`` field and as ``meta.n_ctx``.

        When unset (the default) nothing is advertised. Values:
        - a positive integer: advertised as-is; if it exceeds the model's real
          max_position_embeddings the load warns loudly.
        - ``"auto"``: advertise the model's own max_position_embeddings read from
          its config.json (the only key read -- it is found at the top level or,
          for multimodal models, inside text_config / language_config / ...).
        """,
    )

    # --- Model-level request defaults, authored in config.yaml ---
    # Each entry is a plain dict of only the keys the author wrote, keyed by
    # block name (e.g. 'sampler_config', 'kokoro_config'). Validated against the
    # matching request contract by validate_config_blocks().
    # These seed per-request configs; anything the client sends wins.
    # Precedence: request > config.yaml block > contract default.
    model_config_blocks: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description=(
            "Model-level request defaults keyed by block name. Each block is "
            "validated against the request contract it configures."
        ),
    )

    def validate_config_blocks(self) -> None:
        """Validate every supplied config block against its contract.

        Checks that each block name is known, applies to this model's
        model_type, and contains no key the contract does not define. Unknown
        keys are an error so a typo fails loudly instead of being ignored.

        Also normalizes each block, dropping unset (None) values so that
        "not authored" stays distinct from "authored as the contract default".

        Raises:
            ValueError: If any block is unknown, mismatched, or has bad keys.
        """
        from src.server.schemas.modeling.config_blocks import validate_block

        model_type = self.model_type.value
        validated: Dict[str, Dict[str, Any]] = {}

        for block_name, payload in (self.model_config_blocks or {}).items():
            try:
                resolved = validate_block(block_name, payload, model_type)
            except ValueError as exc:
                raise ValueError(f"'{self.model_name}': {exc}") from exc
            if resolved:
                validated[block_name] = resolved

        self.model_config_blocks = validated

class ModelUnloadConfig(BaseModel):
    model_name: str = Field(..., description="Name of the model to unload")
