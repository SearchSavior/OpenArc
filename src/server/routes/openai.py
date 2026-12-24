import asyncio
import base64
import datetime
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from src.engine.ov_genai.diffusion import GenerationCancelled
from src.server.deps import _registry, _workers, verify_api_key
from src.server.schemas.modeling.contract_kokoro import (
    KokoroLanguage,
    KokoroVoice,
    OV_KokoroGenConfig,
)
from src.server.schemas.modeling.contract_optimum_emb import (
    EMB_TOKENIZER_DEFAULTS,
    PreTrainedTokenizerConfig,
    encode_embedding_base64,
    shorten_embedding,
)
from src.server.schemas.modeling.contract_optimum_rerank import RerankerConfig
from src.server.schemas.modeling.contract_qwen3asr import OV_Qwen3ASRGenConfig
from src.server.schemas.modeling.contract_ovgenai_diffusion import OVGenAI_DiffusionGenConfig
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig
from src.server.schemas.modeling.contract_qwen3tts import (
    OV_Qwen3TTSCustomVoice,
    OV_Qwen3TTSVoiceClone,
    OV_Qwen3TTSVoiceDesign,
)
from src.server.schemas.modeling.contract_whisper import OVGenAI_WhisperGenConfig
from src.engine.openvino.model_type import is_arc_model_type
from src.server.schemas.registration import EngineType, ModelLoadConfig, ModelType, ModelUnloadConfig
from src.server.schemas.requests_internal import OpenArcBenchRequest
from src.server.schemas.requests_openai import (
    EmbeddingsRequest,
    OpenAIChatCompletionRequest,
    OpenAICompletionRequest,
    OpenAIImageGenerationRequest,
    OpenAISpeechRequest,
    OpenArcASRConfig,
    RerankRequest,
)
from src.server.utils.merge import (
    build_config,
    defaults_for_record,
    resolve_enable_thinking,
)
from src.engine.ov_genai.tool_parse import gemma4, hermes, museglimmer, qwen35

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1")


# Tool-call parser modules keyed by ModelLoadConfig.tool_call_parser value.
_TOOL_PARSERS = {
    "qwen35": qwen35,
    "hermes": hermes,
    "gemma4": gemma4,
    "museglimmer": museglimmer,
}

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_GENERATED_IMAGE_DIR = _PROJECT_ROOT / "output"


def _engine_parses_output(record) -> bool:
    """Engines that cut their output into reasoning / content / tool_calls themselves (no tool_call_parser)."""
    return getattr(record, "engine", None) == EngineType.OPENVINO and is_arc_model_type(getattr(record, "model_type", None))


def _generated_image_path(model_name: str) -> Path:
    """Return the next sequential path under output/ for one saved image.

    Files are named after the model that produced them (sanitized: runs of
    spaces/punctuation collapse to a single '-'), with a four-digit suffix that
    continues across requests, e.g. SD1-5-0001.png, SD1-5-0002.png.
    """
    slug = re.sub(r"[^A-Za-z0-9]+", "-", model_name or "").strip("-")
    if not slug:
        slug = "model"

    prefix = f"{slug}-"
    next_num = 1
    for existing in _GENERATED_IMAGE_DIR.glob(f"{prefix}*.png"):
        tail = existing.name[len(prefix):-len(".png")]
        if tail.isdigit():
            next_num = max(next_num, int(tail) + 1)

    candidate = _GENERATED_IMAGE_DIR / f"{slug}-{next_num:04d}.png"
    while candidate.exists():
        next_num += 1
        candidate = _GENERATED_IMAGE_DIR / f"{slug}-{next_num:04d}.png"
    return candidate


def _get_record(model_name: str):
    """Return the loaded ModelRecord for a model_name, or None.

    Caller must not hold _registry._lock (this takes it). The returned record's
    plain-dict config blocks are safe to read outside the lock.
    """
    for record in list(_registry._models.values()):
        if record.model_name == model_name:
            return record
    return None


def _record_defaults(model_name: str) -> Dict[str, Any]:
    """Resolve the config.yaml defaults that apply to a loaded model."""
    record = _get_record(model_name)
    if record is None:
        return {}
    return defaults_for_record(record)


def _build_timings(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Map OpenArc engine metrics to the llama.cpp-compatible `timings` object.

    The engine reports OpenVINO GenAI `PerfMetrics`: `ttft (s)` is the time to
    the first token (prompt processing + first token), `tpot (ms)` is the mean
    time per generated token, and `decode_throughput (tokens/s)` / `decode_duration
    (s)` describe the generation phase. Token counts come from `input_token`,
    `new_input_tokens` (tokens actually processed, excluding prefix-cache hits),
    `prefix_cache_hit_tokens`, and `new_token`.

    The result uses the llama.cpp field names so Open WebUI and other clients can
    read prompt/predicted speed directly. Values are never `None` so streaming
    clients that merge the dict stay safe.
    """

    def _num(key: str, default: float = 0.0) -> float:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return default
        return float(value)

    # Prompt phase: `prompt_n` is the tokens processed this pass (cache hits are
    # reported separately), matching llama.cpp where prompt_n + cache_n is the
    # total context used.
    cache_n = int(_num("prefix_cache_hit_tokens"))
    input_token = _num("input_token")
    new_input = _num("new_input_tokens") or max(input_token - cache_n, 0.0)
    prompt_n = int(new_input)
    # `ttft` is seconds; llama.cpp reports `prompt_ms` in milliseconds.
    prompt_ms = _num("ttft (s)") * 1000.0
    prompt_per_token_ms = prompt_ms / prompt_n if prompt_n > 0 else 0.0
    prompt_per_second = 1000.0 / prompt_per_token_ms if prompt_per_token_ms > 0 else 0.0

    # Generation phase: derive the total from the per-token time so
    # predicted_n / predicted_ms * 1000 stays consistent with the reported speed.
    predicted_n = int(_num("new_token"))
    predicted_per_token_ms = _num("tpot (ms)")
    predicted_ms = predicted_per_token_ms * predicted_n
    if predicted_per_token_ms <= 0 and predicted_n > 0:
        # No per-token metric: fall back to (generate duration - time to first token).
        predicted_ms = max(_num("decode_duration (s)") * 1000.0 - prompt_ms, 0.0)
        predicted_per_token_ms = predicted_ms / predicted_n
    predicted_per_second = (
        1000.0 / predicted_per_token_ms
        if predicted_per_token_ms > 0
        else _num("decode_throughput (tokens/s)")
    )

    return {
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "prompt_ms": round(prompt_ms, 3),
        "prompt_per_token_ms": round(prompt_per_token_ms, 3),
        "prompt_per_second": round(prompt_per_second, 3),
        "predicted_n": predicted_n,
        "predicted_ms": round(predicted_ms, 3),
        "predicted_per_token_ms": round(predicted_per_token_ms, 3),
        "predicted_per_second": round(predicted_per_second, 3),
    }


def _prepend_system_instruction(messages: Any, instruction: str) -> Any:
    if not isinstance(messages, list):
        return messages
    messages = [dict(message) for message in messages]
    if messages and messages[0].get("role") == "system":
        content = messages[0].get("content") or ""
        messages[0]["content"] = f"{content}\n\n{instruction}".strip()
    else:
        messages.insert(0, {"role": "system", "content": instruction})
    return messages


def _apply_tool_choice(
    messages: Any,
    tools: Optional[List[Dict[str, Any]]],
    tool_choice: Optional[Any],
    parallel_tool_calls: Optional[bool],
) -> tuple[Any, Optional[List[Dict[str, Any]]]]:
    """Translate OpenAI tool-choice controls into Qwen prompt constraints."""
    if tool_choice == "none":
        return messages, None

    effective_tools = tools
    instruction = ""

    if tool_choice in (None, "auto"):
        pass
    elif tool_choice == "required":
        if not tools:
            raise ValueError("tool_choice='required' needs at least one tool")
        instruction = (
            "You must emit at least one tool call now. Do not answer in natural "
            "language. Select the best available tool and infer reasonable arguments."
        )
    elif isinstance(tool_choice, dict):
        function = tool_choice.get("function") or {}
        name = function.get("name")
        if tool_choice.get("type") != "function" or not name:
            raise ValueError("Named tool_choice must specify type='function' and function.name")
        effective_tools = [
            tool for tool in tools or []
            if (tool.get("function") or {}).get("name") == name
        ]
        if not effective_tools:
            raise ValueError(f"tool_choice references unknown function '{name}'")
        instruction = (
            f"You must call the provided '{name}' tool now. Output exactly one tool "
            "call and no natural-language answer. Infer reasonable arguments from "
            "the user's request."
        )
    else:
        raise ValueError("tool_choice must be 'auto', 'none', 'required', or a named function")

    if parallel_tool_calls is False and effective_tools:
        suffix = "Call at most one tool in your response."
        instruction = f"{instruction} {suffix}".strip()

    if instruction:
        messages = _prepend_system_instruction(messages, instruction)
    return messages, effective_tools


# ---- endpoints ----

@router.get("/models", dependencies=[Depends(verify_api_key)])
async def openai_list_models():
    try:
        registry_status = await _registry.status()
        created = int(datetime.datetime.now().timestamp())

        models = []
        for entry in registry_status["models"]:
            model_name = entry["model_name"]
            context_window = entry.get("context_window")

            item: Dict[str, Any] = {
                "id": model_name,
                "object": "model",
                "created": created,
                "owned_by": "OpenArc",
            }

            # Opt-in: the record only carries a value when the operator set
            # load_config.context_window, so nothing is advertised unless it was.
            # context_window (OpenAI-standard) and meta.n_ctx (llama.cpp/Ollama)
            # are emitted from the same resolved value.
            if isinstance(context_window, int) and context_window > 0:
                item["context_window"] = context_window
                item["meta"] = {"n_ctx": context_window}

            models.append(item)

        return {"object": "list", "data": models}
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to list models: {str(exc)}"
        )


@router.post("/chat/completions", dependencies=[Depends(verify_api_key)])
async def openai_chat_completions(
    request: OpenAIChatCompletionRequest, raw_request: Request
):
    try:
        logger.info(f'"{request.model}" request received')

        tool_parser_name = None
        engine_parses = False
        async with _registry._lock:
            for record in _registry._models.values():
                if record.model_name == request.model:
                    # record.tool_call_parser is a ToolCallParser enum; the
                    # parser registry below is keyed by its string value.
                    parser_enum = record.tool_call_parser
                    tool_parser_name = parser_enum.value if parser_enum else None
                    engine_parses = _engine_parses_output(record)
                    break
        if engine_parses:
            # The engine buckets its own output on the ids of the architecture's vocab enum.
            tool_parser_name = None

        if tool_parser_name is None and request.tools and not engine_parses:
            raise ValueError(
                f"Model '{request.model}' has no tool_call_parser configured; "
                "set one under load_config in config.yaml (tool_call_parser: qwen35|hermes|gemma4|museglimmer')"
            )
        parser_module = _TOOL_PARSERS.get(tool_parser_name) if tool_parser_name else None

        messages, tools = _apply_tool_choice(
            request.messages,
            request.tools,
            request.tool_choice,
            request.parallel_tool_calls,
        )
        chat_template_kwargs = dict(request.chat_template_kwargs or {})
        if request.tool_choice == "required" or isinstance(request.tool_choice, dict):
            chat_template_kwargs.setdefault("enable_thinking", False)

        config_kwargs = {
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
            "top_k": request.top_k,
            "repetition_penalty": request.repetition_penalty,
            "do_sample": request.do_sample,
            "num_return_sequences": request.num_return_sequences,
            "seed": request.seed,
            "frequency_penalty": request.frequency_penalty,
            "presence_penalty": request.presence_penalty,
            "response_format": request.response_format,
        }
        if parser_module is not None:
            config_kwargs["tool_call_parser"] = tool_parser_name

        # Layer the model's config.yaml sampler defaults under the request.
        # Precedence: request-time > config.yaml > engine default.
        generation_config = build_config(
            OVGenAI_GenConfig,
            request={**config_kwargs, "chat_template_kwargs": chat_template_kwargs},
            defaults=_record_defaults(request.model),
            messages=messages,
            tools=tools,
            stream=request.stream,
        )

        model_name = request.model
        created_ts = int(time.time())
        request_id = f"ov-{uuid.uuid4().hex[:24]}"

        # Derive thinking from the merged config so a config.yaml
        # sampler_config.chat_template_kwargs.enable_thinking default is honored
        # even when the request omits chat_template_kwargs (#220).
        thinking_enabled = resolve_enable_thinking(generation_config)

        if generation_config.stream:

            async def event_stream() -> AsyncIterator[bytes]:
                metrics_data = None
                tool_call_sent = False
                cancel_request_id = None
                stream_parser = None
                # qwen35 tool requests and gemma4/museglimmer requests (all
                # museglimmer traffic; gemma4 when tools or thinking) stream
                # through the engine's tool streamers (parsed deltas on the
                # worker queue); the text-delta facade only handles no-tool
                # qwen35 requests.
                engine_tool_stream = (
                    parser_module is qwen35 and bool(tools)
                ) or (
                    parser_module is gemma4
                    and gemma4.wants_engine_stream(tools, thinking_enabled)
                ) or (
                    parser_module is museglimmer
                    and museglimmer.wants_engine_stream(tools, thinking_enabled)
                )
                if parser_module is qwen35 and not engine_tool_stream:
                    stream_parser = qwen35.Qwen35StreamParser(
                        tools, enable_thinking=thinking_enabled
                    )
                elif parser_module is hermes:
                    stream_parser = hermes.HermesStreamParser(
                        enable_thinking=thinking_enabled
                    )

                def _chunk(delta: dict) -> bytes:
                    return (
                        f"data: {json.dumps({'id': request_id, 'object': 'chat.completion.chunk', 'created': created_ts, 'model': model_name, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]})}\n\n"
                    ).encode()

                try:
                    async for item in _workers.stream_generate(
                        model_name, generation_config
                    ):
                        if cancel_request_id is None and generation_config.request_id:
                            cancel_request_id = generation_config.request_id

                        if await raw_request.is_disconnected():
                            if cancel_request_id:
                                await _workers.infer_cancel(cancel_request_id)
                                logger.info(
                                    f"[chat/completions] Client disconnected, cancelled {cancel_request_id}"
                                )
                            return

                        if isinstance(item, dict):
                            if item.get("error"):
                                raise RuntimeError(item["error"])
                            if "chat_delta" in item:
                                # Parsed deltas from Qwen35ToolCallStreamer
                                for delta in item["chat_delta"]:
                                    if "tool_calls" in delta:
                                        tool_call_sent = True
                                    yield _chunk(delta)
                                continue
                            metrics_data = item.get("metrics", item)
                            continue

                        if stream_parser is not None:
                            for delta in stream_parser.feed(item):
                                if "tool_calls" in delta:
                                    tool_call_sent = True
                                yield _chunk(delta)
                        else:
                            yield _chunk({"content": item})
                except asyncio.CancelledError:
                    if cancel_request_id:
                        await _workers.infer_cancel(cancel_request_id)
                        logger.info(
                            f"[chat/completions] Task cancelled, cleaned up {cancel_request_id}"
                        )
                    raise

                if stream_parser is not None:
                    for delta in stream_parser.finish():
                        if "tool_calls" in delta:
                            tool_call_sent = True
                        yield _chunk(delta)

                prompt_tokens = (metrics_data or {}).get("input_token", 0)
                completion_tokens = (metrics_data or {}).get("new_token", 0)
                total_tokens = (metrics_data or {}).get(
                    "total_token", prompt_tokens + completion_tokens
                )

                finish_reason = "tool_calls" if tool_call_sent else "stop"

                final_payload = {
                    "id": request_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "timings": _build_timings(metrics_data or {}),
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                    },
                }
                yield (f"data: {json.dumps(final_payload)}\n\n").encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")
        else:
            result = await _workers.generate(model_name, generation_config)
            text = result.get("text", "")
            metrics = result.get("metrics", {}) or {}

            prompt_tokens = metrics.get("input_token", 0)
            completion_tokens = metrics.get("new_token", 0)
            total_tokens = metrics.get("total_token", prompt_tokens + completion_tokens)

            if result.get("message") is not None:
                parsed = result["message"]
                return {
                    "id": request_id,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": model_name,
                    "choices": [{"index": 0, "message": parsed["message"], "finish_reason": parsed.get("finish_reason", "stop")}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                    },
                    "metrics": metrics,
                }

            if parser_module is not None:
                reasoning_text, content_text, tool_calls = parser_module.parse_generation(
                    text, tools, thinking_enabled
                )
            else:
                reasoning_text, content_text, tool_calls = None, text, None
            message = {"role": "assistant"}
            finish_reason = "stop"

            if reasoning_text:
                message["reasoning_content"] = reasoning_text

            if tool_calls:
                message["content"] = content_text or None
                message["tool_calls"] = tool_calls
                finish_reason = "tool_calls"
            else:
                message["content"] = content_text if content_text else text

            return {
                "id": request_id,
                "object": "chat.completion",
                "created": created_ts,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                },
                "timings": _build_timings(metrics),
                "metrics": metrics,
            }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(exc)}")


@router.post("/completions", dependencies=[Depends(verify_api_key)])
async def openai_completions(request: OpenAICompletionRequest, raw_request: Request):
    try:
        logger.info(f'"{request.model}" request received')
        prompt = (
            request.prompt if isinstance(request.prompt, str) else request.prompt[0]
        )

        config_kwargs = {
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "top_p": request.top_p,
            "top_k": request.top_k,
            "repetition_penalty": request.repetition_penalty,
            "do_sample": request.do_sample,
            "num_return_sequences": request.num_return_sequences,
        }

        # Layer the model's config.yaml sampler defaults under the request.
        generation_config = build_config(
            OVGenAI_GenConfig,
            request=config_kwargs,
            defaults=_record_defaults(request.model),
            prompt=prompt,
            stream=request.stream,
        )

        model_name = request.model
        created_ts = int(time.time())
        request_id = f"ov-{uuid.uuid4().hex[:24]}"

        if generation_config.stream:

            async def event_stream() -> AsyncIterator[bytes]:
                metrics_data = None
                cancel_request_id = None

                try:
                    async for item in _workers.stream_generate(
                        model_name, generation_config
                    ):
                        if cancel_request_id is None and generation_config.request_id:
                            cancel_request_id = generation_config.request_id

                        if await raw_request.is_disconnected():
                            if cancel_request_id:
                                await _workers.infer_cancel(cancel_request_id)
                                logger.info(
                                    f"[completions] Client disconnected, cancelled {cancel_request_id}"
                                )
                            return

                        if isinstance(item, dict):
                            if item.get("error"):
                                raise RuntimeError(item["error"])
                            metrics_data = item.get("metrics", item)
                            continue

                        chunk_payload = {
                            "id": request_id,
                            "object": "text_completion.chunk",
                            "created": created_ts,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": item,
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield (f"data: {json.dumps(chunk_payload)}\n\n").encode()
                except asyncio.CancelledError:
                    if cancel_request_id:
                        await _workers.infer_cancel(cancel_request_id)
                        logger.info(
                            f"[completions] Task cancelled, cleaned up {cancel_request_id}"
                        )
                    raise

                prompt_tokens = (metrics_data or {}).get("input_token", 0)
                completion_tokens = (metrics_data or {}).get("new_token", 0)
                total_tokens = (metrics_data or {}).get(
                    "total_token", prompt_tokens + completion_tokens
                )

                logger.info(
                    f"[completions] stream=true model={model_name} metrics={metrics_data}"
                )

                final_payload = {
                    "id": request_id,
                    "object": "text_completion.chunk",
                    "created": created_ts,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "text": "",
                            "finish_reason": "stop",
                        }
                    ],
                    "timings": _build_timings(metrics_data or {}),
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                    },
                }
                yield (f"data: {json.dumps(final_payload)}\n\n").encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")
        else:
            result = await _workers.generate(model_name, generation_config)
            text = result.get("text", "")
            metrics = result.get("metrics", {}) or {}

            prompt_tokens = metrics.get("input_token", 0)
            completion_tokens = metrics.get("new_token", 0)
            total_tokens = metrics.get("total_token", prompt_tokens + completion_tokens)

            logger.info(
                f"[completions] stream=false model={model_name} metrics={metrics}"
            )

            return {
                "id": request_id,
                "object": "text_completion",
                "created": created_ts,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "text": text,
                        "finish_reason": "stop",
                    }
                ],
                "timings": _build_timings(metrics),
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                },
            }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Completion failed: {str(exc)}")


@router.post("/audio/transcriptions", dependencies=[Depends(verify_api_key)])
async def openai_audio_transcriptions(
    file: UploadFile = File(..., description="The audio file to transcribe"),
    model: str = Form(..., description="ID of the model to use"),
    language: Optional[str] = Form(
        None,
        description=(
            "Language of the input audio as an ISO-639-1 code (e.g. 'en') or "
            "full name (e.g. 'English'). When set, overrides "
            "openarc_asr.qwen3_asr.language; when unset, that value is used."
        ),
    ),
    response_format: Optional[str] = Form("json", description="Format of output"),
    openarc_asr: Optional[str] = Form(
        None, description="JSON: OpenArcASRConfig with qwen3_asr params"
    ),
):
    try:
        logger.info(f'"{model}" request received')
        audio_bytes = await file.read()
        audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

        selected_model_type = None
        async with _registry._lock:
            for record in _registry._models.values():
                if record.model_name == model:
                    selected_model_type = record.model_type
                    break

        if selected_model_type is None:
            raise ValueError(f"Model '{model}' is not loaded")

        normalized_model_type = ModelType(selected_model_type)

        if normalized_model_type == ModelType.QWEN3_ASR:
            payload = json.loads(openarc_asr) if openarc_asr else {}
            if not payload.get("qwen3_asr"):
                # Fall back to defaults if qwen3_asr config is not provided
                payload["qwen3_asr"] = {}

            cfg = OpenArcASRConfig.model_validate(payload)
            # Layer the model's config.yaml qwen3_asr_config under the request.
            # The original handler used model_copy(update=...), which skips
            # validation; passing through build_config re-validates, so only
            # real values (not unset FastAPI Form sentinels) may be injected.
            request_fields = cfg.qwen3_asr.model_dump(exclude_unset=True)
            request_fields["audio_base64"] = audio_base64
            if isinstance(language, str) and language:
                # Whisper-style top-level `language` takes precedence; otherwise
                # fall back to openarc_asr.qwen3_asr.language (current behavior).
                request_fields["language"] = language
            gen_config = build_config(
                OV_Qwen3ASRGenConfig,
                request=request_fields,
                defaults=_record_defaults(model),
            )
            result = await _workers.transcribe_qwen3_asr(model, gen_config)
        else:
            gen_config = OVGenAI_WhisperGenConfig(audio_base64=audio_base64)
            result = await _workers.transcribe_whisper(model, gen_config)

        metrics: Dict[str, Any] = result.get("metrics", {})
        logger.info(f"[audio/transcriptions] model={model} metrics={metrics}")

        if response_format == "json":
            return {"text": result.get("text", "")}
        elif response_format == "verbose_json":
            return {
                "text": result.get("text", ""),
                "language": metrics.get("language"),
                "duration": metrics.get("duration") or metrics.get("audio_duration_sec"),
                "segments": result.get("segments", []),
                "metrics": metrics,
            }
        elif response_format == "diarized_json":
            return {
                "duration": metrics.get("duration") or metrics.get("audio_duration_sec"),
                "segments": result.get("segments", []),
                "task": "transcribe",
                "text": result.get("text", ""),
            }
        else:
            return result.get("text", "")

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error(f"Transcription failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(exc)}")


@router.post("/audio/speech", dependencies=[Depends(verify_api_key)])
async def openai_audio_speech(request: OpenAISpeechRequest):
    try:
        logger.info(f'"{request.model}" request received')

        selected_model_type = None
        async with _registry._lock:
            for record in _registry._models.values():
                if record.model_name == request.model:
                    selected_model_type = record.model_type
                    break

        if selected_model_type is None:
            raise ValueError(f"Model '{request.model}' is not loaded")

        normalized = ModelType(selected_model_type)
        tts_defaults = _record_defaults(request.model)

        if normalized in (
            ModelType.QWEN3_TTS_CUSTOM_VOICE,
            ModelType.QWEN3_TTS_VOICE_DESIGN,
            ModelType.QWEN3_TTS_VOICE_CLONE,
        ):
            if not request.openarc_tts:
                raise ValueError("openarc_tts required for Qwen3 TTS models")
            _qwen3_tts_field = {
                ModelType.QWEN3_TTS_CUSTOM_VOICE: "qwen3_tts_custom_voice",
                ModelType.QWEN3_TTS_VOICE_DESIGN: "qwen3_tts_voice_design",
                ModelType.QWEN3_TTS_VOICE_CLONE: "qwen3_tts_voice_clone",
            }[normalized]
            _contract = {
                ModelType.QWEN3_TTS_CUSTOM_VOICE: OV_Qwen3TTSCustomVoice,
                ModelType.QWEN3_TTS_VOICE_DESIGN: OV_Qwen3TTSVoiceDesign,
                ModelType.QWEN3_TTS_VOICE_CLONE: OV_Qwen3TTSVoiceClone,
            }[normalized]
            supplied = getattr(request.openarc_tts, _qwen3_tts_field)
            if supplied is None:
                raise ValueError(f"openarc_tts.{_qwen3_tts_field} required for {normalized.value} models")
            # Seed the contract from config.yaml, letting explicitly supplied
            # request fields win. Anything neither layer sets stays unset, so
            # the guards below still see "not provided by the caller".
            gen_config = build_config(
                _contract,
                request=supplied.model_dump(exclude_unset=True),
                defaults=tts_defaults,
                input=request.input,
            )
            if request.language is not None and "language" not in gen_config.model_fields_set:
                gen_config.language = request.language
            if (
                request.instructions is not None
                and hasattr(gen_config, "instruct")
                and "instruct" not in gen_config.model_fields_set
            ):
                gen_config.instruct = request.instructions
            if (
                request.voice is not None
                and isinstance(gen_config, OV_Qwen3TTSCustomVoice)
                and "speaker" not in gen_config.model_fields_set
            ):
                gen_config.speaker = request.voice
            if gen_config.stream:
                return StreamingResponse(
                    _workers.stream_generate_speech_qwen3_tts(
                        request.model, gen_config
                    ),
                    media_type="audio/L16;rate=24000;channels=1",
                )
            result = await _workers.generate_speech_qwen3_tts(request.model, gen_config)
        else:
            if not request.openarc_tts or not request.openarc_tts.kokoro:
                raise ValueError("openarc_tts.kokoro required for Kokoro models")
            gen_config = build_config(
                OV_KokoroGenConfig,
                request=request.openarc_tts.kokoro.model_dump(exclude_unset=True),
                defaults=tts_defaults,
                input=request.input,
            )
            if request.voice is not None and "voice" not in gen_config.model_fields_set:
                try:
                    gen_config.voice = KokoroVoice(request.voice)
                except ValueError:
                    raise ValueError(f"Unknown Kokoro voice: '{request.voice}'. See KokoroVoice for valid values.")
            if request.language is not None and "lang_code" not in gen_config.model_fields_set:
                try:
                    gen_config.lang_code = KokoroLanguage(request.language)
                except ValueError:
                    raise ValueError(f"Unknown Kokoro language code: '{request.language}'. See KokoroLanguage for valid values.")
            if "response_format" not in gen_config.model_fields_set and request.response_format is not None:
                gen_config.response_format = request.response_format
            if gen_config.stream:
                return StreamingResponse(
                    _workers.stream_generate_speech_kokoro(request.model, gen_config),
                    media_type="audio/L16;rate=24000;channels=1",
                )
            result = await _workers.generate_speech_kokoro(request.model, gen_config)

        metrics = result.get("metrics", {})
        logger.info(
            f"[audio/speech] model={request.model} voice={request.voice} metrics={metrics}"
        )

        audio_bytes = base64.b64decode(result.get("audio_base64", ""))
        return StreamingResponse(
            iter([audio_bytes]),
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=speech.wav"},
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Speech synthesis failed: {str(exc)}"
        )


@router.post("/embeddings", dependencies=[Depends(verify_api_key)])
async def embeddings(request: EmbeddingsRequest):
    try:
        logger.info(f'"{request.model}" request received')

        tok_config = request.config or PreTrainedTokenizerConfig()
        if not tok_config.text:
            tok_config.text = request.input

        # OpenAI clients send no tokenizer settings, and a batch of different-length
        # texts cannot become one tensor without padding. Fill in the server defaults
        # for every field the client did not set itself.
        for field, value in EMB_TOKENIZER_DEFAULTS.items():
            if field not in tok_config.model_fields_set:
                setattr(tok_config, field, value)

        if request.dimensions is not None and request.dimensions < 1:
            raise ValueError("dimensions must be a positive integer")

        model_name = request.model
        created_ts = int(time.time())
        request_id = f"ov-{uuid.uuid4().hex[:24]}"

        result = await _workers.embed(model_name, tok_config)
        data = result.get("data", None)
        metrics = result.get("metrics", {}) or {}

        prompt_tokens = metrics.get("input_token", 0)
        total_tokens = metrics.get("total_token", prompt_tokens)

        logger.info(f"[embeddings] model={model_name} metrics={metrics}")

        if request.dimensions is not None:
            data = [shorten_embedding(vector, request.dimensions) for vector in data]
        if request.encoding_format == "base64":
            data = [encode_embedding_base64(vector) for vector in data]

        embs =[{"index": i, "object": "embedding", "embedding": data[i]} for i in range(len(data))]

        return {
            "id": request_id,
            "object": "list",
            "created": created_ts,
            "model": model_name,
            "data": embs,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "total_tokens": total_tokens,
            },
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Embedding failed: {str(exc)}")


@router.post("/rerank", dependencies=[Depends(verify_api_key)])
async def rerank(request: RerankRequest):
    try:
        logger.info(f'"{request.model}" request received')
        config_data = {"query": request.query, "documents": request.documents}
        if request.prefix is not None:
            config_data["prefix"] = request.prefix
        if request.suffix is not None:
            config_data["suffix"] = request.suffix
        if request.instruction is not None:
            config_data["instruction"] = request.instruction

        rr_config = RerankerConfig.model_validate(config_data)

        model_name = request.model
        created_ts = int(time.time())
        request_id = f"ov-{uuid.uuid4().hex[:24]}"

        result = await _workers.rerank(model_name, rr_config)
        data = result.get("data", None)
        metrics = result.get("metrics", {}) or {}

        prompt_tokens = metrics.get("input_token", 0)
        total_tokens = metrics.get("total_token", prompt_tokens)

        docs = [
            {"index": i, "object": "ranked_documents", "ranked_documents": data[i]}
            for i in range(len(data))
        ]

        return {
            "id": request_id,
            "object": "list",
            "created": created_ts,
            "model": model_name,
            "data": docs,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "total_tokens": total_tokens,
            },
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Reranking failed: {str(exc)}")


@router.post("/images/generations", dependencies=[Depends(verify_api_key)])
async def openai_images_generations(request: OpenAIImageGenerationRequest, raw_request: Request):
    try:
        logger.info(f'"{request.model}" request received')

        selected_model_type = None
        async with _registry._lock:
            for record in _registry._models.values():
                if record.model_name == request.model:
                    selected_model_type = record.model_type
                    break

        if selected_model_type is None:
            raise ValueError(f"Model '{request.model}' is not loaded")

        if ModelType(selected_model_type) is not ModelType.DIFFUSION:
            raise ValueError(f"Model '{request.model}' is not a diffusion model")

        diffusion_defaults = _record_defaults(request.model)

        gen_config = build_config(
            OVGenAI_DiffusionGenConfig,
            request=request.openarc_diffusion.model_dump(exclude_unset=True) if request.openarc_diffusion else None,
            defaults=diffusion_defaults,
            prompt=request.prompt,
        )

        if gen_config.strength is not None:
            raise ValueError(
                "'strength' drives image-to-image generation, which is not exposed by /v1/images/generations; "
                "use 'guidance_scale' to steer text-to-image results"
            )

        response_format = (request.response_format or "b64_json").lower()
        if response_format != "b64_json":
            raise ValueError(
                f"Invalid response_format '{request.response_format}'. OpenArc always returns "
                "'b64_json' base64 PNG; 'url' needs a public asset host that OpenArc does not provide"
            )

        if request.size is not None and "width" not in gen_config.model_fields_set:
            try:
                width_str, height_str = request.size.lower().split("x", 1)
                gen_config.width = int(width_str)
                gen_config.height = int(height_str)
            except ValueError:
                raise ValueError(f"Invalid size '{request.size}'. Expected format: 'WIDTHxHEIGHT', e.g. '1024x1024'")

        if request.n is not None and "num_images_per_prompt" not in gen_config.model_fields_set:
            gen_config.num_images_per_prompt = request.n

        if gen_config.num_images_per_prompt is not None and gen_config.num_images_per_prompt < 1:
            raise ValueError(
                f"Invalid image count {gen_config.num_images_per_prompt}: at least one image must be requested"
            )

        # Sizes the pipeline cannot build a latent for are a bad request, not a broken
        # model: GenAI throws a RuntimeError for an off-grid size, and an inference
        # RuntimeError is what asks the registry to unload the model. Checked here so
        # the client gets a 400 and the loaded model survives.
        vae_scale_factor = 8
        for name, value in (("width", gen_config.width), ("height", gen_config.height)):
            if value is not None and (value <= 0 or value % vae_scale_factor):
                raise ValueError(
                    f"Invalid {name} {value}. Both 'width' and 'height' must be a positive "
                    f"multiple of {vae_scale_factor}, the VAE's latent grid"
                )

        # Race the generation against a client-disconnect watcher: an image request
        # has no stream for uvicorn to cancel on, so is_disconnected() is what notices
        # the hangup. Each is_disconnected() call is a non-blocking peek: it cancel-
        # scopes receive() and returns False unless a message is already queued. A
        # tight loop around it therefore hot-spins without yielding, which starves
        # the event loop so uvicorn never runs the connection_lost callback; poll at
        # a sleep interval instead so the close is delivered and observed. Cancelling
        # gen_task delivers CancelledError at the worker's inner await, where
        # _cancel_locked fires the engine's cancel() hook.
        gen_task = asyncio.create_task(
            _workers.generate_image(request.model, gen_config)
        )

        async def _wait_for_hangup():
            while not await raw_request.is_disconnected():
                await asyncio.sleep(0.5)

        disconnect_task = asyncio.create_task(_wait_for_hangup())
        done, _pending = await asyncio.wait(
            {gen_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if gen_task in done:
            disconnect_task.cancel()
            result = gen_task.result()
        else:
            gen_task.cancel()
            await gen_task  # CancelledError unwinds here -> except below logs + re-raises
        images = result.get("images", [])
        metrics = result.get("metrics", {}) or {}
        created_ts = int(time.time())
        request_id = f"ov-{uuid.uuid4().hex[:24]}"

        logger.info(f"[images/generations] model={request.model} metrics={metrics}")

        data = []
        try:
            _GENERATED_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning(f"Could not prepare output/ directory: {exc}", exc_info=True)

        for idx, img in enumerate(images, start=1):
            item = {"b64_json": img}
            try:
                png_bytes = base64.b64decode(img, validate=True)
                image_path = _generated_image_path(request.model)
                image_path.write_bytes(png_bytes)
                try:
                    item["file"] = str(image_path.relative_to(_PROJECT_ROOT))
                except ValueError:
                    item["file"] = str(image_path)
                logger.info(f"[images/generations] saved {image_path}")
            except (ValueError, OSError) as exc:
                logger.warning(f"Could not save generated image: {exc}", exc_info=True)
            data.append(item)

        return {
            "id": request_id,
            "created": created_ts,
            "model": request.model,
            "object": "list",
            "data": data,
            "metrics": metrics,
        }
    except asyncio.CancelledError:
        # Task cancelled on client disconnect: generate_image already fired the
        # engine's cancel() through _active_requests, so this only reports.
        logger.info(f"[images/generations] Task cancelled, cleaned up {gen_config.request_id}")
        raise
    except GenerationCancelled as exc:
        logger.info(f"[images/generations] generation cancelled: {exc}")
        raise HTTPException(status_code=400, detail=f"Image generation cancelled: {exc}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error(f"Image generation failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Image generation failed: {str(exc)}")
