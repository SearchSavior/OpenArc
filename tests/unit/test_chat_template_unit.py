"""Chat templates rendered by a real tokenizer: the `from_json` filter and messages the template cannot render."""

import asyncio
from unittest.mock import MagicMock

import pytest
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

import src.engine.ov_genai.llm as llm_module
import src.engine.ov_genai.vlm as vlm_module
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig
from src.server.schemas.registration import EngineType, ModelLoadConfig, ModelType
from src.server.worker_registry import InferWorker, WorkerPacket

# How OpenVINO/Qwen3-Coder-30B-A3B-Instruct-int4-ov reads the arguments of a tool call.
TEMPLATE = """\
{%- for message in messages %}
    {%- for tool_call in message.tool_calls or [] %}
        {%- set arguments = tool_call.function.arguments | from_json %}
        {%- for name, value in arguments|items %}
            {{- name ~ "=" ~ value }}
        {%- endfor %}
    {%- endfor %}
{%- endfor %}"""


def _messages(arguments: str) -> list[dict]:
    call = {"id": "call_1", "type": "function", "function": {"name": "search", "arguments": arguments}}
    return [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "[]"},
    ]


def _engine(engine_class, model_type: ModelType):
    engine = engine_class(
        ModelLoadConfig(
            model_path="model", model_name="m", model_type=model_type, engine=EngineType.OV_GENAI, device="CPU"
        )
    )
    engine.model = engine.model_path = MagicMock()
    engine.tokenizer = engine.encoder_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"?": 0, "query=Rust": 1}, unk_token="?")), chat_template=TEMPLATE
    )
    return engine


def test_llm_prompt_with_from_json() -> None:
    llm = _engine(llm_module.OVGenAI_LLM, ModelType.LLM)
    assert llm.prepare_inputs(_messages('{"query": "Rust"}')).data.tolist() == [[1]]


def test_vlm_prompt_with_from_json() -> None:
    vlm = _engine(vlm_module.OVGenAI_VLM, ModelType.VLM)
    assert vlm.prepare_inputs(_messages('{"query": "Rust"}')) == ("query=Rust", [])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["llm", "vlm"])
def test_unrenderable_messages_do_not_unload_the_model(monkeypatch, kind: str, stream: bool) -> None:
    if kind == "llm":
        module, engine, infer = llm_module, _engine(llm_module.OVGenAI_LLM, ModelType.LLM), InferWorker.infer_llm
    else:
        module, engine, infer = vlm_module, _engine(vlm_module.OVGenAI_VLM, ModelType.VLM), InferWorker.infer_vlm
    monkeypatch.setattr(module, "select_streamer", MagicMock())
    packet = WorkerPacket(
        request_id="r",
        id_model="m",
        gen_config=OVGenAI_GenConfig(messages=_messages("not json"), stream=stream),
        stream_queue=asyncio.Queue(),
    )

    asyncio.run(infer(packet, engine))

    assert packet.error is None  # an error here unloads the model
    assert "Could not apply the chat template" in str(packet.request_error)
    assert packet.stream_queue.qsize() == (2 if stream else 0)
