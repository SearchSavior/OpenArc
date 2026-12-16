"""Inference engines. Names resolve lazily so importing one engine (e.g. the genai-free VLM path) does not import
every backend's dependencies."""

from importlib import import_module

_EXPORTS = {
    "OVGenAI_LLM": "src.engine.ov_genai.llm",
    "OVGenAI_VLM": "src.engine.ov_genai.vlm",
    "OVGenAI_Whisper": "src.engine.ov_genai.whisper",
    "OV_Kokoro": "src.engine.openvino.kokoro",
    "OV_VLM": "src.engine.openvino.vlm.engine",
    "ChunkStreamer": "src.engine.ov_genai.streamers",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
