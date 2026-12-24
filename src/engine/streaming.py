"""Streaming base classes shared by every text engine's streamers and tool-call parsers.

The OpenVINO GenAI pipelines (LLM, Whisper) call streamers from C++ and need instances of
``openvino_genai.StreamerBase`` / ``IncrementalParser``; when ``openvino_genai`` is importable those classes are
re-exported here unchanged. Without it (the genai-free VLM path) pure-Python equivalents with the same surface
are used, so the streamers and parsers in ``src.engine.ov_genai.tool_parse`` run under either engine.
"""

from __future__ import annotations

import enum

try:  # pragma: no cover - exercised implicitly whenever openvino_genai is installed
    from openvino_genai import IncrementalParser, StreamerBase, StreamingStatus

    HAVE_GENAI = True
except ImportError:  # pragma: no cover - exercised in genai-free installs
    HAVE_GENAI = False

    class StreamingStatus(enum.IntEnum):
        """Mirror of ``openvino_genai.StreamingStatus``."""

        RUNNING = 0
        STOP = 1
        CANCEL = 2
        TOOL_CALL_STOP = 3

    class StreamerBase:
        """Mirror of ``openvino_genai.StreamerBase``: ``write`` receives token ids and returns a status."""

        def __init__(self) -> None:
            pass

        def write(self, token) -> StreamingStatus:  # noqa: ANN001 - int or list of ints, as in genai
            raise NotImplementedError

        def end(self) -> None:
            pass

    class IncrementalParser:
        """Mirror of ``openvino_genai.IncrementalParser``."""

        def __init__(self) -> None:
            self._status = StreamingStatus.RUNNING

        def parse(self, msg: dict, delta_text: str, delta_tokens=None) -> str:  # noqa: ANN001
            raise NotImplementedError

        def reset(self) -> None:
            self._status = StreamingStatus.RUNNING

        def get_status(self) -> StreamingStatus:
            return self._status

        def set_status(self, status: StreamingStatus) -> None:
            self._status = status


def keeps_running(status) -> bool:  # noqa: ANN001 - StreamingStatus, None or bool from a callback
    """True when a streamer's ``write`` result asks generation to continue."""
    if status is None:
        return True
    if isinstance(status, bool):
        return not status
    return int(status) == int(StreamingStatus.RUNNING)


__all__ = ["HAVE_GENAI", "IncrementalParser", "StreamerBase", "StreamingStatus", "keeps_running"]
