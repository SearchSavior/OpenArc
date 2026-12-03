"""Launch the OpenArc API server.

This is what the Go CLI's ``openarc serve start`` execs:

    python -m src.server.launch --host 0.0.0.0 --port 8000 -vv

The CLI exports OPENARC_STARTUP_MODELS and OPENARC_API_KEY_REQUIRED before
exec'ing this module; everything that needs Python (pydantic validation of the
startup models, uvicorn) happens here.
"""
import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import uvicorn

from src.server.config import ServerConfig
from src.server.utils.context import check_context_window_exceeded

# Configure logging. Default to openarc.log in project root, but can be overridden with OPENARC_LOG_FILE env var.
# Setting this to /dev/null effectively disables file logging if desired.
default_log_file = Path(__file__).resolve().parent.parent.parent / "openarc.log"
log_file = Path(os.getenv("OPENARC_LOG_FILE", default_log_file))

def _level_from_verbose(verbose: int) -> str:
    # our own code (src.* and OpenArc loggers)
    if verbose >= 3:
        return "DEBUG"
    if verbose >= 2:
        return "INFO"
    if verbose == 1:
        return "WARNING"
    return "ERROR"


def _access_level_from_verbose(verbose: int) -> str:
    # http request logs (openarc.access + uvicorn.access). shown from -vv.
    if verbose >= 4:
        return "DEBUG"
    if verbose >= 2:
        return "INFO"
    return "WARNING"


def _root_level_from_verbose(verbose: int) -> str:
    # floor for third-party libraries (httpx, transformers, openvino, ...).
    # kept above our own level so -vvv shows our debug without library noise;
    # -vvvv drops it to DEBUG too.
    if verbose >= 4:
        return "DEBUG"
    if verbose >= 2:
        return "INFO"
    if verbose == 1:
        return "WARNING"
    return "ERROR"


def _build_log_config(verbose: int):
    app_level = _level_from_verbose(verbose)
    access_level = _access_level_from_verbose(verbose)
    root_level = _root_level_from_verbose(verbose)
    uvicorn_level = "DEBUG" if verbose >= 4 else "INFO"

    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "default": {
                "format": "%(asctime)s - %(levelname)s - %(message)s",
            },
            "access": {
                "format": "%(asctime)s - %(levelname)s - %(message)s",
            },
        },
        "handlers": {
            "default": {
                "formatter": "default",
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stderr",
            },
            "file": {
                "formatter": "default",
                "class": "logging.FileHandler",
                "filename": str(log_file),
            },
            "access": {
                "formatter": "access",
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
            },
            "access_file": {
                "formatter": "access",
                "class": "logging.FileHandler",
                "filename": str(log_file),
            },
        },
        "loggers": {
            "uvicorn": {
                "handlers": ["default", "file"],
                "level": uvicorn_level,
                "propagate": False,
            },
            "uvicorn.error": {
                "level": uvicorn_level,
                "handlers": ["default", "file"],
                "propagate": False,
            },
            "uvicorn.access": {
                "handlers": ["access", "access_file"],
                "level": access_level,
                "propagate": False,
            },
            # our own application code. set explicitly so -vvv shows our debug
            # logs while the root floor keeps third-party libraries quiet.
            "src": {
                "level": app_level,
                "propagate": True,
            },
            "OpenArc": {
                "level": app_level,
                "propagate": True,
            },
            "openarc.access": {
                "handlers": ["default", "file"],
                "level": access_level,
                "propagate": False,
            },
        },
        "root": {
            "level": root_level,
            "handlers": ["default", "file"],
        },
    }


logger = logging.getLogger("OpenArc")


def startup_context_window_warning(server_config: ServerConfig, name: str) -> Optional[str]:
    """Mirror the server-side check up-front so a pinned context_window larger
    than the real max_position_embeddings is warned about in the foreground.
    Advertisement-only; returns None (unset / "auto" / a config that can't be
    resolved) when there is nothing to warn about."""
    try:
        load_config = server_config.get_model_load_config(name)
    except Exception:
        return None
    if load_config is None:
        return None
    return check_context_window_exceeded(
        load_config.model_name,
        load_config.model_path,
        load_config.context_window,
    )


def _warn_startup_models() -> None:
    """Print a loud warning for each startup model pinning an over-large
    context_window; register_load logs the same warning on the server side."""
    names = [m.strip() for m in os.getenv("OPENARC_STARTUP_MODELS", "").split(",") if m.strip()]
    if not names:
        return
    server_config = ServerConfig()
    loud = sys.stdout.isatty()
    for name in names:
        warning = startup_context_window_warning(server_config, name)
        if warning:
            print(f"\033[1;31m{warning}\033[0m\n" if loud else f"{warning}\n")


def start_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False, verbose: int = 0):
    """
    Launches the OpenArc API server

    Args:
        host: Host to bind the server to
        port: Port to bind the server to
    """

    # applies only until uvicorn.run() installs the dict config below.
    logger.setLevel(getattr(logging, _level_from_verbose(verbose)))
    logging.getLogger().setLevel(getattr(logging, _root_level_from_verbose(verbose)))

    _warn_startup_models()

    print(f"Launching  {host}:{port}")
    print("--------------------------------")
    print("OpenArc endpoints:")
    print("  - POST   /openarc/load           Load a model")
    print("  - POST   /openarc/unload         Unload a model")
    print("  - GET    /openarc/status         Get model status")
    print("  - GET    /openarc/metrics            Get hardware telemetry")
    print("  - POST   /openarc/models/update      Update model configuration")
    print("  - POST   /openarc/bench              Run inference benchmark")
    print("  - GET    /openarc/devices            List OpenVINO devices")
    print("  - GET    /openarc/devices/properties Query OpenVINO device properties")
    print("  - POST   /openarc/inspect-ir         Inspect OpenVINO IR ops")
    print("  - GET    /openarc/downloader         List active model downloads")
    print("  - POST   /openarc/downloader         Start a model download")
    print("  - DELETE /openarc/downloader         Cancel a model download")
    print("  - POST   /openarc/downloader/pause   Pause a model download")
    print("  - POST   /openarc/downloader/resume  Resume a model download")
    print("--------------------------------")
    print("OpenAI compatible endpoints:")
    print("  - GET    /v1/models")
    print("  - POST   /v1/chat/completions")
    print("  - POST   /v1/audio/transcriptions: Whisper only")
    print("  - POST   /v1/audio/speech: Kokoro only")
    print("  - POST   /v1/embeddings")
    print("  - POST   /v1/rerank")
    print("  - POST   /v1/images/generations")


    uvicorn.run(
        "src.server.main:app",
        host=host,
        port=port,
        log_config=_build_log_config(verbose),
        reload=reload
    )


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m src.server.launch",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("-v", "--verbose", action="count", default=0)
    args = parser.parse_args(argv)
    start_server(host=args.host, port=args.port, verbose=args.verbose)


if __name__ == "__main__":
    main()
