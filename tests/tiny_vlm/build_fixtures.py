"""Build the tiny random VLM checkpoints the CPU tests run on.

Each model is downloaded from optimum-intel's tiny random test checkpoints and exported with ``optimum-cli export
openvino`` in its own throwaway virtualenv, pinned to the transformers version optimum-intel's exporter supports for
that architecture. The pin matters: an export traced under another transformers version can produce a graph the
OpenVINO paged-attention fusions do not match (qwen3_5 exported under transformers 5.27 keeps its linear-attention
``Loop`` and fails ``SDPAToPagedAttention``), so the fixture would not be the IR optimum ships.

Every export venv uses the same OpenVINO nightly stack as the project, so the IR is converted by the OpenVINO the
server runs.

Usage::

    uv run python tests/tiny_vlm/build_fixtures.py               # all models
    uv run python tests/tiny_vlm/build_fixtures.py qwen3_vl gemma4

Output: ``$OPENARC_TINY_VLM_DIR`` (default ``~/.cache/openarc/tiny_vlm``)::

    <dir>/hf/<model_type>/   the HF checkpoint (torch reference for parity tests)
    <dir>/ov/<model_type>/   the fp32 OpenVINO IR export
    <dir>/venvs/<pin>/       export virtualenvs, reused between runs
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from packaging.version import Version

OPTIMUM_INTEL = "optimum-intel[openvino] @ git+https://github.com/huggingface/optimum-intel.git@2d0d63373d83d799b09cb05b27dc5a0d9a142a2d"
OPENVINO_NIGHTLY_INDEX = "https://storage.openvinotoolkit.org/simple/wheels/nightly"
OPENVINO_STACK = (
    "openvino==2027.0.0.dev20261215",
    "openvino-tokenizers==2027.0.0.0.dev20261215",
)
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"


@dataclass(frozen=True)
class TinyModel:
    model_type: str
    repo_id: str
    transformers: str
    trust_remote_code: bool = False


# transformers pins follow MIN/MAX_TRANSFORMERS_VERSION of each optimum-intel export config (model_configs.py).
TINY_MODELS: dict[str, TinyModel] = {
    m.model_type: m
    for m in (
        TinyModel("qwen3_vl", "optimum-intel-internal-testing/tiny-random-qwen3-vl", "5.15.1"),
        TinyModel("qwen3_5", "optimum-intel-internal-testing/tiny-random-qwen3.5", "5.15.1"),
        TinyModel("qwen3_5_moe", "optimum-intel-internal-testing/tiny-random-qwen3.5-moe", "5.15.1"),
        TinyModel("qwen4", "optimum-intel-internal-testing/tiny-random-qwen4", "5.27.1"),
        TinyModel("qwen4_exp", "optimum-intel-internal-testing/tiny-random-qwen38-flash-next", "5.27.1"),
        TinyModel("qwen4_moe", "optimum-intel-internal-testing/tiny-random-qwen4-moe", "5.27.1"),
        TinyModel("gemma4", "optimum-intel-internal-testing/tiny-random-gemma4", "5.15.1"),
        TinyModel("muse_glimmer", "optimum-intel-internal-testing/tiny-random-muse-glimmer", "5.15.1"),
        TinyModel("minicpmv4_6", "optimum-intel-internal-testing/tiny-random-minicpm-v-4_6", "5.15.1"),
        TinyModel("minicpmv4_7", "optimum-intel-internal-testing/tiny-random-minicpmv47", "5.23.0"),
        TinyModel("minicpm_ocr", "optimum-intel-internal-testing/tiny-random-minicpm-ocr", "5.23.0"),
        TinyModel("minicpmv", "optimum-intel-internal-testing/tiny-random-minicpmv-2_6", "4.57.6", True),
        TinyModel("minicpmv4_5", "tiny-random/minicpm-v-4_5", "4.57.6", True),
        TinyModel("minicpmo", "optimum-intel-internal-testing/tiny-random-MiniCPM-o-2_6", "4.51.3", True),
        TinyModel("lfm3_vl", "optimum-intel-internal-testing/tiny-random-lfm3-vl", "5.20.0", True),
        TinyModel("lfm3_omni", "optimum-intel-internal-testing/tiny-random-lfm3-omni", "5.20.0", True),
    )
}

# Extra packages the remote modeling code of some checkpoints imports at export time.
EXTRA_PACKAGES = {
    "4.57.6": ("timm", "einops"),
    "4.51.3": ("timm", "einops", "soundfile", "librosa", "vector_quantize_pytorch", "vocos"),
    "5.20.0": ("timm", "einops"),
}


def fixtures_dir() -> Path:
    return Path(os.environ.get("OPENARC_TINY_VLM_DIR", Path.home() / ".cache" / "openarc" / "tiny_vlm"))


def _run(cmd: list[str], **kwargs) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def ensure_venv(root: Path, transformers_version: str) -> Path:
    venv = root / "venvs" / f"transformers-{transformers_version}"
    python = venv / "bin" / "python"
    marker = venv / ".openarc-ready"
    if marker.exists():
        return venv
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required to build the export environments")
    _run([uv, "venv", "-q", "--clear", "--no-config", "-p", "3.12", str(venv)], cwd=root)
    overrides = venv / "overrides.txt"
    lines = [f"transformers=={transformers_version}", *OPENVINO_STACK]
    if Version(transformers_version) >= Version("5.25"):
        lines.append("huggingface-hub>=2.4.0")  # transformers >=5.25 needs it; optimum-intel caps hub <2.0
    overrides.write_text("\n".join(lines) + "\n")
    env = {**os.environ, "VIRTUAL_ENV": str(venv)}
    _run(
        [
            uv, "pip", "install", "-q", "--no-config", "--prerelease", "allow", "--index-strategy", "unsafe-best-match",
            "--extra-index-url", TORCH_INDEX, "--extra-index-url", OPENVINO_NIGHTLY_INDEX,
            "--override", str(overrides),
            "torch==2.12.0+cpu", "torchvision", OPTIMUM_INTEL, *OPENVINO_STACK,
            *EXTRA_PACKAGES.get(transformers_version, ()),
        ],
        env=env,
        cwd=root,  # keep the project's [tool.uv] overrides out of the export environment
    )
    subprocess.run([str(python), "-c", "import transformers, openvino"], check=True)
    marker.touch()
    return venv


def build(model: TinyModel, root: Path, force: bool = False) -> Path:
    hf_dir = root / "hf" / model.model_type
    ov_dir = root / "ov" / model.model_type
    if (ov_dir / "openvino_language_model.xml").exists() and not force:
        print(f"{model.model_type}: up to date ({ov_dir})")
        return ov_dir
    venv = ensure_venv(root, model.transformers)
    if not (hf_dir / "config.json").exists():
        _run([str(venv / "bin" / "hf"), "download", model.repo_id, "--local-dir", str(hf_dir)])
    if ov_dir.exists():
        shutil.rmtree(ov_dir)
    cmd = [
        str(venv / "bin" / "optimum-cli"), "export", "openvino", "-m", str(hf_dir),
        "--task", "image-text-to-text", "--weight-format", "fp32",
    ]
    if model.trust_remote_code:
        cmd.append("--trust-remote-code")
    cmd.append(str(ov_dir))
    log = root / "logs" / f"{model.model_type}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        print("+", " ".join(cmd), f"> {log}", flush=True)
        result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0 or not (ov_dir / "openvino_language_model.xml").exists():
        raise RuntimeError(f"{model.model_type}: export failed, see {log}")
    print(f"{model.model_type}: exported to {ov_dir}")
    return ov_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", nargs="*", help=f"subset of: {', '.join(TINY_MODELS)}")
    parser.add_argument("--force", action="store_true", help="re-export even if the IR exists")
    args = parser.parse_args(argv)
    root = fixtures_dir()
    names = args.models or list(TINY_MODELS)
    failed = []
    for name in names:
        try:
            build(TINY_MODELS[name], root, force=args.force)
        except Exception as exc:  # keep going, report at the end
            print(f"FAILED {name}: {exc}", file=sys.stderr)
            failed.append(name)
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
