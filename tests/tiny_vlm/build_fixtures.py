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
    uv run python tests/tiny_vlm/build_fixtures.py Qwen3VLForConditionalGeneration Gemma4ForConditionalGeneration-31B

A fixture is named after the transformers class of its checkpoint (``config.json`` ``architectures``), which is the
``Architecture`` OpenArc must identify its export as; further releases of one architecture whose graphs differ get a
``-<variant>`` suffix (Gemma 4 31B and MoE: no audio, ``token_type_ids``, empty per-layer inputs).

Output: ``$OPENARC_TINY_VLM_DIR`` (default ``~/.cache/openarc/tiny_vlm``)::

    <dir>/hf/<name>/         the HF checkpoint (torch reference for parity tests)
    <dir>/ov/<name>/         the fp32 OpenVINO IR export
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
    name: str  # the checkpoint's transformers class, "-<variant>" for another release of it
    repo_id: str
    revision: str  # pinned Hub commit: the HF parity tests and the hub golden snapshot hold to these files
    transformers: str
    trust_remote_code: bool = False

    @property
    def architecture(self) -> str:
        """The ``Architecture`` member the export must be identified as."""
        return self.name.split("-")[0]


# transformers pins follow MIN/MAX_TRANSFORMERS_VERSION of each optimum-intel export config (model_configs.py). Gemma 4
# unified is pinned below its exporter's newest supported release: traced under transformers 5.27 its language model
# keeps attention_mask / beam_idx references that SDPAToPagedAttention cannot rewrite.
TINY_MODELS: dict[str, TinyModel] = {
    m.name: m
    for m in (
        TinyModel("Qwen3VLForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-qwen3-vl", "098dceb06fabbdbc1d4b9cecaf9aa4ee403d6bbb", "5.15.1"),
        TinyModel("Qwen3_5ForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-qwen3.5", "aa8ac4a953c6081e0afaa34bd95cefd9c852ddbf", "5.15.1"),
        TinyModel("Qwen3_5MoeForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-qwen3.5-moe", "3061bafacf5a42fc57e620dc54ab19fae19ad594", "5.15.1"),
        TinyModel("Qwen4ForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-qwen4", "6871505320374fa073067c7f1dfee58bf1107af4", "5.27.1"),
        TinyModel("Qwen4ExpForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-qwen38-flash-next", "b22804341534ca4f1f5e773c470f5f5bd6790a31", "5.27.1"),
        TinyModel("Qwen4MoeForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-qwen4-moe", "702926437696b39324e4b955cd6159c94c2ad5c7", "5.27.1"),
        TinyModel("Gemma4ForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-gemma4", "422d12880b72b92b1547ac7ce2e1a4865f6bec6c", "5.15.1"),
        TinyModel("Gemma4ForConditionalGeneration-31B", "optimum-intel-internal-testing/tiny-random-gemma4-31B", "737d788c3f87c65f5a2e1ef8f7d795041d99d142", "5.15.1"),
        TinyModel("Gemma4ForConditionalGeneration-MoE", "optimum-intel-internal-testing/tiny-random-gemma4-moe", "dea814fec5762a2c0ddce1d66d33b854aac81dd2", "5.15.1"),
        TinyModel("Gemma4UnifiedForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-gemma4-unified-it", "becd0eb532fcbccb96576e32eab0dd304e4e4c47", "5.15.1"),
        TinyModel("MuseGlimmerForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-muse-glimmer", "cb70af191bbbf704a47b7d24dd5287d97dd60103", "5.15.1"),
        TinyModel("MiniCPMV4_7ForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-minicpmv47", "fe694eb87bfce475016e67dad456eb3c5f4cb56b", "5.23.0"),
        TinyModel("Lfm3VlForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-lfm3-vl", "f85d8efa6acad95eccc08cffd67775c4fb8e0fc8", "5.20.0", True),
        TinyModel("Lfm3OmniForConditionalGeneration", "optimum-intel-internal-testing/tiny-random-lfm3-omni", "3f676311194543d9d150df336f038369c1bf5283", "5.20.0", True),
    )
}

# Extra packages the remote modeling code of some checkpoints imports at export time.
EXTRA_PACKAGES = {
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
    hf_dir = root / "hf" / model.name
    ov_dir = root / "ov" / model.name
    if (ov_dir / "openvino_language_model.xml").exists() and not force:
        print(f"{model.name}: up to date ({ov_dir})")
        return ov_dir
    venv = ensure_venv(root, model.transformers)
    if not (hf_dir / "config.json").exists():
        _run([str(venv / "bin" / "hf"), "download", model.repo_id, "--revision", model.revision, "--local-dir", str(hf_dir)])
    if ov_dir.exists():
        shutil.rmtree(ov_dir)
    cmd = [
        str(venv / "bin" / "optimum-cli"), "export", "openvino", "-m", str(hf_dir),
        "--task", "image-text-to-text", "--weight-format", "fp32",
    ]
    if model.trust_remote_code:
        cmd.append("--trust-remote-code")
    cmd.append(str(ov_dir))
    log = root / "logs" / f"{model.name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        print("+", " ".join(cmd), f"> {log}", flush=True)
        result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0 or not (ov_dir / "openvino_language_model.xml").exists():
        raise RuntimeError(f"{model.name}: export failed, see {log}")
    print(f"{model.name}: exported to {ov_dir}")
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
