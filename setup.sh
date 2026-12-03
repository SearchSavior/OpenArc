#!/usr/bin/env bash
set -e

echo OpenArc setup script for Linux

if ! command -v uv &> /dev/null; then
    echo "installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv sync
source .venv/bin/activate

uv pip install "optimum-intel[openvino] @ git+https://github.com/huggingface/optimum-intel"
uv pip install --pre -U openvino-genai --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly

echo "checking for Intel oneAPI..."
if [ ! -f "/opt/intel/oneapi/setvars.sh" ]; then
    echo "Warning: Intel oneAPI not found. Skipping gpu-metrics install."
    echo "install from https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit.html"
else
    source /opt/intel/oneapi/setvars.sh intel64 --force

    echo "installing gpu-metrics (soft dependency)..."
    uv pip install ./gpu-metrics || echo "Warning: gpu-metrics build failed. Intel GPU telemetry will be unavailable."
fi

echo "building the openarc CLI (Go)..."
if ! command -v go &> /dev/null; then
    echo "Error: Go is not installed. Install Go 1.21 or newer from https://go.dev/dl/ and re-run this script."
    exit 1
fi
(cd cli && go build -o ../.venv/bin/openarc ./cmd/openarc)

read -p "set OPENARC_API_KEY? (y/N): " set_key
if [[ "$set_key" =~ ^[Yy]$ ]]; then
    read -p "key (default: openarc-api-key): " api_key
    export OPENARC_API_KEY="${api_key:-openarc-api-key}"
    echo "OPENARC_API_KEY set for this session."
fi

openarc --help
