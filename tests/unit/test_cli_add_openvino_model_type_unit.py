"""`openarc add` registers an openvino engine model by its config.json model_type."""

import pytest
import yaml
from click.testing import CliRunner

from src.cli import cli
from src.engine.openvino.model_type import ArcModelType


@pytest.fixture
def export(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    for name in ("openvino_language_model.xml", "openvino_language_model.bin"):
        (model / name).write_text("")
    config = tmp_path / "config.yaml"
    monkeypatch.setenv("OPENARC_CONFIG_FILE", str(config))
    return model, config


def _add(model, *args):
    return CliRunner().invoke(cli, ["add", "--model-name", "m", "--model-path", str(model), "--engine", "openvino", "--device", "CPU", *args])


@pytest.mark.parametrize("model_type", [t.value for t in ArcModelType])
def test_every_openvino_model_type_is_registered_with_sampler_defaults(export, model_type):
    model, config = export
    result = _add(model, "--model-type", model_type, "--temperature", "0.6", "--max-model-len", "32K")
    assert result.exit_code == 0, result.output
    entry = yaml.safe_load(config.read_text())["models"]["m"]
    assert entry["load_config"]["model_type"] == model_type
    assert entry["load_config"]["max_model_len"] == "32K"
    assert entry["runtime_config"]["CACHE_DIR"] == str((model / "model_cache").resolve())
    assert entry["sampler_config"] == {"temperature": 0.6}


def test_a_model_type_no_engine_defines_is_rejected(export):
    model, _ = export
    result = _add(model, "--model-type", "qwen9_vl")
    assert result.exit_code != 0
    assert "qwen9_vl" in result.output
