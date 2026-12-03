"""OVUnlimitedSVG on an IR folder written by src.engine.openvino.unlimited_svg.export (int8), on CPU.

The image is a flat icon (a yellow disc, a blue rectangle, a red triangle): the model answers it with one SVG that
names the image's colours, ending at EOS well inside the token budget.
"""

import asyncio
import base64
import io
from xml.etree import ElementTree

import pytest  # type: ignore[import]
from PIL import Image, ImageDraw
from test_model_path import model_path

from src.engine.openvino.unlimited_svg.unlimited_svg import OVUnlimitedSVG
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig
from src.server.schemas.registration import EngineType, ModelLoadConfig, ModelType

MODEL_PATH = model_path("Unlimited-SVG-int8")


def _icon_data_url() -> str:
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((96, 96, 416, 416), fill="#f4b400")
    draw.rectangle((176, 200, 336, 312), fill="#4285f4")
    draw.polygon([(256, 120), (300, 190), (212, 190)], fill="#db4437")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _config(stream: bool) -> OVGenAI_GenConfig:
    # the model card's client: the image and the trained prompt, greedy
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _icon_data_url()}},
                                             {"type": "text", "text": "<image> SVG:"}]}]
    return OVGenAI_GenConfig(messages=messages, temperature=0.0, max_tokens=2000, stream=stream)


@pytest.fixture(scope="module")
def engine() -> OVUnlimitedSVG:
    if not MODEL_PATH.exists():
        pytest.skip(f"Model path not found: {MODEL_PATH}")
    load_config = ModelLoadConfig(model_path=str(MODEL_PATH), model_name="unlimited-svg",
                                  model_type=ModelType.UNLIMITED_SVG, engine=EngineType.OPENVINO, device="CPU")
    model = OVUnlimitedSVG(load_config)
    model.load_model(load_config)
    return model


async def _collect(iterator):
    return [item async for item in iterator]


@pytest.fixture(scope="module")
def generated(engine: OVUnlimitedSVG):
    metrics, text = asyncio.run(_collect(engine.generate_type(_config(stream=False))))
    return text, metrics


def test_prompt_ids_are_the_references(engine: OVUnlimitedSVG) -> None:
    prepared = engine.prepare(_config(stream=False))
    # UnlimitedSVGForCausalLM.infer: BOS, 1057 image ids for the 2048 global view, " SVG:"
    assert prepared.input_ids == [0] + [128815] * 1057 + [125430, 28]
    assert prepared.image_start == 1
    assert prepared.pixel_values.shape == (1, 3, 2048, 2048)


def test_answers_with_one_svg_of_the_image(generated) -> None:
    text, metrics = generated
    start, end = text.find("<svg"), text.rfind("</svg>")
    assert start >= 0 and end > start, text
    root = ElementTree.fromstring(text[start:end + len("</svg>")])
    assert root.tag.endswith("svg")
    fills = {element.get("fill", "").lower() for element in root.iter()}
    assert {"#f4b400", "#4285f4"} <= fills, fills
    assert metrics["finish_reason"] == "stop"
    assert metrics["input_token"] == 1060
    assert 0 < metrics["new_token"] < 2000
    assert metrics["total_token"] == metrics["input_token"] + metrics["new_token"]


def test_stream_gives_the_same_text(engine: OVUnlimitedSVG, generated) -> None:
    items = asyncio.run(_collect(engine.generate_type(_config(stream=True))))
    *pieces, metrics = items
    assert all(isinstance(piece, str) for piece in pieces) and len(pieces) > 1
    assert "".join(pieces) == generated[0]
    assert metrics["new_token"] == generated[1]["new_token"]
