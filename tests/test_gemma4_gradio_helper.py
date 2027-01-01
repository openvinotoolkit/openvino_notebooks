# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for notebooks/gemma4/gradio_helper.py.

Verifies that Gemma 4 chat generation uses openvino_genai.ChatHistory instead of
the removed start_chat()/finish_chat() API across text and image inputs.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import openvino as ov
import openvino_genai as ov_genai
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HELPER_PATH = ROOT / "notebooks" / "gemma4" / "gradio_helper.py"


class FakeVLMPipeline:
    """Minimal VLMPipeline double without removed start_chat/finish_chat methods."""

    def __init__(self, tokens=("Hello", " world")):
        self.tokens = tokens
        self.calls = []

    def generate(self, history, **kwargs):
        self.calls.append({"history": history, "kwargs": kwargs})
        streamer = kwargs.get("streamer")
        if streamer is not None:
            for token in self.tokens:
                streamer(token)


@pytest.fixture
def gemma4_run(monkeypatch):
    fake_gr = SimpleNamespace(
        ChatInterface=lambda **kwargs: SimpleNamespace(fn=kwargs["fn"]),
        Chatbot=lambda *args, **kwargs: None,
        MultimodalTextbox=lambda *args, **kwargs: None,
        Textbox=lambda *args, **kwargs: None,
        Slider=lambda *args, **kwargs: None,
        Warning=lambda msg: None,
    )
    monkeypatch.setitem(sys.modules, "gradio", fake_gr)

    spec = importlib.util.spec_from_file_location("gemma4_gradio_helper", HELPER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "download_example_images", lambda: None)

    pipe = FakeVLMPipeline()
    demo = module.make_demo(pipe)
    return demo.fn, pipe


def _save_dummy_image(path: Path) -> str:
    Image.new("RGB", (8, 8), color=(128, 64, 32)).save(path)
    return str(path)


def test_text_only_uses_chat_history_and_streams(gemma4_run):
    run, pipe = gemma4_run
    outputs = list(run({"text": "Hello Gemma", "files": []}, [], system_prompt="Be concise.", max_new_tokens=64))

    assert outputs[-1] == "Hello world"
    assert len(pipe.calls) == 1
    call = pipe.calls[0]
    assert isinstance(call["history"], ov_genai.ChatHistory)
    assert call["history"].get_messages() == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hello Gemma"},
    ]
    assert "image" not in call["kwargs"]
    assert "images" not in call["kwargs"]
    assert call["kwargs"]["max_new_tokens"] == 64


def test_empty_system_prompt_uses_default(gemma4_run):
    run, pipe = gemma4_run
    list(run({"text": "Hi", "files": []}, [], system_prompt=""))

    assert pipe.calls[0]["history"].get_messages() == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hi"},
    ]


def test_single_image_passes_image_tensor(gemma4_run, tmp_path):
    run, pipe = gemma4_run
    img_path = _save_dummy_image(tmp_path / "one.png")
    list(run({"text": "Describe this", "files": [img_path]}, []))

    call = pipe.calls[0]
    assert isinstance(call["history"], ov_genai.ChatHistory)
    assert isinstance(call["kwargs"]["image"], ov.Tensor)
    assert "images" not in call["kwargs"]


def test_multiple_images_passes_images_list(gemma4_run, tmp_path):
    run, pipe = gemma4_run
    img1 = _save_dummy_image(tmp_path / "one.png")
    img2 = _save_dummy_image(tmp_path / "two.png")
    list(run({"text": "Compare these", "files": [img1, img2]}, []))

    call = pipe.calls[0]
    assert isinstance(call["history"], ov_genai.ChatHistory)
    assert "image" not in call["kwargs"]
    assert len(call["kwargs"]["images"]) == 2
    assert all(isinstance(tensor, ov.Tensor) for tensor in call["kwargs"]["images"])
