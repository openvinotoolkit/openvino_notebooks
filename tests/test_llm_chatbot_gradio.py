import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def llm_chatbot_gradio(monkeypatch):
    recorded = {}

    class _DummyContext:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _DummyComponent:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def submit(self, *args, **kwargs):
            return self

        def then(self, *args, **kwargs):
            return self

        def click(self, fn=None, *args, **kwargs):
            recorded.setdefault("clicks", []).append(fn)
            return self

    def _chatbot(*args, **kwargs):
        recorded["chatbot_kwargs"] = kwargs
        return _DummyComponent(*args, **kwargs)

    fake_gr = ModuleType("gradio")
    fake_gr.Blocks = _DummyContext
    fake_gr.Row = _DummyContext
    fake_gr.Column = _DummyContext
    fake_gr.Accordion = _DummyContext
    fake_gr.State = _DummyComponent
    fake_gr.Markdown = _DummyComponent
    fake_gr.Chatbot = _chatbot
    fake_gr.Textbox = _DummyComponent
    fake_gr.Button = _DummyComponent
    fake_gr.Slider = _DummyComponent
    fake_gr.Examples = _DummyComponent
    fake_gr.themes = SimpleNamespace(Soft=lambda: None)

    monkeypatch.setitem(sys.modules, "gradio", fake_gr)
    helper_dir = Path(__file__).resolve().parents[1] / "notebooks" / "llm-chatbot"
    monkeypatch.syspath_prepend(str(helper_dir))
    monkeypatch.delitem(sys.modules, "gradio_helper", raising=False)
    mod = importlib.import_module("gradio_helper")
    return mod, recorded


def test_handle_user_message_appends_message_dicts(llm_chatbot_gradio):
    mod, _ = llm_chatbot_gradio
    history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    empty, updated = mod.handle_user_message("How are you?", history)

    assert empty == ""
    assert updated == history + [
        {"role": "user", "content": "How are you?"},
        {"role": "assistant", "content": ""},
    ]


def test_handle_user_message_handles_none_history(llm_chatbot_gradio):
    mod, _ = llm_chatbot_gradio
    empty, updated = mod.handle_user_message("First message", None)

    assert empty == ""
    assert updated == [
        {"role": "user", "content": "First message"},
        {"role": "assistant", "content": ""},
    ]


def test_make_demo_uses_messages_chatbot_and_empty_list_clear(llm_chatbot_gradio):
    mod, recorded = llm_chatbot_gradio
    mod.make_demo(run_fn=lambda *args: None, stop_fn=lambda: None)

    assert recorded["chatbot_kwargs"]["type"] == "messages"
    assert recorded["chatbot_kwargs"]["height"] == 500
    clear_fn = recorded["clicks"][-1]
    assert clear_fn() == []


def test_notebook_history_helpers_and_gradio_pin():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "llm-chatbot" / "llm-chatbot.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_sources = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"]

    install_cell = next(src for src in code_sources if "gradio" in src and "%pip install" in src)
    assert '"gradio>=4.44,<6"' in install_cell

    bot_cell = next(src for src in code_sources if "def convert_history_to_token" in src)
    assert "history = history[-2:]" in bot_cell
    assert 'history[-1]["content"] = partial_text' in bot_cell

    ns = {}
    helper_end = bot_cell.index("\ndef bot(")
    prefix = bot_cell[bot_cell.index("def _history_to_pairs(") : helper_end]
    exec(prefix, ns)

    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "What is OpenVINO?"},
        {"role": "assistant", "content": ""},
    ]
    assert ns["_history_to_pairs"](history) == [
        ("Hi", "Hello"),
        ("What is OpenVINO?", ""),
    ]

    captured = {}

    class _FakeTokenizer:
        def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, return_tensors="pt"):
            captured["messages"] = messages
            return "tokens"

        def encode(self, text):
            return [len(text)]

        def __call__(self, text, return_tensors="pt", **kwargs):
            captured["text"] = text
            return SimpleNamespace(input_ids="template_tokens")

    ns.update(
        {
            "pt_model_name": "qwen",
            "start_message": "sys",
            "history_template": None,
            "has_chat_template": True,
            "current_message_template": None,
            "tokenizer_kwargs": {},
            "tok": _FakeTokenizer(),
        }
    )
    assert ns["convert_history_to_token"](history) == "tokens"
    assert captured["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "What is OpenVINO?"},
    ]

    ns["history_template"] = "{num}:{user}->{assistant}\n"
    ns["has_chat_template"] = False
    ns["current_message_template"] = "{num}:{user}->{assistant}"
    assert ns["convert_history_to_token"](history) == "template_tokens"
    assert captured["text"] == "sys0:Hi->Hello\n3:What is OpenVINO?->"
