import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANSWER = "<think>\n\n</think>\n\nHello"


@pytest.fixture(
    params=[
        ("llm-chatbot/gradio_helper_genai.py", (0.0, 1.0, 1, 1.1)),
        ("deepseek-r1/gradio_helper.py", (0.0, 1.0, 1, 1.1, 64)),
    ],
    ids=["llm-chatbot", "deepseek-r1"],
)
def chat(request, monkeypatch):
    pytest.importorskip("gradio")
    genai = pytest.importorskip("openvino_genai")
    monkeypatch.syspath_prepend(str(ROOT / "utils"))
    helper, sliders = request.param
    spec = importlib.util.spec_from_file_location("chat_demo_helper", ROOT / "notebooks" / helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # The spec makes a call of a method that OpenVINO GenAI does not have fail
    pipe = Mock(spec=genai.LLMPipeline)
    pipe.get_tokenizer.return_value.decode.side_effect = lambda tokens: "".join(map(chr, tokens))
    prompts = []

    def generate(inputs, config, streamer):
        prompts.append(inputs.get_messages())
        reason = genai.GenerationFinishReason.STOP
        for token in map(ord, ANSWER):
            if streamer.write(token) != genai.StreamingStatus.RUNNING:
                reason = genai.GenerationFinishReason.NONE
                break
        # The real pipeline also ends the streamer after a complete answer
        streamer.end()
        return SimpleNamespace(texts=[ANSWER], finish_reasons=[reason])

    pipe.generate.side_effect = generate

    def start(system_prompt="Be brief."):
        demo = module.make_demo(pipe, {"start_message": system_prompt}, "test-model", "English")
        handlers = {fn.fn.__name__: fn.fn for fn in demo.fns.values() if fn.fn is not None}

        def send(message, history):
            return handlers["bot"](message, history, *sliders)

        return send, handlers["stop_chat_and_clear_history"]

    return SimpleNamespace(start=start, prompts=prompts)


def last_history(events):
    return list(events)[-1][1]


def test_second_message_contains_the_first_turn(chat):
    send, _ = chat.start()
    history = last_history(send("Hi", []))
    last_history(send("And now?", history))

    first = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    assert chat.prompts == [first, [*first, {"role": "assistant", "content": ANSWER}, {"role": "user", "content": "And now?"}]]


def test_clear_starts_a_new_chat(chat):
    send, clear = chat.start(system_prompt="")
    *_, (_, _, streamer) = send("Hi", [])
    clear(streamer)
    last_history(send("New chat", None))

    assert chat.prompts[1] == [{"role": "user", "content": "New chat"}]


def test_stopped_turn_is_forgotten(chat, monkeypatch):
    import genai_helper

    send, _ = chat.start(system_prompt="")
    with monkeypatch.context() as patch:
        # The user presses Stop before the first token
        patch.setattr(genai_helper.ChunkStreamer, "reset", lambda self: self.end())
        list(send("Stopped question", []))
    last_history(send("Next question", [["Stopped question", ""]]))

    assert chat.prompts[1] == [{"role": "user", "content": "Next question"}]
