import json
from functools import partial

import gradio as gr

from agent_helper import Completion, EmptyAnswerError, SYSTEM_MESSAGE, run_agent


def message_text(content: str | list[dict[str, object]]) -> str:
    if isinstance(content, str):
        return content
    if any(part.get("type") != "text" or not isinstance(part.get("text"), str) for part in content):
        raise ValueError("This demo accepts text messages only.")
    return "".join(str(part["text"]) for part in content)


def respond(
    message: str, history: list[dict], state: list[dict[str, str]], thinking: bool, complete: Completion
) -> tuple[str, list[dict[str, str]], list[dict[str, str]], str]:
    if not message.strip():
        raise gr.Error("Enter a text request.")
    visible = [{"role": item["role"], "content": message_text(item["content"])} for item in history]
    messages = state or [{"role": "system", "content": SYSTEM_MESSAGE}]
    messages = [*messages, {"role": "user", "content": message}]
    try:
        result = run_agent(messages=messages, complete=complete, thinking=thinking)
    except EmptyAnswerError as error:
        return "", [*visible, {"role": "user", "content": message}, {"role": "assistant", "content": str(error)}], state, str(error)
    except (ValueError, RuntimeError) as error:
        raise gr.Error(str(error)) from error
    visible += [{"role": "user", "content": message}, {"role": "assistant", "content": result.answer}]
    return "", visible, result.messages, json.dumps(result.events, indent=2)


def make_demo(complete: Completion) -> gr.Blocks:
    with gr.Blocks(title="MiniCPM5 local tools") as demo:
        gr.Markdown("# MiniCPM5 local tool calling\nAsk for notebook and pen prices, then ask a follow-up.")
        chatbot = gr.Chatbot()
        state = gr.State([])
        thinking = gr.Checkbox(value=False, label="Enable thinking")
        message = gr.Textbox(label="Request", value="Use tools to find the total price of 3 notebooks and 2 pens.")
        trace = gr.Textbox(label="Tool calls from the latest turn", interactive=False)
        with gr.Row():
            submit = gr.Button("Send")
            clear = gr.Button("Clear conversation")
        callback = partial(respond, complete=complete)
        inputs = [message, chatbot, state, thinking]
        outputs = [message, chatbot, state, trace]
        message.submit(fn=callback, inputs=inputs, outputs=outputs, concurrency_limit=1, concurrency_id="minicpm5")
        submit.click(fn=callback, inputs=inputs, outputs=outputs, concurrency_limit=1, concurrency_id="minicpm5")
        clear.click(fn=lambda: ("", [], [], ""), outputs=outputs)
    return demo
