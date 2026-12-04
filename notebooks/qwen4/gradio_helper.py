import gradio as gr
import openvino_genai as ov_genai
from transformers import PreTrainedTokenizerBase


def message_text(content: str | list[dict]) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or any(
        not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str) for part in content
    ):
        raise gr.Error("This chat demo accepts text only. Use the notebook cells for images and video.")
    return "".join(part["text"] for part in content)


def make_demo(
    pipe: ov_genai.VLMPipeline,
    tokenizer: PreTrainedTokenizerBase,
    max_new_tokens: int = 1024,
    max_input_tokens: int = 2048,
    enable_thinking: bool = False,
) -> gr.ChatInterface:
    def respond(message: str, history: list[dict]) -> str:
        messages = [{"role": item["role"], "content": message_text(item["content"])} for item in history]
        messages.append({"role": "user", "content": message_text(message)})
        input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True, enable_thinking=enable_thinking)[
            "input_ids"
        ]
        if len(input_ids) > max_input_tokens:
            raise gr.Error(f"The conversation is longer than {max_input_tokens} tokens. Clear the chat or shorten the message.")
        config = ov_genai.GenerationConfig()
        config.max_new_tokens = max_new_tokens
        config.do_sample = False
        chat_history = ov_genai.ChatHistory(messages)
        chat_history.set_extra_context({"enable_thinking": enable_thinking})
        result = pipe.generate(chat_history, generation_config=config)
        answer = result.texts[0]
        if not answer.strip():
            return "The model returned an empty answer. Please rephrase the request."
        if result.perf_metrics.get_num_generated_tokens() >= max_new_tokens:
            raise gr.Error("The answer was cut by the token limit. Ask for a shorter answer.")
        return answer

    return gr.ChatInterface(
        respond,
        title="Qwen4-35B-A3B chat with OpenVINO",
        examples=["In one sentence, explain why a lighthouse helps ships.", "Write a short poem about the sea."],
        cache_examples=False,
        concurrency_limit=1,
    )
