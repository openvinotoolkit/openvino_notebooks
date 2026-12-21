import mimetypes

import av
import gradio as gr
import numpy as np
import openvino as ov
import openvino_genai as ov_genai
from PIL import Image
from transformers import PreTrainedTokenizerBase

from notebook_utils import download_file

MAX_IMAGE_SIDE = 1024
VIDEO_FRAMES = 8
EXAMPLE_FILES = {
    "cat.png": "https://github.com/openvinotoolkit/openvino_notebooks/assets/29454499/d5fbbd1a-d484-415c-88cb-9986625b7b11",
    "sunset.png": "https://github.com/user-attachments/assets/da3edb79-ae36-4973-9eaf-6ef712425faa",
    "coco.mp4": "https://storage.openvinotoolkit.org/repositories/openvino_notebooks/data/data/video/Coco%20Walking%20in%20Berkeley.mp4",
}


def is_video(path: str) -> bool:
    return (mimetypes.guess_type(path)[0] or "").startswith("video/")


def resize(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    return np.array(image)


def load_video(path: str) -> tuple[ov.Tensor, ov_genai.VideoMetadata]:
    with av.open(path) as container:
        stream = container.streams.video[0]
        if not stream.frames or not stream.average_rate:
            raise gr.Error("Cannot read the number of frames in the video.")
        selected = set(np.linspace(0, stream.frames - 1, VIDEO_FRAMES).round().astype(int).tolist())
        frames = [resize(frame.to_image()) for index, frame in enumerate(container.decode(stream)) if index in selected]
        duration = stream.frames / float(stream.average_rate)
    metadata = ov_genai.VideoMetadata()
    # Only the selected frames are passed, so the frame rate is set to keep their timestamps within the video duration
    metadata.fps = len(frames) / duration
    metadata.frames_indices = list(range(len(frames)))
    return ov.Tensor(np.stack(frames)), metadata


def content_parts(content: str | list[dict]) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [part for part in content if part.get("type") in ("text", "file")]


def text_of(content: str | list[dict]) -> str:
    return "".join(part["text"] for part in content_parts(content) if part["type"] == "text")


def make_demo(
    pipe: ov_genai.VLMPipeline,
    tokenizer: PreTrainedTokenizerBase,
    max_new_tokens: int = 1024,
    max_input_tokens: int = 2048,
    enable_thinking: bool = False,
    num_assistant_tokens: int = 0,
) -> gr.ChatInterface:
    for filename, url in EXAMPLE_FILES.items():
        download_file(url, filename=filename, show_progress=False)
    # The same ChatHistory object is reused, so OpenVINO GenAI keeps the encoded images and videos of earlier messages
    chat = ov_genai.ChatHistory()

    def respond(message: dict, history: list[dict]) -> str:
        files = [item if isinstance(item, str) else item["path"] for item in message.get("files", [])]
        current = [{"type": "file", "file": {"path": path}} for path in files] + [{"type": "text", "text": message.get("text", "")}]
        messages = []
        for item in [*history, {"role": "user", "content": current}]:
            if item["role"] != "user":
                messages.append({"role": item["role"], "content": text_of(item["content"])})
                continue
            parts = []
            for part in content_parts(item["content"]):
                if part["type"] == "text":
                    parts.append({"type": "text", "text": part["text"]})
                else:
                    parts.append({"type": "video" if is_video(part["file"]["path"]) else "image"})
            messages.append({"role": "user", "content": parts})

        text_messages = [{"role": item["role"], "content": text_of(item["content"])} for item in [*history, {"role": "user", "content": current}]]
        input_ids = tokenizer.apply_chat_template(text_messages, tokenize=True, add_generation_prompt=True, return_dict=True, enable_thinking=enable_thinking)[
            "input_ids"
        ]
        if len(input_ids) > max_input_tokens:
            raise gr.Error(f"The conversation is longer than {max_input_tokens} tokens. Clear the chat or shorten the message.")

        images = [ov.Tensor(resize(Image.open(path))[None]) for path in files if not is_video(path)]
        videos = [load_video(path) for path in files if is_video(path)]
        config = ov_genai.GenerationConfig()
        config.max_new_tokens = max_new_tokens
        config.do_sample = False
        # A pipeline with an MTP draft model requires the number of speculated tokens
        if num_assistant_tokens > 0:
            config.num_assistant_tokens = num_assistant_tokens
        chat.set_messages(messages)
        chat.set_extra_context({"enable_thinking": enable_thinking})
        try:
            result = pipe.generate(
                chat,
                images=images,
                videos=[video for video, _ in videos],
                videos_metadata=[metadata for _, metadata in videos],
                generation_config=config,
            )
        except Exception as error:
            print(f"Generation failed: {error}")
            raise gr.Error("Generation failed, see the notebook output for details. Clear the chat and try again.")
        answer = result.texts[0]
        if not answer.strip():
            return "The model returned an empty answer. Please rephrase the request."
        if result.perf_metrics.get_num_generated_tokens() >= max_new_tokens:
            raise gr.Error("The answer was cut by the token limit. Ask for a shorter answer.")
        return answer

    return gr.ChatInterface(
        respond,
        multimodal=True,
        textbox=gr.MultimodalTextbox(file_types=["image", "video"], file_count="multiple"),
        title="Qwen4-35B-A3B chat with OpenVINO",
        description="Ask a question about text, images or a short video. Attach files with the clip button.",
        examples=[
            {"text": "What is unusual in this picture?", "files": ["cat.png"]},
            {"text": "Which of these images has a warmer color palette?", "files": ["cat.png", "sunset.png"]},
            {"text": "Describe what happens in this video.", "files": ["coco.mp4"]},
            {"text": "Write a short poem about the sea.", "files": []},
        ],
        cache_examples=False,
        concurrency_limit=1,
    )
