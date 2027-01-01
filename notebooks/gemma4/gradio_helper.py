import os
from collections.abc import Iterator
from threading import Event, Thread

from pathlib import Path
import gradio as gr
import requests
from PIL import Image
import numpy as np
import openvino as ov
import openvino_genai as ov_genai
import queue

MAX_NUM_IMAGES = int(os.getenv("MAX_NUM_IMAGES", "5"))


def _get_file_path(file_item) -> str:
    """Extract file path from Gradio 6 file object (dict or str)."""
    if isinstance(file_item, dict):
        return file_item.get("path", "") or file_item.get("url", "")
    return str(file_item)


example_images = {
    "barchart.png": "https://github.com/user-attachments/assets/7779e110-691a-40db-b7db-f226cd4d06bd",
    "sunset.png": "https://github.com/user-attachments/assets/da3edb79-ae36-4973-9eaf-6ef712425faa",
    "colors.png": "https://github.com/user-attachments/assets/d8e027f5-27d9-4d4d-9195-e89f8b972cb0",
    "sign.png": "https://github.com/user-attachments/assets/491c4af5-dc55-477b-9dc0-0960742980f2",
    "integral.png": "https://github.com/user-attachments/assets/8e9662f2-01fe-485d-8110-b5ce2d0d2b27",
    "house.png": "https://github.com/user-attachments/assets/a395f740-6e9a-4fa7-823b-e2862b910891",
}


def download_example_images():
    for file_name, url in example_images.items():
        if not Path(file_name).exists():
            try:
                Image.open(requests.get(url, stream=True, timeout=30).raw).save(file_name)
            except Exception:
                pass


def image_to_tensor(pil_image):
    """Convert PIL Image to ov.Tensor for VLMPipeline (NHWC uint8)."""
    return ov.Tensor(np.array(pil_image.convert("RGB"))[None])


def count_files_in_new_message(paths: list) -> tuple[int, int]:
    image_count = 0
    video_count = 0
    for item in paths:
        if _get_file_path(item).endswith(".mp4"):
            video_count += 1
        else:
            image_count += 1
    return image_count, video_count


def count_files_in_history(history: list[dict]) -> tuple[int, int]:
    image_count = 0
    video_count = 0
    for item in history:
        if item["role"] != "user":
            continue
        for block in item.get("content", []):
            if not isinstance(block, dict) or block.get("type") != "file":
                continue
            file_path = block.get("file", {}).get("path", "")
            if file_path.endswith(".mp4"):
                video_count += 1
            else:
                image_count += 1
    return image_count, video_count


def validate_media_constraints(message: dict, history: list[dict]) -> bool:
    new_image_count, new_video_count = count_files_in_new_message(message["files"])
    history_image_count, history_video_count = count_files_in_history(history)
    image_count = history_image_count + new_image_count
    video_count = history_video_count + new_video_count
    if video_count > 1:
        gr.Warning("Only one video is supported.")
        return False
    if video_count == 1:
        if image_count > 0:
            gr.Warning("Mixing images and videos is not allowed.")
            return False
        if "<image>" in message["text"]:
            gr.Warning("Using <image> tags with video files is not supported.")
            return False
    if video_count == 0 and image_count > MAX_NUM_IMAGES:
        gr.Warning(f"You can upload up to {MAX_NUM_IMAGES} images.")
        return False
    if "<image>" in message["text"] and message["text"].count("<image>") != new_image_count:
        gr.Warning("The number of <image> tags in the text does not match the number of images.")
        return False
    return True


def make_demo(pipe):
    download_example_images()

    def run(message: dict, history: list[dict], system_prompt: str = "", max_new_tokens: int = 512) -> Iterator[str]:
        if not validate_media_constraints(message, history):
            yield ""
            return

        # Collect images from current message
        images = []
        if message["files"]:
            for file_item in message["files"]:
                file_path = _get_file_path(file_item)
                if not file_path.endswith(".mp4"):
                    pic = Image.open(file_path).convert("RGB")
                    images.append(image_to_tensor(pic))

        # Set up streaming via queue
        output_queue = queue.Queue()
        stream_complete = Event()

        def streamer(subword):
            output_queue.put(subword)
            return ov_genai.StreamingStatus.RUNNING

        # Build chat history with system prompt and user message
        chat_history = ov_genai.ChatHistory(
            [
                {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                {"role": "user", "content": message["text"]},
            ]
        )

        def generate_in_thread():
            try:
                if len(images) == 1:
                    pipe.generate(
                        chat_history,
                        image=images[0],
                        max_new_tokens=max_new_tokens,
                        streamer=streamer,
                    )
                elif images:
                    pipe.generate(
                        chat_history,
                        images=images,
                        max_new_tokens=max_new_tokens,
                        streamer=streamer,
                    )
                else:
                    pipe.generate(
                        chat_history,
                        max_new_tokens=max_new_tokens,
                        streamer=streamer,
                    )
            finally:
                stream_complete.set()

        thread = Thread(target=generate_in_thread)
        thread.start()

        # Stream results
        buffer = ""
        while not stream_complete.is_set() or not output_queue.empty():
            try:
                subword = output_queue.get(timeout=0.1)
                buffer += subword
                yield buffer
            except queue.Empty:
                continue

        thread.join()
        yield buffer

    examples = [
        [
            {
                "text": "I need to be in Japan for 10 days, going to Tokyo, Kyoto and Osaka. Think about number of attractions in each of them and allocate number of days to each city. Make public transport recommendations.",
                "files": [],
            }
        ],
        [
            {
                "text": "Write the matplotlib code to generate the same bar chart.",
                "files": ["barchart.png"],
            }
        ],
        [
            {
                "text": "Write a short story about what might have happened in this house.",
                "files": ["house.png"],
            }
        ],
        [
            {
                "text": "Evaluate this integral.",
                "files": ["integral.png"],
            }
        ],
        [
            {
                "text": "What's the sign says?",
                "files": ["sign.png"],
            }
        ],
        [
            {
                "text": "List all the objects in the image and their colors.",
                "files": ["colors.png"],
            }
        ],
        [
            {
                "text": "Describe the atmosphere of the scene.",
                "files": ["sunset.png"],
            }
        ],
    ]

    DESCRIPTION = """\
    This is a demo of **Gemma 4** with OpenVINO GenAI — a multimodal model supporting text and images.
    Upload images or use interleaved `<image>` tags.
    """

    demo = gr.ChatInterface(
        fn=run,
        chatbot=gr.Chatbot(scale=1),
        textbox=gr.MultimodalTextbox(file_types=["image"], file_count="multiple", autofocus=True),
        multimodal=True,
        additional_inputs=[
            gr.Textbox(label="System Prompt", value="You are a helpful assistant."),
            gr.Slider(label="Max New Tokens", minimum=100, maximum=2000, step=10, value=700),
        ],
        stop_btn=False,
        title="Gemma 4 with OpenVINO GenAI",
        description=DESCRIPTION,
        examples=examples,
        run_examples_on_click=False,
        cache_examples=False,
    )

    return demo
