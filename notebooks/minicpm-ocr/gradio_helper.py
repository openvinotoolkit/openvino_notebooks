from queue import Queue
from threading import Thread

import gradio as gr

PROMPTS = {
    "Text": "Text Recognition:",
    "Table": "Table Recognition:",
    "Formula": "Formula Recognition:",
    "Seal": "Seal Recognition:",
    "Chart": "Chart to Table:",
    "Markdown": "Convert this page to markdown.",
    "Key information": 'Extract the "field_1", "field_2". Format the output as a JSON object with keys: "field_1", "field_2". If an item is not in the image, use "###".',
    "Custom": "",
}


def make_demo(recognize, examples=(), verify=None):
    def run_ocr(image, prompt, enable_thinking, max_new_tokens, small_image_upsize="always", run_verify=False):
        if image is None or not prompt.strip():
            raise gr.Error("Upload an image and enter a prompt.")
        image = image.convert("RGB")
        chunks = Queue()
        errors = []
        results = []

        def generate():
            try:
                results.append(
                    recognize(
                        image,
                        prompt,
                        enable_thinking=enable_thinking,
                        max_new_tokens=int(max_new_tokens),
                        small_image_upsize=small_image_upsize,
                        on_text=chunks.put,
                    )
                )
            except Exception as error:
                errors.append(error)
            finally:
                chunks.put(None)

        generation = Thread(target=generate, daemon=True)
        generation.start()
        text = ""
        for chunk in iter(chunks.get, None):
            text += chunk
            yield text, ""
        generation.join()
        if errors:
            raise gr.Error(f"Recognition failed: {errors[0]}")
        if results[0] != text:
            text = results[0]
            yield text, ""
        if run_verify:
            yield text, "Verifying..."
            yield text, verify(image, text.strip())

    with gr.Blocks(title="MiniCPM-OCR with OpenVINO") as demo:
        gr.Markdown("# MiniCPM-OCR with OpenVINO")
        gr.Markdown("Upload a document, screenshot or photo with text and choose a task.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Image")
                task = gr.Radio(list(PROMPTS), value="Text", label="Task")
                prompt = gr.Textbox(value=PROMPTS["Text"], label="Prompt")
                run_verify = gr.Checkbox(value=verify is not None, visible=verify is not None, label="Verify with Jev")
                with gr.Accordion("Generation settings", open=False):
                    enable_thinking = gr.Checkbox(value=False, label="Enable thinking")
                    max_new_tokens = gr.Slider(64, 2048, value=1024, step=64, label="Max new tokens")
                    small_image_upsize = gr.Radio(["always", "never", "adaptive"], value="always", label="Small image upscaling")
                submit = gr.Button("Run OCR", variant="primary")
            with gr.Column():
                output = gr.Textbox(label="Result", lines=24)
                verdict = gr.Textbox(label="Jev verdict", visible=verify is not None)
        if examples:
            gr.Examples(examples=[[path] for path in examples], inputs=[image])
        task.change(lambda name: PROMPTS[name], inputs=task, outputs=prompt)
        submit.click(run_ocr, inputs=[image, prompt, enable_thinking, max_new_tokens, small_image_upsize, run_verify], outputs=[output, verdict])
    return demo
