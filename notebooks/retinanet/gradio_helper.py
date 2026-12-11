"""Interactive Gradio demo for RetinaNet object detection with OpenVINO."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import gradio as gr
import numpy as np
import openvino as ov

from notebook_utils import download_file
from retinanet_helper import (
    SELECTABLE_COCO_CLASSES,
    RetinaNetDetector,
    draw_detections,
    process_video,
)

EXAMPLE_IMAGES: dict[str, str] = {
    "coco_bike.jpg": "https://storage.openvinotoolkit.org/repositories/openvino_notebooks/data/data/image/coco_bike.jpg",
    "coco.jpg": "https://storage.openvinotoolkit.org/repositories/openvino_notebooks/data/data/image/coco.jpg",
}

EXAMPLE_VIDEOS: dict[str, str] = {
    "coco_walking.mp4": "https://storage.openvinotoolkit.org/repositories/openvino_notebooks/data/data/video/Coco%20Walking%20in%20Berkeley.mp4",
}


def _download_examples(data_dir: Path) -> tuple[list[list[str]], list[list[str]]]:
    """Download sample COCO images and street-scene video into ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    image_examples: list[list[str]] = []
    for filename, url in EXAMPLE_IMAGES.items():
        local_path = data_dir / filename
        if not local_path.exists():
            download_file(url=url, filename=filename, directory=data_dir, show_progress=False)
        image_examples.append([str(local_path)])

    video_examples: list[list[str]] = []
    for filename, url in EXAMPLE_VIDEOS.items():
        local_path = data_dir / filename
        if not local_path.exists():
            download_file(url=url, filename=filename, directory=data_dir, show_progress=False)
        video_examples.append([str(local_path)])

    return image_examples, video_examples


def _extract_video_path(video_input: Optional[str | dict]) -> Optional[str]:
    """Normalize Gradio Video component values across Gradio versions."""
    if video_input is None:
        return None
    if isinstance(video_input, dict):
        return video_input.get("video") or video_input.get("name")
    return str(video_input)


def make_demo(
    model_path: Path,
    default_device: str = "AUTO",
    data_dir: Path = Path("data"),
    npu_model_path: Optional[Path] = None,
) -> gr.Blocks:
    """
    Build a Gradio Blocks application for RetinaNet image and video object detection on CPU, GPU, and NPU.

    :param model_path: Path to the OpenVINO RetinaNet ``.xml`` IR file (used for CPU/GPU/AUTO).
    :param default_device: Initially selected OpenVINO device name.
    :param data_dir: Directory used to store downloaded sample media.
    :param npu_model_path: Optional NPU-compatible ``.xml`` IR path; auto-detected as ``<stem>_npu.xml`` if present.
    :return: Configured :class:`gradio.Blocks` app.
    """
    model_path = Path(model_path)
    if npu_model_path is None:
        candidate_npu = model_path.with_name(f"{model_path.stem}_npu{model_path.suffix}")
        npu_model_path = candidate_npu if candidate_npu.exists() else model_path
    else:
        npu_model_path = Path(npu_model_path)
    data_dir = Path(data_dir)
    image_examples, video_examples = _download_examples(data_dir=data_dir)

    core = ov.Core()
    available_devices = core.available_devices + ["AUTO"]
    if default_device not in available_devices:
        available_devices.append(default_device)

    detectors: dict[str, RetinaNetDetector] = {}

    def get_detector(device_name: str) -> RetinaNetDetector:
        if device_name not in detectors:
            selected_model = npu_model_path if "NPU" in device_name.upper() else model_path
            detector = RetinaNetDetector(model_path=selected_model, device=device_name)
            detector.warmup()
            detectors[device_name] = detector
        return detectors[device_name]

    def run_image_detection(
        image: Optional[np.ndarray],
        device_name: str,
        score_threshold: float,
        nms_threshold: float,
        max_detections: int,
        selected_classes: list[str],
    ) -> tuple[Optional[np.ndarray], str, list[list[object]]]:
        if image is None:
            return None, "Upload an image or pick one of the examples below.", []

        detector = get_detector(device_name=device_name)
        detections, infer_ms = detector.predict(
            image_rgb=image,
            score_threshold=float(score_threshold),
            nms_threshold=float(nms_threshold),
            max_detections=int(max_detections),
            selected_classes=selected_classes or None,
        )
        fps = 1000.0 / infer_ms if infer_ms > 0.0 else 0.0
        hud = f"RetinaNet | {device_name} | {infer_ms:.1f} ms ({fps:.1f} FPS) | {len(detections['class_names'])} objs"
        annotated = draw_detections(image_rgb=image, detections=detections, overlay_text=hud)

        rows: list[list[object]] = []
        for class_name, score, box in zip(detections["class_names"], detections["scores"], detections["boxes"]):
            coords = [round(float(v), 1) for v in box]
            rows.append([class_name, round(float(score), 3), f"[{coords[0]}, {coords[1]}, {coords[2]}, {coords[3]}]"])

        summary = f"**Device:** `{device_name}` | **Inference time:** `{infer_ms:.1f} ms` (`{fps:.1f} FPS`) | **Detections:** `{len(rows)}`"
        return annotated, summary, rows

    def run_video_detection(
        video_input: Optional[str | dict],
        device_name: str,
        score_threshold: float,
        nms_threshold: float,
        max_frames: int,
        selected_classes: list[str],
        progress: gr.Progress = gr.Progress(),
    ) -> tuple[Optional[str], str]:
        video_path_str = _extract_video_path(video_input=video_input)
        if not video_path_str:
            raise gr.Error("Please upload a video or select the sample video first.")

        detector = get_detector(device_name=device_name)
        with tempfile.NamedTemporaryFile(prefix="retinanet_", suffix=".mp4", delete=False) as tmp_file:
            output_path = Path(tmp_file.name)

        def on_progress(current: int, total: int) -> None:
            if total > 0:
                progress(current / total, desc=f"Processing frame {current}/{total} on {device_name}")

        stats = process_video(
            detector=detector,
            video_path=Path(video_path_str),
            output_path=output_path,
            score_threshold=float(score_threshold),
            nms_threshold=float(nms_threshold),
            max_detections=100,
            selected_classes=selected_classes or None,
            max_frames=int(max_frames),
            progress_callback=on_progress,
        )

        top_classes = list(stats["class_counts"].items())[:8]
        classes_text = ", ".join(f"`{name}` ({count})" for name, count in top_classes) if top_classes else "None"
        summary = (
            f"**Device:** `{device_name}` | "
            f"**Frames processed:** `{stats['frames_processed']}` | "
            f"**Avg inference:** `{stats['avg_infer_ms']:.1f} ms` (`{stats['avg_fps']:.1f} FPS`)  \n"
            f"**Top detected COCO objects (frame-instances):** {classes_text}"
        )
        return str(stats["output_path"]), summary

    with gr.Blocks(title="RetinaNet Object Detection with OpenVINO") as demo:
        gr.Markdown(
            "# RetinaNet ResNet50-FPN v2 Object Detection with OpenVINO™\n"
            "General 80-class COCO object detection on **CPU** and **GPU** (animals, vehicles, street scenes, and everyday objects — "
            "not facial recognition or demographic analysis)."
        )

        with gr.Tabs():
            with gr.Tab("Image Detection"):
                with gr.Row():
                    with gr.Column(scale=1):
                        img_input = gr.Image(type="numpy", label="Input Image")
                        img_device = gr.Dropdown(choices=available_devices, value=default_device, label="OpenVINO Device")
                        with gr.Row():
                            img_score = gr.Slider(minimum=0.05, maximum=0.95, value=0.50, step=0.05, label="Confidence Threshold")
                            img_nms = gr.Slider(minimum=0.10, maximum=0.90, value=0.50, step=0.05, label="NMS IoU Threshold")
                        img_max_det = gr.Slider(minimum=10, maximum=200, value=100, step=10, label="Max Detections")
                        img_classes = gr.Dropdown(
                            choices=SELECTABLE_COCO_CLASSES,
                            multiselect=True,
                            value=[],
                            label="Filter COCO Classes (leave empty for all)",
                        )
                        img_btn = gr.Button("Detect Objects", variant="primary")

                    with gr.Column(scale=1):
                        img_output = gr.Image(type="numpy", label="Detected Objects")
                        img_metrics = gr.Markdown(value="Upload an image or select an example below to run inference.")
                        img_table = gr.Dataframe(
                            headers=["Class", "Confidence", "Box [x1, y1, x2, y2]"],
                            datatype=["str", "number", "str"],
                            label="Detections",
                            interactive=False,
                        )

                img_inputs = [img_input, img_device, img_score, img_nms, img_max_det, img_classes]
                img_outputs = [img_output, img_metrics, img_table]
                img_btn.click(fn=run_image_detection, inputs=img_inputs, outputs=img_outputs)
                img_input.change(fn=run_image_detection, inputs=img_inputs, outputs=img_outputs)
                img_score.release(fn=run_image_detection, inputs=img_inputs, outputs=img_outputs)
                img_nms.release(fn=run_image_detection, inputs=img_inputs, outputs=img_outputs)
                img_classes.change(fn=run_image_detection, inputs=img_inputs, outputs=img_outputs)
                img_device.change(fn=run_image_detection, inputs=img_inputs, outputs=img_outputs)

                gr.Examples(
                    examples=image_examples,
                    inputs=[img_input],
                    label="Sample COCO Images",
                )

            with gr.Tab("Video Detection"):
                with gr.Row():
                    with gr.Column(scale=1):
                        vid_input = gr.Video(label="Input Video")
                        vid_device = gr.Dropdown(choices=available_devices, value=default_device, label="OpenVINO Device")
                        with gr.Row():
                            vid_score = gr.Slider(minimum=0.05, maximum=0.95, value=0.50, step=0.05, label="Confidence Threshold")
                            vid_nms = gr.Slider(minimum=0.10, maximum=0.90, value=0.50, step=0.05, label="NMS IoU Threshold")
                        vid_max_frames = gr.Slider(minimum=15, maximum=300, value=90, step=15, label="Max Frames to Process")
                        vid_classes = gr.Dropdown(
                            choices=SELECTABLE_COCO_CLASSES,
                            multiselect=True,
                            value=[],
                            label="Filter COCO Classes (leave empty for all)",
                        )
                        vid_btn = gr.Button("Run Video Detection", variant="primary")

                    with gr.Column(scale=1):
                        vid_output = gr.Video(label="Annotated Video Output")
                        vid_metrics = gr.Markdown(value="Upload a video or select the sample video below to run detection.")

                vid_btn.click(
                    fn=run_video_detection,
                    inputs=[vid_input, vid_device, vid_score, vid_nms, vid_max_frames, vid_classes],
                    outputs=[vid_output, vid_metrics],
                )

                gr.Examples(
                    examples=video_examples,
                    inputs=[vid_input],
                    label="Sample Street Scene Video (COCO Object Detection)",
                )

    return demo
