"""Helper utilities for exporting and running TorchVision RetinaNet with OpenVINO."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import numpy as np
import openvino as ov
from PIL import Image

INPUT_SIZE: tuple[int, int] = (800, 800)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
TOPK_CANDIDATES: int = 2000
PREFILTER_TOPN: int = 2048

# Exact 91-entry COCO label table from RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"].
# Index 0 is background; indices 1..90 correspond directly to RetinaNet's class channels.
COCO_CATEGORIES: tuple[str, ...] = (
    "__background__",
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "N/A",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "N/A",
    "backpack",
    "umbrella",
    "N/A",
    "N/A",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "N/A",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "N/A",
    "dining table",
    "N/A",
    "N/A",
    "toilet",
    "N/A",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "N/A",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

SELECTABLE_COCO_CLASSES: list[str] = sorted(label for label in COCO_CATEGORIES if label not in {"__background__", "N/A"})


def _build_class_palette(num_classes: int) -> list[tuple[int, int, int]]:
    """Build deterministic high-contrast RGB colors for each class id."""
    rng = np.random.default_rng(seed=42)
    colors = rng.integers(low=40, high=235, size=(num_classes, 3), dtype=np.int32)
    return [(int(c[0]), int(c[1]), int(c[2])) for c in colors]


CLASS_COLORS: list[tuple[int, int, int]] = _build_class_palette(num_classes=len(COCO_CATEGORIES))


def _batched_nms_numpy(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, iou_threshold: float, max_detections: int) -> np.ndarray:
    """
    Perform per-class greedy Non-Maximum Suppression using pure NumPy.

    :param boxes: Array of shape ``[N, 4]`` in ``[x1, y1, x2, y2]`` format.
    :param scores: Confidence scores of shape ``[N]``.
    :param labels: Integer class IDs of shape ``[N]``.
    :param iou_threshold: IoU suppression threshold.
    :param max_detections: Maximum number of boxes returned.
    :return: Indices of surviving boxes sorted by descending score.
    """
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    max_coord = float(np.max(boxes)) if boxes.size else 0.0
    offsets = labels.astype(np.float32) * (max_coord + 1.0)
    shifted = boxes.astype(np.float32) + offsets[:, None]

    x1 = shifted[:, 0]
    y1 = shifted[:, 1]
    x2 = shifted[:, 2]
    y2 = shifted[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]

    keep: list[int] = []
    while order.size > 0 and len(keep) < max_detections:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


class RetinaNetDetector:
    """OpenVINO runtime wrapper for RetinaNet object detection on CPU and GPU."""

    def __init__(self, model_path: Path, device: str = "AUTO", image_size: tuple[int, int] = INPUT_SIZE) -> None:
        """
        Compile the OpenVINO RetinaNet IR for the requested device.

        :param model_path: Path to the OpenVINO ``.xml`` model file.
        :param device: Target OpenVINO device (for example ``CPU``, ``GPU``, or ``AUTO``).
        :param image_size: Input ``(height, width)`` expected by the static IR.
        """
        self.model_path = Path(model_path)
        self.device = device
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.core = ov.Core()
        self.compiled_model = self.core.compile_model(model=self.model_path, device_name=device)
        self.infer_request = self.compiled_model.create_infer_request()
        self.boxes_output = self.compiled_model.output("boxes")
        self.scores_output = self.compiled_model.output("scores")
        self.labels_output = self.compiled_model.output("labels")

    def preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        """
        Resize and normalize an RGB ``uint8`` image to ``[1, 3, H, W]`` ``float32``.

        Matches TorchVision's ``GeneralizedRCNNTransform`` normalization order.

        :param image_rgb: Input image as ``H x W x 3`` RGB array.
        :return: Contiguous ``float32`` tensor with shape ``[1, 3, H, W]``.
        """
        net_h, net_w = self.image_size
        resized = cv2.resize(src=image_rgb, dsize=(net_w, net_h), interpolation=cv2.INTER_LINEAR)
        normalized = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    def postprocess(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        labels: np.ndarray,
        orig_hw: tuple[int, int],
        score_threshold: float = 0.5,
        nms_threshold: float = 0.5,
        max_detections: int = 100,
        selected_classes: Optional[Sequence[str]] = None,
    ) -> dict[str, np.ndarray | list[str]]:
        """
        Apply confidence filtering, per-class NMS, optional class filtering, and coordinate scaling.

        :param boxes: Pre-NMS boxes in network coordinates ``[N, 4]``.
        :param scores: Pre-NMS confidence scores ``[N]``.
        :param labels: Pre-NMS COCO class IDs ``[N]``.
        :param orig_hw: Original ``(height, width)`` of the input image.
        :param score_threshold: Minimum confidence score to keep.
        :param nms_threshold: IoU threshold for per-class NMS.
        :param max_detections: Maximum detections to return.
        :param selected_classes: Optional list of COCO class names to keep; ``None`` or empty keeps all.
        :return: Dictionary containing ``boxes``, ``scores``, ``labels``, and ``class_names``.
        """
        boxes = np.asarray(boxes, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        labels = np.asarray(labels, dtype=np.int64).reshape(-1)

        keep_mask = (scores >= float(score_threshold)) & (labels > 0) & (labels < len(COCO_CATEGORIES))
        if selected_classes:
            allowed_ids = {idx for idx, name in enumerate(COCO_CATEGORIES) if name in set(selected_classes)}
            keep_mask &= np.isin(labels, list(allowed_ids))

        boxes = boxes[keep_mask]
        scores = scores[keep_mask]
        labels = labels[keep_mask]

        if boxes.shape[0] == 0:
            return {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
                "class_names": [],
            }

        keep_idx = _batched_nms_numpy(
            boxes=boxes,
            scores=scores,
            labels=labels,
            iou_threshold=float(nms_threshold),
            max_detections=int(max_detections),
        )
        boxes = boxes[keep_idx].copy()
        scores = scores[keep_idx]
        labels = labels[keep_idx]

        net_h, net_w = self.image_size
        scale_x = float(orig_hw[1]) / float(net_w)
        scale_y = float(orig_hw[0]) / float(net_h)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * scale_x, 0.0, float(orig_hw[1]))
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * scale_y, 0.0, float(orig_hw[0]))

        class_names = [COCO_CATEGORIES[int(label)] for label in labels]
        return {
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
            "class_names": class_names,
        }

    def predict(
        self,
        image_rgb: np.ndarray,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.5,
        max_detections: int = 100,
        selected_classes: Optional[Sequence[str]] = None,
    ) -> tuple[dict[str, np.ndarray | list[str]], float]:
        """
        Run end-to-end object detection on a single RGB image.

        :param image_rgb: Input RGB ``uint8`` image ``[H, W, 3]``.
        :param score_threshold: Minimum confidence score.
        :param nms_threshold: NMS IoU threshold.
        :param max_detections: Maximum detections to keep.
        :param selected_classes: Optional subset of COCO class names.
        :return: Tuple of ``(detections_dict, inference_time_ms)``.
        """
        orig_hw = (int(image_rgb.shape[0]), int(image_rgb.shape[1]))
        input_tensor = self.preprocess(image_rgb=image_rgb)

        start_time = time.perf_counter()
        self.infer_request.infer(inputs={0: input_tensor})
        infer_ms = (time.perf_counter() - start_time) * 1000.0

        boxes = self.infer_request.get_tensor(self.boxes_output).data
        scores = self.infer_request.get_tensor(self.scores_output).data
        labels = self.infer_request.get_tensor(self.labels_output).data

        detections = self.postprocess(
            boxes=boxes,
            scores=scores,
            labels=labels,
            orig_hw=orig_hw,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            max_detections=max_detections,
            selected_classes=selected_classes,
        )
        return detections, infer_ms

    def warmup(self) -> None:
        """Run one dummy inference pass to warm up device kernels."""
        dummy = np.zeros((1, 3, self.image_size[0], self.image_size[1]), dtype=np.float32)
        self.infer_request.infer(inputs={0: dummy})


def draw_detections(
    image_rgb: np.ndarray,
    detections: dict[str, np.ndarray | list[str]],
    show_labels: bool = True,
    show_scores: bool = True,
    overlay_text: Optional[str] = None,
) -> np.ndarray:
    """
    Draw bounding boxes, class labels, and an optional HUD text badge on an RGB image.

    :param image_rgb: Input RGB ``uint8`` image.
    :param detections: Output dictionary from :meth:`RetinaNetDetector.predict`.
    :param show_labels: Whether to draw class names.
    :param show_scores: Whether to include confidence scores in labels.
    :param overlay_text: Optional status text drawn in the top-left corner.
    :return: Annotated RGB ``uint8`` image copy.
    """
    canvas = image_rgb.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, int(round(min(height, width) / 300.0)))
    font_scale = max(0.45, min(height, width) / 1100.0)

    boxes = detections["boxes"]
    scores = detections["scores"]
    labels = detections["labels"]
    class_names = detections["class_names"]

    for box, score, label_id, class_name in zip(boxes, scores, labels, class_names):
        x1, y1, x2, y2 = [int(round(coord)) for coord in box]
        color = CLASS_COLORS[int(label_id) % len(CLASS_COLORS)]
        cv2.rectangle(img=canvas, pt1=(x1, y1), pt2=(x2, y2), color=color, thickness=thickness)

        if show_labels or show_scores:
            if show_labels and show_scores:
                caption = f"{class_name} {float(score):.2f}"
            elif show_labels:
                caption = class_name
            else:
                caption = f"{float(score):.2f}"

            (text_w, text_h), baseline = cv2.getTextSize(text=caption, fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=font_scale, thickness=1)
            text_y = max(y1, text_h + baseline + 4)
            cv2.rectangle(
                img=canvas,
                pt1=(x1, text_y - text_h - baseline - 4),
                pt2=(min(width - 1, x1 + text_w + 6), text_y),
                color=color,
                thickness=-1,
            )
            cv2.putText(
                img=canvas,
                text=caption,
                org=(x1 + 3, text_y - baseline - 2),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=font_scale,
                color=(255, 255, 255),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    if overlay_text:
        (hud_w, hud_h), hud_base = cv2.getTextSize(text=overlay_text, fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.65, thickness=2)
        cv2.rectangle(img=canvas, pt1=(10, 10), pt2=(22 + hud_w, 22 + hud_h + hud_base), color=(20, 20, 20), thickness=-1)
        cv2.putText(
            img=canvas,
            text=overlay_text,
            org=(16, 16 + hud_h),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.65,
            color=(255, 255, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    return canvas


def _write_mp4_frames(frames_rgb: list[np.ndarray], output_path: Path, fps: float) -> Path:
    """Write RGB frames to a browser-playable H.264 MP4 (using PyAV when available, OpenCV fallback otherwise)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_rgb:
        raise ValueError("Cannot write an empty video.")

    height, width = frames_rgb[0].shape[:2]
    # H.264 yuv420p requires even width and height.
    even_w = width - (width % 2)
    even_h = height - (height % 2)

    try:
        import av
        from fractions import Fraction

        safe_fps = max(1.0, min(60.0, float(fps)))
        fps_frac = Fraction(safe_fps).limit_denominator(1000)
        with av.open(str(output_path), mode="w") as container:
            stream = container.add_stream("libx264", rate=fps_frac)
            stream.width = even_w
            stream.height = even_h
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "23", "preset": "veryfast"}
            for frame_rgb in frames_rgb:
                if frame_rgb.shape[0] != even_h or frame_rgb.shape[1] != even_w:
                    frame_rgb = frame_rgb[:even_h, :even_w]
                video_frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
                for packet in stream.encode(video_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        return output_path
    except Exception:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(filename=str(output_path), fourcc=fourcc, fps=max(1.0, float(fps)), frameSize=(even_w, even_h))
        try:
            for frame_rgb in frames_rgb:
                frame_bgr = cv2.cvtColor(src=frame_rgb[:even_h, :even_w], code=cv2.COLOR_RGB2BGR)
                writer.write(frame_bgr)
        finally:
            writer.release()
        return output_path


def process_video(
    detector: RetinaNetDetector,
    video_path: Path,
    output_path: Path,
    score_threshold: float = 0.5,
    nms_threshold: float = 0.5,
    max_detections: int = 100,
    selected_classes: Optional[Sequence[str]] = None,
    max_frames: Optional[int] = 120,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict[str, object]:
    """
    Run general COCO object detection across frames of a video and save the annotated output MP4.

    :param detector: Compiled :class:`RetinaNetDetector` instance.
    :param video_path: Path to the input video file.
    :param output_path: Destination path for the annotated MP4 video.
    :param score_threshold: Minimum confidence score.
    :param nms_threshold: NMS IoU threshold.
    :param max_detections: Maximum detections per frame.
    :param selected_classes: Optional list of COCO class names to filter.
    :param max_frames: Optional cap on the number of frames processed (``None`` or ``0`` processes all).
    :param progress_callback: Optional callback invoked as ``progress_callback(current_frame, total_frames)``.
    :return: Dictionary containing ``output_path``, ``frames_processed``, ``avg_infer_ms``, ``avg_fps``,
             ``class_counts``, and ``sample_frame`` (RGB numpy array).
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 1.0 or source_fps > 120.0:
        source_fps = 24.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frame_limit = int(max_frames) if max_frames and int(max_frames) > 0 else None
    target_total = min(total_video_frames, frame_limit) if (total_video_frames and frame_limit) else (frame_limit or total_video_frames)

    detector.warmup()
    annotated_frames: list[np.ndarray] = []
    infer_times_ms: list[float] = []
    class_counts: dict[str, int] = {}

    try:
        frame_idx = 0
        while True:
            if frame_limit is not None and frame_idx >= frame_limit:
                break
            ok, frame_bgr = cap.read()
            if not ok:
                break

            frame_rgb = cv2.cvtColor(src=frame_bgr, code=cv2.COLOR_BGR2RGB)
            detections, infer_ms = detector.predict(
                image_rgb=frame_rgb,
                score_threshold=score_threshold,
                nms_threshold=nms_threshold,
                max_detections=max_detections,
                selected_classes=selected_classes,
            )
            infer_times_ms.append(infer_ms)
            for name in detections["class_names"]:
                class_counts[name] = class_counts.get(name, 0) + 1

            avg_ms = float(np.mean(infer_times_ms[-15:]))
            fps_val = 1000.0 / avg_ms if avg_ms > 0.0 else 0.0
            hud = f"RetinaNet | {detector.device} | {avg_ms:.1f} ms ({fps_val:.1f} FPS) | {len(detections['class_names'])} objs"
            annotated = draw_detections(image_rgb=frame_rgb, detections=detections, overlay_text=hud)
            annotated_frames.append(annotated)

            frame_idx += 1
            if progress_callback is not None:
                progress_callback(frame_idx, target_total or frame_idx)
    finally:
        cap.release()

    if not annotated_frames:
        raise RuntimeError(f"No frames could be decoded from video: {video_path}")

    saved_path = _write_mp4_frames(frames_rgb=annotated_frames, output_path=output_path, fps=source_fps)
    avg_infer_ms = float(np.mean(infer_times_ms))
    avg_fps = 1000.0 / avg_infer_ms if avg_infer_ms > 0.0 else 0.0
    sample_frame = annotated_frames[len(annotated_frames) // 2]

    return {
        "output_path": saved_path,
        "frames_processed": len(annotated_frames),
        "avg_infer_ms": avg_infer_ms,
        "avg_fps": avg_fps,
        "class_counts": dict(sorted(class_counts.items(), key=lambda item: item[1], reverse=True)),
        "sample_frame": sample_frame,
    }


def load_rgb_image(image_path: Path) -> np.ndarray:
    """Load an image from disk as an RGB ``uint8`` numpy array."""
    with Image.open(Path(image_path)) as pil_image:
        return np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
