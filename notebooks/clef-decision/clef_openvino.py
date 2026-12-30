import copy
import itertools
import math
from pathlib import Path
from types import MethodType
from typing import Any

import cv2
import numpy as np
import openvino as ov
import torch
import torch.nn.functional as functional
from openvino.frontend.pytorch import ConversionExtension, ModuleExtension
from optimum.exporters.openvino._ov_ops import convert_recurrent_attention_cell
from optimum.exporters.openvino.model_patcher import RecurrentAttentionCell, patched_recurrent_gated_delta_rule, qwen3_5_gated_delta_net_forward
from transformers import PretrainedConfig
from transformers.video_utils import VideoMetadata
from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids

BACKBONE_INPUTS = ("input_ids", "attention_mask", "position_ids", "visual_embeds", "visual_positions")
VISION_INPUTS = ("pixel_values", "interp_indices", "interp_weights", "position_ids")


class TextBackbone(torch.nn.Module):
    """Language backbone that inserts vision embeddings at their placeholder tokens before running the decoder."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        visual_embeds: torch.Tensor,
        visual_positions: torch.Tensor,
    ) -> torch.Tensor:
        embeds = self.model.embed_tokens(input_ids)
        embeds[0, visual_positions] = visual_embeds.to(embeds.dtype)
        outputs = self.model(inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids, use_cache=False, return_dict=True)
        return outputs.last_hidden_state


def convert_text_backbone(model: torch.nn.Module, example_inputs: dict[str, torch.Tensor], path: Path) -> None:
    """
    Convert the language backbone to OpenVINO IR with Optimum Intel's recurrent-attention extension.

    :param model: Qwen3.5 text model (``model.language_model`` of the Hugging Face model).
    :param example_inputs: example tensors for every name in ``BACKBONE_INPUTS``, used for tracing.
    :param path: output ``.xml`` path.
    """
    wrapper = TextBackbone(model=model).eval()
    layers = [layer.linear_attn for layer in model.layers if hasattr(layer, "linear_attn") and layer.linear_attn is not None]
    originals = [layer.forward for layer in layers]
    for layer in layers:
        layer.forward = MethodType(qwen3_5_gated_delta_net_forward, layer)
        layer.recurrent_gated_delta_rule = patched_recurrent_gated_delta_rule
        layer.recurrent_attention_cell = RecurrentAttentionCell()
    try:
        converted = ov.convert_model(
            wrapper,
            example_input={name: example_inputs[name] for name in BACKBONE_INPUTS},
            extension=[
                ModuleExtension(RecurrentAttentionCell, "RecurrentAttentionCellOp"),
                ConversionExtension("RecurrentAttentionCellOp", convert_recurrent_attention_cell),
            ],
        )
    finally:
        for layer, forward in zip(layers, originals):
            layer.forward = forward
            del layer.recurrent_gated_delta_rule, layer.recurrent_attention_cell
    for port, name in zip(converted.inputs, BACKBONE_INPUTS):
        port.get_tensor().set_names({name})
    preprocessing = ov.preprocess.PrePostProcessor(converted)
    preprocessing.output().tensor().set_element_type(ov.Type.f32)
    converted = preprocessing.build()
    ov.save_model(converted, path)


class VisionEncoder(torch.nn.Module):
    """Vision encoder for one image or video frame group, with position inputs computed outside the model."""

    def __init__(self, visual: torch.nn.Module) -> None:
        super().__init__()
        self.visual = visual

    @staticmethod
    def attention(attn: torch.nn.Module, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        length = hidden.shape[0]
        query, key, value = attn.qkv(hidden).reshape(length, 3, attn.num_heads, -1).permute(1, 2, 0, 3).unbind(0)

        def rotate(states: torch.Tensor) -> torch.Tensor:
            first, second = states.float().chunk(2, dim=-1)
            return (states.float() * cos + torch.cat((-second, first), dim=-1) * sin).to(states.dtype)

        output = functional.scaled_dot_product_attention(query=rotate(query), key=rotate(key), value=value)
        return attn.proj(output.transpose(0, 1).reshape(length, -1))

    def forward(self, pixel_values: torch.Tensor, interp_indices: torch.Tensor, interp_weights: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.visual.patch_embed(pixel_values)
        hidden = hidden + (self.visual.pos_embed(interp_indices) * interp_weights.unsqueeze(-1)).sum(1).to(hidden.dtype)
        rotary = self.visual.rotary_pos_emb(position_ids)
        rotary = torch.cat((rotary, rotary), dim=-1)
        cos, sin = rotary.cos(), rotary.sin()
        for block in self.visual.blocks:
            hidden = hidden + self.attention(attn=block.attn, hidden=block.norm1(hidden), cos=cos, sin=sin)
            hidden = hidden + block.mlp(block.norm2(hidden))
        return self.visual.merger(hidden)


def frame_vision_inputs(vision_config: PretrainedConfig, height: int, width: int) -> dict[str, np.ndarray]:
    """
    Compute the position inputs of the vision encoder for one frame group, as the original model does.

    :param vision_config: vision configuration of the model.
    :param height: patch-grid height.
    :param width: patch-grid width.
    :returns: position-embedding interpolation indices and weights, and rotary position IDs.
    """
    grid = torch.tensor([[1, height, width]])
    indices, weights = get_vision_interpolation_indices_and_weights(
        grid_thw=grid,
        num_grid_per_side=int(vision_config.num_position_embeddings**0.5),
        mode="bilinear",
        align_corners=True,
        spatial_merge_size=vision_config.spatial_merge_size,
    )
    positions = get_vision_position_ids(grid_thw=grid, spatial_merge_size=vision_config.spatial_merge_size)
    return {"interp_indices": indices.numpy(), "interp_weights": weights.numpy(), "position_ids": positions.numpy()}


def convert_vision_encoder(visual: torch.nn.Module, vision_config: PretrainedConfig, pixel_values: torch.Tensor, grid_thw: torch.Tensor, path: Path) -> None:
    """
    Convert the vision encoder to OpenVINO IR.

    :param visual: vision module of the Hugging Face model.
    :param vision_config: vision configuration of the model.
    :param pixel_values: example image patches from the processor.
    :param grid_thw: example image grid from the processor.
    :param path: output ``.xml`` path.
    """
    _, height, width = grid_thw[0].tolist()
    frame = {name: torch.from_numpy(value) for name, value in frame_vision_inputs(vision_config=vision_config, height=height, width=width).items()}
    inputs = {"pixel_values": pixel_values[: height * width].float(), **frame}
    with torch.no_grad():
        # FP32 weights keep image-token features closer to the reference than tracing the BF16 module.
        converted = ov.convert_model(VisionEncoder(visual=copy.deepcopy(visual).float()).eval(), example_input=inputs)
    for port, name in zip(converted.inputs, VISION_INPUTS):
        port.get_tensor().set_names({name})
    preprocessing = ov.preprocess.PrePostProcessor(converted)
    preprocessing.output().tensor().set_element_type(ov.Type.f32)
    ov.save_model(preprocessing.build(), path)


def vision_embeddings(compiled_vision: ov.CompiledModel, vision_config: PretrainedConfig, pixel_values: np.ndarray, grid_thw: np.ndarray) -> np.ndarray:
    """
    Run the vision encoder on every image or video frame group.

    :param compiled_vision: compiled vision encoder.
    :param vision_config: vision configuration of the model.
    :param pixel_values: image or video patches from the processor.
    :param grid_thw: temporal, height, and width patch grid of each image or video.
    :returns: vision embeddings in placeholder-token order.
    """
    pixel_values = np.asarray(pixel_values, dtype=np.float32)
    outputs, offset = [], 0
    for frames, height, width in np.asarray(grid_thw).tolist():
        frame = frame_vision_inputs(vision_config=vision_config, height=height, width=width)
        for _ in range(frames):
            outputs.append(compiled_vision({"pixel_values": pixel_values[offset : offset + height * width], **frame})[0])
            offset += height * width
    return np.concatenate(outputs)


def load_video(path: Path, num_frames: int = 8) -> tuple[list[np.ndarray], VideoMetadata]:
    """
    Read evenly spaced RGB frames from a video file.

    :param path: video file.
    :param num_frames: number of frames to sample.
    :returns: the frames and their metadata, which the processor uses for timestamps.
    """
    capture = cv2.VideoCapture(str(path))
    total, fps = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), capture.get(cv2.CAP_PROP_FPS)
    if total < 1 or fps <= 0:
        capture.release()
        raise ValueError(f"Could not read video: {path}")
    indices = np.linspace(0, total - 1, min(num_frames, total)).round().astype(int).tolist()
    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = capture.read()
        if not success:
            capture.release()
            raise ValueError(f"Could not read frame {index} from {path}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    height, width = frames[0].shape[:2]
    return frames, VideoMetadata(total_num_frames=total, fps=fps, frames_indices=indices, width=width, height=height, duration=total / fps)


def rope_positions(token_types: np.ndarray, image_grid_thw: Any, video_grid_thw: Any, spatial_merge_size: int) -> np.ndarray:
    """
    Compute three-dimensional multimodal rotary positions (M-RoPE) for one record, as the original model does.

    :param token_types: per-token modality: 0 for text, 1 for image, and 2 for video.
    :param image_grid_thw: image patch grids, or ``None``.
    :param video_grid_thw: video patch grids, or ``None``.
    :param spatial_merge_size: number of patches merged along each spatial axis.
    :returns: position IDs with shape ``(3, 1, sequence_length)``.
    """
    video_grids = [] if video_grid_thw is None else [(1, height, width) for frames, height, width in np.asarray(video_grid_thw).tolist() for _ in range(frames)]
    grids = {1: iter([] if image_grid_thw is None else np.asarray(image_grid_thw).tolist()), 2: iter(video_grids)}
    positions, current = [], 0
    for token_type, group in itertools.groupby(token_types.tolist()):
        length = len(list(group))
        if token_type == 0:
            positions.append(np.broadcast_to(np.arange(current, current + length), (3, length)))
            current += length
            continue
        frames, height, width = next(grids[token_type])
        height, width = height // spatial_merge_size, width // spatial_merge_size
        temporal, rows, columns = np.meshgrid(np.arange(frames), np.arange(height), np.arange(width), indexing="ij")
        positions.append(np.stack([temporal, rows, columns]).reshape(3, -1) + current)
        current += max(height, width)
    return np.concatenate(positions, axis=1)[:, None, :].astype(np.int64)


def backbone_inputs(record: Any, config: PretrainedConfig, compiled_vision: ov.CompiledModel | None = None) -> dict[str, np.ndarray]:
    """
    Build the language-backbone inputs for one encoded record, running the vision encoder for its images and videos.

    :param record: record returned by the reference ``encode_record``.
    :param config: model configuration.
    :param compiled_vision: compiled vision encoder, required when the record contains images or videos.
    :returns: inputs keyed by the names in ``BACKBONE_INPUTS``.
    """
    input_ids = np.asarray([record.input_ids], dtype=np.int64)
    media = record.media or {}
    token_types = np.zeros(input_ids.shape[1], dtype=np.int64)
    if "mm_token_type_ids" in media:
        offset = media["token_offset"]
        token_types[offset : offset + len(media["mm_token_type_ids"])] = media["mm_token_type_ids"]
    embeddings = [np.zeros((0, config.text_config.hidden_size), dtype=np.float32)]
    positions = [np.zeros(0, dtype=np.int64)]
    for pixels, grid, token_id in (("pixel_values", "image_grid_thw", config.image_token_id), ("pixel_values_videos", "video_grid_thw", config.video_token_id)):
        if pixels in media:
            if compiled_vision is None:
                raise ValueError("Image and video inputs require the compiled vision encoder.")
            embeddings.append(
                vision_embeddings(
                    compiled_vision=compiled_vision, vision_config=config.vision_config, pixel_values=media[pixels].numpy(), grid_thw=media[grid].numpy()
                )
            )
            positions.append(np.flatnonzero(input_ids[0] == token_id))
    visual_embeds, visual_positions = np.concatenate(embeddings), np.concatenate(positions)
    if len(visual_embeds) != len(visual_positions):
        raise ValueError(f"Visual features ({len(visual_embeds)}) do not match visual tokens ({len(visual_positions)}).")
    return {
        "input_ids": input_ids,
        "attention_mask": np.ones_like(input_ids),
        "position_ids": rope_positions(
            token_types=token_types,
            image_grid_thw=media.get("image_grid_thw"),
            video_grid_thw=media.get("video_grid_thw"),
            spatial_merge_size=config.vision_config.spatial_merge_size,
        ),
        "visual_embeds": visual_embeds,
        "visual_positions": visual_positions,
    }


def schema_inputs(record: Any) -> dict[str, np.ndarray]:
    """
    Build the question and option span inputs of the schema head.

    :param record: record returned by the reference ``encode_record``.
    :returns: span, option-to-question, and question-type tensors.
    """
    return {
        "question_spans": np.asarray([question.question_span for question in record.questions], dtype=np.int64),
        "option_spans": np.asarray([span for question in record.questions for span in question.option_spans], dtype=np.int64),
        "option_to_question": np.asarray([index for index, question in enumerate(record.questions) for _ in question.option_spans], dtype=np.int64),
        "type_ids": np.asarray([question.question_type for question in record.questions], dtype=np.int64),
    }


class SchemaHead(torch.nn.Module):
    """Vectorized reference ``JointSchemaHead`` for one unpadded record, with span tensors as inputs."""

    def __init__(self, head: torch.nn.Module, output_embeddings: torch.Tensor) -> None:
        super().__init__()
        self.head = head
        self.register_buffer("output_embeddings", output_embeddings)

    @staticmethod
    def mean_spans(values: torch.Tensor, spans: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(values.shape[0], device=values.device)
        mask = ((positions.unsqueeze(0) >= spans[:, :1]) & (positions.unsqueeze(0) < spans[:, 1:])).float()
        return ((mask @ values.float()) / mask.sum(-1, keepdim=True)).to(values.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        question_spans: torch.Tensor,
        option_spans: torch.Tensor,
        option_to_question: torch.Tensor,
        type_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.head.hidden_norm(hidden_states)[0]
        memory = self.head.memory_projection(hidden).unsqueeze(0)
        global_vector = hidden[-1]
        questions = self.mean_spans(values=hidden, spans=question_spans)
        contexts = self.mean_spans(values=hidden, spans=option_spans)
        lexical = self.mean_spans(values=functional.embedding(input_ids[0], self.output_embeddings), spans=option_spans)
        routed = (
            self.head.option_context_projection(contexts)
            + self.head.option_lexical_projection(lexical)
            + self.head.option_question_projection(questions)[option_to_question]
        ).unsqueeze(0)
        for layer in self.head.evidence_layers:
            routed = layer(routed, memory)
        routed = routed[0]
        base_fields = self.head.question_projection(questions)
        routing_logits = torch.bmm(routed.unsqueeze(1), base_fields[option_to_question].unsqueeze(-1)).flatten() / math.sqrt(routed.shape[-1])
        groups = torch.arange(questions.shape[0], device=hidden.device).unsqueeze(-1) == option_to_question.unsqueeze(0)
        routing_weights = routing_logits.unsqueeze(0).expand(groups.shape).masked_fill(~groups, float("-inf")).softmax(-1)
        summaries = (routing_weights.unsqueeze(-1) * routed.unsqueeze(0)).sum(1)
        fields = (
            base_fields
            + self.head.option_summary_norm(summaries)
            + self.head.global_projection(global_vector).unsqueeze(0)
            + self.head.type_embedding(type_ids)
        ).unsqueeze(0)
        for layer in self.head.layers:
            fields = layer(fields, memory)
        fields = self.head.field_norm(fields[0])[option_to_question]
        anchors = functional.normalize(questions + global_vector, dim=-1)[option_to_question]
        lexical_anchors = functional.normalize(lexical, dim=-1)
        prior = self.head.prior_logit_scale.clamp(max=math.log(100.0)).exp() * torch.bmm(lexical_anchors.unsqueeze(1), anchors.unsqueeze(-1)).flatten()
        options = self.head.option_norm(routed)
        cosine = (functional.normalize(fields, dim=-1, eps=1e-8) * functional.normalize(options, dim=-1, eps=1e-8)).sum(-1)
        features = torch.cat([fields, options, fields * options, torch.abs(fields - options)], dim=-1)
        residual = self.head.residual_scorer(features).squeeze(-1)
        joint = self.head.joint_logit_scale.clamp(max=math.log(100.0)).exp() * cosine + residual
        return prior + torch.sigmoid(self.head.residual_gate) * joint


def convert_schema_head(
    head: torch.nn.Module, output_embeddings: torch.Tensor, hidden_states: torch.Tensor, input_ids: torch.Tensor, record: Any, path: Path
) -> None:
    """
    Convert the joint schema head, including the output embedding table, to OpenVINO IR.

    :param head: reference ``JointSchemaHead``.
    :param output_embeddings: output embedding weights of the language model.
    :param hidden_states: example backbone hidden states.
    :param input_ids: example token IDs.
    :param record: example record returned by the reference ``encode_record``.
    :param path: output ``.xml`` path.
    """
    wrapper = SchemaHead(head=head, output_embeddings=output_embeddings).eval()
    inputs = {"hidden_states": hidden_states, "input_ids": input_ids, **{name: torch.from_numpy(value) for name, value in schema_inputs(record).items()}}
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        converted = ov.convert_model(wrapper, example_input=inputs)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    for port, name in zip(converted.inputs, inputs):
        port.get_tensor().set_names({name})
    preprocessing = ov.preprocess.PrePostProcessor(converted)
    preprocessing.input("hidden_states").tensor().set_element_type(ov.Type.f32)
    preprocessing.output().tensor().set_element_type(ov.Type.f32)
    ov.save_model(preprocessing.build(), path, compress_to_fp16=False)


def schema_logits(compiled_head: ov.CompiledModel, hidden_states: np.ndarray, input_ids: np.ndarray, record: Any) -> list[np.ndarray]:
    """
    Score every allowed option with the compiled schema head.

    :param compiled_head: compiled schema head.
    :param hidden_states: backbone hidden states.
    :param input_ids: token IDs of the record.
    :param record: record returned by the reference ``encode_record``.
    :returns: one logit array per question.
    """
    flat = compiled_head({"hidden_states": hidden_states, "input_ids": input_ids, **schema_inputs(record)})[0]
    boundaries = np.cumsum([len(question.option_ids) for question in record.questions])[:-1]
    return np.split(flat, boundaries)
