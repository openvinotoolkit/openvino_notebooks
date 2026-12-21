"""OpenHLM PyTorch wrappers for split OpenVINO conversion."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import openvino as ov
import torch
from safetensors.torch import load_file
from transformers.cache_utils import DynamicCache

from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, make_att_2d_masks


def load_model(checkpoint: Path) -> PI0Pytorch:
    config = Pi0Config(pi05=True, action_dim=34, action_horizon=50)
    with patch.object(PI0Pytorch, "compile_for_inference"), torch.device("meta"):
        model = PI0Pytorch(config)

    state = load_file(str(checkpoint), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    expected_missing = {"paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"}
    if set(missing) != expected_missing or unexpected:
        raise ValueError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")

    paligemma = model.paligemma_with_expert.paligemma
    paligemma.model.language_model.embed_tokens.weight = paligemma.lm_head.weight
    embeddings = paligemma.model.vision_tower.vision_model.embeddings
    embeddings.position_ids = torch.arange(embeddings.position_ids.shape[-1]).unsqueeze(0)
    for language_model in (
        paligemma.model.language_model,
        model.paligemma_with_expert.gemma_expert.model,
    ):
        rotary = language_model.rotary_emb
        rotary.inv_freq, rotary.attention_scaling = rotary.rope_init_fn(rotary.config, torch.device("cpu"))
        rotary.original_inv_freq = rotary.inv_freq
        language_model.config._attn_implementation = "eager"

    remaining = [name for name, value in list(model.named_parameters()) + list(model.named_buffers()) if value.is_meta]
    if remaining:
        raise ValueError(f"Uninitialized model tensors: {remaining}")
    return model.eval()


class Prefix(torch.nn.Module):
    def __init__(self, model: PI0Pytorch):
        super().__init__()
        self.model = model

    def forward(self, images, image_masks, tokens, token_mask):
        embeddings, padding, attention = self.model.embed_prefix(
            list(images.unbind(dim=1)),
            list(image_masks.bool().unbind(dim=1)),
            tokens,
            token_mask.bool(),
        )
        attention = self.model._prepare_attention_masks_4d(make_att_2d_masks(padding, attention))
        # OpenVINO must accumulate in int64: the prefix is longer than 127 tokens.
        positions = torch.cumsum(padding.to(torch.int64), dim=1) - 1
        _, cache = self.model.paligemma_with_expert(
            attention_mask=attention,
            position_ids=positions,
            inputs_embeds=[embeddings, None],
            use_cache=True,
        )
        return (padding.int(), *(tensor.float() for pair in cache.to_legacy_cache() for tensor in pair))


class Denoise(torch.nn.Module):
    def __init__(self, model: PI0Pytorch):
        super().__init__()
        self.model = model

    def forward(self, padding, actions, time, *cache_tensors):
        cache = DynamicCache.from_legacy_cache(
            tuple((key.bfloat16(), value.bfloat16()) for key, value in zip(cache_tensors[::2], cache_tensors[1::2]))
        )
        state = torch.zeros_like(actions[:, 0, :])
        return self.model.denoise_step(state, padding.bool(), cache, actions, time)


def example_inputs():
    generator = torch.Generator().manual_seed(42)
    images = torch.rand((1, 3, 3, 224, 224), generator=generator) * 2 - 1
    image_masks = torch.ones((1, 3), dtype=torch.int32)
    tokens = torch.zeros((1, 200), dtype=torch.int64)
    tokens[0, :3] = torch.tensor([2, 100, 1])
    token_mask = torch.zeros((1, 200), dtype=torch.int32)
    token_mask[0, :3] = True
    noise = torch.randn((1, 50, 34), generator=generator)
    return images, image_masks, tokens, token_mask, noise


def pytorch_actions(model, inputs, num_steps=10):
    images, masks, tokens, token_mask, noise = inputs
    names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    observation = SimpleNamespace(
        images=dict(zip(names, images.unbind(1))),
        image_masks=dict(zip(names, masks.bool().unbind(1))),
        state=torch.zeros((1, 34)),
        tokenized_prompt=tokens,
        tokenized_prompt_mask=token_mask.bool(),
        token_ar_mask=None,
        token_loss_mask=None,
    )
    with torch.inference_mode():
        return model.sample_actions(torch.device("cpu"), observation, noise=noise.clone(), num_steps=num_steps)


def convert_models(model, output_dir: Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    images, masks, tokens, token_mask, noise = example_inputs()
    with torch.inference_mode():
        prefix = Prefix(model)
        prefix_output = prefix(images, masks, tokens, token_mask)
        prefix_graph = ov.convert_model(prefix, example_input=(images, masks, tokens, token_mask))
        ov.save_model(prefix_graph, output_dir / "prefix.xml", compress_to_fp16=False)
        del prefix_graph
        denoise_graph = ov.convert_model(
            Denoise(model), example_input=(prefix_output[0], noise, torch.ones(1), *prefix_output[1:])
        )
        ov.save_model(denoise_graph, output_dir / "denoiser.xml", compress_to_fp16=False)


def run_openvino(output_dir: Path, inputs, num_steps=10, device="CPU"):
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    images, masks, tokens, token_mask, noise = (value.detach().cpu().numpy() for value in inputs)
    expected_shapes = ((1, 3, 3, 224, 224), (1, 3), (1, 200), (1, 200), (1, 50, 34))
    if tuple(x.shape for x in (images, masks, tokens, token_mask, noise)) != expected_shapes:
        raise ValueError(f"Expected input shapes {expected_shapes}")

    core = ov.Core()
    options = {"INFERENCE_PRECISION_HINT": "f32"} if device == "CPU" else {}
    prefix_graph = core.read_model(Path(output_dir) / "prefix.xml")
    prefix_inputs = (images, masks, tokens, token_mask)
    prefix_graph.reshape({prefix_graph.input(i): list(value.shape) for i, value in enumerate(prefix_inputs)})
    prefix = core.compile_model(prefix_graph, device, options)
    prefix_result = prefix(prefix_inputs)
    cache = [prefix_result[port] for port in prefix.outputs]

    actions = noise.copy()
    time = np.float32(1.0)
    dt = np.float32(-1.0 / num_steps)
    step_graph = core.read_model(Path(output_dir) / "denoiser.xml")
    step_inputs = (cache[0], actions, np.array([time], dtype=np.float32), *cache[1:])
    step_graph.reshape({step_graph.input(i): list(value.shape) for i, value in enumerate(step_inputs)})
    denoiser = core.compile_model(step_graph, device, options)
    for _ in range(num_steps):
        result = denoiser((cache[0], actions, np.array([time], dtype=np.float32), *cache[1:]))
        actions = actions + dt * result[denoiser.output(0)]
        time = np.float32(time + dt)
    return actions
