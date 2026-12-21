"""Static-shape PyTorch wrappers and pre/post-processing for Cosmos3-Edge text-to-video with OpenVINO."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import openvino as ov
import torch
import torch.nn.functional as F
from openvino import opset13 as ops
from torch import nn

if TYPE_CHECKING:
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

NUM_FRAMES, HEIGHT, WIDTH, FPS = 17, 256, 256, 20.0
TEMPORAL_COMPRESSION = 4
if (NUM_FRAMES - 1) % TEMPORAL_COMPRESSION:
    raise ValueError("NUM_FRAMES must be 1 + a multiple of the temporal compression factor")
LATENT_FRAMES = (NUM_FRAMES - 1) // TEMPORAL_COMPRESSION + 1
LATENT_SHAPE = (1, 48, LATENT_FRAMES, 16, 16)
TEXT_INPUT_NAMES = ("input_ids", "text_cos", "text_sin")
T2V_INPUT_NAMES = ("vision_latents", *TEXT_INPUT_NAMES, "text_mask", "gen_cos", "gen_sin")
# The denoiser timestep embedding (time_proj, time_embedder and the add into the tokens) is 14 operations.
TIME_EMBEDDING_OPS = 14
# rt_info key of the fused generator IR that records the number of denoising steps folded into it
FUSED_STEPS_RT_INFO = ["cosmos3_edge", "fused_steps"]
# rt_info key of the IRs that bake the classifier-free guidance scale into the graph
GUIDANCE_SCALE_RT_INFO = ["cosmos3_edge", "guidance_scale"]
# Traced names of the additions of the precomputed timestep embeddings in the four-step fused graph
FUSED_TIME_ADDS = (
    "__module.denoiser/aten::add/Add_2",
    "__module.denoiser/aten::add/Add_126",
    "__module.denoiser/aten::add/Add_251",
    "__module.denoiser/aten::add/Add_377",
)
DENOISER_INPUT_NAMES = (
    "vision_latents",
    "timestep",
    "text_k",
    "text_v",
    "text_mask",
    "gen_cos",
    "gen_sin",
)


class PromptPreprocessor:
    """Tokenizes the conditional and unconditional prompts and builds the static text and 3D mRoPE tables."""

    def __init__(
        self,
        checkpoint: str | Path,
        lmax: int = 256,
        num_frames: int = NUM_FRAMES,
        height: int = HEIGHT,
        width: int = WIDTH,
        fps: float = FPS,
    ):
        from transformers import AutoTokenizer

        checkpoint = Path(checkpoint)
        self.lmax, self.num_frames, self.height, self.width, self.fps = (
            lmax,
            num_frames,
            height,
            width,
            fps,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint / "text_tokenizer", local_files_only=True)
        config = json.loads((checkpoint / "transformer" / "config.json").read_text())
        self.head_dim = config["head_dim"]
        self.rope_axes_dim = config.get("rope_axes_dim", config["rope_scaling"]["mrope_section"])
        self.temporal_margin = config["unified_3d_mrope_temporal_modality_margin"]
        self.base_fps = config["base_fps"]
        self.temporal_compression = config.get("temporal_compression_factor", 4)
        self.patch_size = config["latent_patch_size"]
        self.eos_token_id = self.tokenizer.eos_token_id
        self.vision_start_id = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.inv_freq = 1.0 / (config["rope_theta"] ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))

    def _tokenize(self, text: str) -> list[int]:
        encoding = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            add_vision_id=False,
            return_dict=True,
        )
        return list(encoding.input_ids) + [self.eos_token_id, self.vision_start_id]

    def _rotary(self, position_ids: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        frequencies = torch.as_tensor(position_ids, dtype=torch.float32)[:, :, None] * self.inv_freq[None, None, :]
        interleaved = frequencies[0].clone()
        for axis, offset in enumerate((1, 2), start=1):
            length = self.rope_axes_dim[axis] * 3
            interleaved[..., slice(offset, length, 3)] = frequencies[axis, ..., slice(offset, length, 3)]
        embedding = torch.cat((interleaved, interleaved), dim=-1)
        return embedding.cos().numpy(), embedding.sin().numpy()

    def _vision_positions(self, text_length: int) -> torch.Tensor:
        latent_t, latent_h, latent_w = LATENT_SHAPE[2:]
        grid_h, grid_w = latent_h // self.patch_size, latent_w // self.patch_size
        temporal = (
            torch.arange(latent_t, dtype=torch.float32) / (self.fps / self.temporal_compression) * (self.base_fps / self.temporal_compression)
            + text_length
            + self.temporal_margin
        )
        temporal = temporal[:, None].expand(-1, grid_h * grid_w).flatten()
        rows = torch.arange(grid_h, dtype=torch.float32)[None, :, None].expand(latent_t, -1, grid_w).flatten()
        cols = torch.arange(grid_w, dtype=torch.float32)[None, None, :].expand(latent_t, grid_h, -1).flatten()
        return torch.stack((temporal, rows, cols))

    def __call__(self, prompt: str, negative_prompt: str | None = None) -> dict:
        duration = self.num_frames / self.fps
        conditional = (
            f"{prompt.rstrip('.')}. The video is {duration:.1f} seconds long and is of "
            f"{self.fps:.0f} FPS. This video is of {self.height}x{self.width} resolution."
        )
        negative = (negative_prompt or "").rstrip(".")
        unconditional = (
            f"{negative + '. ' if negative else ''}The video is not {duration:.1f} seconds long and is not of "
            f"{self.fps:.0f} FPS. This video is not of {self.height}x{self.width} resolution."
        )
        rows = [self._tokenize(conditional), self._tokenize(unconditional)]
        lengths = [len(row) for row in rows]
        if max(lengths) > self.lmax:
            raise ValueError(f"Prompt needs {max(lengths)} tokens; the model supports {self.lmax}")

        input_ids = np.zeros((2, self.lmax), dtype=np.int64)
        text_cos = np.ones((2, self.lmax, self.head_dim), dtype=np.float32)
        text_sin = np.zeros((2, self.lmax, self.head_dim), dtype=np.float32)
        text_mask = np.full((2, 1, 1, self.lmax), -10000.0, dtype=np.float32)
        gen_cos, gen_sin = [], []
        for row, (tokens, length) in enumerate(zip(rows, lengths)):
            input_ids[row, :length] = tokens
            text_cos[row, :length], text_sin[row, :length] = self._rotary(torch.arange(length, dtype=torch.float32).expand(3, -1))
            text_mask[row, :, :, :length] = 0
            cosine, sine = self._rotary(self._vision_positions(length))
            gen_cos.append(cosine[:, None])
            gen_sin.append(sine[:, None])
        return {
            "input_ids": input_ids,
            "text_cos": text_cos,
            "text_sin": text_sin,
            "text_mask": text_mask,
            "gen_cos": np.concatenate(gen_cos),
            "gen_sin": np.concatenate(gen_sin),
            "token_lengths": lengths,
        }


def make_scheduler(config: dict, steps: int) -> "UniPCMultistepScheduler":
    """UniPC scheduler with the native flow sigma schedule used by `Cosmos3OmniPipeline`."""
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    scheduler = UniPCMultistepScheduler.from_config(config)
    scheduler.set_timesteps(
        steps,
        sigmas=np.linspace(1.0 - 1.0 / scheduler.config.num_train_timesteps, 0.0, steps + 1)[:-1],
    )
    return scheduler


def fold_unipc(config: dict, steps: int) -> tuple[list[float], list[list[float]]]:
    """Express each UniPC update as a fixed linear combination of the initial latent and past velocities."""
    scheduler = make_scheduler(config=config, steps=steps)
    state = torch.zeros(1, 1, steps + 1, dtype=torch.float64)
    state[..., 0] = 1
    coefficients = []
    for k, timestep in enumerate(scheduler.timesteps):
        velocity = torch.zeros_like(state)
        velocity[..., k + 1] = 1
        state = scheduler.step(velocity, timestep, state, return_dict=False)[0]
        coefficients.append(state.flatten().tolist())
    return [float(t) for t in scheduler.timesteps], coefficients


def run_denoising(
    step_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    latent: np.ndarray,
    scheduler_config: dict,
    steps: int,
) -> np.ndarray:
    """
    Denoise a latent with UniPC.

    :param step_fn: maps (latent, timestep) as float32 arrays to the guided velocity
    :param latent: initial noise of shape `LATENT_SHAPE`
    :param scheduler_config: UniPC scheduler configuration
    :param steps: number of denoising steps
    :returns: denoised latent
    """
    scheduler = make_scheduler(config=scheduler_config, steps=steps)
    x = torch.from_numpy(latent)
    for t in scheduler.timesteps:
        velocity = torch.from_numpy(np.asarray(step_fn(x.numpy(), np.array([float(t)], dtype=np.float32))))
        x = scheduler.step(velocity, t, x, return_dict=False)[0]
    return x.numpy()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the two halves of the last dimension for rotary position embeddings."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], -1)


class TextKV(nn.Module):
    """Causal text pathway for the conditional and unconditional rows; returns per-layer RoPE'd K and V."""

    def __init__(self, transformer: nn.Module):
        super().__init__()
        self.tr = transformer

    def forward(self, input_ids: torch.Tensor, text_cos: torch.Tensor, text_sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tr = self.tr
        batch, length = input_ids.shape
        cos, sin = text_cos[:, :, None], text_sin[:, :, None]
        hidden = tr.embed_tokens(input_ids)
        keys, values = [], []
        for index, layer in enumerate(tr.layers):
            attn = layer.self_attn
            normed = layer.input_layernorm(hidden)
            k = attn.norm_k(attn.to_k(normed).view(batch, length, attn.num_key_value_heads, attn.head_dim))
            k_gen = attn.k_norm_und_for_gen(k) if attn.k_norm_und_for_gen is not None else k
            v = attn.to_v(normed).view(batch, length, attn.num_key_value_heads, attn.head_dim)
            keys.append((k_gen * cos + rotate_half(k_gen) * sin).transpose(1, 2))
            values.append(v.transpose(1, 2))
            if index == len(tr.layers) - 1:
                break
            q = attn.norm_q(attn.to_q(normed).view(batch, length, attn.num_attention_heads, attn.head_dim))
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=True,
                enable_gqa=True,
            )
            hidden = hidden + attn.to_out(out.transpose(1, 2).reshape(batch, length, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return torch.stack(keys), torch.stack(values)


class DenoiseStep(nn.Module):
    """One denoising step with classifier-free guidance; cond and uncond rows share one pass through the linears and one batched attention."""

    def __init__(self, transformer: nn.Module, guidance_scale: float):
        super().__init__()
        self.tr = transformer
        self.guidance_scale = guidance_scale
        latent_t, latent_h, latent_w = LATENT_SHAPE[2:]
        patch = transformer.config.latent_patch_size
        self.shapes = [(latent_t, latent_h // patch, latent_w // patch)]
        self.noisy = [torch.arange(latent_t)]
        self.num_tokens = latent_t * (latent_h // patch) * (latent_w // patch)

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        text_k: torch.Tensor,
        text_v: torch.Tensor,
        text_mask: torch.Tensor,
        gen_cos: torch.Tensor,
        gen_sin: torch.Tensor,
    ) -> torch.Tensor:
        tr, n = self.tr, self.num_tokens
        vision, original = tr._patchify_and_pack_latents([x])
        tokens = tr.proj_in(vision) + tr.time_embedder(tr.time_proj(timestep * tr.config.timestep_scale))
        hidden = torch.cat([tokens, tokens], 0)
        mask = torch.cat([text_mask, torch.zeros(2, 1, 1, n, dtype=text_mask.dtype)], -1)
        for index, layer in enumerate(tr.layers):
            attn = layer.self_attn
            normed = layer.input_layernorm_moe_gen(hidden)
            q = attn.norm_added_q(attn.add_q_proj(normed).view(-1, attn.num_attention_heads, attn.head_dim))
            k = attn.norm_added_k(attn.add_k_proj(normed).view(-1, attn.num_key_value_heads, attn.head_dim))
            v = attn.add_v_proj(normed).view(-1, attn.num_key_value_heads, attn.head_dim)
            q = q * gen_cos + rotate_half(q) * gen_sin
            k = k * gen_cos + rotate_half(k) * gen_sin
            # [2n, heads, dim] -> [2, heads, n, dim]: batch row 0 is conditional, row 1 unconditional
            q, k, v = (t.view(2, n, t.shape[1], t.shape[2]).transpose(1, 2) for t in (q, k, v))
            out = F.scaled_dot_product_attention(
                q,
                torch.cat([text_k[index], k], 2),
                torch.cat([text_v[index], v], 2),
                attn_mask=mask,
                enable_gqa=True,
            )
            hidden = hidden + attn.to_add_out(out.transpose(1, 2).reshape(2 * n, -1))
            hidden = hidden + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(hidden))
        projected = tr.proj_out(tr.norm_moe_gen(hidden))
        conditional = tr._unpatchify_and_unpack_latents(projected[:n], self.shapes, self.noisy, original)[0]
        unconditional = tr._unpatchify_and_unpack_latents(projected[n:], self.shapes, self.noisy, original)[0]
        return unconditional + self.guidance_scale * (conditional - unconditional)


class CFGDenoiser(nn.Module):
    """All denoising steps with classifier-free guidance and scheduler updates baked into one graph."""

    def __init__(self, transformer: nn.Module, timesteps: list[float], coefficients: list[list[float]], guidance_scale: float):
        super().__init__()
        self.tr = transformer
        self.coefficients = coefficients
        self.guidance_scale = guidance_scale
        latent_t, latent_h, latent_w = LATENT_SHAPE[2:]
        patch = transformer.config.latent_patch_size
        self.shapes = [(latent_t, latent_h // patch, latent_w // patch)]
        self.noisy = [torch.arange(latent_t)]
        self.num_tokens = latent_t * (latent_h // patch) * (latent_w // patch)
        embeddings = [transformer.time_embedder(transformer.time_proj(torch.tensor([t * transformer.config.timestep_scale]))) for t in timesteps]
        self.register_buffer("time_embeddings", torch.cat(embeddings, 0), persistent=False)

    def velocity(
        self,
        x: torch.Tensor,
        step: int,
        text_k: torch.Tensor,
        text_v: torch.Tensor,
        text_mask: torch.Tensor,
        gen_cos: torch.Tensor,
        gen_sin: torch.Tensor,
    ) -> torch.Tensor:
        """Guided velocity of the latent at denoising step `step`."""
        tr, n = self.tr, self.num_tokens
        vision, original = tr._patchify_and_pack_latents([x])
        tokens = tr.proj_in(vision) + self.time_embeddings[step : step + 1]
        hidden = torch.cat([tokens, tokens], 0)
        zeros = torch.zeros(1, 1, 1, n, dtype=text_mask.dtype)
        masks = [torch.cat([text_mask[row : row + 1], zeros], -1) for row in range(2)]
        for index, layer in enumerate(tr.layers):
            attn = layer.self_attn
            normed = layer.input_layernorm_moe_gen(hidden)
            q = attn.norm_added_q(attn.add_q_proj(normed).view(-1, attn.num_attention_heads, attn.head_dim))
            k = attn.norm_added_k(attn.add_k_proj(normed).view(-1, attn.num_key_value_heads, attn.head_dim))
            v = attn.add_v_proj(normed).view(-1, attn.num_key_value_heads, attn.head_dim)
            q = q * gen_cos + rotate_half(q) * gen_sin
            k = k * gen_cos + rotate_half(k) * gen_sin
            q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
            outputs = []
            for row in range(2):
                rows = slice(row * n, (row + 1) * n)
                out = F.scaled_dot_product_attention(
                    q[:, :, rows],
                    torch.cat([text_k[index, row : row + 1], k[:, :, rows]], 2),
                    torch.cat([text_v[index, row : row + 1], v[:, :, rows]], 2),
                    attn_mask=masks[row],
                    enable_gqa=True,
                )
                outputs.append(out[0].transpose(0, 1).reshape(n, -1))
            hidden = hidden + attn.to_add_out(torch.cat(outputs, 0))
            hidden = hidden + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(hidden))
        projected = tr.proj_out(tr.norm_moe_gen(hidden))
        conditional = tr._unpatchify_and_unpack_latents(projected[:n], self.shapes, self.noisy, original)[0]
        unconditional = tr._unpatchify_and_unpack_latents(projected[n:], self.shapes, self.noisy, original)[0]
        return unconditional + self.guidance_scale * (conditional - unconditional)

    def forward(
        self,
        vision_latents: torch.Tensor,
        text_k: torch.Tensor,
        text_v: torch.Tensor,
        text_mask: torch.Tensor,
        gen_cos: torch.Tensor,
        gen_sin: torch.Tensor,
    ) -> torch.Tensor:
        x, history = vision_latents, []
        for step, row in enumerate(self.coefficients):
            history.append(self.velocity(x, step, text_k, text_v, text_mask, gen_cos, gen_sin))
            x = row[0] * vision_latents
            for j, velocity in enumerate(history):
                x = x + row[j + 1] * velocity
        return x


class Cosmos3EdgeT2V(nn.Module):
    """Text tensors and initial noise -> final latent after all fixed denoising steps."""

    def __init__(
        self,
        transformer: nn.Module,
        timesteps: list[float],
        coefficients: list[list[float]],
        guidance_scale: float,
    ):
        super().__init__()
        self.text = TextKV(transformer)
        self.denoiser = CFGDenoiser(transformer, timesteps, coefficients, guidance_scale)

    def forward(
        self,
        vision_latents: torch.Tensor,
        input_ids: torch.Tensor,
        text_cos: torch.Tensor,
        text_sin: torch.Tensor,
        text_mask: torch.Tensor,
        gen_cos: torch.Tensor,
        gen_sin: torch.Tensor,
    ) -> torch.Tensor:
        text_k, text_v = self.text(input_ids, text_cos, text_sin)
        return self.denoiser(vision_latents, text_k, text_v, text_mask, gen_cos, gen_sin)


class VAEDecoder(nn.Module):
    """
    Latent -> video wrapper around the Wan VAE decoder.

    Diffusers decodes one latent frame per pass. Frame 0 needs its own first-chunk pass, but latent frames 1..T-1 are
    decoded together: each causal conv only looks back two frames, which the joint chunk supplies itself, so the result
    is the same while the convolutions run on fewer, larger inputs.
    """

    def __init__(self, vae: nn.Module):
        super().__init__()
        self.vae = vae

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

        vae = self.vae
        vae.clear_cache()
        x = vae.post_quant_conv(z)
        vae._conv_idx = [0]
        first = vae.decoder(
            x[:, :, :1],
            feat_cache=vae._feat_map,
            feat_idx=vae._conv_idx,
            first_chunk=True,
        )
        vae._conv_idx = [0]
        rest = vae.decoder(x[:, :, 1:], feat_cache=vae._feat_map, feat_idx=vae._conv_idx)
        video = torch.cat([first, rest], 2)
        if vae.config.patch_size is not None:
            video = unpatchify(video, patch_size=vae.config.patch_size)
        vae.clear_cache()
        return torch.clamp(video, min=-1.0, max=1.0)


def f16_text_kv(model: ov.Model) -> ov.Model:
    """
    Pass text K/V between the text encoder and the denoiser as f16 tensors.

    The GPU denoiser computes in f16, so this skips a conversion to f32 and back. When a model runs in f32 (the text
    encoder in "balanced" mode, both models in "reference" mode or on CPU), K/V are rounded to f16 at the hand-over.
    """
    from openvino.preprocess import PrePostProcessor

    ppp = PrePostProcessor(model)
    for name in ("text_k", "text_v"):
        if any(name in port.get_names() for port in model.inputs):
            ppp.input(name).tensor().set_element_type(ov.Type.f16)
        if any(name in port.get_names() for port in model.outputs):
            ppp.output(name).tensor().set_element_type(ov.Type.f16)
    return ppp.build()


def write_timestep_embedding_f32(source_path: str | Path, target_path: str | Path) -> int:
    """
    Write a denoiser IR whose timestep embedding is marked precision-sensitive.

    The embedding feeds every block and seeds the residual stream. Marking only its 14 ops keeps the 28 transformer
    blocks in f16 while removing most of the denoiser error caused by GPU f16 inference.
    """
    import os
    import shutil
    import xml.etree.ElementTree as ET  # nosec B405 - parses local OpenVINO IR XML

    source_path, target_path = Path(source_path), Path(target_path)
    tree = ET.parse(source_path)  # nosec B314
    marked = 0
    in_blocks = False
    for layer in tree.getroot().find("layers"):
        name, kind = layer.get("name", ""), layer.get("type")
        in_blocks = in_blocks or re.search(r"layers\.\d+\.", name) is not None
        if in_blocks or kind in ("Const", "Parameter", "Result", "Convert"):
            continue
        if "time_" not in name and name != "aten::add/Add_2":
            continue
        rt_info = layer.find("rt_info")
        if rt_info is None:
            rt_info = ET.Element("rt_info")
            layer.insert(0, rt_info)
        if not any(attribute.get("name") == "precise" for attribute in rt_info.findall("attribute")):
            # OpenVINO's DisableFP16Compression attribute is serialized as "precise".
            ET.SubElement(rt_info, "attribute", {"name": "precise", "version": "0"})
        marked += 1
    # Op names come from tracing; fail instead of silently keeping the whole embedding in f16 if they change.
    if marked != TIME_EMBEDDING_OPS:
        raise RuntimeError(f"Expected {TIME_EMBEDDING_OPS} timestep-embedding operations, found {marked}")
    tree.write(target_path, encoding="utf-8", xml_declaration=True)
    target_bin = target_path.with_suffix(".bin")
    if not target_bin.exists():
        try:
            os.link(source_path.with_suffix(".bin"), target_bin)
        except OSError:
            shutil.copy2(source_path.with_suffix(".bin"), target_bin)
    return marked


def set_guidance_scale(model: ov.Model, guidance_scale: float) -> None:
    """Record the guidance scale that tracing baked into an IR as a constant."""
    model.set_rt_info(repr(float(guidance_scale)), GUIDANCE_SCALE_RT_INFO)


def check_guidance_scale(paths: list[str | Path], guidance_scale: float) -> None:
    """
    Raise if an existing IR was exported with another guidance scale than the one requested.

    The scale is a constant of the traced graph, so a cached IR silently keeps the value it was exported with.

    :param paths: IR files to check; files that do not exist yet are skipped
    :param guidance_scale: guidance scale the notebook is configured with
    """
    core = ov.Core()
    for path in map(Path, paths):
        if not path.exists():
            continue
        model = core.read_model(path)
        recorded = float(model.get_rt_info(GUIDANCE_SCALE_RT_INFO).astype(str)) if model.has_rt_info(GUIDANCE_SCALE_RT_INFO) else None
        if recorded != float(guidance_scale):
            raise RuntimeError(
                f"{path.name} was exported with guidance scale {recorded}, but GUIDANCE_SCALE is {guidance_scale}. "
                "Delete the converted IRs (the .xml and .bin files) from the model directory and run the conversion again."
            )


def set_fused_steps(model: ov.Model, steps: int) -> None:
    """Record the number of denoising steps folded into a fused generator IR."""
    model.set_rt_info(str(steps), FUSED_STEPS_RT_INFO)


def get_fused_steps(model: ov.Model) -> int:
    """Number of denoising steps folded into a fused generator IR; raises for IRs exported without it."""
    if not model.has_rt_info(FUSED_STEPS_RT_INFO):
        raise RuntimeError("The fused generator IR does not record its number of steps; delete it and run the conversion again")
    return int(model.get_rt_info(FUSED_STEPS_RT_INFO).astype(str))


def write_fused_balanced_ir(source_path: str | Path, target_path: str | Path, steps: int) -> tuple[int, int]:
    """Mark the fused text tower and the timestep additions as precision-sensitive, sharing the source weights."""
    import os
    import shutil
    import xml.etree.ElementTree as ET  # nosec B405 - parses local OpenVINO IR XML

    if steps != len(FUSED_TIME_ADDS):
        raise ValueError(f"Precision markers are defined for a {len(FUSED_TIME_ADDS)}-step fused graph, got {steps} steps")
    time_adds = set(FUSED_TIME_ADDS)
    source_path, target_path = Path(source_path), Path(target_path)
    tree = ET.parse(source_path)  # nosec B314
    marked_text = marked_time = 0
    for layer in tree.getroot().find("layers"):
        name = layer.get("name", "")
        is_text_compute = name.startswith("__module.text/")
        is_time_add = name in time_adds
        if not (is_text_compute or is_time_add):
            continue
        rt_info = layer.find("rt_info")
        if rt_info is None:
            rt_info = ET.SubElement(layer, "rt_info")
        if not any(attribute.get("name") == "precise" for attribute in rt_info.findall("attribute")):
            ET.SubElement(rt_info, "attribute", {"name": "precise", "version": "0"})
        marked_text += is_text_compute
        marked_time += is_time_add
    if marked_text == 0 or marked_time != len(time_adds):
        raise RuntimeError(f"Unexpected fused precision-marker counts: text={marked_text}, timestep={marked_time}")
    tree.write(target_path, encoding="utf-8", xml_declaration=True)
    target_bin = target_path.with_suffix(".bin")
    if not target_bin.exists():
        try:
            os.link(source_path.with_suffix(".bin"), target_bin)
        except OSError:
            shutil.copy2(source_path.with_suffix(".bin"), target_bin)
    return marked_text, marked_time


def use_nearest_upsampling(model: nn.Module) -> int:
    """Switch 'nearest-exact' upsampling to 'nearest', which is identical for the integer scale factors used here."""
    upsamples = [m for m in model.modules() if isinstance(m, nn.Upsample) and m.mode == "nearest-exact"]
    for module in upsamples:
        module.mode = "nearest"
    return len(upsamples)


def _const(output: ov.Output) -> np.ndarray | None:
    """Value of a Constant input, or None if the input is computed."""
    node = output.get_node()
    return np.array(node.get_data()) if node.get_type_name() == "Constant" else None


def _const_i64(values: list[int]) -> ov.Node:
    return ops.constant(np.array(values, dtype=np.int64))


def sdpa_to_rank4(model: ov.Model) -> int:
    """Fold grouped-query 5D attention [B,G,R,L,D] x [B,G,1,S,D] into standard 4D attention with G*R heads."""
    count = 0
    for sdpa in model.get_ordered_ops():
        if sdpa.get_type_name() != "ScaledDotProductAttention" or len(sdpa.get_input_shape(0)) != 5:
            continue
        batch, groups, repeat, length, dim = sdpa.get_input_shape(0)
        k_batch, k_groups, k_repeat, source, _ = sdpa.get_input_shape(1)
        if k_repeat != 1 or k_groups != groups:
            continue
        heads = groups * repeat
        query = ops.reshape(sdpa.input_value(0), _const_i64([batch, heads, length, dim]), False)
        key, value = (
            ops.reshape(
                ops.broadcast(
                    sdpa.input_value(i),
                    _const_i64([k_batch, groups, repeat, source, dim]),
                ),
                _const_i64([k_batch, heads, source, dim]),
                False,
            )
            for i in (1, 2)
        )
        extra = []
        if sdpa.get_input_size() > 3:
            mask_shape = list(sdpa.get_input_shape(3))
            if len(mask_shape) != 5 or mask_shape[1] != 1 or mask_shape[2] != 1:
                continue
            extra.append(
                ops.reshape(
                    sdpa.input_value(3),
                    _const_i64(mask_shape[:2] + mask_shape[3:]),
                    False,
                )
            )
        if sdpa.get_input_size() > 4:
            extra.append(sdpa.input_value(4))
        attention = ops.scaled_dot_product_attention(query, key, value, *extra, causal=sdpa.get_attributes()["causal"])
        output = ops.reshape(attention, _const_i64([batch, groups, repeat, length, dim]), False)
        for target in list(sdpa.output(0).get_target_inputs()):
            target.replace_source_output(output.output(0))
        count += 1
    return count


def unshare_fc_weights(model: ov.Model, pattern: str = "mlp_moe_gen.down_proj") -> int:
    """Give each reuse of a shared FC weight a byte-distinct, mathematically identical copy."""
    count = 0
    for op in model.get_ordered_ops():
        name = op.get_friendly_name()
        match = re.search(r"/MatMul_(\d+)$", name)
        if op.get_type_name() != "MatMul" or pattern not in name or not match:
            continue
        reuse = int(match.group(1))
        if reuse > 3:
            raise ValueError("Only three byte-distinct variants (W^T, -W, -W^T) are available")
        weight_value = op.input_value(1)
        weight_node = weight_value.get_node()
        if weight_node.get_type_name() == "Convert":
            weight_node = weight_node.input_value(0).get_node()
        if weight_node.get_type_name() != "Constant":
            raise ValueError(f"Expected constant weights for {name}, got {weight_node.get_type_name()}")
        weight = weight_node.get_data()
        transpose, negate = reuse in (1, 3), reuse in (2, 3)
        variant = (weight.T if transpose else weight) * (-1 if negate else 1)
        constant = ops.convert(ops.constant(np.ascontiguousarray(variant)), weight_value.get_element_type())
        output = ops.matmul(op.input_value(0), constant, False, not transpose)
        if negate:
            output = ops.multiply(output, ops.constant(np.array(-1, np.float32)))
        for target in list(op.output(0).get_target_inputs()):
            target.replace_source_output(output.output(0))
        count += 1
    return count


F16_MAX = 65504.0


def _skip_converts(output: ov.Output) -> ov.Output:
    """Follow a chain of Convert operations back to their source."""
    while output.get_node().get_type_name() == "Convert":
        output = output.get_node().input_value(0)
    return output


def _single_consumer(node: ov.Node, type_name: str) -> ov.Node | None:
    """The only consumer of the node output if it has the given type, otherwise None."""
    targets = list(node.output(0).get_target_inputs())
    if len(targets) != 1 or targets[0].get_node().get_type_name() != type_name:
        return None
    return targets[0].get_node()


def _perm(node: ov.Node) -> list[int] | None:
    """Constant permutation of a Transpose, or None."""
    value = _const(node.input_value(1))
    return None if value is None else value.tolist()


def _l2_norm_axes(node: ov.Node, source: ov.Output) -> ov.Output | None:
    """Reduction axes if the node is an L2 norm of `source`, either ReduceL2 or torch.export's pow(sum(pow(x, 2)), 0.5)."""
    if node.get_type_name() == "ReduceL2":
        return node.input_value(1)
    exponent = _const(node.input_value(1)) if node.get_type_name() == "Power" else None
    total = node.input_value(0).get_node() if exponent is not None else None
    if total is None or total.get_type_name() != "ReduceSum" or exponent.item() != 0.5:
        return None
    square = total.input_value(0).get_node()
    exponent = _const(square.input_value(1)) if square.get_type_name() == "Power" else None
    if exponent is None or exponent.item() != 2.0 or square.input_value(0) != source:
        return None
    return total.input_value(1)


def rmsnorm_f16(model: ov.Model) -> int:
    """Keep only the [1,1,T,H,W] reciprocal of WanRMSNorm in f32 instead of the full-size Divide and Converts."""
    count = 0
    for div in model.get_ordered_ops():
        if div.get_type_name() != "Divide":
            continue
        to_f32, clamp = div.input_value(0).get_node(), div.input_value(1).get_node()
        if to_f32.get_type_name() != "Convert" or clamp.get_type_name() != "Maximum" or to_f32.get_input_element_type(0) != ov.Type.f16:
            continue
        eps = _const(clamp.input_value(1))
        axes = _l2_norm_axes(clamp.input_value(0).get_node(), to_f32.output(0))
        if axes is None or eps is None:
            continue
        # torch.export leaves a no-op Broadcast after the Divide.
        to_f16 = _single_consumer(_single_consumer(div, "Broadcast") or div, "Convert")
        if to_f16 is None or to_f16.get_output_element_type(0) != ov.Type.f16:
            continue
        x = to_f32.input_value(0)
        norm = ops.convert(ops.reduce_l2(x, axes, True), ov.Type.f32)
        recip = ops.divide(
            ops.constant(np.ones([1] * eps.ndim, np.float32)),
            ops.maximum(norm, ops.constant(eps.astype(np.float32))),
        )
        recip = ops.minimum(recip, ops.constant(np.full([1] * eps.ndim, F16_MAX, np.float32)))
        out = ops.multiply(x, ops.convert(recip, ov.Type.f16))
        for target in list(to_f16.output(0).get_target_inputs()):
            target.replace_source_output(out.output(0))
        count += 1
    return count


def upsampler_5d(model: ov.Model) -> int:
    """Resample: Transpose -> Reshape(frames) -> Interpolate -> Conv2D -> Reshape -> Transpose  =>  Interpolate(H,W) -> Conv3D(1x3x3)."""
    count = 0
    for conv in model.get_ordered_ops():
        if conv.get_type_name() != "Convolution" or len(conv.get_output_shape(0)) != 4:
            continue
        interp = _skip_converts(conv.input_value(0)).get_node()
        if interp.get_type_name() != "Interpolate" or interp.get_attributes().get("mode") != "nearest":
            continue
        frames = _skip_converts(interp.input_value(0)).get_node()
        if frames.get_type_name() != "Reshape":
            continue
        to_frames = frames.input_value(0).get_node()
        if to_frames.get_type_name() != "Transpose" or _perm(to_frames) != [
            0,
            2,
            1,
            3,
            4,
        ]:
            continue
        x5 = to_frames.input_value(0)
        bias = _single_consumer(conv, "Add")
        if x5.get_shape()[0] != 1 or bias is None or _const(bias.input_value(1)) is None:
            continue
        back = _single_consumer(bias, "Reshape")
        to_5d = _single_consumer(back, "Transpose") if back is not None else None
        weight = _const(_skip_converts(conv.input_value(1)))
        if to_5d is None or _perm(to_5d) != [0, 2, 1, 3, 4] or weight is None:
            continue
        attrs, conv_attrs = interp.get_attributes(), conv.get_attributes()
        scales = np.array(
            [
                o / i
                for o, i in zip(
                    list(interp.get_output_shape(0))[2:],
                    list(frames.get_output_shape(0))[2:],
                )
            ],
            np.float32,
        )
        up = ops.interpolate(
            x5,
            ops.constant(scales),
            "nearest",
            "scales",
            coordinate_transformation_mode=attrs["coordinate_transformation_mode"],
            nearest_mode=attrs["nearest_mode"],
            axes=_const_i64([3, 4]),
        )
        conv5 = ops.convolution(
            up,
            ops.constant(weight[:, :, None]),
            [1] + conv_attrs["strides"],
            [0] + conv_attrs["pads_begin"],
            [0] + conv_attrs["pads_end"],
            [1] + conv_attrs["dilations"],
            conv_attrs["auto_pad"],
        )
        conv5.set_friendly_name(conv.get_friendly_name() + "/5d")
        out = ops.add(conv5, ops.constant(_const(bias.input_value(1)).reshape(1, -1, 1, 1, 1)))
        if list(out.get_output_shape(0)) != list(to_5d.get_output_shape(0)):
            continue
        for target in list(to_5d.output(0).get_target_inputs()):
            target.replace_source_output(out.output(0))
        count += 1
    return count


def dupup_shortcut(model: ov.Model) -> int:
    """DupUp3D: channel repeat_interleave + 8D shuffle at full size  =>  small channel->depth shuffle + nearest upsampling."""
    count = 0
    for gather in model.get_ordered_ops():
        if gather.get_type_name() != "Gather" or "repeat_interleave" not in gather.get_friendly_name():
            continue
        x, axis = gather.input_value(0), _const(gather.input_value(2))
        if axis is None or int(axis) != 1 or len(x.get_shape()) != 5:
            continue
        _, c_in, t, h, w = x.get_shape()
        if gather.get_output_shape(0)[1] % c_in:
            continue
        repeats = gather.get_output_shape(0)[1] // c_in
        split = _single_consumer(gather, "Reshape")
        if split is None or len(split.get_output_shape(0)) != 8:
            continue
        perm = _single_consumer(split, "Transpose")
        if perm is None or _perm(perm) != [0, 1, 5, 2, 6, 3, 7, 4]:
            continue
        merges = [t.get_node() for t in perm.output(0).get_target_inputs() if t.get_node().get_type_name() == "Reshape"]
        _, c_out, *block = split.get_output_shape(0)[:5]
        if len(merges) != 1 or list(split.get_output_shape(0)[5:]) != [t, h, w]:
            continue
        # Channels c*R+r map to (o, a, b, c) blocks; R covers a suffix of the block dims.
        lead, dup, rest = list(block), [1, 1, 1], repeats
        for i in (2, 1, 0):
            if rest % block[i]:
                break
            rest //= block[i]
            lead[i], dup[i] = 1, block[i]
        if rest != 1 or c_out * int(np.prod(lead)) != c_in:
            continue
        y = x
        if any(v > 1 for v in lead):
            y = ops.reshape(y, _const_i64([1, c_out, *lead, t, h, w]), False).output(0)
            y = ops.transpose(y, _const_i64([0, 1, 5, 2, 6, 3, 7, 4])).output(0)
            y = ops.reshape(y, _const_i64([1, c_out, t * lead[0], h * lead[1], w * lead[2]]), False).output(0)
        axes = [i + 2 for i in range(3) if dup[i] > 1]
        if axes:
            y = ops.interpolate(
                y,
                ops.constant(np.array([dup[a - 2] for a in axes], np.float32)),
                "nearest",
                "scales",
                coordinate_transformation_mode="asymmetric",
                nearest_mode="floor",
                axes=_const_i64(axes),
            ).output(0)
        if y == x or list(y.get_shape()) != list(merges[0].get_output_shape(0)):
            continue
        for target in list(merges[0].output(0).get_target_inputs()):
            target.replace_source_output(y)
        count += 1
    return count


def optimize_vae_decoder(model: ov.Model) -> dict[str, int]:
    """Apply all decoder graph rewrites; the model must be an f16 graph exported from a half-precision VAE."""
    counts = {
        "RMSNorm": rmsnorm_f16(model),
        "5D upsampler": upsampler_5d(model),
        "DupUp3D": dupup_shortcut(model),
    }
    model.validate_nodes_and_infer_types()
    return counts


def to_frames(video: np.ndarray) -> np.ndarray:
    """[1, 3, T, H, W] in [-1, 1] -> [T, H, W, 3] uint8."""
    return np.clip((video[0].transpose(1, 2, 3, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8)


def save_video(video: np.ndarray, path: str | Path, fps: float = FPS) -> Path:
    """Write a [1, 3, T, H, W] video in [-1, 1] as an H.264 MP4."""
    import imageio.v2 as imageio

    imageio.mimwrite(
        path,
        list(to_frames(video)),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
    )
    return Path(path)
