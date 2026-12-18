"""Export KAIROS action components to OpenVINO IR.

The export adapters are consolidated here from the KAIROS action export work.
Native model implementations remain in the separately cloned Apache-2.0
DAXIAORobotics/kairos repository at the pinned PR #63 revision.
See licensing/third-party-programs.txt for attribution; no simulator framework is bundled.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import sys

import openvino as ov
import torch
import torch.nn.functional as F
from torch import nn
from mmengine.config import Config
from PIL import Image
from safetensors.torch import load_file


@torch.jit.script
def gated_delta_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    q = q.float()
    k = k.float()
    v = v.float()
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * q.shape[-1] ** -0.5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    state = torch.zeros(
        (q.shape[0], q.shape[2], q.shape[3], v.shape[3]),
        dtype=torch.float32,
        device=q.device,
    )
    output = torch.zeros_like(v)
    for i in range(q.shape[1]):
        state = state * decay[:, i, :, None, None]
        prediction = (state * k[:, i, :, :, None]).sum(-2)
        delta = (v[:, i] - prediction) * beta[:, i, :, None]
        state = state + k[:, i, :, :, None] * delta[:, :, None, :]
        output[:, i] = (state * q[:, i, :, :, None]).sum(-2)
    return output


class ExportGatedDeltaNet(nn.Module):
    """Keep the learned projections; express causal convolution and recurrence in ATen."""

    def __init__(self, layer):
        super().__init__()
        if not layer.use_short_conv or not layer.use_gate or layer.num_v_heads != layer.num_heads:
            raise ValueError("This adapter requires the LIBERO gated, short-conv, equal-head configuration")
        for name in (
            "q_proj",
            "k_proj",
            "v_proj",
            "a_proj",
            "b_proj",
            "g_proj",
            "o_proj",
            "q_conv1d",
            "k_conv1d",
            "v_conv1d",
            "A_log",
            "dt_bias",
        ):
            setattr(self, name, getattr(layer, name))
        self.norm_weight = layer.o_norm.weight
        self.norm_eps = layer.o_norm.eps
        self.head_k_dim = layer.head_k_dim
        self.head_v_dim = layer.head_v_dim
        self.allow_neg_eigval = layer.allow_neg_eigval

    @staticmethod
    def convolve(conv, x):
        x = F.pad(x.transpose(1, 2), (conv.weight.shape[-1] - 1, 0))
        return F.silu(F.conv1d(x, conv.weight, conv.bias, groups=conv.weight.shape[0])).transpose(1, 2)

    def forward(self, hidden_states):
        q = self.convolve(self.q_conv1d, self.q_proj(hidden_states))
        k = self.convolve(self.k_conv1d, self.k_proj(hidden_states))
        v = self.convolve(self.v_conv1d, self.v_proj(hidden_states))
        q = q.unflatten(-1, (-1, self.head_k_dim))
        k = k.unflatten(-1, (-1, self.head_k_dim))
        v = v.unflatten(-1, (-1, self.head_v_dim))
        beta = self.b_proj(hidden_states).sigmoid()
        if self.allow_neg_eigval:
            beta = beta * 2
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(hidden_states).float() + self.dt_bias)
        o = gated_delta_recurrence(q, k, v, g.exp(), beta).to(hidden_states.dtype)
        gate = self.g_proj(hidden_states).unflatten(-1, (-1, self.head_v_dim))
        normalized = o.float() * torch.rsqrt(o.float().square().mean(-1, keepdim=True) + self.norm_eps)
        normalized = (normalized * self.norm_weight.float()).to(o.dtype)
        o = normalized * F.silu(gate.float()).to(o.dtype)
        return self.o_proj(o.flatten(2)), None, None


class ExportSelfAttention(nn.Module):
    def __init__(self, attention, freqs):
        super().__init__()
        for name in ("q", "k", "v", "o", "norm_q", "norm_k"):
            setattr(self, name, getattr(attention, name))
        self.num_heads = attention.num_heads
        self.register_buffer("cos", freqs.real.float())
        self.register_buffer("sin", freqs.imag.float())

    def rotate(self, x):
        pairs = x.reshape(x.shape[0], x.shape[1], self.num_heads, -1, 2)
        real, imag = pairs[..., 0], pairs[..., 1]
        return torch.stack(
            (real * self.cos - imag * self.sin, real * self.sin + imag * self.cos),
            -1,
        ).flatten(2)

    def get_atten_qkv(self, x, f, freqs, L):
        return self.rotate(self.norm_q(self.q(x))), self.rotate(self.norm_k(self.k(x))), self.v(x)


def video_frequencies(dit, height, width, latent_frames=1):
    f, h, w = latent_frames, height // 16, width // 16
    return torch.cat(
        [
            dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ],
        -1,
    ).reshape(f * h * w, 1, -1)


def adapt_dit(dit, height, width, horizon, latent_frames=1):
    video_freqs = video_frequencies(dit.video_dit, height, width, latent_frames)
    for model, freqs in (
        (dit.video_dit, video_freqs),
        (dit.action_dit, dit.action_dit.freqs[:horizon].view(horizon, 1, -1)),
    ):
        for block in model.blocks:
            if block.use_linear_attn:
                block.gated_delta = ExportGatedDeltaNet(block.gated_delta)
                block.gated_delta_chunk_size = height * width
            else:
                block.self_attn = ExportSelfAttention(block.self_attn, freqs)


def action_masks():
    # One history image: all video tokens are mutually visible, and every action
    # can attend to the complete video cache and action horizon.
    return {
        "video_only@SWA": (None, {}),
        "video_only@DSWA": (None, {}),
        "action_only@FA": (None, {}),
        "action_with_video_cache@SWA": (None, {}),
    }


class VideoPrefill(nn.Module):
    def __init__(self, video_dit, height, width):
        super().__init__()
        self.dit = video_dit
        self.freqs = video_frequencies(video_dit, height, width)
        self.register_buffer("time_positions", torch.zeros(height * width // 256))
        self.cache_layers = [i for i, kind in enumerate(video_dit.layers_settings) if kind != "GATED"]

    def forward(self, latents, context, context_mask):
        from kairos.modules.dits.mot import mot_dit_blocks_forward, sinusoidal_embedding_1d

        # All tokens belong to the observed frame, so their diffusion timestep is
        # zero. Avoid tracing the generic path's zero-length future-frame tensor.
        t = self.dit.time_embedding(sinusoidal_embedding_1d(self.dit.freq_dim, self.time_positions).unsqueeze(0))
        t_mod = self.dit.time_projection(t).unflatten(2, (6, self.dit.dim))
        tokens, _ = self.dit.patchify(latents, None)
        out = mot_dit_blocks_forward(
            dit_d={"video": self.dit},
            attention_mask_d=action_masks(),
            embed_d={"video": tokens},
            freqs_d={"video": self.freqs.to(tokens.device)},
            context_d={"video": {"context": self.dit.text_embedding(context), "context_mask": context_mask}},
            t_mod_d={"video": t_mod},
            video_seq_len=tokens.shape[1],
            return_kv_cache=True,
        )
        cache = out["kv_cache"]["video"]
        return torch.stack([torch.stack((cache[i]["k"], cache[i]["v"])) for i in self.cache_layers])


class ImageEncoder(nn.Module):
    def __init__(self, vae, height, width):
        super().__init__()
        self.vae = vae
        self.height = height
        self.width = width
        self.tiles = []
        normalizer = torch.zeros(1, 1, 1, height // 8, width // 8)
        for top in range(0, height, 120):
            if top >= 120 and top - 120 + 240 >= height:
                continue
            for left in range(0, width, 208):
                if left >= 208 and left - 208 + 416 >= width:
                    continue
                bottom, right = min(top + 240, height), min(left + 416, width)
                shape = (1, 16, 1, (bottom - top) // 8, (right - left) // 8)
                mask = vae.build_mask(
                    torch.empty(shape),
                    (top == 0, bottom == height, left == 0, right == width),
                    border_width=(15, 26),
                )
                padding = (left // 8, (width - right) // 8, top // 8, (height - bottom) // 8)
                self.register_buffer(f"blend_mask_{len(self.tiles)}", mask)
                normalizer += F.pad(mask, padding)
                self.tiles.append((top, bottom, left, right, padding))
        if not (normalizer > 0).all():
            raise ValueError("VAE tile layout left uncovered pixels")
        self.register_buffer("normalizer", normalizer)

    def forward(self, image):
        output = image.new_zeros(1, 16, 1, self.height // 8, self.width // 8)
        for index, (top, bottom, left, right, padding) in enumerate(self.tiles):
            encoded = self.vae.model.encode(image[:, :, :, top:bottom, left:right], self.vae.scale)
            # Out-of-place accumulation avoids aliasing of overlapping slice
            # updates when tracing the repository's tiled_encode implementation.
            output = output + F.pad(encoded * getattr(self, f"blend_mask_{index}"), padding)
        return output / self.normalizer


class QwenVision(nn.Module):
    def __init__(self, visual, grid):
        super().__init__()
        self.visual = visual
        rotary = visual.rot_pos_emb(grid)
        window_index, window_lengths = visual.get_window_index(grid)
        merge = visual.spatial_merge_unit
        rotary = rotary.reshape(-1, merge, rotary.shape[-1])[window_index].flatten(0, 1)
        rotary = torch.cat((rotary, rotary), dim=-1)
        self.register_buffer("cos", rotary.cos())
        self.register_buffer("sin", rotary.sin())
        self.register_buffer("window_index", window_index)
        self.register_buffer("reverse_index", window_index.argsort())
        self.register_buffer("window_lengths", torch.tensor(window_lengths, dtype=torch.int32).unique_consecutive())
        self.register_buffer(
            "full_lengths",
            F.pad(
                torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0]).cumsum(0).to(torch.int32),
                (1, 0),
            ),
        )

    def forward(self, pixel_values):
        x = self.visual.patch_embed(pixel_values)
        seq_len, dim = x.shape
        x = x.reshape(-1, self.visual.spatial_merge_unit, dim)
        x = torch.index_select(x, 0, self.window_index).reshape(seq_len, dim)
        for index, block in enumerate(self.visual.blocks):
            lengths = self.full_lengths if index in self.visual.fullatt_block_indexes else self.window_lengths
            x = block(x, cu_seqlens=lengths, position_embeddings=(self.cos, self.sin))
        return torch.index_select(self.visual.merger(x), 0, self.reverse_index)


class QwenLanguage(nn.Module):
    def __init__(self, language_model):
        super().__init__()
        self.model = language_model

    def forward(self, inputs_embeds, causal_mask, position_ids):
        return self.model(
            inputs_embeds=inputs_embeds,
            attention_mask={"full_attention": causal_mask},
            position_ids=position_ids,
            use_cache=False,
            return_dict=False,
        )[0]


def cache_layers(video_dit):
    return [i for i, kind in enumerate(video_dit.layers_settings) if kind != "GATED"]


def cache_names(layers):
    return [f"video_layer_{layer:02d}_{kind}" for layer in layers for kind in ("k", "v")]


class VideoCache(nn.Module):
    def __init__(self, video_dit, height, width):
        super().__init__()
        self.prefill = VideoPrefill(video_dit, height, width)
        self.layers = cache_layers(video_dit)

    def forward(self, latents, context, context_mask):
        stacked = self.prefill(latents, context, context_mask)
        return tuple(stacked[i, kind] for i in range(len(self.layers)) for kind in range(2))


class ActionStep(nn.Module):
    def __init__(self, action_dit, video_dit, video_seq_len):
        super().__init__()
        self.dit = action_dit
        self.video_layers = list(video_dit.layers_settings)
        self.video_seq_len = video_seq_len

    def forward(self, actions, timestep, context, context_mask, *cache_tensors):
        from kairos.modules.dits.mot import mot_infer_pure_action_dit_once_with_video_cache

        if len(cache_tensors) != 2 * sum(kind != "GATED" for kind in self.video_layers):
            raise ValueError("Expected one K/V cache pair for each non-GATED video layer")
        cache = []
        index = 0
        for kind in self.video_layers:
            if kind == "GATED":
                cache.append({"k": None, "v": None})
            else:
                cache.append({"k": cache_tensors[index], "v": cache_tensors[index + 1]})
                index += 2
        return mot_infer_pure_action_dit_once_with_video_cache(
            self.dit,
            actions,
            timestep,
            context,
            context_mask,
            action_masks(),
            cache,
            self.video_seq_len,
        )


class NormalizedProprio(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, state, state_mask):
        masked = state.unsqueeze(1) * state_mask.unsqueeze(1)
        return self.encoder(masked), state_mask.any(-1, keepdim=True)


def entry(name, port):
    return {
        "name": name,
        "shape": str(port.get_partial_shape()),
        "dtype": str(port.get_element_type()),
    }


def save(name, module, inputs, input_names, output_names, output_dir, shapes=None):
    path = output_dir / f"{name}.xml"
    if path.exists() or path.with_suffix(".bin").exists():
        raise FileExistsError(f"Refusing to overwrite {path} or its BIN")
    module.eval().requires_grad_(False)
    with torch.inference_mode():
        outputs = module(*inputs)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        if len(inputs) != len(input_names) or len(outputs) != len(output_names):
            raise ValueError(f"{name}: input/output count mismatch")
        ir = ov.convert_model(
            module,
            example_input=inputs,
            input=[ov.PartialShape(shape) for shape in shapes] if shapes is not None else None,
        )
    for port, port_name in zip(ir.inputs, input_names, strict=True):
        port.get_tensor().set_names({port_name})
    for port, port_name in zip(ir.outputs, output_names, strict=True):
        port.get_tensor().set_names({port_name})
    ov.save_model(ir, path, compress_to_fp16=True)
    print(f"Saved {path} (not validated)", flush=True)
    return {
        "inputs": [entry(key, port) for key, port in zip(input_names, ir.inputs, strict=True)],
        "outputs": [entry(key, port) for key, port in zip(output_names, ir.outputs, strict=True)],
        "weight_storage": "FP16",
        "validated": False,
    }, outputs


def export_qwen(args, manifest):
    from kairos.modules.text_encoders import QwenVLTextEncoder

    prompter = QwenVLTextEncoder(
        dtype=torch.float32,
        device="cpu",
        from_pretrained=str(args.model_dir / "Qwen/Qwen2.5-VL-7B-Instruct"),
    ).eval()
    model = prompter.text_encoder.model
    model.set_attn_implementation("sdpa")
    image = Image.new("RGB", (448, 224))
    content = [{"type": "text", "text": "pick up the object"}]
    if not args.drop_image:
        content.insert(0, {"type": "image"})
    messages = [{"role": "user", "content": content}]
    if not args.rm_system_prompt:
        messages.insert(0, {"role": "system", "content": prompter.system_prompt})
    text = prompter.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    data = prompter.processor(
        text=[text],
        images=None if args.drop_image else [image],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
        images_kwargs={"max_pixels": 448 * 448, "do_resize": True},
    )
    grid = data.get("image_grid_thw")
    if grid is not None:
        manifest["components"]["qwen_vision"], _ = save(
            "qwen_vision",
            QwenVision(model.visual, grid),
            (data["pixel_values"].float(),),
            ["pixel_values"],
            ["image_embeds"],
            args.output_dir,
        )
    ids = data["input_ids"]
    manifest["components"]["qwen_embedding"], _ = save(
        "qwen_embedding",
        model.language_model.embed_tokens,
        (ids,),
        ["input_ids"],
        ["inputs_embeds"],
        args.output_dir,
        [[1, -1]],
    )
    with torch.inference_mode():
        embeds = model.language_model.embed_tokens(ids)
        if grid is not None:
            vision = model.visual(data["pixel_values"].float(), grid_thw=grid).pooler_output
            embeds[ids == model.config.image_token_id] = vision
        positions, _ = model.get_rope_index(
            ids,
            image_grid_thw=grid,
            attention_mask=data["attention_mask"],
        )
        length = ids.shape[1]
        causal = torch.zeros(1, 1, length, length).masked_fill(
            ~torch.ones(length, length, dtype=torch.bool).tril(),
            torch.finfo(torch.float32).min,
        )
    manifest["components"]["qwen_language"], _ = save(
        "qwen_language",
        QwenLanguage(model.language_model),
        (embeds, causal, positions),
        ["inputs_embeds", "causal_mask", "position_ids"],
        ["hidden_states"],
        args.output_dir,
        [[1, -1, 3584], [1, 1, -1, -1], [3, 1, -1]],
    )
    prompter.processor.save_pretrained(args.output_dir / "processor")
    model.config.save_pretrained(args.output_dir / "processor")
    manifest["qwen"].update(
        {
            "image_grid_thw": grid.tolist() if grid is not None else None,
            "prompt_start_index": prompter.prompt_template_encode_start_idx,
            "image_token_id": model.config.image_token_id,
            "system_prompt": prompter.system_prompt,
        }
    )


def export_vae(args, manifest):
    from kairos.modules.vaes import WanVideoVAE

    vae = WanVideoVAE().eval()
    state = torch.load(args.model_dir / "Wan2.1-T2V-14B/Wan2.1_VAE.pth", map_location="cpu", weights_only=True)
    vae.load_state_dict(vae.state_dict_converter().from_civitai(state), strict=True)
    image = torch.zeros(1, 3, 1, 224, 448)
    manifest["components"]["vae_encoder"], _ = save(
        "vae_encoder",
        ImageEncoder(vae, 224, 448),
        (image,),
        ["image"],
        ["latents"],
        args.output_dir,
    )


def export_dit(args, manifest):
    from kairos.modules.dits import Simple_Multi_DIT_Wrapper
    from kairos.modules.dits.kairos_dit_v2 import precompute_freqs_cis, precompute_freqs_cis_3d

    cfg = Config.fromfile(str(args.config), lazy_import=False).pipeline.pipeline_args.dit_config.to_dict()
    cfg.pop("dit_type")
    with torch.device("meta"):
        dit = Simple_Multi_DIT_Wrapper(**cfg)
    dit.load_state_dict(load_file(str(args.checkpoint)), strict=True, assign=True)
    head_dim = cfg["video_dit"]["dim"] // cfg["video_dit"]["num_heads"]
    dit.video_dit.freqs = precompute_freqs_cis_3d(head_dim)
    dit.action_dit.freqs = precompute_freqs_cis(head_dim)
    dit.action_dit.action_dim_weight = torch.ones(1, 1, dit.action_dit.action_dim) / dit.action_dit.action_dim
    dit.eval().requires_grad_(False)
    for model in (dit.video_dit, dit.action_dit):
        model.attn_method = "sdpa"
    adapt_dit(dit, 224, 448, 32)

    context = torch.zeros(1, 128, cfg["video_dit"]["text_dim"])
    context_mask = torch.ones(1, 128, dtype=torch.bool)
    latents = torch.zeros(1, 16, 1, 28, 56)
    video = VideoCache(dit.video_dit, 224, 448)
    layers = cache_layers(dit.video_dit)
    names = cache_names(layers)
    manifest["components"]["video_prefill"], cached = save(
        "video_prefill",
        video,
        (latents, context, context_mask),
        ["latents", "context", "context_mask"],
        names,
        args.output_dir,
        [[1, 16, 1, 28, 56], [1, -1, 3584], [1, -1]],
    )
    manifest["cache_order"] = [{"index": i, "video_layer": layer, "key": names[2 * i], "value": names[2 * i + 1]} for i, layer in enumerate(layers)]
    manifest["components"]["proprio_encoder"], _ = save(
        "proprio_encoder",
        NormalizedProprio(dit.action_dit.proprio_encoder),
        (torch.zeros(1, 8), torch.ones(1, 8, dtype=torch.bool)),
        ["state", "state_mask"],
        ["proprio_token", "proprio_mask"],
        args.output_dir,
        [[1, 8], [1, 8]],
    )
    actions = torch.zeros(1, 32, dit.action_dit.action_dim)
    step = ActionStep(dit.action_dit, dit.video_dit, latents.shape[3] * latents.shape[4] // 4)
    manifest["components"]["action_step"], _ = save(
        "action_step",
        step,
        (actions, torch.tensor([500.0]), context, context_mask, *cached),
        ["noisy_actions", "timestep", "context", "context_mask", *names],
        ["prediction"],
        args.output_dir,
        [[1, 32, 7], [1], [1, -1, 3584], [1, -1], *[list(t.shape) for t in cached]],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--repo-dir", type=Path, default=root / "deps/kairos")
    parser.add_argument("--model-dir", type=Path, default=root / "models")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=root / "models/openvino/action-fp16")
    parser.add_argument("--component", choices=("all", "qwen", "vae", "dit"), default="all")
    parser.add_argument("--export-device", choices=("cpu",), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.repo_dir = args.repo_dir.expanduser().resolve()
    if not (args.repo_dir / "kairos").is_dir():
        parser.error(f"Missing KAIROS checkout: {args.repo_dir}; run the notebook setup cell")
    sys.path.insert(0, str(args.repo_dir))
    args.model_dir = args.model_dir.expanduser().resolve()
    args.checkpoint = (
        (args.checkpoint or args.model_dir / ("Kairos-model/kairos-agi/kairos-4B-robot-LIBERO-plus/kairos-4B-robot-LIBERO-plus.safetensors"))
        .expanduser()
        .resolve()
    )
    args.config = (args.config or args.repo_dir / "benchmarks/libero_plus/configs/libero_wam_infer_config_xpu.py").expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Missing checkpoint: {args.checkpoint}")
    cfg = Config.fromfile(str(args.config), lazy_import=False)
    video = cfg.pipeline.pipeline_args.dit_config.video_dit
    action = cfg.pipeline.pipeline_args.dit_config.action_dit
    if (video.in_dim, video.dim, video.text_dim, action.in_dim, action.out_dim, action.text_dim) != (
        16,
        2560,
        3584,
        7,
        7,
        3584,
    ):
        parser.error("Configuration does not match the fixed LIBERO-plus action interface")
    if (
        video.num_heads != 20
        or video.num_layers != 32
        or action.num_layers != 32
        or video.layers_settings != ["SWA", "SWA", "DSWA", "GATED"] * 8
        or not video.seperated_timestep
        or not video.fuse_vae_embedding_in_latents
        or action.action_head_cfg.action_state_dim != 8
        or action.action_head_cfg.action_dim != 7
    ):
        parser.error("Configuration does not match the fixed cache/proprioception layout")
    args.drop_image = os.environ.get("QW_DROP_IMG_IN_VLM", "0") == "1"
    args.rm_system_prompt = os.environ.get("QW_RM_SYS_PROMPT_IN_VLM", "0") == "1"
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    path = args.output_dir / "io_manifest.json"
    manifest = (
        json.loads(path.read_text())
        if path.exists()
        else {
            "mode": "action",
            "frames": 1,
            "batch": 1,
            "height": 224,
            "width": 448,
            "action_horizon": 32,
            "config": str(args.config),
            "checkpoint": str(args.checkpoint),
            "qwen": {"drop_image": args.drop_image, "remove_system_prompt": args.rm_system_prompt},
            "components": {},
        }
    )
    if (
        manifest["mode"] != "action"
        or manifest["frames"] != 1
        or manifest["checkpoint"] != str(args.checkpoint)
        or manifest["config"] != str(args.config)
        or manifest["qwen"]["drop_image"] != args.drop_image
        or manifest["qwen"]["remove_system_prompt"] != args.rm_system_prompt
    ):
        parser.error("Output directory has incompatible action export settings")
    selected = []
    if args.component in ("all", "qwen"):
        selected.extend(["qwen_embedding", "qwen_language"])
        if not args.drop_image:
            selected.append("qwen_vision")
    if args.component in ("all", "vae"):
        selected.append("vae_encoder")
    if args.component in ("all", "dit"):
        selected.extend(["video_prefill", "proprio_encoder", "action_step"])
    for name in selected:
        for suffix in (".xml", ".bin"):
            target = args.output_dir / f"{name}{suffix}"
            if target.exists():
                parser.error(f"Refusing to overwrite: {target}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for group, exporter in (("qwen", export_qwen), ("vae", export_vae), ("dit", export_dit)):
        if args.component in ("all", group):
            exporter(args, manifest)
            path.write_text(json.dumps(manifest, indent=2) + "\n")
            gc.collect()


if __name__ == "__main__":
    main()
