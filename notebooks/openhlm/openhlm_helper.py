"""OpenHLM PyTorch wrappers for split OpenVINO conversion."""

import os
import shutil
from contextlib import contextmanager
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
        self.cache_dtype = model.paligemma_with_expert.gemma_expert.model.layers[0].self_attn.k_proj.weight.dtype

    def forward(self, padding, actions, time, *cache_tensors):
        cache = DynamicCache.from_legacy_cache(
            tuple((key.to(self.cache_dtype), value.to(self.cache_dtype)) for key, value in zip(cache_tensors[::2], cache_tensors[1::2]))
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


@contextmanager
def _staged_export(output_dir: Path):
    """Yield a staging directory for prefix/denoiser IRs and move them into `output_dir` only if the block succeeds.

    The notebook skips conversion when denoiser.xml exists, and ov.save_model creates the .xml before the .bin is
    complete, so an interrupted export must not leave denoiser.xml behind. It is moved last.
    """
    output_dir = Path(output_dir)
    staging = output_dir / ".partial"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        yield staging
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    for name in ("prefix.bin", "prefix.xml", "denoiser.bin", "denoiser.xml"):
        os.replace(staging / name, output_dir / name)
    staging.rmdir()


def convert_models(model, output_dir: Path):
    images, masks, tokens, token_mask, noise = example_inputs()
    with torch.inference_mode(), _staged_export(output_dir) as staging:
        prefix = Prefix(model)
        prefix_output = prefix(images, masks, tokens, token_mask)
        prefix_graph = ov.convert_model(prefix, example_input=(images, masks, tokens, token_mask))
        ov.save_model(prefix_graph, staging / "prefix.xml", compress_to_fp16=False)
        del prefix_graph
        denoise_graph = ov.convert_model(Denoise(model), example_input=(prefix_output[0], noise, torch.ones(1), *prefix_output[1:]))
        ov.save_model(denoise_graph, staging / "denoiser.xml", compress_to_fp16=False)


_LANGUAGE_LAYER = ".language_model.layers."

# Weight groups that stay in FP16 instead of INT8. Quantizing all weights to INT8 changed the demonstration error by
# +2.0% on 240 real frames, mostly through the token embedding, and the adaRMS modulation and language-model attention
# projections added a smaller part (see README).
INT8_KEEP_FP16 = {
    "token_embedding": lambda name: "language_model.embed_tokens" in name,
    "adarms_modulation": lambda name: "norm.dense" in name,
    "language_attention": lambda name: _LANGUAGE_LAYER in name and ".self_attn." in name,
}
_WEIGHT_OPS = {"MatMul": 1, "Gather": 0}  # input index of the weight


def _weighted_nodes(graph, predicate):
    return [
        node
        for node in graph.get_ordered_ops()
        if node.get_type_name() in _WEIGHT_OPS
        and node.input_value(_WEIGHT_OPS[node.get_type_name()]).get_node().get_type_name() == "Constant"
        and predicate(node.friendly_name)
    ]


def _store_weights_fp16(nodes):
    """Store the weight constants of the nodes as FP16 with an FP32 decompression Convert, which halves their size on disk."""
    import openvino.opset16 as opset

    for node in nodes:
        index = _WEIGHT_OPS[node.get_type_name()]
        weight = node.input_value(index).get_node()
        cast = opset.convert(opset.constant(weight.get_data().astype(np.float16)), ov.Type.f32)
        cast.get_rt_info()["decompression"] = ""
        node.input(index).replace_source_output(cast.output(0))


def compress_weights_int8(source_dir: Path, output_dir: Path, keep_fp16=tuple(INT8_KEEP_FP16)):
    """Compress an FP32 export to symmetric per-channel INT8 weights (weight-only, no activation calibration).

    The groups named in `keep_fp16` (keys of INT8_KEEP_FP16) are stored as FP16; pass `()` to compress every weight.
    """
    import nncf

    unknown = set(keep_fp16) - set(INT8_KEEP_FP16)
    if unknown:
        raise ValueError(f"Unknown weight groups {sorted(unknown)}; choose from {sorted(INT8_KEEP_FP16)}")
    predicates = [INT8_KEEP_FP16[group] for group in keep_fp16]

    def kept(name):
        return any(predicate(name) for predicate in predicates)

    source_dir = Path(source_dir)
    core = ov.Core()
    found = set()
    with _staged_export(output_dir) as staging:
        for name in ("prefix", "denoiser"):
            graph = core.read_model(source_dir / f"{name}.xml")
            nodes = _weighted_nodes(graph, kept)
            found |= {group for group in keep_fp16 for node in nodes if INT8_KEEP_FP16[group](node.friendly_name)}
            ignored = nncf.IgnoredScope(names=[node.friendly_name for node in nodes], validate=False)
            graph = nncf.compress_weights(graph, mode=nncf.CompressWeightsMode.INT8_SYM, ignored_scope=ignored)
            if not any(node.get_type_name() == "Constant" and node.get_output_element_type(0) == ov.Type.i8 for node in graph.get_ordered_ops()):
                raise RuntimeError(f"No INT8 constants in the compressed {name} graph")
            _store_weights_fp16(_weighted_nodes(graph, kept))
            ov.save_model(graph, staging / f"{name}.xml", compress_to_fp16=False)
        if found != set(keep_fp16):
            raise RuntimeError(f"No weights matched the groups {sorted(set(keep_fp16) - found)}")


def _prepare_inputs(inputs, num_steps):
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    images, masks, tokens, token_mask, noise = (value.detach().cpu().numpy() for value in inputs)
    expected_shapes = ((1, 3, 3, 224, 224), (1, 3), (1, 200), (1, 200), (1, 50, 34))
    if tuple(x.shape for x in (images, masks, tokens, token_mask, noise)) != expected_shapes:
        raise ValueError(f"Expected input shapes {expected_shapes}")
    return images, masks, tokens, token_mask, noise


_KEEP_FP32 = "precise_0"  # rt_info key of ov::disable_fp16_compression
_WEIGHT_PATH = {"Constant", "Convert", "Multiply", "Subtract", "Reshape", "Transpose", "Unsqueeze"}


def _is_constant(node, depth=0):
    if node.get_type_name() == "Constant":
        return True
    return node.get_type_name() in _WEIGHT_PATH and depth < 6 and all(_is_constant(value.get_source_output().get_node(), depth + 1) for value in node.inputs())


def _keep_fp32(node):
    node.get_rt_info()[_KEEP_FP32] = ""
    pending = [value.get_source_output().get_node() for value in node.inputs()]
    pending = [source for source in pending if _is_constant(source)]
    while pending:
        source = pending.pop()
        source.get_rt_info()[_KEEP_FP32] = ""
        pending.extend(value.get_source_output().get_node() for value in source.inputs())


def _fp32_time_embedding(graph):
    # The exported sinusoidal embedding is FP64, which the GPU lowers to the inference precision.
    # Its phase reaches about 1571 rad, where adjacent FP16 values are 1.0 apart.
    import openvino.opset16 as opset

    for sin in [n for n in graph.get_ordered_ops() if n.get_type_name() == "Sin"]:
        if sin.get_output_element_type(0) != ov.Type.f64:
            continue
        concat = next(iter(sin.output(0).get_target_inputs())).get_node()
        cast = next(iter(concat.output(0).get_target_inputs())).get_node()
        phase = sin.input_value(0).get_node()
        scale, time = (value.get_source_output().get_node() for value in phase.inputs())
        if time.get_type_name() != "Convert":
            scale, time = time, scale
        frequencies = ov.Core().compile_model(ov.Model([scale.output(0)], []), "CPU")({})[0]
        phase32 = opset.multiply(time.input_value(0), opset.constant(frequencies.astype(np.float32)))
        embedding = opset.concat([opset.sin(phase32), opset.cos(phase32)], axis=1)
        cast.output(0).replace(embedding.output(0))


def _unfuse_rms(graph):
    # GPU RMS fusion produces an FP16 primitive even when its source nodes are marked FP32.
    import openvino.opset16 as opset

    for node in graph.get_ordered_ops():
        if node.get_type_name() != "Power":
            continue
        exponent = node.input_value(1).get_node()
        if exponent.get_type_name() == "Constant" and np.all(exponent.get_data() == 2):
            value = node.input_value(0)
            node.output(0).replace(opset.multiply(value, value, name=node.friendly_name).output(0))


def keep_sensitive_ops_fp32(graph):
    """Leave multi-row weight MatMuls to the FP16 hint and keep every other operation in FP32."""
    _fp32_time_embedding(graph)
    _unfuse_rms(graph)
    skipped = {"Constant", "Parameter", "Result", "ShapeOf"}
    chosen = set()
    for node in graph.get_ordered_ops():
        kind = node.get_type_name()
        if kind in skipped:
            continue
        if kind == "MatMul" and _is_constant(node.input_value(1).get_node()):
            shape = node.get_input_partial_shape(0)
            if shape.is_static and int(np.prod(shape.to_shape()[:-1])) > 1:
                continue
        chosen.add(node.get_instance_id())
    for node in graph.get_ordered_ops():
        if node.get_instance_id() not in chosen:
            continue
        # A marked Convert feeding an FP16 MatMul leaves mismatched input types.
        if node.get_type_name() == "Convert" and not all(
            target.get_node().get_instance_id() in chosen or target.get_node().get_type_name() == "Result"
            for output in node.outputs()
            for target in output.get_target_inputs()
        ):
            continue
        _keep_fp32(node)
    return graph


PRECISIONS = {"f32": "f32", "f16": "f16", "mixed": "f16"}


class OpenHLMOpenVINO:
    def __init__(self, output_dir: Path, device="CPU", precision_hint="f32"):
        if precision_hint not in PRECISIONS:
            raise ValueError(f"precision_hint must be one of {sorted(PRECISIONS)}")
        core = ov.Core()
        options = {"INFERENCE_PRECISION_HINT": PRECISIONS[precision_hint]}
        prefix_graph = core.read_model(Path(output_dir) / "prefix.xml")
        input_shapes = ((1, 3, 3, 224, 224), (1, 3), (1, 200), (1, 200))
        prefix_graph.reshape({prefix_graph.input(i): list(shape) for i, shape in enumerate(input_shapes)})

        cache_shapes = [list(port.get_shape()) for port in prefix_graph.outputs]
        step_graph = core.read_model(Path(output_dir) / "denoiser.xml")
        step_shapes = (cache_shapes[0], (1, 50, 34), (1,), *cache_shapes[1:])
        step_graph.reshape({step_graph.input(i): list(shape) for i, shape in enumerate(step_shapes)})
        if precision_hint == "mixed":
            keep_sensitive_ops_fp32(prefix_graph)
            keep_sensitive_ops_fp32(step_graph)
        self.prefix = core.compile_model(prefix_graph, device, options)
        self.denoiser = core.compile_model(step_graph, device, options)

    @property
    def execution_devices(self):
        return {
            "prefix": self.prefix.get_property("EXECUTION_DEVICES"),
            "denoiser": self.denoiser.get_property("EXECUTION_DEVICES"),
        }

    def infer(self, inputs, num_steps=10):
        images, masks, tokens, token_mask, noise = _prepare_inputs(inputs, num_steps)
        prefix_result = self.prefix((images, masks, tokens, token_mask))
        cache = [prefix_result[port] for port in self.prefix.outputs]

        actions = noise.copy()
        time = np.float32(1.0)
        dt = np.float32(-1.0 / num_steps)
        for _ in range(num_steps):
            result = self.denoiser((cache[0], actions, np.array([time], dtype=np.float32), *cache[1:]))
            actions = actions + dt * result[self.denoiser.output(0)]
            time = np.float32(time + dt)
        return actions


def run_openvino(output_dir: Path, inputs, num_steps=10, device="CPU", precision_hint="f32"):
    _prepare_inputs(inputs, num_steps)
    return OpenHLMOpenVINO(output_dir, device=device, precision_hint=precision_hint).infer(inputs, num_steps=num_steps)
