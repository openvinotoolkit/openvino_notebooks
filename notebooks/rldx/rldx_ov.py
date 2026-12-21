#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""OpenVINO export and inference for RLDX-1.1 checkpoints.

Export once to OpenVINO IR (IR_DIR/rldx.xml + IR_DIR/rldx.bin):
    python -u rldx_ov.py --export --model /path/to/RLDX-1.1-FT-ROBOCASA --ir-dir ov_ir

Run OpenVINO inference on GPU (f16, diffusion head kept in f32) or CPU (f32):
    python -u rldx_ov.py --model /path/to/RLDX-1.1-FT-ROBOCASA --ir-dir ov_ir --device GPU --precision f16
    python -u rldx_ov.py --model /path/to/RLDX-1.1-FT-ROBOCASA --ir-dir ov_ir --device CPU --precision f32
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from unittest import mock

os.environ.setdefault("RLDX_ATTN_IMPL", "sdpa")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

HERE = Path(__file__).resolve().parent
for candidate in (HERE / "rldx_repo", HERE.parent):
    if (candidate / "rldx").is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
        break

import numpy as np  # noqa: E402
import openvino as ov  # noqa: E402
import optree  # noqa: E402
import torch  # noqa: E402
from transformers.feature_extraction_utils import BatchFeature  # noqa: E402

from rldx.configs.execution import InferenceRuntimeProfile  # noqa: E402
from rldx.configs.model.inference import InferenceConfig  # noqa: E402
from rldx.configs.model.rldx import RLDXConfig  # noqa: E402
from rldx.data.embodiment_tags import EmbodimentTag  # noqa: E402
from rldx.model.contracts import ActionOutput  # noqa: E402
from rldx.model.core.collator import PromptEncoder, RLDXDataCollator  # noqa: E402
from rldx.model.core.processor import RLDXProcessor  # noqa: E402
from rldx.model.inference_noise import noise_source  # noqa: E402
from rldx.model.modules.backbone import modeling_qwen3_vl  # noqa: E402
from rldx.planner import BatchPlanner, tree  # noqa: E402
from rldx.planner.input.qwen3vl import Qwen3VLInputPlanner  # noqa: E402
from rldx.planner.input.spec import Qwen3VLInputSpec  # noqa: E402
from rldx.runtime.inference import InferenceRuntime, InferenceSpec, _graph_inputs  # noqa: E402
from rldx.runtime.tensor_image import TensorImages  # noqa: E402
from rldx.serving import loader  # noqa: E402
from rldx.serving.policy import RLDXPolicy, load_policy  # noqa: E402

DEFAULT_MODEL = str(HERE.parent / "ckpt" / "RLDX-1.1-FT-ROBOCASA")
DEFAULT_INSTRUCTION = "pick up the black bowl on the stove and put it on the counter"
ACTION_KEYS = ("state", "action_dim_mask", "embodiment_id")


def make_synthetic_observation(policy: RLDXPolicy, instruction: str = DEFAULT_INSTRUCTION, seed: int = 0) -> dict:
    """Create a deterministic observation for the checkpoint's modality layout (video + state + language).

    The number of views, frames and state widths come from the checkpoint's own modality configs,
    so the same helper serves ROBOCASA, GR1 and LIBERO checkpoints.
    """
    rng = np.random.default_rng(seed)
    mcfg = policy.modality_configs
    n_frames = len(mcfg["video"].delta_indices)
    sap = policy.processor.state_action_processor
    tag = policy.embodiment_tag.value
    state_layout = sap.layout(tag, "state")
    return {
        "video": {k: rng.integers(0, 256, (1, n_frames, 256, 256, 3), dtype=np.uint8) for k in mcfg["video"].modality_keys},
        "state": {k: rng.normal(0, 0.1, (1, len(mcfg["state"].delta_indices), d)).astype(np.float32) for k, d in state_layout.items()},
        "language": {mcfg["language"].modality_keys[0]: [[instruction]]},
    }


def leaf_names(inputs: dict) -> list[str]:
    paths, leaves, _ = optree.tree_flatten_with_path(inputs, namespace=tree.NAMESPACE)
    return [".".join(map(str, p)) for p, x in zip(paths, leaves) if torch.is_tensor(x)]


class BackboneWrapper(torch.nn.Module):
    """Wrap model.backbone so torch.export takes flat tensor leaves."""

    def __init__(self, backbone: torch.nn.Module, bb_inputs: dict):
        super().__init__()
        self.backbone = backbone
        leaves, self.treespec = tree.flatten(bb_inputs)
        self.consts = [None if torch.is_tensor(x) else x for x in leaves]

    def forward(self, *args):
        it = iter(args)
        inputs = self.treespec.unflatten([next(it) if c is None else c for c in self.consts])
        return self.backbone(inputs)["backbone_features"]


class DenoiseWrapper(torch.nn.Module):
    """Wrap model.action_model.get_action with explicit vl_embeds and noise inputs."""

    def __init__(self, action_model: torch.nn.Module):
        super().__init__()
        self.action_model = action_model

    def forward(self, vl_embeds, state, action_dim_mask, embodiment_id, noise):
        backbone_outputs = BatchFeature(data={"backbone_features": vl_embeds, "backbone_attention_mask": None})
        action_input = {"state": state, "action_dim_mask": action_dim_mask, "embodiment_id": embodiment_id}
        with noise_source(lambda shape, dtype, device: noise.to(dtype)):
            return self.action_model.get_action(backbone_outputs, action_input).action_pred


def _decomp_mt(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(-2, -1)


def _decomp_diagonal(x: torch.Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1) -> torch.Tensor:
    y = x.movedim((dim1, dim2), (-2, -1))
    h, w = y.shape[-2], y.shape[-1]
    r0, c0 = max(0, -offset), max(0, offset)
    n = min(h - r0, w - c0)
    idx = torch.arange(n, device=y.device)
    return y[..., idx + r0, idx + c0]


def convert_module(
    module: torch.nn.Module,
    example: list[torch.Tensor],
    names: list[str],
    decompositions: dict | None = None,
) -> ov.Model:
    """Export via torch.export.export(..., strict=False) and convert with ov.convert_model."""
    with torch.no_grad():
        ep = torch.export.export(module, tuple(example), strict=False)
        if decompositions:
            ep = ep.run_decompositions(decompositions)
        ov_model = ov.convert_model(ep)

    shapes = {}
    for pos, param in enumerate(ov_model.inputs):
        raw = param.get_any_name()
        idx = int(raw[5:]) if raw.startswith("args_") and raw[5:].isdigit() else pos
        name = names[idx]
        param.get_node().set_friendly_name(name)
        param.get_tensor().set_names({name})
        shapes[name] = list(example[idx].shape)
    ov_model.reshape(shapes)
    return ov_model


def stitch_single_ir(backbone_ov: ov.Model, denoise_ov: ov.Model) -> ov.Model:
    """Stitch backbone and denoise into one ov.Model, marking denoise ops `precise_0` for GPU f16."""
    vl_param = next(p for p in denoise_ov.get_parameters() if p.get_friendly_name() == "vl_embeds")
    cog = backbone_ov.get_results()[0].input_value(0)
    for op in denoise_ov.get_ops():
        if op.get_type_name() not in ("Parameter", "Result"):
            op.get_rt_info()["precise_0"] = ""
    for tgt in list(vl_param.output(0).get_target_inputs()):
        tgt.replace_source_output(cog)
    params = backbone_ov.get_parameters() + [p for p in denoise_ov.get_parameters() if p.get_friendly_name() != "vl_embeds"]
    model = ov.Model(denoise_ov.get_results(), params, "rldx")
    model.outputs[0].get_tensor().set_names({"actions"})
    return model


def to_ov_input(inp, tensor: torch.Tensor):
    if inp.get_element_type() == ov.Type.bf16:
        arr = np.ascontiguousarray(tensor.float().numpy(), dtype=np.float32)
        u32 = arr.view(np.uint32)
        bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
        ov_t = ov.Tensor(ov.Type.bf16, list(arr.shape))
        ov_t.data.view(np.uint16)[...] = bf16
        return ov_t
    return np.ascontiguousarray(tensor.numpy())


def from_ov_output(out_tensor: ov.Tensor) -> np.ndarray:
    if out_tensor.get_element_type() == ov.Type.bf16:
        return (out_tensor.data.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return np.asarray(out_tensor.data, dtype=np.float32)


def export_model(args: argparse.Namespace) -> None:
    ir_dir = Path(args.ir_dir)
    ir_dir.mkdir(parents=True, exist_ok=True)
    print(f"[export] torch={torch.__version__} ov={ov.__version__} model={args.model}", flush=True)

    policy = load_policy(
        embodiment_tag=EmbodimentTag.GENERAL_EMBODIMENT,
        model_path=args.model,
        device="cpu",
        runtime_profile=InferenceRuntimeProfile(backend="eager"),
    )
    model = policy.inference._module.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    runtime = policy.inference

    obs = make_synthetic_observation(policy, instruction=args.instruction, seed=args.seed)
    _, collated = policy._prepare_inputs(policy.parse(obs))
    call = policy._inference_call(collated, None, None)
    inputs = {**call.planned_batch["inputs"], **call.controls, **runtime._memory_controls(call)}
    runtime._images.to_pixel_values(inputs, runtime.spec.dtype)
    inputs = _graph_inputs(inputs)

    bb_inputs = {k: v for k, v in inputs.items() if k not in ACTION_KEYS}
    bb_names = leaf_names(bb_inputs)
    bb_tensors = tree.tensors(bb_inputs)
    bb_mod = BackboneWrapper(model.backbone, bb_inputs).eval()

    # Planned text layers attend via cu_seqlens and ignore the transformers 4D causal mask.
    with mock.patch.object(modeling_qwen3_vl, "create_causal_mask", lambda *a, **k: None):
        bb_ov = convert_module(
            bb_mod,
            bb_tensors,
            bb_names,
            decompositions={
                torch.ops.aten.mT.default: _decomp_mt,
                torch.ops.aten.diagonal.default: _decomp_diagonal,
            },
        )

    noise_shape = (1, model.action_model.config.action_horizon, model.action_model.action_dim)
    cog_sample = torch.zeros(tuple(bb_ov.outputs[0].shape), dtype=runtime.spec.dtype)
    noise_sample = torch.zeros(noise_shape, dtype=runtime.spec.dtype)
    dn_names = ["vl_embeds", "state", "action_dim_mask", "embodiment_id", "noise"]
    dn_tensors = [cog_sample, inputs["state"], inputs["action_dim_mask"], inputs["embodiment_id"], noise_sample]
    dn_mod = DenoiseWrapper(model.action_model).eval()
    dn_ov = convert_module(dn_mod, dn_tensors, dn_names)

    single_ov = stitch_single_ir(bb_ov, dn_ov)
    xml_path = ir_dir / "rldx.xml"
    ov.save_model(single_ov, xml_path)

    meta = {
        "model": args.model,
        "instruction": args.instruction,
        "input_spec": dataclasses.asdict(model.backbone.input_spec),
        "action_dim": runtime.spec.action_dim,
        "input_names": [p.get_friendly_name() for p in single_ov.get_parameters()],
        "noise_shape": list(noise_shape),
    }
    (ir_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[export] ops={len(single_ov.get_ops())} -> {xml_path}", flush=True)


class OvRuntime:
    """Lightweight OpenVINO runtime implementing InferenceRuntime.execute without loading PyTorch weights."""

    _memory_controls = InferenceRuntime._memory_controls

    def __init__(self, processor: RLDXProcessor, meta: dict, compiled: ov.CompiledModel, seed: int = 0):
        self.meta = meta
        self.seed = seed
        self.spec = InferenceSpec(meta["action_dim"], None, torch.bfloat16)
        self._device = torch.device("cpu")
        self._images = TensorImages(processor.eval_image_spec, self._device)
        self.compiled = compiled
        self.request = compiled.create_infer_request()

    def build_feed(self, call) -> list:
        inputs = {**call.planned_batch["inputs"], **call.controls, **self._memory_controls(call)}
        self._images.to_pixel_values(inputs, torch.bfloat16)
        inputs = _graph_inputs(inputs)
        bb_inputs = {k: v for k, v in inputs.items() if k not in ACTION_KEYS}
        feed_map = dict(zip(leaf_names(bb_inputs), tree.tensors(bb_inputs)))
        gen = torch.Generator().manual_seed(self.seed)
        feed_map.update(
            state=inputs["state"],
            action_dim_mask=inputs["action_dim_mask"],
            embodiment_id=inputs["embodiment_id"],
            noise=torch.randn(self.meta["noise_shape"], generator=gen, dtype=torch.bfloat16),
        )
        return [to_ov_input(inp, feed_map[name]) for inp, name in zip(self.compiled.inputs, self.meta["input_names"])]

    def execute(self, call) -> ActionOutput:
        self.request.infer(self.build_feed(call))
        pred = from_ov_output(self.request.get_output_tensor(0)).copy()
        return ActionOutput(action_pred=torch.from_numpy(pred), memory=None)


def build_ov_policy(model_path: str, meta: dict, compiled: ov.CompiledModel, seed: int) -> RLDXPolicy:
    """Build RLDXPolicy (processor + planner + OvRuntime) without loading the PyTorch weights."""
    model_dir = Path(model_path)
    inference_config = InferenceConfig()
    config = inference_config.model_config(RLDXConfig.from_dict(json.loads((model_dir / "config.json").read_text())))
    tag = EmbodimentTag.GENERAL_EMBODIMENT
    mcfg = inference_config.modality_configs(RLDXProcessor.load_config(model_dir).modality_configs[tag.value], config)
    processor = RLDXProcessor.from_pretrained(model_dir, rldx_config=inference_config.processor_config(config, mcfg), modality_configs={tag.value: mcfg})
    processor.eval()
    encoder = PromptEncoder(
        processor.collator.encoder.processor,
        image_max_area=config.image.max_area,
        image_first=config.conversation_image_first,
    )
    planner = Qwen3VLInputPlanner(
        dtype=torch.bfloat16,
        spec=Qwen3VLInputSpec(**meta["input_spec"]),
        text_attention=True,
        memo_size=loader.INFERENCE_PLANNER_MEMO_SIZE,
    )
    return RLDXPolicy(
        processor=processor,
        inference=OvRuntime(processor, meta, compiled, seed=seed),
        modality_configs=mcfg,
        embodiment_tag=tag,
        collate_fn=BatchPlanner(collator=RLDXDataCollator(encoder), input_planner=planner),
        physics_keys=[],
        rtc_timing=None,
    )


def infer_model(args: argparse.Namespace) -> None:
    ir_dir = Path(args.ir_dir)
    meta = json.loads((ir_dir / "meta.json").read_text())

    core = ov.Core()
    compiled = core.compile_model(
        str(ir_dir / "rldx.xml"),
        args.device,
        {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": args.precision},
    )
    dev_name = core.get_property(args.device, "FULL_DEVICE_NAME")
    print(
        f"[ov] {ov.__version__} {args.device} ({dev_name}) " f"precision={compiled.get_property('INFERENCE_PRECISION_HINT')}",
        flush=True,
    )

    policy = build_ov_policy(args.model, meta, compiled, seed=args.seed)
    obs = make_synthetic_observation(policy, instruction=meta["instruction"], seed=args.seed)
    actions, _ = policy.step(policy.parse(obs))
    print(f"[infer] decoded first step: { {k: np.round(v[0, 0], 4).tolist() for k, v in actions.items()} }", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export an RLDX-1.1 checkpoint to OpenVINO IR and run it (OpenVINO Python API).")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Local checkpoint directory")
    ap.add_argument("--ir-dir", default=str(HERE / "ov_ir"), help="Directory for rldx.xml, rldx.bin, meta.json")
    ap.add_argument("--export", action="store_true", help="Export to OpenVINO IR")
    ap.add_argument("--device", default="CPU", help="OpenVINO device (GPU, CPU)")
    ap.add_argument("--precision", default="f16", choices=["f16", "f32"], help="INFERENCE_PRECISION_HINT")
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION, help="Language instruction")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for synthetic observation and diffusion noise")
    args = ap.parse_args()

    if args.export:
        export_model(args)
    else:
        infer_model(args)


if __name__ == "__main__":
    main()
