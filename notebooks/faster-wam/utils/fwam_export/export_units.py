#!/usr/bin/env python
"""Export the FasterWAM inference units to OpenVINO IR, verify them, and post-process the graphs.

The cloned FasterWAM repo is READ-ONLY: every adaptation lives here, as `torch.nn.Module` wrappers
plus runtime monkeypatching (never repo edits), and as IR surgery in `ir_surgery.py`.

Units (`--unit`)
  action : ONE sparse-action-expert denoising step, run 10x per replan chunk.
           in latents_action[1,32,7], t[1], context[1,129,4096] (proprio token pre-appended) and
           8 fused video K/V pairs (16 tensors) -> 19 inputs;  out pred[1,32,7].
           masks and the cross-attn context mask are baked INSIDE the wrapper as additive fp32 consts.
  vae    : single-frame VAE encode [1,3,1,224,448] -> [1,48,1,14,28], bypassing WanVideoVAE38's
           python list/feat_cache loop (encoder + conv1 + mu scale).
  video  : the whole 5 B video prefill -> 8 fused K/V pairs.
  video_slice : the same wrapper over the first `--layers` blocks, plus the block-N hidden state
           (verification only) -- a cheap probe of ONNX/IR size, RSS and kernel coverage.

Steps (`--step`, default `all`; every step is a separate process and re-runnable, the hand-off is on
disk: `onnx` leaves `<out-dir>/<unit>/onnx/` + `export_manifest.json` + the torch reference, and the
later steps read the manifest instead of rebuilding torch)
  onnx    build model + wrapper, derive/load the torch reference, trace ONNX, write the manifest.
  ir      ONNX -> IR (`to_ir`), verify against the cached torch reference, give it its final name.
  surgery the unit's IR-level transform: the VAE depth-tap fold.  `action` and `video` have none, and
          the 4-D encoder is a torch wrapper, so it belongs to the `onnx` step.
  int8    weight-only INT8 compression of the action / video graphs.
  all     the four steps in order in one process (the single-process behaviour of earlier versions).

Torch-side surgery that makes the graph exportable (monkeypatched in
fasterwam.models.wan22.wan_video_dit, and one in wan_video_vae):
  * precompute_freqs_cis -> real (cos,sin) table packed as [end, dim//2, 2] float32 (angles in fp64)
  * rope_apply           -> real-valued rotation (kills torch.view_as_complex + float64)
  * flash_attention      -> bool attn_mask converted to additive float (-1e4) before SDPA
  * sinusoidal_embedding_1d -> fp32 or fp64 accumulation (flag --sin64)
  * AvgDown3D.forward    -> drops the degenerate `mean(dim=2)` when group_size == 1: a no-op average
                            that the OV GPU plugin cannot lower, which kept the VAE IR from compiling
RoPE needs no export switch: the packed-pair rotation `rope_apply` traces is exactly what OpenVINO's
`RoPEFusion` matches (RoPEFusionPackedPairs), so the IR carries ONE `ocl::rope::opt` kernel with
bit-identical output.  Do not reshape or re-order the head layout here -- the fused kernel is only
selected for that trace, and the exported K/V interface keeps the basis the repo itself stores.

Graph-shaping flags (`0` / `--no-*` reproduces the older graph; each is bit-identical in fp16):
  --tmod2 1   the video expert's `t_mod` producer runs on the 2 distinct token timesteps (M=2)
              instead of all 294, then gathers back (`pre_dit_tmod2` + `_RowDedup`).
  --modg 1    (needs --tmod2) keeps `t_mod` as ONE ROW PER LATENT FRAME and broadcasts it against x
              reshaped to (B,f,tpf,C), deleting the per-block `modulation + t_mod` adds.  Auditable:
              with 1 the IR holds no op of shape 1x294x6x3072.
  --txtp N / --ctxpad N
              EXPERIMENTAL (0 = shipping): re-lay-out the odd-M text-context projection (`_TxtProj`),
              or pad the text stream inside `pre_dit` so all 57 odd-M text GEMMs become M=136
              (`_ctxpad_pair`), leaving the graph interface untouched.
  --vae-4d    export the VAE encoder with 4-D internals (T == 1 squeezed at the boundary, interface
              still 5-D), which makes --vae-fold moot; --vae-fold is the IR-level depth-tap fold.
  --action-int8 / --video-int8
              NNCF weight-only INT8 (`INT8_SYM`, data-free) over the constant-B MatMuls, replaced
              under the SAME filenames; the GPU plugin folds the dequant into
              `FullyConnectedCompressed`.  The fp16 bytes are parked as `*.fp16tmp.*` beside themselves
              (a rename, no extra disk) and dropped once the INT8 graph verifies --
              `FWAM_KEEP_FP16_ARCHIVE=1` keeps them.  nncf must be importable in THIS interpreter
              (the step fails loudly, with the remedy).

Usage (from the notebook directory, in the notebook virtual environment, so this script, torch and
OpenVINO are one interpreter):
  python utils/fwam_export/export_units.py --unit action --out-dir model/ir/fp16 --dry-run
  python utils/fwam_export/export_units.py --unit action --out-dir model/ir/fp16 --dtype fp32 --verify --bench
  python utils/fwam_export/export_units.py --unit vae --out-dir model/ir/fp16 --step onnx   # then --step ir, ...
  python utils/fwam_export/export_units.py --dump-ref utils/fwam_export/artifacts/ref_libero.pt
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 8))
os.environ.setdefault("MKL_NUM_THREADS", str(os.cpu_count() or 8))

import numpy as np  # noqa: E402

# Bundled with the openvino_notebooks FasterWAM tutorial: the export toolchain lives next to this
# file, the PyTorch source is the clone the notebook fetches into `model/FasterWAM`.  `REPO` wins;
# otherwise cwd when it IS the clone (the notebook's subprocess cwd), else the clone's usual place.
SCRIPTS = Path(__file__).resolve().parent
REPO = Path(os.environ.get("REPO") or (Path.cwd() if (Path.cwd() / "src" / "fasterwam").is_dir() else SCRIPTS.parents[1] / "model" / "FasterWAM")).resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(REPO / "src"))  # the repo's own package, so `--help` works without a PYTHONPATH
sys.path.insert(0, str(REPO / "experiments" / "latency"))

# ---------------------------------------------------------------- CLI (before torch, so --help works)
# The parser, the checkout of the clone and the two default paths need nothing but the standard
# library, so they come first: `--help` must work in an interpreter without torch - the notebook's
# kernel, for instance, which is deliberately torch-free.
STEPS = ("onnx", "ir", "surgery", "int8")  # `--step all` = these four, in this order, one process


def _default_ckpt() -> str:
    """The released LIBERO checkpoint inside the clone this notebook fetched."""
    return str(REPO / "checkpoints/hustvl/FasterWAM/libero/step_021700.pt")


def _default_ref() -> str:
    """The synthetic input dump the wrapper is checked against (see --dump-ref)."""
    return str(SCRIPTS / "artifacts/ref_inputs_default.pt")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export the FasterWAM units to OpenVINO IR.")
    p.add_argument("--unit", default=None, choices=["action", "vae", "video", "video_slice"], help="which unit to export")
    p.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"], help="IR precision (ONNX is always traced from fp32 torch; fp16 = compress_to_fp16)")
    p.add_argument(
        "--step", default="all", choices=["all", "onnx", "ir", "surgery", "int8"], help="which step to run (default all: the four in order, one process)"
    )
    p.add_argument("--out-dir", default=None, help="IR set root: the exporter writes <out-dir>/<unit>/<unit>_fp16.xml")
    p.add_argument("--model-dir", default=_default_ckpt(), help="checkpoint .pt (hustvl/FasterWAM libero)")
    p.add_argument(
        "--task", default=None, help="hydra task override, e.g. robotwin_fasterwam_3cam_384_1e-4 (default: measure_latency's model->LIBERO task mapping)"
    )
    p.add_argument(
        "--art-suffix",
        default="",
        help="suffix for artifacts/ov_<unit><suffix>_ref.pt + the log name, so a second task's refs/logs do not clobber the first task's (e.g. _robotwin)",
    )
    p.add_argument("--ref", default=_default_ref(), help="dumped smoke-test inputs")
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--min-cos",
        dest="min_cos",
        type=float,
        default=None,
        help="--verify: fail the step unless every device that compiled reaches this cos against the torch reference (the promoted graphs measure >=0.99999)",
    )
    p.add_argument("--bench", action="store_true")
    p.add_argument("--devices", default="CPU,GPU.0,GPU.1")
    p.add_argument("--dry-run", action="store_true", help="wrapper in torch only, no ONNX")
    p.add_argument("--sin64", type=int, default=1, help="1 = fp64 time-embedding (matches repo), 0 = fp32")
    p.add_argument(
        "--fp64-probe",
        action="store_true",
        help="also run the wrapper in float64 and compare, to separate fp32 round-off from real graph error (needs --step all)",
    )
    p.add_argument(
        "--fp16-io",
        dest="fp16_io",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fp16 IRs declare fp16 bulk inputs/outputs (explicit Convert nodes; see set_fp16_interface). --no-fp16-io = the older f32 interface. No effect on --dtype fp32.",
    )
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--layers", type=int, default=3, help="--unit video_slice: number of leading video-expert blocks to export")
    p.add_argument(
        "--tmod2",
        type=int,
        default=1,
        help="1 = the video expert's t_mod producer runs on its 2 distinct token timesteps (M=2) instead of all 294; 0 = the older form.  Exact by construction, see pre_dit_tmod2",
    )
    p.add_argument(
        "--modg",
        type=int,
        default=1,
        help="1 = keep video t_mod as ONE ROW PER LATENT FRAME (needs --tmod2 1) and broadcast it against tokens reshaped to (B,f,tpf,C); 0 = the per-token form.  Auditable: with 1 the IR has no 1x294x6x3072 op",
    )
    p.add_argument(
        "--txtp",
        type=int,
        default=0,
        help="text-context projection layout variant 0..8 (0 = untouched shipping graph, see _TxtProj / TXTP_MODES); experimental, default off",
    )
    p.add_argument(
        "--ctxpad",
        type=int,
        default=0,
        help="pad the text/context stream to a multiple of N inside pre_dit and extend the cross-attn mask for the pad keys (1 -> alignment 8; 0 = untouched graph, see _ctxpad_pair).  Applies to BOTH experts; experimental, default off",
    )
    p.add_argument(
        "--vae-fold",
        dest="vae_fold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--unit vae only: fold the encoder's dead depth taps (Conv3D kd=3 on a D=1 tensor behind a depth-only Pad -> Conv3D kd=1) in the `surgery` step.  --no-vae-fold reproduces the unfolded graph; a --vae-4d graph has no taps to fold",
    )
    p.add_argument(
        "--vae-4d",
        dest="vae_4d",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--unit vae only: export the encoder with 4-D internals (T == 1 squeezed after the input, re-inserted before the output, so the graph interface and every harness stay 5-D).  Same weights, bit-equal at fp32, and it removes the 5-D-only plugin fallbacks.  --no-vae-4d selects the 5-D graph, where --vae-fold applies",
    )
    p.add_argument(
        "--action-int8",
        dest="action_int8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--unit action only: the `int8` step NNCF-compresses the 219 constant-B MatMuls of the action graph and replaces the fp16 bytes under `action_int8.{xml,bin}`.  No fp16 copy is kept (set FWAM_KEEP_FP16_ARCHIVE=1 for <out-dir>/../ir_fp16/); --no-action-int8 ships the fp16 graph.  Needs nncf==3.4.0 in THIS interpreter",
    )
    p.add_argument(
        "--video-int8",
        dest="video_int8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--unit video ONLY (never video_slice / action / vae): NNCF-compress the 5 B video prefill's constant-B MatMuls and replace the fp16 bytes under the same filenames.  No fp16 copy is kept (set FWAM_KEEP_FP16_ARCHIVE=1 or --video-int8-archive to keep it); --no-video-int8 reproduces the fp16 graph",
    )
    p.add_argument(
        "--video-int8-archive",
        default=None,
        help="opt-in override: where --video-int8 KEEPS the fp16 video IR it replaces (default: keep nothing.  With FWAM_KEEP_FP16_ARCHIVE=1 the default is <out-dir>/../ir_pre_video_int8 -- and --out-dir is resolved first, so a symlinked --out-dir parks it next to the real IR set, not next to the link)",
    )
    p.add_argument(
        "--trace-half",
        action="store_true",
        help="trace the graph with HALF-precision weights/activations instead of fp32.  For the 5 B video prefill this halves ONNX+IR size and RAM; the resulting IR is already fp16, so compress_to_fp16 is skipped",
    )
    p.add_argument("--threads", type=int, default=os.cpu_count() or 8, help="torch/MKL threads (default: one per core)")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--reuse-ref", action="store_true", help="reuse artifacts/ov_<unit><suffix>_ref.pt instead of re-deriving the torch reference")
    p.add_argument("--dump-ref", default=None, metavar="PATH", help="write an input dump for --ref for ANY task and exit (no model build, no checkpoint)")
    p.add_argument("--model", default="fasterwam", choices=["fasterwam", "fastwam", "jointwam"], help="model family, --dump-ref only")
    p.add_argument("--seed", type=int, default=0, help="synthetic seed for the random image, --dump-ref only")
    return p.parse_args()


if __name__ == "__main__":
    _argv = sys.argv[1:]
    if not _argv or {"-h", "--help"} & set(_argv):
        _a = parse_args()  # prints usage/help and exits when asked to
        if not _a.dump_ref and (not _a.unit or not _a.out_dir):
            raise SystemExit("[ov] --unit and --out-dir are required (except with --dump-ref)")


import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import mem_usage  # noqa: E402  (same folder: peak/current RSS on Linux, macOS and Windows)


import measure_latency as ml  # noqa: E402  (repo harness, CPU-safe functions only)
import ir_surgery  # noqa: E402  (this folder: the IR-level transforms, no torch involved)
import fasterwam.models.wan22.wan_video_dit as wvd  # noqa: E402
import fasterwam.models.wan22.wan_video_vae as wvv  # noqa: E402
from fasterwam.models.wan22.wan_video_vae import AvgDown3D, count_conv3d, patchify  # noqa: E402


def rss_mb() -> tuple:
    """(current RSS MB, peak RSS MB) of this process - procfs + `getrusage` on Linux, the API on Windows."""
    return round(mem_usage.rss_now_mb(), 1), round(mem_usage.peak_rss_kib() / 1024.0, 1)


def load_cfg(model: str = "fasterwam", task: str | None = None):
    """`ml.load_config` with an optional task override.

    The repo helper hardcodes `task=TASK_BY_MODEL[model]`, i.e. the LIBERO task, so the released
    `configs/task/robotwin_*.yaml` (3 cams, video_size 384x320, action/proprio dim 14, z-score
    stats) is unreachable from it.  Same compose call, same CONFIG_DIR, repo stays read-only.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    name = task or ml.TASK_BY_MODEL[model]
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(ml.CONFIG_DIR), version_base=None):
        cfg = compose(config_name="train", overrides=[f"task={name}"])
    return cfg


def prepare_inputs(spec, device) -> dict:
    """ml.prepare_inputs, but with `proprio` matching spec.proprio_dim.

    The repo helper builds one fixed 8-value vector and *slices* it to proprio_dim, so a 14-dim
    task (robotwin) would silently get [1,8] and die in _append_proprio_to_context.  For
    proprio_dim <= 8 the tensors are byte-identical to the repo's.
    """
    inputs = ml.prepare_inputs(spec, device)
    want = int(spec.proprio_dim)
    if int(inputs["proprio"].shape[-1]) != want:
        base = torch.tensor([[0.45, 0.0, 0.25, 0.0, 0.0, 0.0, 0.04, 0.04]], dtype=torch.float32)
        inputs["proprio"] = base.repeat(1, int(np.ceil(want / 8)))[:, :want].to(device)
    return inputs


def make_spec(model: str, cfg, task: str | None = None, **overrides):
    """ml.make_run_spec + the correct `task` label (RunSpec is frozen -> dataclasses.replace)."""
    import dataclasses

    ns = SimpleNamespace(
        **{
            "action_horizon": overrides.get("action_horizon"),
            "num_inference_steps": overrides.get("num_inference_steps"),
            "synthetic_seed": overrides.get("synthetic_seed", 0),
        }
    )
    spec = ml.make_run_spec(model, cfg, ns)
    if task and spec.task != task:
        spec = dataclasses.replace(spec, task=task)
    return ns, spec


def build_ckpt(args: argparse.Namespace, cfg: Any, dtype: torch.dtype):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    if args.ckpt is None:
        raise SystemExit("--weights ckpt requires --ckpt PATH")
    # Mirror experiments/libero/eval_libero_single.py:720-728 (instantiate + load_checkpoint).
    # This OmegaConf build has no `read_write` context manager -> clear struct/readonly flags
    # on every node we touch.
    for node in (cfg, cfg.model, cfg.model.get("video_dit_config"), cfg.model.get("action_dit_config")):
        if node is not None:
            OmegaConf.set_struct(node, False)
            OmegaConf.set_readonly(node, False)
    cfg.model.load_text_encoder = bool(args.load_text_encoder)
    cfg.model.skip_dit_load_from_pretrain = True  # ckpt is the sole source of DiT weights
    cfg.model.action_dit_pretrained_path = None
    cfg.model.redirect_common_files = False  # shipped .pth files match the md5 registry
    cfg.model.mot_checkpoint_mixed_attn = False  # inference never checkpoints
    for sub in ("video_dit_config", "action_dit_config"):
        if sub in cfg.model:
            cfg.model[sub]["use_gradient_checkpointing"] = False

    start = time.perf_counter()
    model = instantiate(cfg.model, model_dtype=dtype, device="cpu")
    instantiate_s = time.perf_counter() - start

    # Capture the strict=False missing/unexpected keys without editing the repo: wrap
    # mot.load_state_dict just around FastWAM.load_checkpoint's call.
    captured: dict[str, list[str]] = {}
    mot = model.mot
    original = mot.load_state_dict

    def spy(state_dict, strict=True):  # noqa: ANN001
        result = original(state_dict, strict=strict)
        captured["missing"] = list(result.missing_keys)
        captured["unexpected"] = list(result.unexpected_keys)
        return result

    mot.load_state_dict = spy
    start = time.perf_counter()
    payload = model.load_checkpoint(str(args.ckpt))
    load_s = time.perf_counter() - start
    mot.load_state_dict = original

    model = model.to("cpu").eval()
    facts = {
        "instantiate_seconds": instantiate_s,
        "load_checkpoint_seconds": load_s,
        "payload_keys": sorted(str(k) for k in payload.keys()) if isinstance(payload, dict) else None,
        "payload_step": payload.get("step") if isinstance(payload, dict) else None,
        "payload_torch_dtype": payload.get("torch_dtype") if isinstance(payload, dict) else None,
        "missing_keys": captured.get("missing"),
        "unexpected_keys": captured.get("unexpected"),
        "n_missing": len(captured.get("missing", [])),
        "n_unexpected": len(captured.get("unexpected", [])),
        "missing_sample": captured.get("missing", [])[:20],
        "unexpected_sample": captured.get("unexpected", [])[:20],
        "model_paths": getattr(model, "model_paths", None),
    }
    if isinstance(payload, dict):
        for k in ("optimizer",):
            payload.pop(k, None)
    del payload
    gc.collect()
    return model, facts


# ------------------------------------------------------- 4-D VAE encoder wrapper (the 4-D path)
# The 4-D encoder is a *torch* rewrite of the same weights, so it belongs to the `onnx` step: after
# the depth-tap fold every conv has kernel depth 1 and every tensor has T == 1, so the 5-D graph is
# an image model carrying a dummy axis and pays for 5-D-only plugin paths (permute_ref,
# border_gpu_ref, reduce_ref, blocked b_fs_zyx_fsv16).  `patch_4d()` swaps the module forwards and
# `VaeEncode1_4D` keeps the 5-D interface with two boundary Reshapes.
# NB the 4-D win needs the rank-4 RMS fusion in the GPU plugin: a rank-4 `ReduceL2` otherwise lowers
# to `ocl:combined` and costs ~9x more per site.
_CausalConv = None
_ResBlock = None


def _conv_forward_4d(self, x, cache_x=None):
    """CausalConv3d on a T == 1 input -> conv2d on the single live depth tap."""
    kd = int(self.kernel_size[0])
    tap = int(self._padding[4])  # causal front pad in T = index of the real frame
    if not 0 <= tap < kd:
        raise RuntimeError(f"VAE 4D: unexpected causal pad {tap} for kernel depth {kd}")
    pw, ph = int(self._padding[0]), int(self._padding[2])
    if pw or ph:
        x = F.pad(x, (pw, pw, ph, ph))
    return F.conv2d(
        x,
        self.weight[:, :, tap],
        self.bias,
        stride=tuple(int(v) for v in self.stride[1:]),
        padding=0,
        dilation=tuple(int(v) for v in self.dilation[1:]),
        groups=int(self.groups),
    )


def _rms_forward_4d(self, x):
    # gamma/bias are authored for the rank they were built with, so rebuild the broadcast shape from
    # the actual input rank: the channel axis stays at position 1 (or -1), it is NOT appended.
    shape = [1] * x.dim()
    shape[1 if self.channel_first else -1] = -1
    gamma = self.gamma.reshape(shape)
    bias = self.bias.reshape(shape) if torch.is_tensor(self.bias) else self.bias
    return F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * gamma + bias


def _attention_forward_4d(self, x):
    identity = x
    b, c, h, w = x.size()
    y = self.norm(x)
    q, k, v = self.to_qkv(y).reshape(b, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
    y = F.scaled_dot_product_attention(q, k, v)
    y = y.squeeze(1).permute(0, 2, 1).reshape(b, c, h, w)
    return self.proj(y) + identity


def _avgdown_forward_4d(self, x):
    if int(self.group_size) != int(self.factor_s) ** 2:
        raise RuntimeError(
            f"VAE 4D: avg_shortcut group_size {self.group_size} != factor_s^2 ({int(self.factor_s) ** 2}); "
            "the 4-D form assumes the mean is taken over the spatial window only"
        )
    y = F.avg_pool2d(x, int(self.factor_s), int(self.factor_s)) if self.factor_s > 1 else x
    if int(self.factor_t) == 1:
        return y
    # out_c = c*factor_t + ft, ft == 0 is the causal zero frame, the real frame is the last tap
    zeros = torch.zeros_like(y)
    return torch.stack([zeros] * (int(self.factor_t) - 1) + [y], dim=2).flatten(1, 2)


def _resample_forward_4d(self, x, feat_cache=None, feat_idx=(0,)):
    if self.mode == "upsample3d":
        raise RuntimeError("VAE 4D: upsample3d is decoder-only")
    y = self.resample(x)
    if self.mode == "downsample3d" and feat_cache is not None:
        idx = feat_idx[0]
        if feat_cache[idx] is None:  # first visit: the temporal time_conv is skipped
            feat_cache[idx] = y.clone()
            feat_idx[0] += 1
    return y, feat_cache, feat_idx


def _resblock_forward_4d(self, x, feat_cache=None, feat_idx=(0,)):
    h = self.shortcut(x)
    for layer in self.residual:
        x = layer(x, None) if isinstance(layer, _CausalConv) else layer(x)
    return x + h, feat_cache, feat_idx


def _encoder_forward_4d(self, x, feat_cache=None, feat_idx=(0,)):
    x = self.conv1(x)
    for layer in self.downsamples:
        out = layer(x, feat_cache, feat_idx)
        x = out[0] if isinstance(out, tuple) else out
    for layer in self.middle:
        out = layer(x, feat_cache, feat_idx) if isinstance(layer, _ResBlock) else layer(x)
        x = out[0] if isinstance(out, tuple) else out
    for layer in self.head:
        x = layer(x, None) if isinstance(layer, _CausalConv) else layer(x)
    return x, feat_cache, feat_idx


def patch_4d() -> None:
    """Monkeypatch the Wan VAE modules to operate on 4-D tensors (idempotent)."""
    global _CausalConv, _ResBlock
    _CausalConv, _ResBlock = wvv.CausalConv3d, wvv.ResidualBlock
    targets = [
        (wvv.CausalConv3d, _conv_forward_4d),
        (wvv.RMS_norm, _rms_forward_4d),
        (wvv.AttentionBlock, _attention_forward_4d),
        (wvv.AvgDown3D, _avgdown_forward_4d),
        (wvv.Resample, _resample_forward_4d),
        (wvv.ResidualBlock, _resblock_forward_4d),
    ]
    for name in ("Encoder3d", "Encoder3d_38"):
        enc = getattr(wvv, name, None)
        if enc is not None:
            targets.append((enc, _encoder_forward_4d))
    for cls, fn in targets:
        if getattr(cls.forward, "__name__", "") != fn.__name__:
            setattr(cls, "forward", fn)


class VaeEncode1_4D(nn.Module):
    """Single-frame Wan2.2 VAE encode with 4-D internals: `[1,3,1,H,W] -> [1,48,1,H/16,W/16]`.

    Same weights, same interface and same output as `VaeEncode1`; only the tensors inside the
    encoder are rank 4 (the boundary squeeze/unsqueeze are two Reshape nodes).
    """

    def __init__(self, vae):
        super().__init__()
        self.vae = vae
        self._n_conv = count_conv3d(vae.model.encoder)
        self.register_buffer("mean", vae.mean.clone().float(), persistent=False)
        self.register_buffer("inv_std", (1.0 / vae.std.clone().float()), persistent=False)

    def forward(self, x):  # [1,3,1,H,W]
        x = x.squeeze(2)  # -> [1,3,H,W]; the encoder runs rank 4 from here on
        xm = patchify(x, patch_size=2)  # [1,12,H/2,W/2]
        out = self.vae.model.encoder(xm, feat_cache=[None] * self._n_conv, feat_idx=[0])[0]
        mu, _logvar = self.vae.model.conv1(out).chunk(2, dim=1)
        z = self.mean.shape[0]
        mu = (mu - self.mean.view(1, z, 1, 1)) * self.inv_std.view(1, z, 1, 1)
        return mu.unsqueeze(2)  # back to [1,48,1,H/16,W/16]


NEG_INF_MASK = -1e4  # additive mask value for masked positions (finite => fp16-safe)
ORIG = {}

# A2 ("--tmod2"): scratch context shared between the `pre_dit` wrapper, the row-deduping module
# wrappers and the sinusoidal patch below.  Written by `pre_dit_tmod2` around the repo's own call.
TMOD: dict = {}


def _tmod_idx(n: int, tpf: int, device) -> torch.Tensor:
    """Constant gather index [0]*tpf + [1]*(n - tpf): frame-0 tokens -> row 0, all others -> row 1.

    Built from a python list so it lands in the graph as a plain ONNX Constant; `repeat_interleave`
    would crash torch.onnx.export's constant folder.
    """
    return torch.tensor([0] * tpf + [1] * (n - tpf), dtype=torch.long, device=device)


def _tmod_frame_idx(f: int, device) -> torch.Tensor:
    """Gather index giving ONE row per latent frame (A1, `--modg`): [0] + [1]*(f-1), length **f**.

    The deduped producer holds 2 rows (frame 0 -> t=0, any other frame -> t) and `token_timesteps` is
    frame-major, so frame g takes row `min(g, 1)`.  The length must be f, not n = f*tpf: a length-n
    index leaves t_mod at [1,n,6,C] and SILENTLY switches the A1 consumers off.  Built from a python
    list so it lands in the graph as a plain ONNX Constant (`repeat_interleave` crashes
    torch.onnx.export's constant folder).
    """
    return torch.tensor([0] + [1] * (f - 1), dtype=torch.long, device=device)


class _RowDedup:
    """Run a row-independent nn.Sequential on the 2 distinct timestep rows, gather back afterwards.

    Installed per `pre_dit` call (in the instance __dict__) in place of `time_embedding` /
    `time_projection`.  Both are row-independent (each output row depends only on the same input
    row), so values are unchanged -- only the number of rows their GEMMs see is.  `expand` says how
    far to gather the small result back: "tokens" (A2) -> n rows, the shape every consumer already
    expects; "frames" (A1) -> one row per latent frame (f rows), for the two consumers patched under
    `--modg`, which broadcast against x reshaped to (B, f, tpf, C).
    Any shape that does not match `TMOD["expect"]` falls through to the untouched module, so an
    unexpected workload can never silently get different numbers.
    """

    def __init__(self, seq: nn.Module, expand: str = "tokens") -> None:
        self.seq = seq
        self.expand = expand

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        n, tpf = TMOD["rows"]
        axis = {2: 0, 3: 1}.get(x.dim())  # (n, c) or (1, n, c)
        if not TMOD.get("on") or axis is None or x.shape[-1] != TMOD["expect"].get(x.dim()):
            return self.seq(x)
        if x.shape[axis] != n or tpf < 1 or n <= tpf:
            return self.seq(x)
        small = torch.cat([x.narrow(axis, 0, 1), x.narrow(axis, tpf, 1)], dim=axis)  # (…, 2, c)
        if self.expand == "frames":
            f = TMOD["f"]
            if f * tpf != n or f < 2:
                return self.seq(x)
            return self.seq(small).index_select(axis, _tmod_frame_idx(TMOD["f"], x.device))
        return self.seq(small).index_select(axis, _tmod_idx(n, tpf, x.device))


class _TxtProj:
    """`text_embedding` with the FIRST Linear re-laid out for skinny-M (`--txtp`).

    Installed per `pre_dit` call, in the instance __dict__, exactly like `_RowDedup`, in place of
    `WanVideoDiT.text_embedding` = `Sequential(Linear(4096,3072), GELU(tanh), Linear(3072,3072))`.
    Its first Linear is `MatMul([1,129,4096], [4096,3072])`, and clDNN's `jit:gemm:any` re-streams
    the 25.2 MB weight table for the odd M=129 (540 us/GMAC, ~13x the sibling 294-token GEMM).  Only
    the *layout* of that one GEMM changes here -- weights, bias, GELU and the second Linear are the
    repo's own objects, so it is the same math on the same data (bit-identical in fp32 except for
    split-K, which re-associates the accumulator).

    `mode` (0 = off, the shipping graph):
      1 pad M up to the next multiple of 8 with zeros (`cat`), slice the output back   [136 for 129]
      2 same padding, done with `F.pad` (ONNX `Pad` -> clDNN `border_gpu_ref` instead of `Concat`)
      3 split K in 2 -> two MatMuls of K=2048 summed
      4 split K in 4 -> four MatMuls of K=1024 summed
      5 transposed product `(W[N,K] @ x^T[K,M])^T`
      6 squeeze the batch dim so the operand is 2-D `129x4096` (different kernel-selection path)
      7 1x1 `Convolution` form (`x` viewed as NCHW `[1,K,M,1]`, weight `[N,K,1,1]`)
      8 pad M up to the next multiple of 32 (160 for 129), like mode 1
    Every mode is guarded on the exact shape/structure of the module and the input; anything else
    runs `self.seq(x)`, the untouched repo expression.
    """

    def __init__(self, seq: nn.Module, mode: int) -> None:
        self.seq = seq
        self.mode = int(mode)

    def _applicable(self, x: torch.Tensor) -> bool:
        seq = self.seq
        if self.mode == 0 or x.dim() != 3 or int(x.shape[0]) != 1 or len(seq) != 3:
            return False
        lin0, act, lin2 = seq[0], seq[1], seq[2]
        return (
            isinstance(lin0, nn.Linear)
            and lin0.bias is not None
            and type(act).__name__ == "GELU"
            and isinstance(lin2, nn.Linear)
            and int(lin0.out_features) == int(lin2.in_features)
            and int(x.shape[2]) == int(lin0.in_features)
            and int(x.shape[1]) >= 8
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.seq
        if not self._applicable(x):
            return seq(x)  # verbatim repo expression
        lin0, act, lin2 = seq[0], seq[1], seq[2]
        w, bias, m = lin0.weight, lin0.bias, int(x.shape[1])
        mode = self.mode
        if mode in (1, 2, 8):
            align = {1: 8, 2: 8, 8: 32}[mode]
            pad = (-m) % align
            if pad == 0:
                return seq(x)
            if mode == 2:
                xp = F.pad(x, (0, 0, 0, pad))
            else:  # constant zeros -> clDNN `Concat`
                z = torch.zeros((int(x.shape[0]), pad, int(x.shape[2])), dtype=x.dtype, device=x.device)
                xp = torch.cat([x, z], dim=1)
            return lin2(act(F.linear(xp, w, bias).narrow(1, 0, m)))
        if mode in (3, 4):
            parts, k = (2 if mode == 3 else 4), int(w.shape[1])
            if k % parts:
                return seq(x)
            kh = k // parts
            y = None
            for i in range(parts):
                part = F.linear(x.narrow(2, i * kh, kh), w.narrow(1, i * kh, kh))
                y = part if y is None else y + part
            return lin2(act(y + bias))
        if mode == 5:
            return lin2(act(torch.matmul(w, x.transpose(1, 2)).transpose(1, 2) + bias))
        if mode == 6:
            return lin2(act(F.linear(x.squeeze(0), w, bias).unsqueeze(0)))
        if mode == 7:
            xc = x.transpose(1, 2).unsqueeze(-1)  # [B,K,M,1]
            y = F.conv2d(xc, w.reshape(w.shape[0], w.shape[1], 1, 1), bias)
            return lin2(act(y.squeeze(-1).transpose(1, 2)))  # [B,M,N]
        return seq(x)


def _pre_dit_txtp(mode: int):
    """`pre_dit` wrapper that shadows `text_embedding` with `_TxtProj` for the duration of the call.

    Wraps whatever `WanVideoDiT.pre_dit` currently is, so it composes with `pre_dit_tmod2` (install
    this one *after* that one).  The shadow lives in the instance __dict__ only while the original
    `pre_dit` runs, so nothing else in the process ever sees the re-laid-out module.
    """
    prev = wvd.WanVideoDiT.pre_dit

    def pre_dit_txtp(self, *args, **kwargs):
        te = getattr(self, "text_embedding", None)
        if not isinstance(te, nn.Sequential):
            return prev(self, *args, **kwargs)
        object.__setattr__(self, "text_embedding", _TxtProj(te, mode))
        try:
            return prev(self, *args, **kwargs)
        finally:
            self.__dict__.pop("text_embedding", None)  # look up through to _modules again

    pre_dit_txtp.__name__ = f"pre_dit_txtp{mode}"
    return pre_dit_txtp


TXTP_MODES = {
    1: "pad M to next x8 via cat",
    2: "pad M to next x8 via F.pad",
    3: "split K into 2",
    4: "split K into 4",
    5: "transposed (W @ x^T)^T",
    6: "2-D operand (squeeze batch)",
    7: "1x1 Convolution",
    8: "pad M to next x32",
}

CTXPAD_ALIGN_DEFAULT = 8  # `--ctxpad 1` -> pad the text stream to the next multiple of this


def _ctxpad_pair(ctx, msk, align: int):
    """Pad a `[B,L,D]` context and its `[B,L]` mask to L' = ceil(L/align)*align (`--ctxpad`).

    Returns `(ctx, msk)` UNCHANGED (identity, so the caller can tell) unless the pad applies.  What
    makes it a numerical no-op:
      * `context` pad rows are zeros and no downstream op reduces across the token axis, so the value
        they carry (a constant out of `text_embedding`) can not leak.
      * the mask pad value means "attend to nothing": `-1e4` (finite, so fp16-safe) for a float mask,
        `False` for a bool one -- the two conventions `VideoPrefill.forward` / `flash_attention`
        already use.  Softmax then gets score + (-1e4) -> exp() underflows to exactly 0.
      * the mask is REQUIRED: with `context_mask=None` `pre_dit` would synthesise an ALL-KEEP mask of
        the padded length, i.e. the pad keys would really be attended -> a different answer.
      * a float mask is assumed ADDITIVE (0 = keep, -1e4 = drop), which is what every exported
        caller passes; a bool mask is converted downstream by `flash_attention`.
    Guards: 3-D context, mask shape == context.shape[:2], float/bool mask, L >= 8, align >= 2.
    Anything else returns the inputs verbatim, so an unexpected workload cannot silently get
    different numbers.

    What it cannot be made of: `exp(-1e4)` is exactly 0, but the device's softmax/P@V kernels block
    by key count, so 136 keys vs 129 re-associates the sums (~1 ulp per element, against ~3e-02 if
    the pad keys were attended).  Not removable -- any padding changes the key count -- and it is
    what `--verify`'s min_cos measures on the GPU.

    Constants are built with `torch.zeros` / `torch.full` on a static shape, so they fold to ONNX
    `Const` nodes; nothing here may use `repeat_interleave` (it crashes torch.onnx.export's
    constant folder).
    """
    align = int(align)
    if align < 2 or not isinstance(ctx, torch.Tensor) or ctx.dim() != 3 or not msk_is_padgable(msk, ctx):
        return ctx, msk
    b, m = int(ctx.shape[0]), int(ctx.shape[1])
    pad = (-m) % align
    if pad == 0 or m < 8:
        return ctx, msk
    ctx_p = torch.cat([ctx, torch.zeros((b, pad, int(ctx.shape[2])), dtype=ctx.dtype, device=ctx.device)], dim=1)
    if msk.dtype == torch.bool:
        pad_row = torch.zeros((b, pad), dtype=torch.bool, device=msk.device)
    else:
        pad_row = torch.full((b, pad), NEG_INF_MASK, dtype=msk.dtype, device=msk.device)
    return ctx_p, torch.cat([msk, pad_row], dim=1)


def msk_is_padgable(msk, ctx) -> bool:
    """True if `msk` is a bool/float `[B, L]` mask matching `ctx`'s (B, L); None is NOT padgable."""
    return (
        isinstance(msk, torch.Tensor) and msk.dim() == 2 and tuple(msk.shape) == tuple(ctx.shape[:2]) and (msk.dtype == torch.bool or msk.is_floating_point())
    )


def _sparse_action_dit_cls():
    """`SparseActionDiT` or None -- imported lazily so a video-only export never needs the module."""
    try:
        from fasterwam.models.wan22.sparse_action_dit import SparseActionDiT

        return SparseActionDiT
    except Exception:  # pragma: no cover
        return None


def _pre_dit_ctxpad(align: int = CTXPAD_ALIGN_DEFAULT, cls: type | None = None):
    """`pre_dit` wrapper that pads the TEXT STREAM, not the graph interface (`--ctxpad`).

    `cls` selects the expert whose `pre_dit` gets wrapped -- `wvd.WanVideoDiT` (default) or
    `sad.SparseActionDiT`, which has its own `pre_dit` and is the odd-M victim of the same effect.
    Both have the identical signature `(tokens, timestep, context, context_mask=None)` and feed the
    padded pair through the SAME consumer (`Mot._apply_expert_post_block` ->
    `block.cross_attn(..., ctx_mask=...)` -> additive-mask `flash_attention`), which is what makes
    the pad a no-op for either.  Patching the expert that is not being exported is inert.

    Why: the context token count is ODD (L = 129), and clDNN's `jit:gemm:any` re-streams the weight
    table for odd/skinny M.  Every one of the 57 `1x129x3072 @ 3072x3072` GEMMs (text_embedding's
    2nd Linear plus the k AND v projections of all 28 cross-attentions) reads the SAME
    `pre["context"]` tensor as its A operand, so padding the stream ONCE at its entry point converts
    all 57 to M=136 and pays the padding glue exactly once.  The pad is created INSIDE the graph, on
    `pre_dit`'s own arguments, so the exported interface (`context [1,129,4096]` in, the 16 fused K/V
    out) is untouched and no runtime needs to know.

    Why this is exact: the cross-attention path applies no RoPE and no reduction over keys (RoPE
    lives only on the 294 video tokens, norm_q/norm_k are RMSNorms over channels, `_fuse_video_kv`
    caches the SELF-attention k/v), and the `--modg` modulation guards key on `mod.shape[1] == f` /
    `x.shape[1] == f*tpf`, which 136 padded context rows can neither match nor defeat.

    Wraps whatever `cls.pre_dit` currently is, so it composes with `pre_dit_tmod2` and
    `pre_dit_txtp` in either install order.  Anything unexpected -> `prev()` verbatim.
    """
    cls = wvd.WanVideoDiT if cls is None else cls
    prev = cls.pre_dit

    def pre_dit_ctxpad(self, *args, **kwargs):
        ctx_kw, msk_kw = "context" in kwargs, "context_mask" in kwargs
        ctx = kwargs["context"] if ctx_kw else (args[2] if len(args) > 2 else None)
        msk = kwargs["context_mask"] if msk_kw else (args[3] if len(args) > 3 else None)
        ctx_p, msk_p = _ctxpad_pair(ctx, msk, align)
        if ctx_p is ctx:  # nothing to pad -> verbatim call
            return prev(self, *args, **kwargs)
        a, kw = list(args), dict(kwargs)
        for name, pos, val, was_kw in (("context", 2, ctx_p, ctx_kw), ("context_mask", 3, msk_p, msk_kw)):
            if val is None:
                continue
            if was_kw or len(a) <= pos:
                kw[name] = val
            else:
                a[pos] = val  # keep the caller's binding style
        return prev(self, *a, **kw)

    pre_dit_ctxpad.__name__ = f"pre_dit_ctxpad{align}"
    return pre_dit_ctxpad


# ----------------------------------------------------------------------------- monkeypatches
def patch_all(sin64: bool = True, tmod2: bool = False, modg: bool = False, txtp: int = 0, ctxpad: int = 0) -> None:
    """Real-valued RoPE + additive float masks + optional fp64 sinusoidal embedding.

    `tmod2` computes the video expert's `t_mod` from its 2 distinct timesteps instead of all 294
    (see `pre_dit_tmod2`); `modg` (= A1, needs `tmod2`) keeps it as one row per *latent frame*.
    All default off, so a caller that does not ask gets the untouched repo path.
    """
    if modg and not tmod2:
        raise ValueError("modg (A1) needs tmod2 (A2): the 2-row timestep producer comes first")
    if not ORIG:
        ORIG["rope"] = wvd.rope_apply
        ORIG["pcf"] = wvd.precompute_freqs_cis
        ORIG["fa"] = wvd.flash_attention
        ORIG["sin"] = wvd.sinusoidal_embedding_1d
        ORIG["avgdown"] = AvgDown3D.forward
        ORIG["predit"] = getattr(wvd.WanVideoDiT, "pre_dit", None)
        ORIG["sad_predit"] = getattr(_sparse_action_dit_cls(), "pre_dit", None)
        ORIG["modulate"] = getattr(wvd, "modulate", None)
        ORIG["gate"] = getattr(wvd.GateModule, "forward", None)
    acc = torch.float64 if sin64 else torch.float32

    # --- AvgDown3D: kill the size-1 ReduceMean that the intel_gpu plugin cannot lower --------
    # Repo tail is `x.view(...); return x.mean(dim=2)`.  The last encoder downsample has
    # group_size == 1, so the average is a no-op -- but the GPU plugin dies on it ("Failed to select
    # implementation for ... ReduceMean type: reduce").  Reducing a size-1 axis is the identity, and
    # group_size > 1 keeps the repo's mean(dim=2) verbatim, so the output is bit-identical.
    def avgdown3d_forward(self: AvgDown3D, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        B, C, T, H, W = x.shape
        ft, fs, g = self.factor_t, self.factor_s, self.group_size
        Tt, Hh, Ww = T // ft, H // fs, W // fs
        x = x.view(B, C, Tt, ft, Hh, fs, Ww, fs)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(B, C * self.factor, Tt, Hh, Ww)
        x = x.view(B, self.out_channels, g, Tt, Hh, Ww)
        if g == 1:
            return x.view(B, self.out_channels, Tt, Hh, Ww)
        return x.mean(dim=2)

    def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
        # angles in fp64, then cos/sin in fp64, stored packed fp32: [end, dim//2, 2]
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].double() / dim))
        ang = torch.outer(torch.arange(end, dtype=torch.float64), freqs)
        return torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1).to(torch.float32)

    def rope_apply(x, freqs, num_heads):
        """The repo's packed-pair rotation, made real-valued -- the ONE RoPE form this exporter emits.

        `cos`/`sin` come from the packed `[end, dim//2, 2]` table above and the two elements of every
        rotation pair stay adjacent in the head, which is the trace OpenVINO's `RoPEFusion` matches
        (`RoPEFusionPackedPairs`) and turns into one `ocl::rope::opt` kernel.  Do not reshape or
        re-order the head layout here: the fused kernel is only selected for this form.
        """
        b, s = x.shape[0], x.shape[1]
        hd = x.shape[-1] // num_heads
        xr = x.reshape(b, s, num_heads, hd // 2, 2)
        cs = freqs.reshape(s, 1, hd // 2, 2).to(x.dtype)
        c, sn = cs[..., 0], cs[..., 1]
        x0, x1 = xr[..., 0], xr[..., 1]
        out = torch.stack([x0 * c - x1 * sn, x0 * sn + x1 * c], dim=-1)
        return out.reshape(b, s, -1)

    def flash_attention(q, k, v, num_heads, ctx_mask=None, compatibility_mode=True):
        from einops import rearrange

        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        if ctx_mask is not None and ctx_mask.dtype == torch.bool:
            ctx_mask = (ctx_mask.to(q.dtype) - 1.0) * (-NEG_INF_MASK)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask)
        return rearrange(x, "b n s d -> b s (n d)", n=num_heads)

    def sinusoidal_embedding_1d(dim, position):
        pos = position.type(acc)
        sinusoid = torch.outer(pos, torch.pow(torch.tensor(10000.0, dtype=acc), -torch.arange(dim // 2, dtype=acc, device=pos.device).div(dim // 2)))
        x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
        return x.to(position.dtype)

    # --- A2: video-expert `t_mod` from 2 distinct timesteps instead of all 294 ----------------
    # `pre_dit` builds token_timesteps = ones(B, f, tpf) * t and zeroes frame 0, so the M = B*f*tpf
    # token timesteps hold exactly TWO distinct values (0 and t).  sinusoidal_embedding_1d ->
    # time_embedding -> time_projection are row-independent, so evaluating them on [0, t] and
    # gathering back to B*f*tpf rows is exact (same values, same fp64 accumulation) while t_mod keeps
    # the shape and dtype every consumer expects.  That M=2 table is also what unlocks A1 below.
    sin_impl = sinusoidal_embedding_1d

    def sinusoidal_embedding_1d_tmod2(dim, position):
        """`sinusoidal_embedding_1d` for the (2-valued) token-timestep call; else untouched."""
        n, tpf = TMOD.get("rows", (0, 0))
        if not TMOD.get("on") or int(dim) != TMOD["expect"].get(2) or position.dim() != 1 or int(position.shape[0]) != n or tpf < 1:
            return sin_impl(dim, position)
        small = torch.cat([position.narrow(0, 0, 1), position.narrow(0, tpf, 1)], dim=0)  # [0, t]
        return sin_impl(dim, small).index_select(0, _tmod_idx(n, tpf, position.device))

    orig_predit = ORIG["predit"]

    def pre_dit_tmod2(self, *args, **kwargs):
        """`WanVideoDiT.pre_dit` with the t_mod producer squeezed to M=2 (see the note above).

        Only the row structure of `token_timesteps` is assumed; the maths is the repo's own code, so
        any other workload takes the verbatim repo path.  `time_embedding` / `time_projection` are
        shadowed in the *instance* __dict__ (nn.Module.__setattr__ refuses to reassign a registered
        submodule), so state_dict and the exported weights stay untouched; `finally` undoes it.
        """
        x = kwargs.get("x", args[0] if args else None)
        ts = kwargs.get("timestep", args[1] if len(args) > 1 else None)
        ok = (
            x is not None
            and ts is not None
            and bool(kwargs.get("fuse_vae_embedding_in_latents", False))
            and bool(getattr(self, "seperated_timestep", False))
            and int(x.shape[0]) == 1
            and int(x.shape[2]) >= 2
        )
        if ok:
            patch_h, patch_w = int(self.patch_size[1]), int(self.patch_size[2])
            tpf = (int(x.shape[3]) // patch_h) * (int(x.shape[4]) // patch_w)
            ok = tpf >= 1 and int(ts.numel()) == 1
        if not ok:
            return orig_predit(self, *args, **kwargs)
        TMOD["rows"] = (int(x.shape[2]) * tpf, tpf)
        TMOD["f"] = int(x.shape[2])
        TMOD["expect"] = {2: int(self.freq_dim), 3: int(self.hidden_dim)}
        held, shadowed = {}, {}
        for name in ("time_embedding", "time_projection"):
            held[name] = getattr(self, name)
            shadowed[name] = name in self.__dict__  # nn.Module keeps it in _modules instead
            expand = "frames" if (modg and name == "time_projection") else "tokens"
            object.__setattr__(self, name, _RowDedup(held[name], expand))
        TMOD["on"] = True
        try:
            return orig_predit(self, *args, **kwargs)
        finally:
            TMOD["on"] = False
            for name, mod in held.items():  # undo the shadow, exactly as found
                if shadowed[name]:
                    object.__setattr__(self, name, mod)
                else:
                    self.__dict__.pop(name, None)  # look up through to _modules again

    wvd.precompute_freqs_cis = precompute_freqs_cis
    wvd.rope_apply = rope_apply
    wvd.flash_attention = flash_attention
    wvd.sinusoidal_embedding_1d = sinusoidal_embedding_1d
    wvv.AvgDown3D.forward = avgdown3d_forward

    # --- A1 (`--modg`): keep `t_mod` per LATENT FRAME and broadcast it against reshaped tokens ----
    # MoT._split_modulation is rank-generic: with t_mod [1,f,6,C] it returns 6 chunks of [1,f,C], so
    # only its two consumers need to know the token axis is now (f, tpf) instead of (f*tpf):
    # `modulate` and `GateModule.forward`.  Reshaping x to (B,f,tpf,C) turns the per-token
    # scale/shift/gate into a [B,f,1,C] broadcast, which deletes the per-block `modulation + t_mod`
    # adds and the per-token modulation reads; the arithmetic per element is unchanged, so the
    # result is bit-identical.
    if modg:

        def _frame_split(x: torch.Tensor, mod: torch.Tensor):
            """(B, f*tpf, C) + its (B, f, C) modulation -> ((B,f,tpf,C), (B,f,1,C)); None if not that.

            Keyed on shapes: the modulation has exactly TMOD["f"] rows (one per latent frame) while `x`
            still carries f*tpf tokens; per-token modulation (the `--modg 0` case) and the action
            expert's [1,1,C] broadcast return None, so the caller runs the repo expression verbatim.
            A shape-only guard cannot separate the video case from an action-expert call that happens
            to have f*tpf == its own token count, which is safe: folding rows into (f, tpf) IS the
            per-token expansion there.
            """
            f = int(TMOD.get("f", 0))
            tpf = int(TMOD.get("rows", (0, 0))[1])
            if (
                x.dim() != 3
                or mod.dim() != 3
                or f < 2
                or tpf < 1
                or int(mod.shape[1]) != f
                or int(mod.shape[0]) != int(x.shape[0])
                or int(mod.shape[2]) != int(x.shape[2])
                or int(x.shape[1]) != f * tpf
            ):
                return None
            return (x.reshape(x.shape[0], f, tpf, x.shape[2]), mod.reshape(mod.shape[0], f, 1, mod.shape[2]))

        def modulate_modg(x, shift, scale):
            xs, sv = _frame_split(x, shift) or (None, None)
            xc, cv = _frame_split(x, scale) or (None, None)
            if xs is None or sv is None or xc is None or cv is None:
                return x * (1 + scale) + shift  # verbatim repo expression
            return (xs * (1 + cv) + sv).reshape(x.shape)

        def gate_modg(self, x, gate, residual):
            xs, gv = _frame_split(x, gate) or (None, None)
            rs, _ = _frame_split(residual, gate) or (None, None)
            if xs is None or gv is None or rs is None:
                return x + gate * residual  # verbatim repo expression
            return (xs + gv * rs).reshape(x.shape)

        wvd.modulate = modulate_modg
        wvd.GateModule.forward = gate_modg
    if tmod2:
        wvd.sinusoidal_embedding_1d = sinusoidal_embedding_1d_tmod2
        wvd.WanVideoDiT.pre_dit = pre_dit_tmod2
    if int(txtp):
        # must come after the tmod2 install: it wraps whatever pre_dit is now (see _pre_dit_txtp)
        print(f"[ov] txtp={txtp}: text_embedding first Linear -> {TXTP_MODES.get(int(txtp), '?')} " f"(default 0 = untouched graph)", flush=True)
        wvd.WanVideoDiT.pre_dit = _pre_dit_txtp(int(txtp))
    if int(ctxpad):
        # outermost: pads pre_dit's own `context`/`context_mask` arguments, so it reaches whichever
        # wrapper (txtp / tmod2 / the repo method) is installed below it.  Default 0 -> untouched.
        align = int(ctxpad) if int(ctxpad) >= 2 else CTXPAD_ALIGN_DEFAULT
        print(
            f"[ov] ctxpad={ctxpad}: context/context_mask padded to a multiple of {align} INSIDE the "
            f"graph, cross-attn mask extended with {NEG_INF_MASK:g} on BOTH experts "
            f"(WanVideoDiT + SparseActionDiT) (default 0 = untouched graph)",
            flush=True,
        )
        wvd.WanVideoDiT.pre_dit = _pre_dit_ctxpad(align)
        sad_cls = _sparse_action_dit_cls()
        if sad_cls is not None:  # TASK D: the ACTION expert has its own pre_dit, and
            sad_cls.pre_dit = _pre_dit_ctxpad(align, sad_cls)  # its text projection is the odd-M victim
    # `from .x import y` copies already made by other modules must be re-pointed too.
    import fasterwam.models.wan22.mot as mot_mod
    import fasterwam.models.wan22.sparse_mot as smot_mod
    import fasterwam.models.wan22.sparse_action_dit as sad_mod
    import fasterwam.models.wan22.wan_video_text_encoder as wte_mod

    for mod in (mot_mod, smot_mod):
        if hasattr(mod, "rope_apply"):
            mod.rope_apply = rope_apply
        if hasattr(mod, "flash_attention"):
            mod.flash_attention = flash_attention
    if hasattr(sad_mod, "sinusoidal_embedding_1d"):
        sad_mod.sinusoidal_embedding_1d = sinusoidal_embedding_1d
    if hasattr(wte_mod, "precompute_freqs_cis"):
        wte_mod.precompute_freqs_cis = precompute_freqs_cis
    if modg:  # `from .wan_video_dit import modulate` copies must be re-pointed too
        for mod in (mot_mod, sad_mod):
            if hasattr(mod, "modulate"):
                mod.modulate = modulate_modg
    if hasattr(wvd, "WanVideoDiT"):
        pass  # video expert uses module globals -> already patched


def rebuild_freqs(model) -> None:
    """Expert RoPE tables are plain attributes (not buffers), so they were built by the
    ORIGINAL complex function at construction time. Recompute them with the patched one."""
    ae = getattr(model, "action_expert", None)
    if ae is not None and hasattr(ae, "freqs"):
        ae.freqs = wvd.precompute_freqs_cis(int(ae.attn_head_dim), end=int(ae.freqs.shape[0]))
    ve = getattr(model, "video_expert", None)
    if ve is not None and hasattr(ve, "freqs"):
        end = int(ve.freqs[0].shape[0]) if isinstance(ve.freqs, tuple) else 1024
        ve.freqs = wvd.precompute_freqs_cis_3d(int(ve.attn_head_dim), end=end)


def build(args) -> tuple:
    """Build FasterWAM with the real checkpoint in fp32 (the `build_ckpt` recipe above)."""
    cfg = load_cfg("fasterwam", getattr(args, "task", None))
    _ns, spec = make_spec("fasterwam", cfg, getattr(args, "task", None), action_horizon=None, num_inference_steps=args.steps, synthetic_seed=0)
    nargs = SimpleNamespace(ckpt=args.model_dir, load_text_encoder=False)
    model, facts = build_ckpt(nargs, cfg, torch.float32)
    model.eval()
    # torch.onnx.export re-enables grad while tracing, which makes `param.to(...)` inside the
    # repo's blocks a grad-tracking tensor the tracer refuses to bake as a constant.
    for _p in model.parameters():
        _p.requires_grad_(False)
    torch.set_grad_enabled(False)
    return model, spec, facts


# ------------------------------------------------------------------------------- wrappers
class ActionStep(nn.Module):
    """One sparse-action-expert denoising step; repo path reused, masks baked as constants."""

    def __init__(self, model, masks, ctx_mask, video_seq_len, cond_layers):
        super().__init__()
        self._m = [model]  # plain attr: keep 5 B video expert out of our state_dict
        self.video_seq_len = int(video_seq_len)
        self.cond_layers = list(cond_layers)
        # bool [S,S] -> additive fp32 [S,S] constants (export-friendly, no bool SDPA mask)
        add = [(m.to(torch.float32) - 1.0) * (-NEG_INF_MASK) for m in masks]
        for i, t in enumerate(add):
            self.register_buffer(f"mask_{i}", t, persistent=False)
        self.register_buffer("ctx_mask", ctx_mask.to(torch.bool), persistent=False)

    def forward(self, latents_action, t, context, *kvs):
        model = self._m[0]
        n = model.mot.num_layers
        cache: list = [None] * n
        for i, layer in enumerate(self.cond_layers):
            cache[layer] = {"k": kvs[2 * i], "v": kvs[2 * i + 1]}
        masks = [getattr(self, f"mask_{i}") for i in range(n)]
        return model._predict_action_noise_with_cache(
            latents_action=latents_action,
            timestep_action=t,
            context=context,
            context_mask=self.ctx_mask,
            video_kv_cache=cache,
            attention_mask=masks,
            video_seq_len=self.video_seq_len,
        )


class VaeEncode1(nn.Module):
    """Single-frame Wan2.2-TI2V-5B VAE encode: [1,3,1,H,W] -> [1,48,1,H/16,W/16]."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae
        self._n_conv = count_conv3d(vae.model.encoder)
        self.register_buffer("mean", vae.mean.clone().float(), persistent=False)
        self.register_buffer("inv_std", (1.0 / vae.std.clone().float()), persistent=False)

    def forward(self, x):
        xm = patchify(x, patch_size=2)  # [1,12,1,H/2,W/2]
        out, _, _ = self.vae.model.encoder(xm[:, :, :1, :, :], feat_cache=[None] * self._n_conv, feat_idx=[0])
        mu, _logvar = self.vae.model.conv1(out).chunk(2, dim=1)
        z = self.mean.shape[0]
        mu = (mu - self.mean.view(1, z, 1, 1, 1)) * self.inv_std.view(1, z, 1, 1, 1)
        return mu


class VideoPrefill(nn.Module):
    """Video-expert prefill: patchify + per-token time/text embedding + `layers` blocks.

    Reuses the repo's own MoT helpers in exactly the order `SparseMoT.prefill_video_cache` uses
    them, so `layers=None` (30) IS the full video unit and a smaller N is a strict prefix of the same
    graph.  Outputs: fused K/V for every condition layer inside the slice, then the block-(N-1)
    hidden state (verification only; the production graph drops it).
    """

    def __init__(self, model, video_mask: torch.Tensor, layers=None, out_hidden: bool = True):
        super().__init__()
        self._m = [model]  # keep the 5 B expert out of state_dict
        self.layers = None if layers is None else int(layers)
        self.out_hidden = bool(out_hidden)
        # bool [S,S] self-attn mask -> additive fp32 constant (export-friendly, no bool SDPA mask)
        self.register_buffer("vmask", (video_mask.to(torch.float32) - 1.0) * (-NEG_INF_MASK), persistent=False)

    def forward(self, latents, t, context, ctx_mask):
        model = self._m[0]
        ve, mot = model.video_expert, model.mot
        fuse = bool(getattr(ve, "fuse_vae_embedding_in_latents", False))
        # context mask arrives 1.0/0.0 (bool is awkward as an ONNX input) -> additive, in the
        # activation dtype (fp16 when the graph was traced with half weights; SDPA requires the
        # float attn_mask to match the query dtype exactly)
        ctx_add = (ctx_mask.to(latents.dtype) - 1.0) * (-NEG_INF_MASK)
        pre = ve.pre_dit(x=latents, timestep=t, context=context, context_mask=ctx_add, action=None, fuse_vae_embedding_in_latents=fuse)
        x = pre["tokens"]
        payload = {"context": pre["context"], "mask": pre["context_mask"]}
        n = int(mot.num_layers) if self.layers is None else min(int(self.layers), int(mot.num_layers))
        outs: list = []
        interval: list = []
        for layer_idx in range(n):
            block = ve.blocks[layer_idx]
            q, k, v, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp, use_gc = mot._build_expert_attention_io(
                expert=ve, block=block, x=x, freqs=pre["freqs"], t_mod=pre["t_mod"]
            )
            interval.append({"k": k, "v": v})
            mixed = mot._mixed_attention_with_num_heads(q_cat=q, k_cat=k, v_cat=v, attention_mask=self.vmask.to(q.dtype), num_heads=mot.num_heads)
            x = mot._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gc,
                mixed_slice=mixed,
                context_payload=payload,
            )
            if layer_idx in mot.condition_layer_set:
                kv = mot._fuse_video_kv(layer_idx, interval)
                interval = []
                outs += [kv["k"], kv["v"]]
        return tuple(outs + ([x] if self.out_hidden else []))


def derive_action_ref(model, spec, inputs, seed: int = 1234) -> dict:
    """Replay infer_action_one_pass_future_cache up to the first action step (repo code, unpatched)."""
    dev = torch.device("cpu")
    dt = model.torch_dtype
    torch.manual_seed(seed)
    img = inputs["input_image"]
    first_frame = model._encode_input_image_latents_tensor(input_image=img, tiled=False)
    latent_t = (spec.num_video_frames - 1) // model.vae.temporal_downsample_factor + 1
    lh = int(img.shape[-2]) // model.vae.upsampling_factor
    lw = int(img.shape[-1]) // model.vae.upsampling_factor
    latents_video = torch.randn((1, model.vae.model.z_dim, latent_t, lh, lw), dtype=torch.float32).to(dt)
    latents_video[:, :, 0:1] = first_frame.clone()
    latents_action = torch.randn((1, spec.action_horizon, model.action_expert.action_dim), dtype=torch.float32).to(dt)
    proprio = inputs["proprio"].to(dt)
    context = inputs["context"].to(dt)
    context_mask = inputs["context_mask"].to(torch.bool)
    context, context_mask = model._append_proprio_to_context(context, context_mask, proprio)
    fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    sched = model.infer_video_scheduler.build_inference_schedule(num_inference_steps=10, device=dev, dtype=dt)
    t_video = sched[0][0].unsqueeze(0).to(dt)
    pre = model.video_expert.pre_dit(
        x=latents_video, timestep=t_video, context=context, context_mask=context_mask, action=None, fuse_vae_embedding_in_latents=fuse
    )
    vs = int(pre["tokens"].shape[1])
    tpf = int(pre["meta"]["tokens_per_frame"])
    masks = model._build_mot_attention_masks(video_seq_len=vs, action_seq_len=latents_action.shape[1], video_tokens_per_frame=tpf, device=dev)
    vmask = model._build_video_attention_mask(video_seq_len=vs, video_tokens_per_frame=tpf, device=dev)
    kv = model.mot.prefill_video_cache(
        video_tokens=pre["tokens"],
        video_freqs=pre["freqs"],
        video_t_mod=pre["t_mod"],
        video_context_payload={"context": pre["context"], "mask": pre["context_mask"]},
        video_attention_mask=vmask,
    )
    asch = model.infer_action_scheduler.build_inference_schedule(num_inference_steps=10, device=dev, dtype=dt)
    t_action = asch[0][0].unsqueeze(0).to(dt)
    pred = model._predict_action_noise_with_cache(
        latents_action=latents_action,
        timestep_action=t_action,
        context=context,
        context_mask=context_mask,
        video_kv_cache=kv,
        attention_mask=masks,
        video_seq_len=vs,
    )
    cond = [i for i, e in enumerate(kv) if e is not None]
    return {
        "latents_action": latents_action.float().cpu(),
        "t": t_action.float().cpu(),
        "context": context.float().cpu(),
        "ctx_mask": context_mask.cpu(),
        "kv_k": [kv[i]["k"].float().cpu() for i in cond],
        "kv_v": [kv[i]["v"].float().cpu() for i in cond],
        "masks": [m.cpu() for m in masks],
        "video_seq_len": vs,
        "cond_layers": cond,
        "timesteps_all": asch[0].float().cpu(),
        "pred": pred.float().cpu(),
    }


def derive_vae_ref(model, inputs) -> dict:
    img = inputs["input_image"]  # [1,3,H,W] as fed to infer_action_*
    z = model._encode_input_image_latents_tensor(input_image=img, tiled=False)
    x = img.float().unsqueeze(2).cpu()  # [1,3,1,H,W] = the graph input
    return {"x": x, "z": z.float().cpu()}


# ------------------------------------------------------------------------------- metrics
def derive_video_ref(model, spec, inputs, keep_blocks: int = 8, seed: int = 1234) -> dict:
    """Unpatched repo video prefill + a spy on MoT._apply_expert_post_block, so each layer's
    output token state is captured for slice verification (the MoT path never calls block(...),
    so nn.Module hooks on the blocks would not fire)."""
    import types  # noqa: F401

    dev = torch.device("cpu")
    dt = model.torch_dtype
    captured: list = []
    cls = type(model.mot)
    orig_post = cls._apply_expert_post_block

    def spy(**kw):
        out = orig_post(**kw)
        captured.append(out.detach().float().cpu())
        return out

    model.mot._apply_expert_post_block = spy
    try:
        torch.manual_seed(seed)
        img = inputs["input_image"]
        first_frame = model._encode_input_image_latents_tensor(input_image=img, tiled=False)
        latent_t = (spec.num_video_frames - 1) // model.vae.temporal_downsample_factor + 1
        lh = int(img.shape[-2]) // model.vae.upsampling_factor
        lw = int(img.shape[-1]) // model.vae.upsampling_factor
        latents_video = torch.randn((1, model.vae.model.z_dim, latent_t, lh, lw), dtype=torch.float32).to(dt)
        latents_video[:, :, 0:1] = first_frame.clone()
        proprio = inputs["proprio"].to(dt)
        context = inputs["context"].to(dt)
        context_mask = inputs["context_mask"].to(torch.bool)
        context, context_mask = model._append_proprio_to_context(context, context_mask, proprio)
        fuse = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
        sched = model.infer_video_scheduler.build_inference_schedule(num_inference_steps=10, device=dev, dtype=dt)
        t_video = sched[0][0].unsqueeze(0).to(dt)
        pre = model.video_expert.pre_dit(
            x=latents_video, timestep=t_video, context=context, context_mask=context_mask, action=None, fuse_vae_embedding_in_latents=fuse
        )
        vs = int(pre["tokens"].shape[1])
        tpf = int(pre["meta"]["tokens_per_frame"])
        vmask = model._build_video_attention_mask(video_seq_len=vs, video_tokens_per_frame=tpf, device=dev)
        kv = model.mot.prefill_video_cache(
            video_tokens=pre["tokens"],
            video_freqs=pre["freqs"],
            video_t_mod=pre["t_mod"],
            video_context_payload={"context": pre["context"], "mask": pre["context_mask"]},
            video_attention_mask=vmask,
        )
    finally:
        try:
            del model.mot._apply_expert_post_block
        except Exception:  # noqa: BLE001
            pass
    cond = [i for i, e in enumerate(kv) if e is not None]
    return {
        "latents": latents_video.float().cpu(),
        "t": t_video.float().cpu(),
        "context": context.float().cpu(),
        "ctx_mask": context_mask.float().cpu(),  # fp32 1.0/0.0 graph input
        "ctx_mask_bool": context_mask.cpu(),
        "vmask": vmask.cpu(),
        "video_seq_len": vs,
        "cond_layers": cond,
        "kv_k": [kv[i]["k"].float().cpu() for i in cond],
        "kv_v": [kv[i]["v"].float().cpu() for i in cond],
        "blk_out": [t for t in captured[:keep_blocks]],
    }


def metrics(ref: torch.Tensor, got: torch.Tensor) -> dict:
    a = ref.detach().double().reshape(-1)
    b = got.detach().double().reshape(-1)
    d = (a - b).abs()
    denom = a.abs().clamp_min(1e-6)
    cos = float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-30))
    amax = float(a.abs().max())
    return {
        "max_abs": float(d.max()),
        "max_rel": float((d / denom).max()),
        "rmse": float((d * d).mean().sqrt()),
        "cos": cos,
        "ref_absmax": amax,
        "rel_to_range": float(d.max() / max(amax, 1e-30)),
    }


def fmt(m: dict) -> str:
    return f"maxabs={m['max_abs']:.3e} maxrel={m['max_rel']:.3e} " f"maxrel_over_outrange={m['rel_to_range']:.3e} rmse={m['rmse']:.3e} cos={m['cos']:.9f}"


# ------------------------------------------------------------------------------- export/bench
def export(wrapper: nn.Module, sample: tuple, onnx_dir: Path, names: dict, tag: str) -> dict:
    # torch's ONNX exporter writes big initializers as ONE FILE PER TENSOR next to the .onnx,
    # so give each unit its own clean directory and count everything in it.
    onnx_dir = onnx_dir / tag
    for stale in onnx_dir.glob("*"):
        stale.unlink() if stale.is_file() else None
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / f"{tag}.onnx"
    t0 = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            wrapper, sample, str(onnx_path), opset_version=17, dynamo=False, input_names=names["in"], output_names=names["out"], do_constant_folding=True
        )
    export_s = time.perf_counter() - t0
    rss_cur, rss_peak = rss_mb()
    onnx_mb = sum(f.stat().st_size for f in onnx_dir.rglob("*") if f.is_file()) / 1e6
    n_files = sum(1 for f in onnx_dir.rglob("*") if f.is_file())
    return {"onnx": onnx_path, "onnx_mb": onnx_mb, "export_s": export_s, "n_files": n_files, "rss_after_cur_mb": rss_cur, "rss_peak_mb": rss_peak}


# ---- fp16 graph interfaces (--fp16-io, DEFAULT ON for fp16 IRs) -----------------------------
# `compress_to_fp16` only converts the WEIGHTS, so the graph still declares f32 inputs/outputs and the
# plugin casts every bulk tensor at the boundary (the 16 video K/V outputs feeding 16 action inputs,
# re-cast on each of the 10 steps).  Declaring the bulk tensors f16 removes that, with explicit
# Convert nodes rather than PrePostProcessor (whose build() also constant-folds the graph).  It is
# applied right after `read_model`, so the fold and the INT8 passes inherit it.
# Kept f32 on purpose: video `timestep` (fp16 spacing near t=1000 is 0.5) and the action unit's
# `latents_action` / `t` / `pred` (the host accumulates the Euler state in f32).
FP16_KEEP_IN = {"video": {"timestep"}, "action": {"latents_action", "t"}}
FP16_KEEP_OUT = {"action": {"pred"}}


def _iface_unit(tag: str) -> str:
    return "video" if tag.startswith("video") else tag


def set_fp16_interface(model, unit: str) -> dict:
    """Insert Convert nodes so every f32 input/output of `model` is f16, except the FP16_KEEP_* tensors.

    Names, order and shapes of the interface are unchanged (+1 op per converted tensor).  Returns
    {"in": [...], "out": [...]} with the names that became f16.
    """
    from openvino import Type
    from openvino import opset13 as ops

    keep_in, keep_out = FP16_KEEP_IN.get(unit, set()), FP16_KEEP_OUT.get(unit, set())
    changed = {"in": [], "out": []}
    for idx, prm in enumerate(list(model.get_parameters())):
        name = prm.get_output_tensor(0).get_any_name()
        if prm.get_output_element_type(0) != Type.f32 or name in keep_in:
            continue
        new = ops.parameter(prm.get_output_partial_shape(0), Type.f16, name=prm.get_friendly_name())
        new.output(0).get_tensor().set_names(set(prm.output(0).get_names()))
        conv = ops.convert(new, Type.f32)
        for tin in list(prm.output(0).get_target_inputs()):
            tin.replace_source_output(conv.output(0))
        model.replace_parameter(idx, new)
        changed["in"].append(name)
    for res in model.get_results():
        src = res.input_value(0)
        names = set(res.output(0).get_names()) or set(src.get_names())
        name = sorted(names)[0] if names else res.get_friendly_name()
        if src.get_element_type() != Type.f32 or name in keep_out:
            continue
        conv = ops.convert(src, Type.f16)
        src.get_tensor().set_names(set())
        conv.output(0).get_tensor().set_names(names)
        res.input(0).replace_source_output(conv.output(0))
        changed["out"].append(name)
    model.validate_nodes_and_infer_types()
    return changed


def feed_arrays(model, sample) -> list:
    """The sample tensors as numpy arrays, each in the element type the model DECLARES for that input."""
    out = []
    for prm, t in zip(model.inputs, sample):
        et = str(prm.get_element_type())
        dt = {"<Type: 'float16'>": np.float16, "<Type: 'float32'>": np.float32}.get(et)
        a = t.contiguous().numpy()
        out.append(a.astype(dt) if dt is not None and a.dtype != dt else a)
    return out


def to_ir(onnx_path: Path, ir_dir: Path, tag: str, fp16: bool, compress: bool = True, fp16_io: bool = False) -> dict:
    import openvino as ov

    core = ov.Core()
    rss_before = rss_mb()
    t0 = time.perf_counter()
    om = core.read_model(str(onnx_path))
    read_s = time.perf_counter() - t0
    rss_read = rss_mb()
    n_ops = len(om.get_ops())
    iface = set_fp16_interface(om, _iface_unit(tag)) if (fp16_io and fp16) else None
    ir_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}_{'fp16' if fp16 else 'fp32'}"
    xml = ir_dir / f"{stem}.xml"
    t0 = time.perf_counter()
    ov.save_model(om, str(xml), compress_to_fp16=bool(compress))
    save_s = time.perf_counter() - t0
    bin_mb = (ir_dir / f"{stem}.bin").stat().st_size / 1e6 if (ir_dir / f"{stem}.bin").exists() else 0.0
    t0 = time.perf_counter()
    om = core.read_model(str(xml))
    read_ir_s = time.perf_counter() - t0
    rss_reload = rss_mb()
    return {
        "core": core,
        "model": om,
        "xml": xml,
        "n_ops": n_ops,
        "fp16_io": iface,
        "read_s": round(read_s, 2),
        "save_s": round(save_s, 2),
        "read_ir_s": round(read_ir_s, 2),
        "bin_mb": bin_mb,
        "stem": stem,
        "rss_read_model_mb": [rss_read[0], max(rss_read[1], rss_before[1])],
        "rss_reload_mb": [rss_reload[0], max(rss_reload[1], rss_read[1])],
    }


# ---- INT8 weight compression (DEFAULT ON for action + video) --------------------------------
# Both big units are weight-byte-bound, so weight-only INT8 (no activation calibration, no data)
# halves the bytes and the GPU plugin folds the compressed-weight pattern (`Constant i8 -> Convert
# f16 -> Subtract(zp) -> Multiply(scale) -> MatMul`; NNCF 3.4 INT8_SYM writes i8 weights) into its
# `FullyConnectedCompressed` primitive.
NNCF_VERSION = "3.4.0"


def nncf_or_die(flag: str = "--action-int8", no_flag: str = "--no-action-int8", remedy: str | None = None):
    """Import nncf, or fail the export loudly with the exact remedy (never silently ship fp16)."""
    import sys as _sys

    try:
        import nncf  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"[ov] {flag}: `import nncf` failed in THIS interpreter "
            f"({_sys.executable}): {type(exc).__name__}: {exc}\n"
            "     This INT8 step is ON by default; it is not optional silent behaviour.\n"
            "     Remedy (one of):\n"
            f"       1. {_sys.executable} -m pip install 'nncf=={NNCF_VERSION}'   "
            "   # then re-run this export\n"
            "       2. run the export under a python that already has nncf==3.4.0 + the same "
            "OpenVINO build (the compression is serialised by OvWriter, so mixing OV versions "
            "changes the .bin bytes)\n"
            f"       3. {remedy or no_flag}"
            "   (explicitly ship the fp16 graph: no compression)\n"
            "     Reference envs: nncf 3.4.0 + OpenVINO master (pip), nncf 3.4.0 + "
            "OpenVINO 2026.4.1, and the FasterWAM repo's own torch venv with nncf installed."
        )
    import nncf

    return nncf


def _const_b_matmuls(model) -> list:
    """`(friendly_name, shape)` of every MatMul whose B input is a 2-D Constant (the weight)."""
    out = []
    for o in model.get_ordered_ops():
        if o.get_type_name() != "MatMul":
            continue
        src = o.inputs()[1].get_source_output()
        if src.get_node().get_type_name() != "Constant":
            continue
        sh = tuple(int(str(d)) for d in src.get_partial_shape())
        if len(sh) == 2:
            out.append((o.get_friendly_name(), sh))
    return out


# Every op NNCF may treat as a weight holder (same list as the video-compression script's
# the script that produced the promoted video bytes: for each of these take the FIRST input that is a
# static `Constant`).  The video profile builds its `ignored_scope` from exactly this enumeration, so
# changing it changes the compressed bytes.
_WEIGHTY_OPS = {
    "MatMul",
    "Gather",
    "Convolution",
    "GroupConvolution",
    "ConvolutionBackpropData",
    "GroupConvolutionBackpropData",
    "MatMulInteger",
    "FullyConnected",
    "EmbeddingBagOffsetsSum",
}

# ---- weight-only INT8 profiles ----------------------------------------------------------------
# One recipe for both units (`INT8_SYM`, ratio 1.0, group_size -1, subset_size 1, data-free); the
# profiles differ in whether the non-target weight holders are named in NNCF's `ignored_scope`, in the
# node counts that prove the scope, and in the OPT-IN archive name.
#   ACTION: NNCF leaves the action unit's few non-2-D constants alone, so `ignored_scope` stays None.
#   VIDEO : 287 MatMul targets plus the Gather tables and the one Conv filter, which NNCF WOULD
#           compress unless named -- a GRAPH-DEPENDENT count, so derived (`_derive_ignored`).
PROFILE_ACTION = {
    "name": "action",
    "flag": "--action-int8",
    "no_flag": "--no-action-int8",
    "archive": "ir_fp16",
    "ignore_by_name": False,
    "expect_targets": None,  # caller-dependent: 219 for the exported action graph
    "expect_matmuls": None,
    "expect_ignored": None,
}
PROFILE_VIDEO = {
    "name": "video",
    "flag": "--video-int8",
    "no_flag": "--no-video-int8",
    "archive": "ir_pre_video_int8",
    "ignore_by_name": True,
    # 228 x 3072^2 + 28 x 3072->14336 + 28 x 14336->3072 + 3072->18432 + 4096->3072 + 256->3072
    "expect_targets": 287,
    "expect_matmuls": 399,  # the 112 dynamic-B (attention / q.k^T) MatMuls stay MatMuls
    # NB: no `expect_ignored` literal.  How many weight nodes fall OUTSIDE the 287 targets depends on
    # the graph (the packed-pair RoPE the exporter emits adds 2 scalar-index `Gather`s per RoPE site,
    # so 57 sites take 147 -> 261), so the count is derived from the IR being compressed
    # (`_derive_ignored`) and only the ROLE set is asserted (`_IGNORED_ROLES`).  An explicit
    # `VIDEO_INT8_EXPECT="287,399,<n>"` still overrides it, as a documented escape hatch.
    "expect_ignored": None,
    "ignored_roles": ("Gather", "Convolution", "GroupConvolution"),
}


def _profile_expect(profile: dict) -> tuple:
    """`(targets, matmuls, ignored)` expected for this profile; overridable for a fresh config.

    `VIDEO_INT8_EXPECT="287,399,262"` lets an intentional export with a different flag set still
    ship, and prints what it overrode; the normal path asserts the ignored nodes' role set plus the
    two graph-independent counts (287 targets, 399 MatMuls) instead.
    """
    exp = (profile["expect_targets"], profile["expect_matmuls"], profile["expect_ignored"])
    raw = os.environ.get("VIDEO_INT8_EXPECT")
    if raw and profile["name"] == "video":
        exp = tuple(int(x) for x in raw.split(","))
        print(f"[ov] {profile['flag']}: VIDEO_INT8_EXPECT override -> targets/matmuls/ignored={exp}", flush=True)
    return exp


def _weight_nodes(model) -> list:
    """`(name, type, const_port, shape, element_type)` for every weight-bearing node.

    Same enumeration as the video-compression script's; used to (a) build the video
    `ignored_scope` by name and (b) prove afterwards that those weights were left alone.
    """
    out = []
    for o in model.get_ordered_ops():
        tn = o.get_type_name()
        if tn not in _WEIGHTY_OPS:
            continue
        for pi, inp in enumerate(o.inputs()):
            src = inp.get_source_output()
            if src.get_node().get_type_name() != "Constant":
                continue
            ps = src.get_partial_shape()
            if not ps.is_static:
                continue
            out.append((o.get_friendly_name(), tn, pi, tuple(int(str(d)) for d in ps), src.get_element_type()))
            break
    return out


# The op types that may legitimately appear in the video unit's `ignored_scope`, i.e. the weight
# holders NNCF must leave in fp16: `Gather` (the RoPE index/frequency tables -- int64 INDEX data, not
# weights; quantising one corrupts the model, which is why they have to be named at all) and
# `(Group)Convolution` (the video unit's single fp16 VAE-side conv filter).  This role SET is the
# graph-independent half of the scope guard; the COUNT is derived from the IR (`_derive_ignored`).
_IGNORED_ROLES = ("Gather", "Convolution", "GroupConvolution")

_ET_SHORT = {
    "int64_t": "int64",
    "int32_t": "int32",
    "float16": "f16",
    "float32": "f32",
    "uint8_t": "u8",
    "int8_t": "i8",
}


def _et_short(et) -> str:
    """Short, build-independent name for an element type (`<Type: 'int64_t'>` -> `int64`).

    NB `str(ov.Type)` spells `<Type: 'uint8_t'>` on the 2026.5 build and `uint8` elsewhere, so the
    quoted spelling is unwrapped before mapping.
    """
    s = str(et)
    if "'" in s:
        s = s.split("'")[1]
    return _ET_SHORT.get(s, s)


def _ignored_role(type_name: str, et) -> str:
    """Role label of an ignored weight node, e.g. `Gather(int64)` or `Convolution(f16)`."""
    return f"{type_name}({_et_short(et)})"


def _role_allowed(role: str, profile: dict) -> bool:
    """True when this ignored-node role may legitimately stay uncompressed.

    A `Gather` table must be INDEX data (int64): a floating-point Gather table would be a real weight
    table, and excluding it would be a silent scope regression rather than the intended "do not
    quantise the RoPE tables".  Convolutions are allowed by role, not by count.
    """
    tn, _, et = role.partition("(")
    if tn not in profile.get("ignored_roles", ()):
        return False
    return et.startswith("int64") if tn == "Gather" else True


def _derive_ignored(model, target_names) -> dict:
    """`{role: count}` of the weight nodes that must stay uncompressed, DERIVED from the IR.

    Walks exactly the `_weight_nodes` enumeration the `ignored_scope` is built from and buckets the
    nodes that are not compression targets by role (`_ignored_role`).

    Derived and not a literal because the count is a property of the GRAPH, not of the INT8 recipe:
    the packed-pair RoPE appends 2 scalar-index `Gather`s per site, so a literal count aborts an
    export for a graph that is perfectly fine.  The graph-independent facts (399 MatMuls, 287
    constant-B targets) stay hard-coded in `PROFILE_VIDEO` and are still asserted.
    """
    roles = {}
    for name, tn, pi, shape, et in _weight_nodes(model):
        if name in target_names:
            continue
        role = _ignored_role(tn, et)
        roles[role] = roles.get(role, 0) + 1
    return roles


def finalize_ir_names(xml: Path, unit: str, precision: str, bin_before: float | None = None) -> dict:
    """Give a finished IR the precision's own file names -- atomically, and always.

    to_ir() saves `<unit>_fp16.{xml,bin}` whatever the weights are, and leaving the rename to the
    caller is what once let a stale, uncompressed `<unit>_int8.bin` outlive a failed INT8 attempt and
    be presented as the INT8 set.  So here:

      * `os.replace` -- atomic (no half-renamed pair) and OVERWRITING, so a stale destination can not
        outlive the bytes that replace it;
      * the other precision's pair in the SAME directory is removed: one graph per directory;
      * asserts xml and bin exist and are non-empty, and -- for INT8, when the pre-compression size
        is known -- that the bin is ~half of it (0.40..0.62 x the fp16 bin).

    Args:
        xml: the IR as the export/compression left it (usually `<unit>_fp16.xml`).
        unit: the file stem prefix used for the graph (`vae`, `video`, `action`, `video_slice3`).
        precision: `int8` when the bytes were compressed, `fp16`/`fp32` otherwise (then only the
            existence checks and the stale-pair cleanup run -- there is nothing to rename).
        bin_before: `.bin` bytes before compression; omitted, a stale fp16/fp32 sibling still on disk
            is used, else the ratio check is skipped.

    Returns:
        `{"xml", "bin_mb", "fp16_bin_mb", "ratio", "removed"}` -- sizes in MB, ratio bin/fp16bin.
    """
    xml = Path(xml)
    bin_path = xml.with_suffix(".bin")
    want_xml = xml.with_name(f"{unit}_{precision}.xml")
    want_bin = want_xml.with_suffix(".bin")
    # every OTHER precision's pair for this unit in this directory is a stale version of the graph
    stale = [xml.with_name(f"{unit}_{p}{ext}") for p in ("fp16", "fp32", "int8") if p != precision for ext in (".xml", ".bin")]
    assert xml.is_file(), f"{xml}: the export did not produce this IR"
    assert bin_path.is_file(), f"{bin_path}: the export did not produce the weights of {xml.name}"
    src_bytes = bin_path.stat().st_size
    assert src_bytes > 0, f"{bin_path}: 0-byte weights -- the IR was not written"
    if bin_before is None:  # an uncompressed pair still on disk is the honest reference
        for p in [xml.with_name(f"{unit}_{q}.bin") for q in ("fp16", "fp32")]:
            if p.is_file() and p.stat().st_size:
                bin_before = float(p.stat().st_size)
                break
    renamed = xml.name != want_xml.name
    if renamed:
        print(f"[ov] {unit}: IR {xml.name} -> {want_xml.name} (bin {src_bytes / 1e6:.1f} MB, xml {xml.stat().st_size / 1e6:.1f} MB)", flush=True)
        os.replace(str(xml), str(want_xml))  # atomic AND overwriting: no stale pair can survive
        os.replace(str(bin_path), str(want_bin))
    removed = []
    for p in stale:
        if p.is_file() and p != want_xml and p != want_bin:
            removed.append((p.name, p.stat().st_size))
            p.unlink()
    for name, size in removed:
        print(f"[ov] {unit}: removed the stale counterpart {name} ({size / 1e6:.1f} MB -- not this graph)", flush=True)
    assert want_xml.is_file() and want_bin.is_file(), f"{want_xml}: rename left no IR on disk"
    new_bytes = want_bin.stat().st_size
    assert new_bytes > 0 and want_xml.stat().st_size > 0, f"{want_xml}: empty IR on disk"
    # the bin may only wear an INT8 name when it really is ~half of the fp16 bin.  No ratio for an
    # uncompressed graph (fp16/fp32): there is nothing to compare it against.
    ratio = (new_bytes / bin_before) if (bin_before and precision not in ("fp16", "fp32")) else None
    if ratio is not None:
        assert 0.40 <= ratio <= 0.62, (
            f"{want_bin}: {new_bytes / 1e6:.1f} MB INT8 bin is {ratio:.3f} x the {bin_before / 1e6:.1f} MB "
            f"fp16 bin -- that is not a compressed graph, so the bytes under the '{precision}' name "
            "are not the INT8 graph (a leftover fp16/partial file survived an earlier attempt)"
        )
    tail = f"" if ratio is None else f" (x{ratio:.3f} of fp16 {bin_before / 1e6:.1f} MB)"
    print(f"[ov] {unit}: {want_xml.name} in place: bin {src_bytes / 1e6:.1f} -> {new_bytes / 1e6:.1f} MB{tail}", flush=True)
    return {
        "xml": str(want_xml),
        "bin_mb": round(new_bytes / 1e6, 1),
        "fp16_bin_mb": round(bin_before / 1e6, 1) if bin_before else None,
        "ratio": None if ratio is None else round(ratio, 4),
        "removed": [n for n, _ in removed],
    }


def _keep_fp16_archive() -> bool:
    """True when the caller asked for the pre-promotion fp16 IRs to be KEPT (default: no).

    Set `FWAM_KEEP_FP16_ARCHIVE=1` to archive instead of deleting.  Nothing else changes: the same
    env var covers the action and the video unit.
    """
    return os.environ.get("FWAM_KEEP_FP16_ARCHIVE", "").strip().lower() not in ("", "0", "false", "no", "off")


def _compress_action_ir(xml: Path, archive_dir: Path | None, compress: bool, nncf, profile: dict = PROFILE_ACTION) -> dict:
    """Weight-only INT8 one IR in place, dropping the fp16 bytes unless an archive is asked for.

    The fp16 pair is parked by RENAME before anything is written -- into `archive_dir` when one is
    given, otherwise as `<stem>.fp16tmp.{xml,bin}` in the SAME directory (no extra disk).  With no
    archive it is an intermediate: unlinked once the INT8 graph is written, restored if
    compression/save fails.

    Asserts afterwards that (a) the bin shrank to ~half, (b) no MatMul keeps a 2-D `Constant` B (that
    is the one the plugin would NOT fuse), (c) the reloaded graph still has all its MatMuls, and
    (d, video profile only) the explicitly ignored Gather/Conv weight holders are still uncompressed
    and number what `_derive_ignored` found.  A failure in the POST-write asserts leaves the fp16
    pair as `<stem>.fp16tmp.*` next to the IR (the error is raised, nothing pretends otherwise);
    `rm */*.fp16tmp.*` then re-export.
    """
    import openvino as ov

    xml = Path(xml)
    flag = profile["flag"]
    bin_path = xml.with_suffix(".bin")
    if archive_dir is not None:
        archive_dir = Path(archive_dir)
        archive_dir.mkdir(parents=True, exist_ok=True)
    bin_before = bin_path.stat().st_size
    dur = time.perf_counter()
    core = ov.Core()
    model = core.read_model(str(xml))  # mmap of the .bin we are about to move
    read_s = time.perf_counter() - dur
    cands = _const_b_matmuls(model)
    assert cands, f"{xml.name}: no constant-B MatMul found -- is this really a " f"{profile['name']} IR?"
    n_mm_before = sum(1 for o in model.get_ordered_ops() if o.get_type_name() == "MatMul")
    # ---- the declared scope, checked BEFORE anything is written --------------------------
    exp_targets, exp_matmuls, exp_ignored = _profile_expect(profile)
    ignored, derived = [], {}
    n_derived = 0
    if profile["ignore_by_name"]:
        target_names = {n for n, _ in cands}
        wn = _weight_nodes(model)
        ignored = [n for n, tn, pi, sh, et in wn if n not in target_names]
        # the ignored SET is asserted by ROLE; its SIZE is derived from this very graph, because it
        # moves with the graph (2 scalar-index Gathers per RoPE site) -- see `_derive_ignored`
        derived = _derive_ignored(model, target_names)
        n_derived = sum(derived.values())
        roles = ", ".join(f"{r}={c}" for r, c in sorted(derived.items()))
        print(
            f"[ov] {flag}: {len(wn)} weight-bearing nodes -> {len(cands)} targets, {len(ignored)} explicitly ignored "
            f"[{roles}] (derived from the IR, not a literal)",
            flush=True,
        )
        unexpected = sorted(r for r in derived if not _role_allowed(r, profile))
        assert not unexpected, (
            f"{xml.name}: the INT8 scope would ignore weight-node role(s) {unexpected}, which is not "
            f"in {list(profile.get('ignored_roles', ()))}\n"
            f"    derived roles: {derived}"
            "\n    Only int64 Gather index/frequency tables (RoPE) and (Group)Convolution filters may "
            "stay uncompressed: an ignored MatMul is a weight the INT8 arm would silently lose."
        )
        assert len(ignored) == n_derived, f"{xml.name}: {len(ignored)} ignored nodes but roles sum to {n_derived} ({derived})"
        if exp_targets is not None:
            assert len(cands) == exp_targets, (
                f"{xml.name}: {len(cands)} constant-B MatMuls, expected {exp_targets} for the "
                f"{profile['name']} profile (this is the promoted scope; set "
                f'VIDEO_INT8_EXPECT="targets,matmuls,ignored" if this export really is a '
                "different graph)"
                f"\n    observed: targets={len(cands)} matmuls={n_mm_before} ignored={len(ignored)} "
                f"(derived {n_derived}: {derived})"
            )
        if exp_ignored is not None:  # explicit VIDEO_INT8_EXPECT escape hatch
            assert len(ignored) == exp_ignored, (
                f"{xml.name}: VIDEO_INT8_EXPECT wants {exp_ignored} ignored weight nodes, observed "
                f"{len(ignored)} (derived from the IR: {n_derived} {derived}).  Either the override is "
                "stale or the graph is not the one it was calibrated for -- drop the override to use "
                "the derived scope, or recompute the roles above"
            )
    if exp_matmuls is not None:
        assert n_mm_before == exp_matmuls, f"{xml.name}: {n_mm_before} MatMuls, expected {exp_matmuls} for the " f"{profile['name']} profile"
    # park the fp16 bytes by RENAME: into the archive when one was asked for, else beside itself
    keep_fp16 = archive_dir is not None
    park_dir = archive_dir if keep_fp16 else xml.parent
    park_xml = park_dir / (xml.name if keep_fp16 else f"{xml.stem}.fp16tmp.xml")
    park_bin = park_dir / (bin_path.name if keep_fp16 else f"{xml.stem}.fp16tmp.bin")
    os.replace(str(xml), str(park_xml))
    os.replace(str(bin_path), str(park_bin))
    # compress the already-loaded in-memory model and write the SAME filenames back
    tmp_xml = xml.with_name(xml.stem + ".i8tmp.xml")
    try:
        t0 = time.perf_counter()
        cm = nncf.compress_weights(
            model,
            mode=nncf.CompressWeightsMode.INT8_SYM,
            ratio=1.0,
            group_size=-1,
            ignored_scope=nncf.IgnoredScope(names=ignored) if ignored else None,
            all_layers=None,
            subset_size=1,
        )
        comp_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        ov.save_model(cm, str(tmp_xml), compress_to_fp16=bool(compress))
        save_s = time.perf_counter() - t0
        os.replace(str(tmp_xml), str(xml))
        os.replace(str(tmp_xml.with_suffix(".bin")), str(bin_path))
        del cm, model
    except BaseException:
        # rollback: drop the half-written INT8 bytes and put the fp16 pair back where it was
        for p in (xml, bin_path, tmp_xml, tmp_xml.with_suffix(".bin")):
            if p.exists():
                p.unlink()
        os.replace(str(park_xml), str(xml))
        os.replace(str(park_bin), str(bin_path))
        raise
    # ---- verification of the bytes that are now in place
    # After compression a MatMul's B input is no longer a Constant but
    # `Convert(i8 weights) -> Subtract(zp) -> Multiply(scale) -> MatMul`, so count the INT8 WEIGHT
    # constants instead (one [K,N] i8 constant per compressed MatMul with NNCF 3.4 INT8_SYM).  Both
    # axes must be > 1:
    # the per-row/per-channel zero-points are [1,N] (action unit) or [K,1] (video unit), and the
    # scales are float.  NB: str(element_type) spells `<Type: 'uint8_t'>` on the 2026.5 build and
    # `<Type: uint8>` elsewhere -- compare via ov.Type, never by string.
    om = core.read_model(str(xml))  # the bytes that are now on disk
    u8t = (ov.Type.u8, ov.Type.i8)
    n_u8 = 0
    for o in om.get_ordered_ops():
        if o.get_type_name() != "Constant" or o.get_output_element_type(0) not in u8t:
            continue
        sh = tuple(int(str(d)) for d in o.get_output_partial_shape(0))
        if len(sh) == 2 and sh[0] > 1 and sh[1] > 1:
            n_u8 += 1
    n_mm = sum(1 for o in om.get_ordered_ops() if o.get_type_name() == "MatMul")
    assert n_mm == n_mm_before, f"{xml.name}: MatMul count {n_mm_before} -> {n_mm}"
    # what the GPU plugin matches: B is no longer a Constant but the tail of a dequant chain.
    # NB this count is a FLOOR, not the target count: on the video unit it reads 343 = 287
    # compressed + the 56 q/k projection MatMuls whose B was already a `Multiply`, so assert
    # `>=` targets, never `==`.
    n_dq = 0
    for o in om.get_ordered_ops():
        if o.get_type_name() != "MatMul":
            continue
        if o.inputs()[1].get_source_output().get_node().get_type_name() in ("Multiply", "Convert", "Subtract"):
            n_dq += 1
    bin_after = bin_path.stat().st_size
    ratio = bin_after / max(bin_before, 1)
    n_cb_after = len(_const_b_matmuls(om))
    assert n_cb_after == 0, (
        f"{xml.name}: {n_cb_after} MatMuls still have a Constant B (all {len(cands)} targets must be "
        "dequant chains; a surviving Constant weight is one the plugin will NOT fuse into "
        "FullyConnectedCompressed)"
    )
    assert n_dq >= len(cands), f"{xml.name}: {n_dq} MatMuls have a dequant-chain B input, expected " f">= {len(cands)}"
    assert len(cands) <= n_u8 <= len(cands) + 16, (
        f"{xml.name}: {n_u8} u8/i8 weight constants for {len(cands)} target MatMuls " f"({flag} expects ~one per compressed MatMul plus a few NNCF extras)"
    )
    # ---- (d) the EXPLICITLY IGNORED weight holders must be untouched ---------------------
    # After compression a target MatMul has no Constant input left, so `_weight_nodes` now returns
    # exactly the ignored ones: for the video unit the int64 `Gather` index/frequency tables + the
    # fp16 `Convolution` filter (count: whatever `_derive_ignored` found in this graph).  They must
    # still be uncompressed -- a quantised Gather table or
    # Conv filter would be out-of-scope weight loss the latency measurement could not explain.
    n_kept, kept_types = 0, {}
    if profile["ignore_by_name"]:
        wn_after = _weight_nodes(om)
        n_kept = len(wn_after)
        bad = [(n, tn, str(et)) for n, tn, pi, sh, et in wn_after if et in u8t]
        assert not bad, (
            f"{xml.name}: {len(bad)} ignored weight node(s) were compressed anyway " f"({[b[0] for b in bad[:4]]}) -- the ignored_scope did not take"
        )
        for n, tn, pi, sh, et in wn_after:
            kept_types[str(et)] = kept_types.get(str(et), 0) + 1
        # observed vs DERIVED -- the message prints both, so a graph change is diagnosable
        assert n_kept == n_derived, (
            f"{xml.name}: {n_kept} weight-bearing nodes still hold a Constant weight, but the IR had "
            f"{n_derived} non-target weight nodes before compression ({derived}) -- either a node that "
            f"should have been compressed was skipped, or one that should have been kept was folded "
            f"away; the other {len(cands)} MatMul weights are u8 dequant chains now"
        )
        if exp_ignored is not None:  # explicit VIDEO_INT8_EXPECT escape hatch
            assert n_kept == exp_ignored, (
                f"{xml.name}: VIDEO_INT8_EXPECT wants {exp_ignored} kept weight nodes, observed " f"{n_kept} (derived {n_derived}: {derived})"
            )
        print(f"[ov] {flag}: ignored weight nodes kept uncompressed: observed {n_kept} / derived {n_derived} {derived}", flush=True)
    assert 0.40 <= ratio <= 0.62, f"{xml.name}: bin {bin_before/1e6:.1f} -> {bin_after/1e6:.1f} MB " f"(ratio {ratio:.3f}) is not the expected ~0.50"
    if not keep_fp16:
        # the parked fp16 bytes are an intermediate: the INT8 graph is written and verified
        park_xml.unlink()
        park_bin.unlink()
        park_xml = None
    return {
        "xml": str(xml),
        "bin_mb_before": round(bin_before / 1e6, 1),
        "bin_mb_after": round(bin_after / 1e6, 1),
        "ratio": round(ratio, 4),
        "matmuls": len(cands),
        "i8_weights": n_u8,
        "dequant_b": n_dq,
        "matmuls_before": n_mm_before,
        "matmuls_after": n_mm,
        "ignored_nodes": len(ignored),
        "ignored_derived": dict(derived),
        "kept_weights": n_kept,
        "kept_types": kept_types,
        "archive": str(park_xml) if park_xml else None,
        "read_s": round(read_s, 2),
        "compress_s": round(comp_s, 2),
        "save_s": round(save_s, 2),
    }


def apply_int8(info: dict, unit: str, compress: bool = True, out_root: Path | None = None, archive_dir: Path | None = None) -> tuple:
    """INT8-compress one unit's IR in place, under the names the runtime opens.

    Writes `<unit>_int8.{xml,bin}`, renamed from the exported `<unit>_fp16.*`, and keeps no fp16
    copy -- `--no-<unit>-int8` reproduces that arm -- unless `FWAM_KEEP_FP16_ARCHIVE=1` or an
    explicit `archive_dir` / `--video-int8-archive` asks for one.  `out_root` is RESOLVED before the
    two `parent`s below, so a symlinked `--out-dir` parks the archive next to the REAL set, never
    next to the link.
    """
    profile = PROFILE_VIDEO if unit == "video" else PROFILE_ACTION
    nncf = nncf_or_die(profile["flag"], profile["no_flag"])
    xml = Path(info["xml"])
    if archive_dir is None and _keep_fp16_archive():
        if out_root is None:
            raise SystemExit(
                f"[ov] --{unit}-int8: FWAM_KEEP_FP16_ARCHIVE=1 but no --out-dir to place the fp16 " f"archive of {xml} (or pass --video-int8-archive)"
            )
        archive_dir = Path(out_root).resolve().parent.parent / profile["archive"] if unit == "video" else Path(out_root) / profile["archive"]
    t0 = time.perf_counter()
    st = _compress_action_ir(xml, archive_dir, compress, nncf, profile)
    fin = finalize_ir_names(xml, unit, "int8", bin_before=st["bin_mb_before"] * 1e6)
    xml = Path(fin["xml"])
    meta = {
        "nncf": getattr(nncf, "__version__", "?"),
        f"{unit}_fp16": st,
        "archive_dir": str(archive_dir) if archive_dir else None,
        "names": fin,
        "total_s": round(time.perf_counter() - t0, 2),
    }
    return {**info, "model": None, "bin_mb": st["bin_mb_after"], "n_ops": None, f"{unit}_int8": meta, "xml": xml}, meta


def bench_device(info: dict, device: str, ordered: list, warmup: int = 5, runs: int = 20) -> dict:
    core, om = info["core"], info["model"]
    try:
        t0 = time.perf_counter()
        cm = core.compile_model(om, device)
        compile_s = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        return {"device": device, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    if len(cm.inputs) != len(ordered):
        return {"device": device, "error": f"input count {len(cm.inputs)} != {len(ordered)}"}
    try:
        for _ in range(warmup):
            cm(ordered)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            cm(ordered)
            ts.append((time.perf_counter() - t0) * 1e3)
        return {
            "device": device,
            "mean_ms": float(np.mean(ts)),
            "min_ms": float(np.min(ts)),
            "p90_ms": float(np.percentile(ts, 90)),
            "compile_s": round(compile_s, 2),
            "rss_peak_mb": rss_mb()[1],
        }
    except Exception as exc:  # noqa: BLE001
        return {"device": device, "compile_s": round(compile_s, 2), "rss_peak_mb": rss_mb()[1], "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


LOG: dict = {}  # the run log: every `emit()` line below is also the JSON written to `logs/`


def emit(k, v) -> None:
    """Record one progress line in the run log and print it (the `[ov] ...` lines of the export)."""
    LOG[k] = v
    print(f"[ov] {k}: {v}", flush=True)


def out_paths(unit: str, layers: int, out_dir, dtype: str, trace_half: bool) -> SimpleNamespace:
    """Every on-disk path of one run, derived from the unit/flags (the ONE place that names them)."""
    tag = unit if unit != "video_slice" else f"video_slice{int(layers)}"
    fp16 = (dtype == "fp16") or bool(trace_half)
    out_root = Path(out_dir) / tag
    return SimpleNamespace(
        tag=tag,
        out_root=out_root,
        fp16=fp16,
        compress=not bool(trace_half),  # fp16-weight ONNX needs no fp16 compression
        prec="fp16w" if trace_half else dtype,
        ir_prec="fp16" if fp16 else "fp32",
        xml=out_root / f"{tag}_{'fp16' if fp16 else 'fp32'}.xml",
        manifest=out_root / "export_manifest.json",
    )


def paths_for(man: dict, args) -> SimpleNamespace:
    """The same paths, from the manifest -- which, not the CLI, is authoritative after the `onnx` step."""
    return out_paths(man["unit"], man["layers"] or int(args.layers), args.out_dir, man["dtype"], bool(man["trace_half"]))


def load_manifest(P: SimpleNamespace) -> dict:
    """The `onnx` step's hand-off; every later step reads it instead of rebuilding torch."""
    assert P.manifest.is_file(), f"{P.manifest}: no export manifest -- run `--step onnx` first (that is the step that needs torch)"
    man = json.loads(P.manifest.read_text(encoding="utf-8"))
    for key in ("unit", "dtype", "trace_half", "prec", "flags", "onnx", "ref", "names", "tag", "layers"):
        assert key in man, f"{P.manifest}: {key!r} missing -- written by an older exporter?"
    return man


def plan_from_ref(unit: str, layers: int, ref: dict) -> dict:
    """Graph inputs, interface names and torch reference outputs, from the cached reference ONLY.

    The `onnx` step needs this to build the wrapper and the `ir` step needs it to verify the
    converted graph, and both must see the SAME tensors in the SAME order -- so both take it here,
    and the `ir` step never needs torch beyond loading the reference.
    """
    if unit == "action":
        cond = ref["cond_layers"]
        names = {"in": ["latents_action", "t", "context"] + [f"kv{i}_{c}" for i in range(len(cond)) for c in ("k", "v")], "out": ["pred"]}
        sample = (ref["latents_action"], ref["t"], ref["context"], *[t for pair in zip(ref["kv_k"], ref["kv_v"]) for t in pair])
        return {"sample": sample, "names": names, "reference": ref["pred"], "ref_outputs": None, "cond": cond}
    if unit in ("video_slice", "video"):
        full = unit == "video"
        n = None if full else int(layers)
        cond_all = ref["cond_layers"]
        cond = [i for i in cond_all if full or i < n]
        names = {
            "in": ["latents", "timestep", "context", "context_mask"],
            "out": [f"kv{i}_{c}" for i in cond for c in ("k", "v")] + ([] if full else ["hidden"]),
        }
        sample = (ref["latents"], ref["t"], ref["context"], ref["ctx_mask"])
        ref_outputs = [t for pair in zip([ref["kv_k"][cond_all.index(i)] for i in cond], [ref["kv_v"][cond_all.index(i)] for i in cond]) for t in pair]
        if not full:
            ref_outputs = ref_outputs + [ref["blk_out"][n - 1]]
        return {"sample": sample, "names": names, "reference": None, "ref_outputs": ref_outputs, "cond": cond, "full": full, "n": n}
    return {"sample": (ref["x"],), "names": {"in": ["image"], "out": ["latent"]}, "reference": ref["z"], "ref_outputs": None}


def step_onnx(args, P: SimpleNamespace) -> dict:
    """Step 1: build the model + wrapper, derive/load the torch reference, trace ONNX, write the manifest."""
    art = SCRIPTS / "artifacts"
    art.mkdir(exist_ok=True, parents=True)

    # ---- reference (torch, UNPATCHED repo path) ----------------------------------
    ref_path = art / f"ov_{args.unit}{args.art_suffix}_ref.pt"
    ref = None
    if args.reuse_ref and ref_path.exists():
        ref = torch.load(str(ref_path), map_location="cpu", weights_only=False)
        emit("ref_source", f"cached {ref_path}")
    t0 = time.perf_counter()
    model, spec, facts = build(args)
    emit("build_s", round(time.perf_counter() - t0, 1))
    emit("rss_after_build_mb", rss_mb())
    emit("build_facts", {k: facts[k] for k in ("n_missing", "n_unexpected", "payload_torch_dtype")})
    if ref is None:
        dump = torch.load(args.ref, map_location="cpu", weights_only=False)
        inputs = dump["inputs"]
        emit("inputs", {k: (list(v.shape), str(v.dtype)) for k, v in inputs.items()})
        with torch.no_grad():
            if args.unit == "action":
                ref = derive_action_ref(model, spec, inputs)
            elif args.unit == "vae":
                ref = derive_vae_ref(model, inputs)
            else:
                ref = derive_video_ref(model, spec, inputs, keep_blocks=8)
        torch.save(ref, str(ref_path))
        emit("ref_saved", str(ref_path))
    if args.unit in ("video_slice", "video"):
        emit("ref_out", [[list(t.shape), float(t.sum())] for t in (ref["kv_k"][0], ref["kv_v"][-1])])
    else:
        emit("ref_out", [list(ref.get("pred", ref.get("z")).shape), float(ref.get("pred", ref.get("z")).sum())])

    if args.unit == "video":
        print("[ov] unit=video: full 30-block prefill (5 B).", flush=True)

    # ---- build wrapper (patched rope/masks), check it against the unpatched ref ---
    patch_all(
        sin64=bool(args.sin64),
        tmod2=bool(args.tmod2),
        modg=bool(args.modg),
        txtp=int(args.txtp),
        ctxpad=int(args.ctxpad),
    )
    rebuild_freqs(model)
    plan = plan_from_ref(args.unit, args.layers, ref)
    sample, names = plan["sample"], plan["names"]
    reference, ref_outputs = plan["reference"], plan["ref_outputs"]
    if args.unit == "action":
        wrapper = ActionStep(model, ref["masks"], ref["ctx_mask"], ref["video_seq_len"], plan["cond"])
    elif args.unit in ("video_slice", "video"):
        wrapper = VideoPrefill(model, ref["vmask"], layers=plan["n"], out_hidden=not plan["full"])
        emit("slice_cond_layers", plan["cond"])
        emit("slice_inputs", {k: list(v.shape) for k, v in zip(names["in"], sample)})
    elif args.vae_4d:
        patch_4d()  # the 4-D encoder is a torch wrapper: the graph is rank 4, the interface stays 5-D
        wrapper = VaeEncode1_4D(model.vae)
        emit("vae_4d", {"lib": str(Path(__file__).resolve()), "interface": list(ref["x"].shape)})
    else:
        wrapper = VaeEncode1(model.vae)
    wrapper.eval()
    if args.unit == "action":
        vs = ref["video_seq_len"]
        arow = [bool(ref["masks"][l][vs : vs + 32, : vs + 32].all()) for l in ref["cond_layers"]]
        emit("action_row_masks_all_true", arow)
        emit("ctx_mask_all_true", bool(ref["ctx_mask"].all()))

    with torch.no_grad():
        got = wrapper(*sample)
    if ref_outputs is not None:
        outs = list(got) if isinstance(got, tuple) else [got]
        worst = {"max_abs": 0.0, "max_rel": 0.0, "rel_to_range": 0.0}
        for i, (r, g) in enumerate(zip(ref_outputs, outs)):
            m = metrics(r, g)
            emit(f"torch_slice_out{i}_vs_ref", fmt(m))
            for kk in worst:
                worst[kk] = max(worst[kk], m[kk])
        m_patch = {"max_abs": worst["max_abs"], "max_rel": worst["max_rel"], "rmse": 0.0, "cos": 1.0, "rel_to_range": worst["rel_to_range"]}
        reference = ref_outputs[-1]
        got = outs[-1]
        emit("torch_slice_worst", fmt(m_patch))
    else:
        m_patch = metrics(reference, got)
        emit("torch_patched_wrapper_vs_ref", fmt(m_patch))
    print(f"[ov] ref sum={float(reference.sum()):.6f} wrapped sum={float(got.sum()):.6f} " f"shape={list(got.shape)}", flush=True)
    n_params = sum(int(x.numel()) for x in wrapper.parameters())
    emit("wrapper_params", n_params)

    # ---- optional half-precision trace ------------------------------------------
    # Tracing with fp16 weights halves ONNX/IR size and the RAM to convert it, and is what the GPU
    # plugin would do to an fp32 IR anyway (compress weights to fp16, run fp16 math).
    inp_dtype = torch.float32
    if args.trace_half:
        if args.unit in ("video_slice", "video"):
            model.video_expert.half()
        elif args.unit == "action":
            model.action_expert.half()
        wrapper = wrapper.half()  # wrapper-owned mask buffers -> fp16
        sample = tuple(t.half() if t.is_floating_point() else t for t in sample)
        inp_dtype = torch.float16
        emit("rss_after_half_mb", rss_mb())
        with torch.no_grad():
            got_h = wrapper(*sample)
        outs_h = list(got_h) if isinstance(got_h, tuple) else [got_h]
        worst = {"max_abs": 0.0, "max_rel": 0.0, "rel_to_range": 0.0}
        for i, (r, g) in enumerate(zip(ref_outputs if ref_outputs is not None else [reference], outs_h)):
            m = metrics(r, g)
            emit(f"torch_half_out{i}_vs_ref", fmt(m))
            for kk in worst:
                worst[kk] = max(worst[kk], m[kk])
        emit("torch_half_worst", fmt({**worst, "rmse": 0.0, "cos": 1.0}))

    if args.dry_run:
        print("[ov] DRY-RUN done (no ONNX).", flush=True)
        return {"stop": True}

    exp = export(wrapper, sample, P.out_root / "onnx", names, P.tag)
    emit("onnx", f"{exp['onnx']}  {exp['onnx_mb']:.1f} MB in {exp['n_files']} files " f"(graph + external data)  export {exp['export_s']:.1f}s")

    # ---- the hand-off: everything later steps need and cannot recompute without torch ----
    manifest = {
        "unit": args.unit,
        "dtype": args.dtype,
        "trace_half": bool(args.trace_half),
        "prec": P.prec,
        "flags": {
            "sin64": int(args.sin64),
            "tmod2": int(args.tmod2),
            "modg": int(args.modg),
            "txtp": int(args.txtp),
            "ctxpad": int(args.ctxpad),
            "fp16_io": bool(args.fp16_io),
            "vae_fold": bool(args.vae_fold),
            "vae_4d": bool(args.vae_4d),
            "action_int8": bool(args.action_int8),
            "video_int8": bool(args.video_int8),
            "video_int8_archive": args.video_int8_archive,
            "task": args.task,
            "model_dir": args.model_dir,
            "steps": int(args.steps),
            "art_suffix": args.art_suffix,
        },
        "onnx": str(exp["onnx"]),
        "ref": str(ref_path),
        "names": names,
        "tag": P.tag,
        "layers": int(args.layers) if args.unit == "video_slice" else None,
        # not recomputable without the model, and `--bench` reports TFLOP/s from it
        "action_expert_params": sum(int(x.numel()) for x in model.action_expert.parameters()) if args.unit == "action" else None,
    }
    P.manifest.parent.mkdir(parents=True, exist_ok=True)
    P.manifest.write_text(json.dumps(manifest, indent=1, default=str))
    return {
        "model": model,
        "wrapper": wrapper,
        "sample": sample,
        "names": names,
        "reference": reference,
        "ref_outputs": ref_outputs,
        "inp_dtype": inp_dtype,
        "ref": ref,
        "manifest": manifest,
    }


def step_ir(man: dict, args, P: SimpleNamespace) -> dict:
    """Step 2: ONNX -> IR (`to_ir`) and verify it against the cached torch reference."""
    onnx_path = Path(man["onnx"])
    assert onnx_path.is_file(), f"{onnx_path}: the ONNX scratch is gone -- run `--step onnx` again"
    assert Path(man["ref"]).is_file(), f"{man['ref']}: the cached torch reference is gone -- run `--step onnx` again"
    if bool(args.fp16_io) != bool(man["flags"]["fp16_io"]):
        print(
            f"[ov] WARNING: --fp16-io {int(bool(args.fp16_io))} disagrees with the manifest "
            f"({int(bool(man['flags']['fp16_io']))}): the graph interface must match the traced ONNX",
            flush=True,
        )
    ir = to_ir(onnx_path, P.out_root, man["tag"], P.fp16, compress=P.compress, fp16_io=bool(args.fp16_io))
    emit(
        "ir", f"{ir['xml']}  ops={ir['n_ops']}  bin={ir['bin_mb']:.1f} MB  " f"read={ir['read_s']:.1f}s save={ir['save_s']:.1f}s reload={ir['read_ir_s']:.1f}s"
    )
    emit("fp16_io", ir["fp16_io"] if ir["fp16_io"] is not None else "off (f32 interface)")
    ref = torch.load(man["ref"], map_location="cpu", weights_only=False)
    return {"ir": ir, **plan_from_ref(man["unit"], man["layers"] or int(args.layers), ref)}


def step_surgery(man: dict, args, P: SimpleNamespace, ctx: dict) -> dict:
    """Step 3: the unit's IR-level transform, between conversion and compression.

    Only the VAE has one: it folds the encoder's dead depth taps (the 4-D encoder is a torch wrapper,
    so it is part of the `onnx` step, and this step reports the skip).  `action` and `video` have no
    IR-level transform.  The fold detects an already-folded graph, so re-running the step is safe.
    """
    unit = man["unit"]
    if unit == "vae":
        if bool(man["flags"]["vae_4d"]):
            emit("vae_fold", "SKIPPED (--vae-4d): the 4-D encoder has no kernel-depth-3 taps to fold")
            return {}
        if not bool(man["flags"]["vae_fold"]):
            emit("vae_fold", "DISABLED (--no-vae-fold): unfolded pre-promotion VAE graph")
            return {}
        held = ctx.get("ir") or {}  # `--step all` still holds the graph: do not re-read its .bin
        meta = ir_surgery.apply_vae_fold(P.xml, keep_fp16_archive=_keep_fp16_archive(), core=held.get("core"), model=held.get("model"))
        emit(
            "vae_fold",
            f"{meta['macs_before_gmac']:.1f} -> {meta['macs_after_gmac']:.1f} GMAC "
            f"({meta['mac_reduction']:.2f}x), {meta['convs_folded']} convs folded, "
            f"ops {meta['ops_before']} -> {meta['ops_after']}, "
            f"bin {meta['bin_mb']:.1f} MB, kd3 left {len(meta['kd3_convs_remaining'])}",
        )
        emit("vae_fold_detail", meta)
        out = dict(ctx.get("ir") or {})
        if out:  # the in-memory graph is stale now (and `--verify`/`--bench` reload below)
            out = dict(out, model=out["core"].read_model(str(P.xml)), xml=str(P.xml), bin_mb=meta["bin_mb"])
        return {"vae_fold": meta, "ir": out} if out else {"vae_fold": meta}
    if args.step != "all":  # a no-op step must not add a line to a full run's output
        print(f"[ov] surgery: {unit} has no IR-level transform (no-op)", flush=True)
    return {}


def step_int8(man: dict, args, P: SimpleNamespace, ctx: dict) -> dict:
    """Step 4: weight-only INT8 compression, then the precision's own file names for whatever is left.

    A compressed unit is renamed by `finalize_ir_names` inside `apply_*_int8`; an uncompressed one
    (the VAE, `video_slice`, or a unit exported with `--no-*-int8`) is named here, which is also
    where a stale `<unit>_int8.*` pair from an earlier attempt is removed.
    """
    import openvino as ov

    unit = man["unit"]
    wanted = {"action": "action_int8", "video": "video_int8"}.get(unit)
    do_compress = wanted is not None and bool(man["flags"][wanted])
    ir = ctx.get("ir")
    if ir is None:  # a separate process: rebuild what the `ir` step's dict carried
        ir = {"core": ov.Core(), "model": None, "xml": str(P.xml), "n_ops": None, "bin_mb": None}
    if do_compress:
        ir, meta = apply_int8(ir, unit, compress=P.compress, out_root=P.out_root, archive_dir=args.video_int8_archive if unit == "video" else None)
        st = meta[f"{unit}_fp16"]
        emit(
            f"{unit}_int8",
            "{unit}_fp16 {before:.1f}->{after:.1f} MB (x{ratio:.3f}, {i8}/{mm} i8, "
            "{dq}/{mm} dequant-B, {ign} ignored kept {kept}, matmuls {mmb}->{mma}) | nncf {nncf} | "
            "fp16 archive {archive} | {t:.1f}s total".format(
                unit=unit,
                before=st["bin_mb_before"],
                after=st["bin_mb_after"],
                ratio=st["ratio"],
                i8=st["i8_weights"],
                mm=st["matmuls"],
                dq=st["dequant_b"],
                ign=st["ignored_nodes"],
                kept=st["kept_types"],
                mmb=st["matmuls_before"],
                mma=st["matmuls_after"],
                nncf=meta["nncf"],
                archive=meta["archive_dir"] or "none (fp16 dropped)",
                t=meta["total_s"],
            ),
        )
        emit(f"{unit}_int8_detail", meta)
        ir = dict(ir, model=ir["core"].read_model(str(ir["xml"])))  # further checks reload INT8
    elif unit in ("action", "video"):
        emit(wanted, f"DISABLED (--no-{unit}-int8): fp16 {unit} graph")
    if not do_compress:
        fin = finalize_ir_names(ir["xml"], man["tag"], P.ir_prec)
        emit("ir_names", f"{Path(fin['xml']).name}  bin {fin['bin_mb']:.1f} MB" + (f"  removed stale {fin['removed']}" if fin["removed"] else ""))
    return {"ir": ir}


def run_checks(man: dict, args, P: SimpleNamespace, ctx: dict) -> None:
    """`--verify` / `--fp64-probe` / `--bench` on the IR that is on disk NOW (i.e. after INT8)."""
    ir = ctx["ir"]
    prec = man["prec"]
    inp_dtype = ctx.get("inp_dtype", torch.float16 if man["trace_half"] else torch.float32)
    ordered = [t.contiguous().to(inp_dtype).numpy() for t in ctx["sample"]]  # order == names["in"]
    ordered = feed_arrays(ir["model"], [torch.from_numpy(a) for a in ordered])  # follow the DECLARED input element types
    reference, ref_outputs = ctx["reference"], ctx["ref_outputs"]

    if args.verify:
        # `--step all` still holds the torch model and its wrapper (the 56 GB peak) while the block below
        # compiles the same graph on the CPU - for `video` that is the 9.4 GB IR plus a compiled copy.
        # Nothing here needs torch unless `--fp64-probe` asked for a float64 comparison, so let it go.
        if not args.fp64_probe:
            ctx.pop("model", None)
            ctx.pop("wrapper", None)
            gc.collect()
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
        refs = ref_outputs if ref_outputs is not None else [reference]
        for dev in devices:
            try:
                cm = ir["core"].compile_model(ir["model"], dev)
                res = cm(ordered)
                outs = [torch.from_numpy(np.asarray(res[j]).copy()).float() for j in range(len(refs))]
                for j, (r, g) in enumerate(zip(refs, outs)):
                    m = metrics(r, g)
                    emit(f"numerics_{dev}_{prec}_out{j}", fmt(m))
                    LOG.setdefault(f"_max_{dev}", []).append(m)
                if dev == "CPU":
                    LOG["_cpu_out"] = outs[-1]
                del cm
            except Exception as exc:  # noqa: BLE001
                emit(f"numerics_{dev}_{prec}", f"FAILED {type(exc).__name__}: {str(exc)[:300]}")
        measured = []
        for dev in devices:
            if f"_max_{dev}" in LOG:
                ms = LOG.pop(f"_max_{dev}")
                measured.append(dev)
                cosines = [m["cos"] for m in ms]
                # min() would skip a NaN that is not first; a NaN is a failed comparison, not a pass
                worst_cos = min(cosines) if all(np.isfinite(cosines)) else float("nan")
                emit(
                    f"numerics_{dev}_WORST_OF_{len(ms)}",
                    "maxabs={:.3e} maxrel={:.3e} maxrel_over_outrange={:.3e} min_cos={:.9f}".format(
                        max(m["max_abs"] for m in ms), max(m["max_rel"] for m in ms), max(m["rel_to_range"] for m in ms), worst_cos
                    ),
                )
                # a check nobody can fail is not a check: the caller may hold the step to a gate
                assert args.min_cos is None or worst_cos >= args.min_cos, (
                    f"{dev}: cos {worst_cos:.9f} against the torch reference is below --min-cos {args.min_cos} "
                    "- this IR is not the graph the reference describes"
                )
        if args.min_cos is not None:
            # a device that never compiled is not evidence of anything, so it cannot pass the gate
            silent = [dev for dev in devices if dev not in measured]
            assert not silent, (
                f"--min-cos {args.min_cos}: no measurements from {silent} (see the FAILED line above) " "- the gate cannot pass on a check that did not run"
            )

    if args.fp64_probe and not man["trace_half"]:
        # Where does the residual error come from?  torch-fp64 against both the torch-fp32 reference
        # and the OpenVINO fp32 result.  Needs the wrapper, i.e. the same process as the `onnx` step.
        wrapper = ctx.get("wrapper")
        if wrapper is None:
            print("[ov] fp64_probe: skipped -- no torch wrapper in this step (use --step all)", flush=True)
        else:
            try:
                w64 = copy.deepcopy(wrapper).double()
                with torch.no_grad():
                    got64 = w64(*[t.double() for t in ctx["sample"]])
                got64 = got64.float()
                emit("fp64_vs_fp32torch", fmt(metrics(reference, got64)))
                if "_cpu_out" in LOG:
                    emit("fp64_vs_ovfp32", fmt(metrics(LOG["_cpu_out"], got64)))
                del w64
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            except Exception as exc:  # noqa: BLE001
                emit("fp64_probe", f"FAILED {type(exc).__name__}: {str(exc)[:200]}")

    if args.bench:
        flop, n_act = None, man.get("action_expert_params")
        if man["unit"] == "action" and n_act:
            flop = 2.0 * n_act * ctx["sample"][0].shape[1]  # 2 * params * tokens
            emit("action_expert_params", n_act)
        rows = {}
        for dev in [d.strip() for d in args.devices.split(",") if d.strip()]:
            r = bench_device(ir, dev, ordered, args.warmup, args.runs)
            if flop and "mean_ms" in r:
                r["tflops"] = round(flop / (r["mean_ms"] * 1e-3) / 1e12, 3)
            rows[dev] = r
            print(f"[ov] BENCH {man['unit']} {man['dtype']} {dev}: {json.dumps(r)}", flush=True)
        emit("bench", rows)
        if flop:
            emit("flop_per_step", flop)


def write_log(args, P: SimpleNamespace) -> None:
    """Write `logs/ov_<tag><suffix>_<prec>.json`; a single step merges into the run's earlier steps."""
    path = SCRIPTS / "logs" / f"ov_{P.tag}{args.art_suffix}_{P.prec}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    log = dict(LOG)
    if args.step != "all" and path.is_file():
        try:
            log = {**json.loads(path.read_text(encoding="utf-8")), **log}
        except json.JSONDecodeError:  # a half-written log from an interrupted run: start over
            pass
    with open(path, "w") as fh:
        json.dump(log, fh, indent=1, default=str)


def dump_ref(args) -> None:
    """Write an input dump for `--ref` for ANY task, without building the model.

    Only the hydra task config is read (via `prepare_inputs`, so `--task robotwin_...` yields
    input_image [1,3,384,320] / proprio [1,14] instead of LIBERO's), and the export re-derives every
    torch reference itself, so this needs neither the checkpoint nor a model build.
    """
    torch.set_grad_enabled(False)
    cfg = load_cfg(args.model, args.task)
    _ns, spec = make_spec(args.model, cfg, args.task, action_horizon=None, num_inference_steps=args.steps, synthetic_seed=args.seed)
    print(f"[ref] spec {json.dumps(spec.__dict__, default=str)}", flush=True)
    inputs = prepare_inputs(spec, torch.device("cpu"))
    inputs = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in inputs.items()}
    for k, v in inputs.items():
        print(f"[ref] {k}: {list(v.shape)} {v.dtype}", flush=True)
    out = Path(args.dump_ref)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "inputs": inputs,
            "spec": spec.__dict__,
            "kwargs": {
                "prompt": None,
                "action_horizon": int(spec.action_horizon),
                "num_video_frames": int(spec.num_video_frames),
                "num_inference_steps": int(args.steps),
                "seed": 42,
                "rand_device": "cpu",
                "tiled": False,
            },
            "note": "shape-only input dump for export --ref (no action reference stored)",
        },
        str(out),
    )
    print(f"[ref] wrote {out} ({out.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    args = parse_args()
    if args.dump_ref:
        dump_ref(args)
        return
    if not args.unit or not args.out_dir:
        raise SystemExit("[ov] --unit and --out-dir are required (except with --dump-ref)")
    torch.set_num_threads(int(args.threads))
    torch.set_grad_enabled(False)
    import warnings

    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)

    P = out_paths(args.unit, args.layers, args.out_dir, args.dtype, args.trace_half)
    man = None if args.step in ("all", "onnx") else load_manifest(P)
    if man is not None:  # the manifest, not the CLI, is authoritative for unit/layers/precision
        P = paths_for(man, args)
    LOG.clear()
    LOG.update(
        {
            "unit": args.unit,
            "layers": args.layers if args.unit == "video_slice" else None,
            "dtype": args.dtype,
            "trace_half": int(args.trace_half),
            "prec": P.prec,
            "ts": time.strftime("%F %T"),
        }
    )
    if args.step != "all":
        LOG["step"] = args.step
    checks = bool(args.verify or args.bench or args.fp64_probe)
    ctx: dict = {}

    if args.step == "all":  # the single-process path: the four steps back to back, then the checks
        ctx.update(step_onnx(args, P))
        if ctx.get("stop"):
            return
        man = ctx["manifest"]
        ctx.update(step_ir(man, args, P))
        ctx.update(step_surgery(man, args, P, ctx))
        ctx.update(step_int8(man, args, P, ctx))
        if checks:
            run_checks(man, args, P, ctx)
    elif args.step == "onnx":
        ctx.update(step_onnx(args, P))
        if ctx.get("stop"):
            return
    elif args.step == "ir":
        ctx.update(step_ir(man, args, P))
        if checks:
            run_checks(man, args, P, ctx)
    elif args.step == "surgery":
        ctx.update(step_surgery(man, args, P, ctx))
    else:
        ctx.update(step_int8(man, args, P, ctx))
    write_log(args, P)


if __name__ == "__main__":
    main()
