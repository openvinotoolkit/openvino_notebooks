"""Run and time complete KAIROS action inference, or compare saved action tensors."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch


def statistics(samples):
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite timing samples")
    return {
        "median_ms": float(np.median(values)),
        "p10_ms": float(np.percentile(values, 10)),
        "p90_ms": float(np.percentile(values, 90)),
        "samples_ms": values.tolist(),
    }


def checked_actions(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().float().cpu().numpy()
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (1, 32, 7) or not np.isfinite(value).all():
        raise ValueError(f"Expected finite normalized actions [1,32,7], got {value.shape}")
    return value


class StageTimer:
    def __init__(self, device):
        self.device = device
        self.samples = defaultdict(list)

    def synchronize(self):
        if self.device.startswith("xpu"):
            torch.xpu.synchronize(self.device)

    @contextmanager
    def __call__(self, stage, step=None):
        self.synchronize()
        started = time.perf_counter()
        yield
        self.synchronize()
        self.samples[stage].append((time.perf_counter() - started) * 1000)


def build_native(args):
    from mmengine import Config
    from wam_service.wam_infer_engine import _ensure_dist_init
    from kairos.apis.kairos_embodied_api import KairosEmbodiedAPI

    if not torch.xpu.is_available():
        raise RuntimeError("The native reference requires an available Intel XPU")
    _ensure_dist_init()
    config = Config.fromfile(str(args.repo_dir / "benchmarks/libero_plus/configs/libero_wam_infer_config_xpu.py"), lazy_import=False)
    cfg = dict(config.pipeline)
    if cfg.pop("type") != "KairosEmbodiedAPI":
        raise ValueError("Expected KairosEmbodiedAPI")
    cfg["pretrained_dit"] = str(args.checkpoint)
    cfg["pipeline_args"].update(
        stream_dit_weights=True,
        vram_management_enabled=False,
        text_encoder_device=args.qwen_device,
        vae_path=str(args.model_dir / "Wan2.1-T2V-14B/Wan2.1_VAE.pth"),
    )
    return KairosEmbodiedAPI(
        config=cfg,
        torch_dtype=getattr(torch, args.native_dtype),
        device=args.device,
    ).eval()


def build_openvino(args, timer, captures, lifetime):
    from wam_service.ov_action_pipeline import OVActionPipeline

    class TimedPipeline(OVActionPipeline):
        @contextmanager
        def component(self, name):
            @contextmanager
            def acquire():
                with timer("setup." + name):
                    if args.lifetime == "resident":
                        if name not in self.resident:
                            self.resident[name] = lifetime.enter_context(super(TimedPipeline, self).component(name))
                        infer = self.resident[name]
                    else:
                        context = super(TimedPipeline, self).component(name)
                        infer = context.__enter__()
                try:
                    yield infer
                finally:
                    if args.lifetime == "staged":
                        context.__exit__(None, None, None)

            with acquire() as original:

                def infer(inputs):
                    if name not in captures and args.capture_components:
                        directory = args.output_dir / "inputs" / name
                        directory.mkdir(parents=True)
                        captures[name] = {}
                        for key, value in inputs.items():
                            path = directory / f"{key}.npy"
                            array = np.asarray(value)
                            np.save(path, array, allow_pickle=False)
                            captures[name][key] = {"shape": list(array.shape), "dtype": str(array.dtype)}
                    with timer(name):
                        result = original(inputs)
                    cache_path = args.output_dir / "video_prefill_outputs.npz"
                    if args.capture_components and name == "video_prefill" and not cache_path.exists():
                        np.savez(cache_path, **result)
                    return result

                yield infer

    pipeline = TimedPipeline(
        args.ir_dir,
        device=args.device,
        qwen_device=args.qwen_device,
        qwen_text_only=True,
    )
    pipeline.resident = {}
    return pipeline


def benchmark_components(args, captures):
    import openvino as ov

    results = {}
    manifest = json.loads((args.ir_dir / "io_manifest.json").read_text())
    for name in captures:
        inputs = {path.stem: np.load(path, allow_pickle=False) for path in (args.output_dir / "inputs" / name).glob("*.npy")}
        core = ov.Core()
        model = core.read_model(args.ir_dir / f"{name}.xml")
        ports = manifest["components"][name]["inputs"]
        model.reshape({port: list(inputs[entry["name"]].shape) for port, entry in zip(model.inputs, ports)})
        started = time.perf_counter()
        compiled = core.compile_model(
            model,
            args.device,
            {
                "PERFORMANCE_HINT": "LATENCY",
                "NUM_STREAMS": "1",
                "INFERENCE_PRECISION_HINT": "f16" if args.device.startswith("GPU") else "f32",
                "PERF_COUNT": args.profile,
            },
        )
        compile_ms = (time.perf_counter() - started) * 1000
        request = compiled.create_infer_request()
        for port, entry in zip(compiled.inputs, ports):
            array = np.ascontiguousarray(inputs[entry["name"]], dtype=port.element_type.to_dtype())
            request.set_tensor(port, ov.Tensor(array))
        started = time.perf_counter()
        while time.perf_counter() - started < 1:
            request.infer()
        for port in compiled.outputs:
            if not np.isfinite(request.get_tensor(port).data).all():
                raise FloatingPointError(f"Nonfinite {name} warmup output")
        samples = []
        for _ in range(args.component_iterations):
            started = time.perf_counter()
            request.infer()
            samples.append((time.perf_counter() - started) * 1000)
        record = {"compile_ms": compile_ms, **statistics(samples)}
        if args.profile:
            record["profile"] = [
                {
                    "name": item.node_name,
                    "type": item.node_type,
                    "exec_type": item.exec_type,
                    "status": str(item.status),
                    "real_ms": item.real_time.total_seconds() * 1000,
                }
                for item in request.profiling_info
            ]
        results[name] = record
        del request, compiled, model, core, inputs
        gc.collect()
    return results


def benchmark(args):
    if args.iterations < 1 or args.warmup < 1 or args.component_iterations < 1:
        raise ValueError("Warmup and iteration counts must be positive")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.backend == "pytorch" and args.capture_components:
        raise ValueError("Native stage timings use the native timer, not OV input capture")
    if args.backend == "openvino" and args.device != args.qwen_device and args.capture_components:
        raise ValueError("Standalone component benchmarking requires one common OV device")
    image = Image.open(args.image).convert("RGB")
    if image.size != (448, 224):
        raise ValueError("Provide two preprocessed 224x224 camera views joined horizontally")
    state = np.load(args.state, allow_pickle=False)
    if state.shape != (1, 8) or not np.isfinite(state).all():
        raise ValueError("Provide a finite, dataset-normalized robot state [1,8]")
    args.output_dir.mkdir(parents=True)
    timer = StageTimer(args.device if args.backend == "pytorch" else "cpu")
    captures = {}
    with ExitStack() as lifetime:
        started = time.perf_counter()
        pipeline = build_native(args) if args.backend == "pytorch" else build_openvino(args, timer, captures, lifetime)
        timer.synchronize()
        load_ms = (time.perf_counter() - started) * 1000
        call = dict(
            robot_state=torch.from_numpy(state),
            robot_state_mask=torch.ones((1, 8), dtype=torch.bool),
            robot_action_horizon=32,
            input_image=image,
            prompt=args.prompt,
            seed=args.seed,
            tiled=True,
            height=224,
            width=448,
            num_frames=1,
            num_inference_steps=10,
            cfg_scale=1,
            wam_infer_mode="action",
        )
        if args.backend == "pytorch":
            call.update(stage_timer=timer, progress_bar_cmd=lambda values: values)
        samples, first_ms = [], None
        for iteration in range(args.warmup + args.iterations):
            timer.samples.clear()
            timer.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                output = pipeline(**call)
            timer.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000
            actions = checked_actions(output["action"])
            if first_ms is None:
                first_ms = elapsed_ms
            if iteration >= args.warmup:
                samples.append(
                    {
                        "pipeline_ms": elapsed_ms,
                        "stages_ms": {key: values[:] for key, values in timer.samples.items()},
                    }
                )
            print(f"{args.backend} call {iteration + 1}: {elapsed_ms:.2f} ms", flush=True)
        np.save(args.output_dir / "normalized_actions.npy", actions, allow_pickle=False)
        del pipeline
    gc.collect()
    if args.backend == "pytorch" and args.device.startswith("xpu"):
        torch.xpu.empty_cache()
    stages = defaultdict(list)
    for sample in samples:
        for key, values in sample["stages_ms"].items():
            stages[key].append(sum(values))
    report = {
        "backend": args.backend,
        "device": args.device,
        "qwen_device": args.qwen_device,
        "native_dtype": args.native_dtype if args.backend == "pytorch" else None,
        "ov_version": None,
        "fusion": os.environ.get("OV_GPU_ENABLE_CHUNKED_GDN_FUSION", "NO"),
        "lifetime": args.lifetime if args.backend == "openvino" else "native resident",
        "seed": args.seed,
        "prompt": args.prompt,
        "image": str(args.image),
        "state": str(args.state),
        "denoising_steps": 10,
        "actions_shape": list(actions.shape),
        "load_ms": load_ms,
        "first_pipeline_ms": first_ms,
        "warmup_calls": args.warmup,
        "pipeline": statistics([sample["pipeline_ms"] for sample in samples]),
        "stages_per_cycle": {key: statistics(values) for key, values in stages.items()},
        "samples": samples,
        "captured_inputs": captures,
        "timing_scope": "Image decoding/state loading and model construction excluded; tokenization, "
        "conditioning, ten denoising forwards, host scheduler, and transfers included. "
        "Staged OV also includes per-cycle graph compilation/release. Component capture "
        "writes are in warmup only. Native nested stages must not be summed.",
    }
    if args.backend == "openvino":
        import openvino as ov

        report["ov_version"] = ov.get_version()
    # Persist pipeline measurements before optional component benchmarking can fail.
    path = args.output_dir / "timings.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    if args.capture_components:
        report["standalone_components"] = benchmark_components(args, captures)
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"pipeline": report["pipeline"], "report": str(path)}, indent=2))


def array_metrics(left, right, min_cosine, max_relative_l2):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Comparison requires matching shapes and finite tensors")
    left, right = left.astype(np.float64).ravel(), right.astype(np.float64).ravel()
    norm_left, norm_right = np.linalg.norm(left), np.linalg.norm(right)
    if norm_left == 0 or norm_right == 0:
        raise ValueError("Cosine comparison requires nonzero reference and candidate")
    cosine = float(np.dot(left, right) / (norm_left * norm_right))
    relative_l2 = float(np.linalg.norm(right - left) / norm_left)
    return {
        "cosine": cosine,
        "relative_l2": relative_l2,
        "passed": cosine >= min_cosine and relative_l2 <= max_relative_l2,
        "min_cosine": min_cosine,
        "max_relative_l2": max_relative_l2,
    }


def compare(reference, candidate, min_cosine, max_relative_l2, caches=False):
    if caches:
        with np.load(reference, allow_pickle=False) as left, np.load(candidate, allow_pickle=False) as right:
            if len(left.files) != 48 or set(left.files) != set(right.files):
                raise ValueError("Expected 48 matching video-prefill cache outputs")
            entries = {}
            for name in left.files:
                if left[name].shape != (1, 392, 2560) or right[name].shape != (1, 392, 2560):
                    raise ValueError(f"Invalid visual cache shape: {name}")
                entries[name] = array_metrics(left[name], right[name], min_cosine, max_relative_l2)
        result = {"passed": all(entry["passed"] for entry in entries.values()), "outputs": entries}
    else:
        left = checked_actions(np.load(reference, allow_pickle=False))
        right = checked_actions(np.load(candidate, allow_pickle=False))
        result = array_metrics(left, right, min_cosine, max_relative_l2)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise ValueError("Tensor comparison failed the explicitly selected diagnostic thresholds")


def summarize(root):
    records = []
    for path in root.rglob("*_results.json"):
        record = json.loads(path.read_text())
        if "success_episodes" not in record or "failure_episodes" not in record:
            continue
        success, failure = record["success_episodes"], record["failure_episodes"]
        if len(set(success + failure)) != len(success + failure):
            raise ValueError(f"Duplicated or contradictory episode indices in {path}")
        records.append({"path": str(path), "successes": len(success), "completed": len(success + failure)})
    completed = sum(record["completed"] for record in records)
    if not completed:
        raise ValueError(f"No completed episodes under {root}")
    successes = sum(record["successes"] for record in records)
    print(
        json.dumps(
            {
                "successes": successes,
                "completed": completed,
                "success_rate": successes / completed,
                "task_result_files": len(records),
                "records": records,
                "note": "Summed executions; overlapping task/trial runs are not independent coverage.",
            },
            indent=2,
        )
    )


def snapshot(args):
    repo = args.repo_dir.resolve()
    benchmark = repo / "benchmarks/libero_plus/kairos_wam"
    sys.path[:0] = [
        str(repo),
        str(benchmark),
        str(benchmark / "src"),
        str(benchmark / "experiments/libero"),
    ]
    from experiments.libero.eval_libero_single import (
        DEFAULT_PROMPT,
        _center_crop_resize,
        _extract_sim_state,
    )
    from experiments.libero.libero_plus_eval_utils import get_task_suite
    from experiments.libero.libero_utils import get_libero_env, get_libero_image
    from kairoswam.datasets.lerobot.utils.normalizer import (
        SingleFieldLinearNormalizer,
        load_dataset_stats_from_json,
    )

    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    suite = get_task_suite(args.suite, "Background Textures")
    task = suite.get_task(args.task_id)
    states = suite.get_task_init_states(args.task_id)
    env, description = get_libero_env(task, 256, args.seed)
    try:
        env.reset()
        obs = env.set_init_state(states[0])
        for _ in range(30):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        images = get_libero_image(obs)
        paired = np.concatenate([_center_crop_resize(images[key], width=224, height=224) for key in ("image", "wrist_image")], axis=1)
        state = _extract_sim_state(obs).reshape(1, 8)
    finally:
        env.close()
    fields = load_dataset_stats_from_json(
        str(repo / "benchmarks/libero_plus/libero_plus_dataset_stats.json"),
    )[
        "state"
    ]["default"]
    normalizer = SingleFieldLinearNormalizer(
        {key.removeprefix("global_"): value.clone().float() for key, value in fields.items() if key.startswith("global_")},
        mode="min/max",
    )
    normalized = normalizer.forward(torch.from_numpy(state)).numpy()
    if normalized.shape != (1, 8) or not np.isfinite(normalized).all():
        raise ValueError("Invalid normalized simulator state")
    args.output_dir.mkdir(parents=True)
    Image.fromarray(paired).save(args.output_dir / "paired_observation.png")
    np.save(args.output_dir / "state_normalized.npy", normalized, allow_pickle=False)
    np.save(args.output_dir / "state_raw.npy", state, allow_pickle=False)
    metadata = {
        "suite": args.suite,
        "task_id": args.task_id,
        "initial_state": 0,
        "seed": args.seed,
        "settling_steps": 30,
        "prompt": DEFAULT_PROMPT.format(task=description),
        "note": "Real simulator reset observation; no policy rollout or success claim.",
    }
    (args.output_dir / "observation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("benchmark")
    run.add_argument("--repo-dir", type=Path, required=True)
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--backend", choices=("pytorch", "openvino"), required=True)
    run.add_argument("--ir-dir", type=Path)
    run.add_argument("--device", required=True)
    run.add_argument("--qwen-device", required=True)
    run.add_argument("--native-dtype", choices=("float16", "bfloat16"), default="float16")
    run.add_argument("--lifetime", choices=("staged", "resident"), default="staged")
    run.add_argument("--image", type=Path, required=True)
    run.add_argument("--state", type=Path, required=True)
    run.add_argument("--prompt", required=True)
    run.add_argument("--seed", type=int, default=50)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--warmup", type=int, default=1)
    run.add_argument("--iterations", type=int, default=3)
    run.add_argument("--capture-components", action="store_true")
    run.add_argument("--component-iterations", type=int, default=20)
    run.add_argument("--profile", action="store_true")
    diff = commands.add_parser("compare")
    diff.add_argument("--reference", type=Path, required=True)
    diff.add_argument("--candidate", type=Path, required=True)
    diff.add_argument("--min-cosine", type=float, required=True)
    diff.add_argument("--max-relative-l2", type=float, required=True)
    diff.add_argument("--caches", action="store_true")
    summary = commands.add_parser("summarize")
    summary.add_argument("--results", type=Path, required=True)
    capture = commands.add_parser("snapshot")
    capture.add_argument("--repo-dir", type=Path, required=True)
    capture.add_argument("--output-dir", type=Path, required=True)
    capture.add_argument("--suite", default="libero_spatial")
    capture.add_argument("--task-id", type=int, default=0)
    capture.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args.reference, args.candidate, args.min_cosine, args.max_relative_l2, args.caches)
    elif args.command == "summarize":
        summarize(args.results)
    elif args.command == "snapshot":
        snapshot(args)
    else:
        args.repo_dir = args.repo_dir.resolve()
        args.model_dir = args.model_dir.resolve()
        if args.backend == "openvino" and args.ir_dir is None:
            parser.error("--ir-dir is required for OpenVINO")
        if args.checkpoint is None:
            args.checkpoint = args.model_dir / "Kairos-model/kairos-agi/kairos-4B-robot-LIBERO-plus" / "kairos-4B-robot-LIBERO-plus.safetensors"
        sys.path[:0] = [str(args.repo_dir), str(args.repo_dir / "benchmarks/common")]
        os.environ["KAIROS_MODEL_DIR"] = str(args.model_dir)
        os.environ["QW_DROP_IMG_IN_VLM"] = "1"
        os.environ["QW_RM_SYS_PROMPT_IN_VLM"] = "0"
        os.environ.pop("QW_NUM_INFERENCE_STEPS", None)
        benchmark(args)


if __name__ == "__main__":
    main()
