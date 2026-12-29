"""Real-frame evaluation data and accuracy gate for the OpenHLM notebook.

Frames come from the public OpenHLM-data G1 12-task teleoperation subset. Preprocessing follows the openpi pi0.5
pipeline used by the checkpoint: quantile-normalized state, discretized into the prompt, images scaled to [-1, 1].
"""

import hashlib
import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DATASET_ID = "OpenHLM/OpenHLM-data"
DATASET_REVISION = "fe7f13138d0a22a2a2b06b775e4effef9eb54903"
SUBSET = "g1_HLM-12_full_teleop"
TOKENIZER_URL = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model"
TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
CAMERAS = ("head_image_left", "left_wrist_image", "right_wrist_image")
HORIZON, ACTION_DIM, MAX_TOKENS = 50, 34, 200
ROW_GROUP = 100  # frames per parquet row group in this subset
ERROR_BUDGET = 0.02  # allowed relative increase of the demo-action error per task


def manifest_digest(manifest):
    body = {key: manifest[key] for key in ("dataset", "revision", "subset", "samples")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_manifest(episodes, task_of_episode, samples_per_task, seed=0):
    """Draw `samples_per_task` frames per task from distinct episodes.

    `rank` orders the draws inside a task, so the first N ranks form nested evaluation slices. Frames are chosen so that
    the 50-step demo chunk stays inside one parquet row group and one episode.
    """
    rng = np.random.default_rng(seed)
    by_task = {}
    for episode in sorted(episodes):
        by_task.setdefault(task_of_episode[episode], []).append(episode)
    samples = []
    for task, members in sorted(by_task.items()):
        chosen = rng.choice(members, size=min(samples_per_task, len(members)), replace=False)
        for rank, episode in enumerate(int(e) for e in chosen):
            valid = [t for t in range(episodes[episode] - HORIZON + 1) if t % ROW_GROUP + HORIZON <= ROW_GROUP]
            samples.append({"rank": rank, "task": int(task), "episode": episode, "frame": int(rng.choice(valid)), "noise_seed": int(rng.integers(1 << 31))})
    samples.sort(key=lambda s: (s["rank"], s["task"]))
    manifest = {"dataset": DATASET_ID, "revision": DATASET_REVISION, "subset": SUBSET, "samples": samples}
    return {**manifest, "sha256": manifest_digest(manifest)}


def load_manifest(path, samples_per_task):
    manifest = json.loads(Path(path).read_text())
    if manifest["sha256"] != manifest_digest(manifest):
        raise ValueError("Manifest contents do not match its SHA-256")
    samples = [s for s in manifest["samples"] if s["rank"] < samples_per_task]
    if samples_per_task < 1 or not samples:
        raise ValueError("samples_per_task must be at least 1")
    return {**manifest, "samples": samples}


def ensure_tokenizer(directory):
    path = Path(directory) / "paligemma_tokenizer.model"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOKENIZER_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise RuntimeError(f"Unexpected tokenizer file {path}; delete it and retry")
    return path


def _dataset_path(name):
    return f"datasets/{DATASET_ID}@{DATASET_REVISION}/{SUBSET}/{name}"


def fetch_frame(sample, cache_dir):
    """Download one frame (three images, state and the 50-step demo chunk) with a row-group range read."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from PIL import Image

    path = Path(cache_dir) / f"{sample['task']:02d}_{sample['episode']:03d}_{sample['frame']:04d}.npz"
    if path.exists():
        return path
    group, offset = divmod(sample["frame"], ROW_GROUP)
    name = f"data/chunk-{sample['episode'] // 1000:03d}/episode_{sample['episode']:06d}.parquet"
    with HfFileSystem().open(_dataset_path(name), "rb") as handle:
        table = pq.ParquetFile(handle).read_row_group(group, columns=[*CAMERAS, "state", "actions", "episode_index", "frame_index", "task_index"])
    if table["episode_index"][0].as_py() != sample["episode"] or table["task_index"][offset].as_py() != sample["task"]:
        raise RuntimeError(f"Dataset layout changed for {name}")
    if table["frame_index"][offset].as_py() != sample["frame"] or table.num_rows < offset + HORIZON:
        raise RuntimeError(f"Row group does not contain the demo chunk for {name} frame {sample['frame']}")
    images = [np.asarray(Image.open(io.BytesIO(table[camera][offset].as_py()["bytes"])).convert("RGB")) for camera in CAMERAS]
    state = np.asarray(table["state"][offset].as_py(), np.float32)
    demo = np.asarray(table["actions"].slice(offset, HORIZON).to_pylist(), np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".tmp.npz"), images=np.stack(images), state=state, demo=demo)
    path.with_suffix(".tmp.npz").replace(path)
    return path


def fetch_frames(manifest, cache_dir, workers=4):
    """Fetch every manifest frame (cached) and return the raw arrays in manifest order."""
    samples = manifest["samples"]
    with ThreadPoolExecutor(workers) as pool:
        paths = list(pool.map(lambda s: fetch_frame(s, cache_dir), samples))
    frames = []
    for sample, path in zip(samples, paths, strict=True):
        with np.load(path) as data:
            frames.append({**sample, "images": data["images"], "state": data["state"], "demo": data["demo"]})
    return frames


def fetch_task_names():
    from huggingface_hub import HfFileSystem

    lines = HfFileSystem().cat(_dataset_path("meta/tasks.jsonl")).decode().splitlines()
    return {row["task_index"]: row["task"] for row in map(json.loads, lines)}


def fetch_episode_table():
    """Episode lengths and task indices from the dataset metadata (used to build a manifest)."""
    from huggingface_hub import HfFileSystem

    index = {name: task for task, name in fetch_task_names().items()}
    rows = [json.loads(line) for line in HfFileSystem().cat(_dataset_path("meta/episodes.jsonl")).decode().splitlines()]
    return {r["episode_index"]: r["length"] for r in rows}, {r["episode_index"]: index[r["tasks"][0]] for r in rows}


class Preprocessor:
    """State/action normalization and prompt tokenization for the OpenHLM checkpoint."""

    def __init__(self, norm_stats_path, tokenizer_path, task_names):
        import sentencepiece

        stats = json.loads(Path(norm_stats_path).read_text())["norm_stats"]
        self.state_q01, self.state_q99 = (np.asarray(stats["state"][k], np.float32) for k in ("q01", "q99"))
        self.action_q01, self.action_q99 = (np.asarray(stats["actions"][k], np.float32) for k in ("q01", "q99"))
        self.task_names = task_names
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))

    def tokenize(self, task, state):
        normalized = (state - self.state_q01) / (self.state_q99 - self.state_q01 + 1e-6) * 2.0 - 1.0
        bins = np.digitize(normalized, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        text = self.task_names[task].strip().replace("_", " ").replace("\n", " ")
        ids = self.tokenizer.encode(f"Task: {text}, State: {' '.join(map(str, bins))};\nAction: ", add_bos=True)
        count = len(ids)
        padded = np.zeros(MAX_TOKENS, np.int64)
        padded[: min(count, MAX_TOKENS)] = ids[:MAX_TOKENS]
        return padded, (np.arange(MAX_TOKENS) < count).astype(np.int32), count

    def make_inputs(self, frame):
        import torch

        ids, mask, count = self.tokenize(frame["task"], frame["state"])
        images = torch.from_numpy(frame["images"].astype(np.float32) / 255.0 * 2.0 - 1.0).permute(0, 3, 1, 2)[None]
        # An all-black head image means that camera was not recorded.
        image_masks = torch.tensor([[bool(frame["images"][0].any()), True, True]], dtype=torch.int32)
        noise = torch.randn((1, HORIZON, ACTION_DIM), generator=torch.Generator().manual_seed(frame["noise_seed"]))
        return (images, image_masks, torch.from_numpy(ids)[None], torch.from_numpy(mask)[None], noise), count

    def unnormalize(self, actions):
        return (np.asarray(actions)[..., :ACTION_DIM] + 1.0) / 2.0 * (self.action_q99 - self.action_q01 + 1e-6) + self.action_q01


def demo_error(preprocessor, actions, demo):
    """Mean absolute error (physical units) between a predicted chunk and the recorded demonstration chunk."""
    return float(np.abs(preprocessor.unnormalize(actions)[0] - demo).mean())


def accuracy_row(candidate, errors, tasks, outputs, reference_outputs, budget=ERROR_BUDGET):
    """Gate one candidate on task-level demo error against PyTorch FP32 and the same-device OpenVINO FP32 baseline.

    `errors` maps "candidate", "pytorch" and "baseline" to per-frame demo errors. The candidate passes only if every
    output is finite and, for every task, its mean demo error is at most `budget` (relative) above both references.
    Non-finite frames are counted and left out of the error statistics, but fail the gate. The output differences from
    PyTorch FP32 are diagnostics and do not affect the verdict.
    """
    tasks = np.asarray(tasks)
    finite = np.array([np.isfinite(o).all() and np.shape(o) == (1, HORIZON, ACTION_DIM) for o in outputs])
    names = ("candidate", "pytorch", "baseline")
    errors = {name: np.asarray(errors[name], float) for name in names}
    per_task = {}
    for task in sorted(set(tasks[finite].tolist())):
        selected = finite & (tasks == task)
        mean = {name: errors[name][selected].mean() for name in names}
        per_task[task] = {"vs_pytorch": mean["candidate"] / mean["pytorch"] - 1.0, "vs_baseline": mean["candidate"] / mean["baseline"] - 1.0}
    complete = bool(finite.all())
    worst = {name: max(v[name] for v in per_task.values()) for name in ("vs_pytorch", "vs_baseline")}
    overall = {name: errors[name][finite].mean() for name in names}
    difference = np.array([np.abs(np.asarray(o) - np.asarray(r)).max() for o, r, ok in zip(outputs, reference_outputs, finite, strict=True) if ok])
    return {
        "candidate": candidate,
        "frames": len(tasks),
        "non-finite frames": int((~finite).sum()),
        "demo error": float(overall["candidate"]),
        "delta PyTorch %": float((overall["candidate"] / overall["pytorch"] - 1.0) * 100),
        "delta baseline %": float((overall["candidate"] / overall["baseline"] - 1.0) * 100),
        "worst task delta PyTorch %": float(worst["vs_pytorch"] * 100),
        "worst task delta baseline %": float(worst["vs_baseline"] * 100),
        "median max diff": float(np.median(difference)),
        "worst max diff": float(difference.max()),
        "complete": complete,
        "local_slice_pass": bool(complete and worst["vs_pytorch"] <= budget + 1e-12 and worst["vs_baseline"] <= budget + 1e-12),
    }
