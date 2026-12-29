import json

import numpy as np
import pytest

import openhlm_data as data


def synthetic_manifest(samples_per_task=4):
    episodes = {e: 250 + 10 * e for e in range(12)}
    tasks = {e: e // 6 for e in episodes}
    return data.build_manifest(episodes, tasks, samples_per_task), episodes


def test_manifest_frames_keep_the_demo_chunk_in_one_row_group_and_episode():
    manifest, episodes = synthetic_manifest()
    assert {s["task"] for s in manifest["samples"]} == {0, 1}
    for sample in manifest["samples"]:
        assert sample["frame"] + data.HORIZON <= episodes[sample["episode"]]
        assert sample["frame"] // data.ROW_GROUP == (sample["frame"] + data.HORIZON - 1) // data.ROW_GROUP


def test_manifest_slices_are_nested_and_detect_edits(tmp_path):
    manifest, _ = synthetic_manifest()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    one, two = (data.load_manifest(path, n)["samples"] for n in (1, 2))
    assert len(one) == 2 and len(two) == 4 and all(sample in two for sample in one)
    manifest["samples"][0]["frame"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_manifest(path, 1)


def gate(candidate, tasks=(0, 0, 1, 1), finite=True, budget=0.02):
    outputs = [np.zeros((1, data.HORIZON, data.ACTION_DIM)) for _ in tasks]
    if not finite:
        outputs[0][0, 0, 0] = np.nan
    errors = {"candidate": candidate, "pytorch": [1.0] * len(tasks), "baseline": [1.0] * len(tasks)}
    return data.accuracy_row("candidate", errors, tasks, outputs, outputs, budget)


def test_gate_requires_every_task_within_budget():
    assert gate([1.01, 1.01, 1.0, 1.0])["local_slice_pass"]
    # The overall mean is within budget but one task is not.
    row = gate([1.07, 1.07, 0.9, 0.9])
    assert abs(row["delta PyTorch %"] + 1.5) < 1e-9 and not row["local_slice_pass"]


def test_non_finite_frames_fail_the_gate_but_not_the_statistics():
    row = gate([1.0] * 4, finite=False)
    assert row["non-finite frames"] == 1 and not row["complete"] and row["delta PyTorch %"] == 0.0


def test_gate_checks_both_references_and_finiteness():
    errors = {"candidate": [1.03] * 2, "pytorch": [1.03] * 2, "baseline": [1.0] * 2}
    outputs = [np.zeros((1, data.HORIZON, data.ACTION_DIM))] * 2
    assert not data.accuracy_row("candidate", errors, [0, 0], outputs, outputs)["local_slice_pass"]
    assert not gate([1.0] * 4, finite=False)["local_slice_pass"]


class FakeTokenizer:
    def __init__(self, count):
        self.count = count

    def encode(self, text, add_bos):
        assert add_bos and text.startswith("Task: pick up, State: ")
        return list(range(1, self.count + 1))


@pytest.mark.parametrize("count", [30, data.MAX_TOKENS + 25])
def test_prompt_is_padded_or_truncated_to_fixed_length(count):
    pre = object.__new__(data.Preprocessor)
    pre.state_q01, pre.state_q99 = np.full(34, -1.0, np.float32), np.full(34, 1.0, np.float32)
    pre.task_names = {0: "pick_up"}
    pre.tokenizer = FakeTokenizer(count)
    ids, mask, length = pre.tokenize(0, np.zeros(34, np.float32))
    assert ids.shape == mask.shape == (data.MAX_TOKENS,) and length == count
    assert mask.sum() == min(count, data.MAX_TOKENS) and (ids[mask == 0] == 0).all()
