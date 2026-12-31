import json
from pathlib import Path
from typing import Union

import numpy as np
import pytest


def test_binary_f1_counts_missed_and_extra_foreground_pixels():
    torch = pytest.importorskip("torch")
    ov = pytest.importorskip("openvino")
    metrics = pytest.importorskip("torchmetrics")

    # Run only the metric definition, without downloading the dataset or quantizing a model.
    notebook = Path(__file__).resolve().parents[1] / "notebooks" / "ct-segmentation-quantize" / "ct-segmentation-quantize-nncf.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next("".join(cell["source"]) for cell in cells if "".join(cell["source"]).startswith("def compute_f1("))
    namespace = {"Union": Union, "torch": torch, "ov": ov, "KitsDataset": list, "F1": metrics.F1Score}
    exec(compile(source, str(notebook), "exec"), namespace)

    # Identity passes the supplied logits through. Across the two slices there
    # are two true positives, one false positive and two false negatives.
    dataset = [
        (np.array([[[1, -1], [-1, -1]]], dtype=np.float32), np.array([[1, 1], [1, 0]])),
        (np.array([[[1, 1], [-1, -1]]], dtype=np.float32), np.array([[1, 0], [0, 0]])),
    ]
    score = namespace["compute_f1"](torch.nn.Identity(), dataset)
    assert score.item() == pytest.approx(4 / 7)
