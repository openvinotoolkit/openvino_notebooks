from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest


def test_mean_pooling_excludes_padding_and_restores_input_order(monkeypatch):
    pytest.importorskip("langchain_core")
    ov = pytest.importorskip("openvino")
    genai = pytest.importorskip("openvino_genai")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "utils"))
    monkeypatch.syspath_prepend(str(root / "notebooks" / "llm-rag-langchain"))
    from ov_langchain_helper import OpenVINOEmbeddings

    # encode sorts by decreasing length, so the shorter, padded sentence is second.
    tokenizer = Mock()
    tokenizer.encode.return_value = genai.TokenizedInputs(
        ov.Tensor(np.array([[1, 2, 3], [4, 5, 0]], dtype=np.int64)),
        ov.Tensor(np.array([[1, 1, 1], [1, 1, 0]], dtype=np.int64)),
    )
    model_input = Mock(any_name="input_ids")
    model_input.get_partial_shape.return_value = ov.PartialShape([-1, -1])
    hidden_states = np.array([[[1, 2], [3, 4], [5, 6]], [[2, 4], [6, 8], [100, 100]]], dtype=np.float32)
    model = Mock(inputs=[model_input], return_value=[hidden_states])
    embeddings = OpenVINOEmbeddings.model_construct(model_path="unused", tokenizer=tokenizer, ov_model=model)

    result = embeddings.encode(["short", "a longer sentence"], mean_pooling=True, normalize_embeddings=False)

    np.testing.assert_allclose(result, [[4, 6], [3, 4]])
