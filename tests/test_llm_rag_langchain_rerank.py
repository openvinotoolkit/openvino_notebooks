from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest


@pytest.mark.parametrize("backend", ["openvino", "genai"])
def test_reranking_preserves_document_sources(monkeypatch, backend):
    pytest.importorskip("langchain_core")
    pytest.importorskip("openvino")
    genai = pytest.importorskip("openvino_genai")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "utils"))
    monkeypatch.syspath_prepend(str(root / "notebooks" / "llm-rag-langchain"))
    import numpy as np
    from langchain_core.documents import Document
    from ov_langchain_helper import OpenVINOGenAIReranker, OpenVINOReranker

    # Identical passages from different pages must be matched by index, not text.
    documents = [
        Document(id="a", page_content="Same text", metadata={"source": "a.pdf", "page": 1}),
        Document(id="b", page_content="Same text", metadata={"source": "b.pdf", "page": 7}),
    ]
    if backend == "openvino":
        monkeypatch.setattr(genai, "Tokenizer", Mock())
        model = MagicMock(return_value=[np.array([[0.0], [np.log(3)]])])
        reranker = OpenVINOReranker(model_path="unused", ov_model=model, top_n=1)
    else:
        pipe = Mock()
        pipe.rerank.return_value = [(1, 0.75)]
        reranker = OpenVINOGenAIReranker(ov_pipe=pipe, top_n=1)

    (result,) = reranker.compress_documents(documents, "query")

    assert result.id == "b"
    assert result.page_content == "Same text"
    assert result.metadata == {"source": "b.pdf", "page": 7, "id": 1, "relevance_score": pytest.approx(0.75)}
    assert documents[1].metadata == {"source": "b.pdf", "page": 7}
