import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("llama_index.core")

from llama_index.core.callbacks import EventPayload  # noqa: E402 - optional notebook dependency checked above
from llama_index.core.instrumentation.events.rerank import ReRankEndEvent  # noqa: E402
from llama_index.core.schema import NodeWithScore, TextNode  # noqa: E402


@pytest.fixture
def helper():
    path = Path(__file__).resolve().parents[1] / "ov_llamaindex_helper.py"
    spec = importlib.util.spec_from_file_location("ov_llamaindex_helper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.dispatcher = Mock()
    return module


@pytest.fixture
def nodes():
    return [NodeWithScore(node=TextNode(text=f"document {i}", id_=str(i)), score=0.1 * (i + 1)) for i in range(4)]


@pytest.fixture
def make_reranker(helper, monkeypatch):
    def create(top_n=2, keep_retrieval_score=False, ranking=None):
        ranking = [(2, 0.95), (0, 0.75), (3, 0.4), (1, 0.1)] if ranking is None else ranking
        config = SimpleNamespace(top_n=3)
        pipeline = Mock()
        pipeline.rerank.side_effect = lambda query, texts: ranking[: config.top_n]
        pipeline_type = Mock(return_value=pipeline)
        pipeline_type.Config.return_value = config
        monkeypatch.setitem(sys.modules, "openvino_genai", SimpleNamespace(TextRerankPipeline=pipeline_type))
        reranker = helper.OpenVINOGenAIReranking(model_id_or_path="unused-model", device="CPU", top_n=top_n, keep_retrieval_score=keep_retrieval_score)
        return reranker, pipeline, pipeline_type

    return create


def test_rerank_returns_selected_nodes_in_score_order(make_reranker, nodes):
    reranker, pipeline, _ = make_reranker()

    result = reranker.postprocess_nodes(nodes, query_str="question")

    assert [node.node.id_ for node in result] == ["2", "0"]
    assert [node.score for node in result] == [0.95, 0.75]
    assert all(isinstance(node.score, float) for node in result)
    assert "0.950" in str(result[0])
    pipeline.rerank.assert_called_once_with("question", [f"document {i}" for i in range(4)])


@pytest.mark.parametrize("keep_retrieval_score", [False, True])
def test_rerank_preserves_document_metadata_and_optional_retrieval_scores(make_reranker, nodes, keep_retrieval_score):
    for node in nodes:
        node.node.metadata["source"] = f"source {node.node.id_}"
    original_scores = {node.node.id_: node.score for node in nodes}
    reranker, _, _ = make_reranker(keep_retrieval_score=keep_retrieval_score)

    result = reranker.postprocess_nodes(nodes, query_str="question")

    assert [node.node.id_ for node in result] == ["2", "0"]
    for node in result:
        assert node.node.metadata["source"] == f"source {node.node.id_}"
        if keep_retrieval_score:
            assert node.node.metadata["retrieval_score"] == original_scores[node.node.id_]
        else:
            assert "retrieval_score" not in node.node.metadata
    assert nodes[1].score == original_scores["1"]
    assert "retrieval_score" not in nodes[1].node.metadata


@pytest.mark.parametrize("top_n", [0, 1, 3, 4])
def test_updated_top_n_is_applied_without_reloading_pipeline(make_reranker, nodes, top_n):
    reranker, _, pipeline_type = make_reranker(top_n=2)
    reranker.top_n = top_n

    result = reranker.postprocess_nodes(nodes, query_str="question")

    assert [node.node.id_ for node in result] == ["2", "0", "3", "1"][:top_n]
    pipeline_type.assert_called_once()


def test_rerank_returns_no_nodes_for_empty_pipeline_result(make_reranker, nodes):
    reranker, _, _ = make_reranker(ranking=[])

    assert reranker.postprocess_nodes(nodes, query_str="question") == []


def test_empty_input_does_not_call_pipeline(make_reranker):
    reranker, pipeline, _ = make_reranker()

    assert reranker.postprocess_nodes([], query_str="question") == []
    pipeline.rerank.assert_not_called()


def test_missing_query_is_rejected(make_reranker, nodes):
    reranker, pipeline, _ = make_reranker()

    with pytest.raises(ValueError, match="Missing query bundle"):
        reranker.postprocess_nodes(nodes)
    pipeline.rerank.assert_not_called()


def test_rerank_events_contain_only_returned_nodes(helper, make_reranker, nodes):
    reranker, _, _ = make_reranker()
    with patch.object(reranker.callback_manager, "event") as callback:
        result = reranker.postprocess_nodes(nodes, query_str="question")

    assert [node.node.id_ for node in result] == ["2", "0"]
    payload = callback.return_value.__enter__.return_value.on_end.call_args.kwargs["payload"]
    assert payload[EventPayload.NODES] is result
    end_event = helper.dispatcher.event.call_args.args[0]
    assert isinstance(end_event, ReRankEndEvent)
    assert end_event.nodes == result


def test_pipeline_errors_are_propagated(make_reranker, nodes):
    reranker, pipeline, _ = make_reranker()
    pipeline.rerank.side_effect = RuntimeError("reranking failed")

    with pytest.raises(RuntimeError, match="reranking failed"):
        reranker.postprocess_nodes(nodes, query_str="question")


@pytest.mark.skipif(not os.environ.get("OV_RERANK_MODEL_DIR"), reason="Set OV_RERANK_MODEL_DIR to an exported GenAI reranker for CPU integration testing")
def test_cpu_pipeline_results_match_llamaindex_nodes(helper):
    pytest.importorskip("openvino_genai")
    reranker = helper.OpenVINOGenAIReranking(model_id_or_path=os.environ["OV_RERANK_MODEL_DIR"], device="CPU", top_n=2)
    query = "What is OpenVINO used for?"
    texts = [
        "Bananas are yellow fruits.",
        "The Eiffel Tower is in Paris.",
        "OpenVINO optimizes and deploys deep learning models for efficient inference.",
        "Neural network inference runs trained models to make predictions.",
    ]
    expected = reranker._ov_pipe.rerank(query, texts)
    assert len(expected) == len(texts)
    pipeline = reranker._ov_pipe

    for top_n in (2, 1, 3):
        reranker.top_n = top_n
        nodes = [NodeWithScore(node=TextNode(text=text, id_=str(i)), score=0.1) for i, text in enumerate(texts)]

        result = reranker.postprocess_nodes(nodes, query_str=query)

        assert [node.node.id_ for node in result] == [str(index) for index, _ in expected[:top_n]]
        assert [node.score for node in result] == pytest.approx([score for _, score in expected[:top_n]])
        assert reranker._ov_pipe is pipeline
