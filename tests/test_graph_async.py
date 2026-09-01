import asyncio

import pytest

import src.workflow.graph as graph_module


class _FakeRetriever:
    def search(self, query, top_k=5):
        return [("doc one", 0.9), ("doc two", 0.8)]


class _FakeTextBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _FakeResponse:
    def __init__(self, text):
        self.content = [_FakeTextBlock(text)]


@pytest.fixture
def crag_graph(monkeypatch):
    async def fake_batch_score(query, docs):
        return [0.9, 0.8]

    async def fake_create(**kwargs):
        return _FakeResponse("42")

    monkeypatch.setattr(graph_module, "batch_score_documents", fake_batch_score)
    monkeypatch.setattr(graph_module.async_client.messages, "create", fake_create)

    return graph_module.build_crag_graph(_FakeRetriever())


def test_graph_requires_ainvoke_not_invoke(crag_graph):
    # Regression: evaluate_node/generate_node are native async nodes, so the
    # sync invoke() (e.g. if app.py ever reverted to it) fails loudly with a
    # clear TypeError instead of silently misbehaving.
    with pytest.raises(TypeError):
        crag_graph.invoke({"query": "test"})


def test_graph_ainvoke_returns_full_state(crag_graph):
    result = asyncio.run(crag_graph.ainvoke({"query": "test"}))
    assert result["confidence_scores"] == [0.9, 0.8]
    assert result["final_answer"] == "42"
    assert result["action"] in {"CORRECT", "INCORRECT", "AMBIGUOUS"}
