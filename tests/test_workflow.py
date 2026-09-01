import pytest
from src.data.loader import load_processed_corpus
from src.retrieval.hybrid import ProductionRetriever
from src.workflow.graph import build_crag_graph


@pytest.mark.live
def test_crag_flow_execution():
    df = load_processed_corpus(num_samples=3)
    retriever = ProductionRetriever(df["context"].tolist())
    graph = build_crag_graph(retriever)

    result = graph.invoke({"query": "What is the operating income for 2018?"})

    assert "action" in result
    assert result["action"] in ["CORRECT", "INCORRECT", "AMBIGUOUS"]
    assert "final_answer" in result
    assert len(result["confidence_scores"]) > 0
