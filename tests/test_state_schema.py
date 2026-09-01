from src.workflow.state import CRAGState


def test_all_state_fields_are_real_typeddict_annotations():
    # Regression: confidence_scores was once written as
    # `confidence_scores = List[float]` (assignment) instead of
    # `confidence_scores: List[float]` (annotation). TypedDict silently
    # accepts this as a class attribute rather than a schema field, so
    # LangGraph never created a channel for it and the key was dropped
    # from every graph result.
    expected = {
        "query",
        "documents",
        "confidence_scores",
        "action",
        "refined_context",
        "final_answer",
    }
    assert expected <= set(CRAGState.__annotations__.keys())
