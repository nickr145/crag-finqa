from typing import TypedDict, List


class CRAGState(TypedDict):
    query: str
    documents: List[str]
    confidence_scores = List[float]
    action: str
    refined_context: str
    final_answer: str
