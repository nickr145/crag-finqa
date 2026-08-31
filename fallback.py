from typing import List, Tuple


def web_search_fallback(
    query: str, retriever, top_k: int = 3
) -> List[Tuple[int, str, float]]:
    """Fallback search over corpus to simulate web lookup."""
    retriever.retrieve(query, top_k=top_k)
