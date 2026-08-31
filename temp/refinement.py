from evaluator import score_relevance


def refine_knowledge(doc: str, query: str, chunk_size: int = 3) -> str:
    """Decompose doc into sentence chunks, filter low-scoring units, recompose."""
    sentences = [s.strip() for s in doc.split(".") if s.strip()]
    chunks = []

    for i in range(0, len(sentences), chunk_size):
        chunk = ". ".join(sentences[i : i + chunk_size]) + "."
        if chunk.strip():
            chunks.append(chunk)

    if not chunks:
        return doc[:500]

    chunk_scores = [(chunk, score_relevance(query, chunk)) for chunk in chunks]
    top_chunks = [
        c
        for c, score in sorted(chunk_scores, key=lambda x: x[1], reverse=True)
        if score > -0.3
    ][:5]

    return " ".join(top_chunks) if top_chunks else chunk_scores[0][0]
