"""Naive RAG baseline: retrieve top-1, generate directly, no CRAG correction.

Isolates what the CRAG evaluate/route/fallback mechanism actually adds, by
running the same retriever, the same generation prompt, and the same
numeric_tolerance_match scoring as the CRAG pipeline -- the only difference
is this never checks relevance or falls back to SEC EDGAR when the
retrieved context is weak. Makes real Anthropic API calls (small cost).

Run from the repo root with: python -m scripts.naive_rag_benchmark
"""
import asyncio

from anthropic import AsyncAnthropic

from config.settings import settings
from src.data.loader import load_processed_corpus
from src.evaluation.metrics import numeric_tolerance_match
from src.retrieval.hybrid import ProductionRetriever

NUM_SAMPLES = 10
MAX_CONCURRENT_REQUESTS = 4

_workspace_headers = (
    {"anthropic-workspace-id": settings.ANTHROPIC_WORKSPACE_ID}
    if settings.ANTHROPIC_WORKSPACE_ID
    else {}
)
async_client = AsyncAnthropic(
    api_key=settings.ANTHROPIC_API_KEY, default_headers=_workspace_headers
)


async def _naive_answer(retriever, query: str) -> str:
    results = retriever.search(query, top_k=settings.HYBRID_TOP_K)
    top_doc = results[0][0] if results else ""
    context = top_doc[:1500]

    # Same prompt/model/max_tokens as graph.py's generate_node, so the only
    # variable being measured is the presence/absence of CRAG correction.
    prompt = f"""Context:\n{context}\n\nQuestion: {query}\nProvide a clear, accurate numerical/financial answer."""
    response = await async_client.messages.create(
        model=settings.CLAUDE_MODEL,
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in response.content if b.type == "text").strip()


async def _run_one(retriever, semaphore, position, total, row):
    async with semaphore:
        answer = await _naive_answer(retriever, row["question"])

    is_match = numeric_tolerance_match(answer, row["answer"])
    print(f"\n[{position}/{total}] Query: {row['question']}")
    print(f"Match: {is_match}")
    print(f"Pred: {answer} | Gold: {row['answer']}")
    return is_match


async def main():
    print("Initializing naive RAG baseline...")
    df = load_processed_corpus(num_samples=NUM_SAMPLES)
    retriever = ProductionRetriever(df["context"].tolist())

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    tasks = [
        _run_one(retriever, semaphore, idx + 1, len(df), row)
        for idx, row in df.iterrows()
    ]
    matches = await asyncio.gather(*tasks)

    print(f"\nNaive RAG Accuracy Score: {sum(matches) / len(df):.1%}")


if __name__ == "__main__":
    asyncio.run(main())
