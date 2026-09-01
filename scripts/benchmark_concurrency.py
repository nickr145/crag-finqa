"""One-off timing comparison: sequential vs. concurrent CRAG graph execution.

Runs the same set of real FinQA questions through the graph two ways --
one graph.ainvoke() awaited at a time, then via asyncio.gather() with a
bounded semaphore -- and reports real wall-clock numbers for each. Makes
real Anthropic API calls (small cost).

Run from the repo root with: python -m scripts.benchmark_concurrency
(needs -m so the src package is importable; running the file directly
won't have the repo root on sys.path)
"""
import asyncio
import time

from src.data.loader import load_processed_corpus
from src.retrieval.hybrid import ProductionRetriever
from src.workflow.graph import build_crag_graph

NUM_SAMPLES = 5
CONCURRENCY = 4


async def run_sequential(graph, queries):
    start = time.perf_counter()
    for query in queries:
        await graph.ainvoke({"query": query})
    return time.perf_counter() - start


async def run_concurrent(graph, queries, concurrency):
    semaphore = asyncio.Semaphore(concurrency)

    async def _one(query):
        async with semaphore:
            await graph.ainvoke({"query": query})

    start = time.perf_counter()
    await asyncio.gather(*(_one(query) for query in queries))
    return time.perf_counter() - start


async def main():
    print(f"Loading {NUM_SAMPLES} FinQA questions...")
    df = load_processed_corpus(num_samples=NUM_SAMPLES)
    retriever = ProductionRetriever(df["context"].tolist())
    graph = build_crag_graph(retriever)
    queries = df["question"].tolist()

    print(f"\nRunning {NUM_SAMPLES} queries sequentially...")
    sequential_time = await run_sequential(graph, queries)
    print(f"Sequential: {sequential_time:.1f}s")

    print(f"\nRunning {NUM_SAMPLES} queries concurrently (max {CONCURRENCY} at once)...")
    concurrent_time = await run_concurrent(graph, queries, CONCURRENCY)
    print(f"Concurrent: {concurrent_time:.1f}s")

    speedup = sequential_time / concurrent_time if concurrent_time else float("inf")
    print(f"\nSpeedup: {speedup:.2f}x")


if __name__ == "__main__":
    asyncio.run(main())
