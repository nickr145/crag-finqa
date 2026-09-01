import asyncio

from src.data.loader import load_processed_corpus
from src.retrieval.hybrid import ProductionRetriever
from src.workflow.graph import build_crag_graph
from src.evaluation.metrics import numeric_tolerance_match

# Bounds how many graph invocations (and therefore Claude API calls) run at
# once, so the benchmark gets real concurrency without blowing through
# Anthropic's rate limits.
MAX_CONCURRENT_REQUESTS = 4


async def _run_one(graph, semaphore, position, total, row):
    async with semaphore:
        result = await graph.ainvoke({"query": row["question"]})

    is_match = numeric_tolerance_match(result["final_answer"], row["answer"])
    print(f"\n[{position}/{total}] Query: {row['question']}")
    print(f"Action: {result['action']} | Match: {is_match}")
    print(f"Pred: {result['final_answer']} | Gold: {row['answer']}")
    return is_match


async def main_async():
    print("Initializing Financial CRAG Engine...")
    df = load_processed_corpus(num_samples=10)
    retriever = ProductionRetriever(df["context"].tolist())
    graph = build_crag_graph(retriever)

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
    tasks = [
        _run_one(graph, semaphore, idx + 1, len(df), row)
        for idx, row in df.iterrows()
    ]
    matches = await asyncio.gather(*tasks)

    print(f"\nAccuracy Score: {sum(matches) / len(df):.1%}")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
