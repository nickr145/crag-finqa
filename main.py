from src.data.loader import load_processed_corpus
from src.retrieval.hybrid import ProductionRetriever
from src.workflow.graph import build_crag_graph
from src.evaluation.metrics import numeric_tolerance_match


def main():
    print("Initializing Financial CRAG Engine...")
    df = load_processed_corpus(num_samples=10)
    retriever = ProductionRetriever(df["context"].tolist())
    graph = build_crag_graph(retriever)

    correct_count = 0
    for idx, row in df.iterrows():
        print(f"\n[{idx+1}/{len(df)}] Query: {row['question']}")
        result = graph.invoke({"query": row["question"]})

        is_match = numeric_tolerance_match(result["final_answer"], row["answer"])
        if is_match:
            correct_count += 1

        print(f"Action: {result['action']} | Match: {is_match}")
        print(f"Pred: {result['final_answer']} | Gold: {row['answer']}")

    print(f"\nAccuracy Score: {correct_count / len(df):.1%}")


if __name__ == "__main__":
    main()
