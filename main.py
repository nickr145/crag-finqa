from dataset import load_finqa_dataset
from retrieval import HybridRetriever
from pipeline import run_crag
from metrics import compute_exact_match


def main():
    print("Loading FinQA Dataset...")
    df = load_finqa_dataset(num_samples=10)

    print("Building Hybrid Search Index...")
    retriever = HybridRetriever(df["context"].tolist())

    results = []
    for idx, row in df.iterrows():
        out = run_crag(row["question"], retriever)
        out["gold"] = row["answer"]
        results.append(out)
        print(
            f"[{idx+1}/{len(df)}] Action: {out['action']} | Query: {row['question'][:40]}..."
        )

    preds = [r["answer"] for r in results]
    golds = [r["gold"] for r in results]
    print(f"\nExact Match: {compute_exact_match(preds, golds):.1%}")


if __name__ == "__main__":
    main()
