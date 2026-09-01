from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.data.loader import load_processed_corpus
from src.retrieval.hybrid import ProductionRetriever
from src.workflow.graph import build_crag_graph

app = FastAPI(title="Financial CRAG Service", version="2.0.0")

# initialize retriever and workflow graph on startup
corpus_df = load_processed_corpus(num_samples=35)
retriever = ProductionRetriever(corpus_df["context"].tolist())
crag_graph = build_crag_graph(retriever)


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    action: str
    confidence_scores: list[float]
    final_answer: str


@app.post("/v1/query", response_model=QueryResponse)
async def handle_query(req: QueryRequest):
    try:
        # evaluate_node and generate_node are native async nodes now, so the
        # graph must be driven with ainvoke() rather than the sync invoke().
        output = await crag_graph.ainvoke({"query": req.query})
        return QueryResponse(
            query=output["query"],
            action=output["action"],
            confidence_scores=output["confidence_scores"],
            final_answer=output["final_answer"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
