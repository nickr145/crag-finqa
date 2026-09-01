from anthropic import AsyncAnthropic
from langgraph.graph import StateGraph, END
from src.workflow.state import CRAGState
from src.evaluation.scorer import batch_score_documents
from src.retrieval.sec_edgar import search_live_sec_filings
from config.settings import settings

_workspace_headers = (
    {"anthropic-workspace-id": settings.ANTHROPIC_WORKSPACE_ID}
    if settings.ANTHROPIC_WORKSPACE_ID
    else {}
)
async_client = AsyncAnthropic(
    api_key=settings.ANTHROPIC_API_KEY, default_headers=_workspace_headers
)


def build_crag_graph(retriever):
    workflow = StateGraph(CRAGState)

    def retrieve_node(state: CRAGState):
        results = retriever.search(state["query"], top_k=settings.HYBRID_TOP_K)
        return {"documents": [r[0] for r in results]}

    async def evaluate_node(state: CRAGState):
        scores = await batch_score_documents(state["query"], state["documents"])
        mean_score = sum(scores) / len(scores) if scores else 0.0

        if mean_score >= settings.THRESHOLD_HIGH:
            action = "CORRECT"
        elif mean_score <= settings.THRESHOLD_LOW:
            action = "INCORRECT"
        else:
            action = "AMBIGUOUS"

        return {"confidence_scores": scores, "action": action}

    def fallback_node(state: CRAGState):
        external_docs = search_live_sec_filings(state["query"], top_k=2)
        return {"refined_context": "\n\n".join(external_docs)}

    def refine_node(state: CRAGState):
        top_doc = state["documents"][0] if state["documents"] else ""
        return {"refined_context": top_doc[:1500]}

    async def generate_node(state: CRAGState):
        prompt = f"""Context:\n{state['refined_context']}\n\nQuestion: {state['query']}\nProvide a clear, accurate numerical/financial answer."""
        response = await async_client.messages.create(
            model=settings.CLAUDE_MODEL,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        # claude-sonnet-5 can prepend a ThinkingBlock before the TextBlock,
        # so pull out only text blocks rather than assuming content[0] is text.
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        return {"final_answer": text}

    def route_action(state: CRAGState):
        if state["action"] == "INCORRECT":
            return "fallback"
        return "refine"

    # Define Graph Architecture
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("evaluate", evaluate_node)
    workflow.add_node("fallback", fallback_node)
    workflow.add_node("refine", refine_node)
    workflow.add_node("generate", generate_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "evaluate")
    workflow.add_conditional_edges(
        "evaluate", route_action, {"fallback": "fallback", "refine": "refine"}
    )
    workflow.add_edge("fallback", "generate")
    workflow.add_edge("refine", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()
