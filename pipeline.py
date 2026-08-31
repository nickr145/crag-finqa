from anthropic import Anthropic
import config
from evaluator import trigger_action
from refinement import refine_knowledge
from fallback import web_search_fallback

client = Anthropic()


def run_crag(query: str, retriever) -> dict:
    retrieved = retriever.retrieve(query, top_k=10)
    action, confidence, scores = trigger_action(retrieved, query)

    if action == "CORRECT":
        context = refine_knowledge(retrieved[0][1], query)
        source = "internal_refined"
    elif action == "INCORRECT":
        web_results = web_search_fallback(query, retriever, top_k=3)
        context = refine_knowledge(web_results[0][1], query)
        source = "web_search"
    else:
        internal_ctx = refine_knowledge(retrieved[0][1], query)
        web_doc = web_search_fallback(query, retriever, top_k=2)[0][1]
        context = (
            internal_ctx
            + "\n\n[Additional Context]\n"
            + refine_knowledge(web_doc, query)
        )
        source = "hybrid"

    prompt = (
        f"Context:\n{context}\n\nQuestion: {query}\nProvide a clear, concise answer."
    )
    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}],
    )

    return {
        "query": query,
        "action": action,
        "confidence": confidence,
        "source": source,
        "answer": response.content[0].text.strip(),
    }
