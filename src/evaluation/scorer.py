import json
from anthropic import AsyncAnthropic
from typing import List
from config.settings import settings

_workspace_headers = (
    {"anthropic-workspace-id": settings.ANTHROPIC_WORKSPACE_ID}
    if settings.ANTHROPIC_WORKSPACE_ID
    else {}
)
async_client = AsyncAnthropic(
    api_key=settings.ANTHROPIC_API_KEY, default_headers=_workspace_headers
)


async def batch_score_documents(query: str, docs: List[str]) -> List[float]:
    """Evaluate document relevance concurrently using Async Claude API."""
    formatted_docs = "\n\n".join(
        [f"<doc id='{i}'>{d[:800]}</doc>" for i, d in enumerate(docs)]
    )

    prompt = f"""Evaluate how relevant each document is for answering the financial query.
Query: {query}

Documents:
{formatted_docs}

Return ONLY valid JSON matching this schema:
{{
  "scores": [float]  // List of scores between -1.0 (irrelevant) and 1.0 (highly relevant)
}}"""

    response = await async_client.messages.create(
        model=settings.CLAUDE_MODEL,
        max_tokens=250,
        messages=[{"role": "user", "content": prompt}],
    )

    try:
        # claude-sonnet-5 can prepend a ThinkingBlock before the TextBlock,
        # so pull out only text blocks rather than assuming content[0] is text.
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        data = json.loads(text)
        return [max(-1.0, min(1.0, float(s))) for s in data.get("scores", [])]
    except Exception:
        return [0.0] * len(docs)
