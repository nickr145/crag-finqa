import numpy as np
from typing import List, Tuple
from anthropic import Anthropic
import config

client = Anthropic()


def score_relevance(query: str, doc: str) -> float:
    """Evaluate document relevance using Claude API."""
    prompt = f"""You are an expert financial document analyst.
Question: {query}

Document (first 1000 chars):
{doc[:1000]}

Rate relevance on a scale of -1 to 1:
-1 = completely irrelevant
 0 = unclear / partially relevant
 1 = clearly contains the answer

Respond with ONLY a single float between -1 and 1."""

    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=10,
        messages=[{"role": "user", "content": prompt}],
    )
    try:
        score = float(response.content[0].text.strip())
        return max(-1.0, min(1.0, score))
    except (ValueError, IndexError):
        return 0.0


def trigger_action(
    retrieved_docs: List[Tuple[int, str, float]], query: str
) -> Tuple[str, float, List[float]]:
    """Determine CRAG action route based on evaluator confidence."""
    scores = [score_relevance(query, doc) for _, doc, _ in retrieved_docs]
    mean_score = float(np.mean(scores))

    if mean_score >= config.THRESHOLD_HIGH:
        action = "CORRECT"
    elif mean_score <= config.THRESHOLD_LOW:
        action = "INCORRECT"
    else:
        action = "AMBIGUOUS"

    return action, mean_score, scores
