from duckduckgo_search import DDGS
from typing import List


def search_live_sec_filings(query: str, top_k: int = 3) -> List[str]:
    """Execute live external web search fallback via DuckDuckGo API."""
    results = []
    try:
        with DDGS() as ddgs:
            records = ddgs.text(f"financial filing SEC 10-K {query}", max_results=top_k)
            for r in records:
                results.append(f"Source: {r['title']}\nSnippet: {r['body']}")
    except Exception:
        results = ["Fallback search temporarily unavailable"]

    return results if results else ["No external SEC results retrieved."]
