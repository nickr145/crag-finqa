import html
import json
import re
import urllib.parse
import urllib.request
from typing import List, Optional

# SEC requires a descriptive User-Agent identifying the requester for any
# automated access; requests without one are rate-limited/blocked.
_USER_AGENT = "crag-finqa research nicholas.rebello@gmail.com"
_FULL_TEXT_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
_REQUEST_TIMEOUT = 10


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_filing_text(cik: str, accession: str, filename: str) -> str:
    """Fetch the real filing document and strip it down to plain text."""
    accession_nodash = accession.replace("-", "")
    url = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{int(cik)}/{accession_nodash}/{filename}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT) as resp:
        document_html = resp.read().decode("utf-8", errors="ignore")
    # Inline XBRL filings embed a large hidden <ix:header> block of tag/context
    # metadata (element names like "RevenueFromContract...") right at the top
    # of the document, ahead of any visible prose -- strip it before searching
    # or keyword matches land in taxonomy metadata instead of the real text.
    document_html = re.sub(
        r"<ix:header\b.*?</ix:header>", " ", document_html, flags=re.DOTALL | re.IGNORECASE
    )
    text = re.sub(r"<[^>]+>", " ", document_html)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


# Section/year references in cover-page boilerplate ("SECTION 13 OR 15(d)",
# "1934") contain digits too, so a bare digit check isn't selective enough.
# Actual financial figures look like "$5,829", "5,829 million", or "94.0%" --
# require one of those shapes to treat a match window as real financial prose.
_FINANCIAL_FIGURE_RE = re.compile(r"\$\s?\d|\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?\s?%")


_STOPWORDS = {
    "the", "what", "was", "were", "is", "are", "for", "and", "during",
    "compare", "with", "from", "that", "this", "did", "does", "portion",
    "percent", "percentage", "total",
}


def _search_phrases(query: str) -> List[str]:
    """Consecutive-word bigrams first (more targeted, e.g. "net revenue"
    matches together rather than "net" landing on an unrelated sentence),
    then individual significant words as a fallback."""
    words = [w for w in re.findall(r"[a-zA-Z]{3,}", query) if w.lower() not in _STOPWORDS]
    bigrams = [f"{a} {b}" for a, b in zip(words, words[1:])]
    return sorted(set(bigrams), key=len, reverse=True) + sorted(set(words), key=len, reverse=True)


def _extract_snippet(text: str, query: str, window: int = 400) -> Optional[str]:
    """Find a window of real filing text around a matched query phrase.

    A 10-K's cover page and boilerplate legal sections come before the
    actual financial statements, so the *first* keyword match is often
    irrelevant (e.g. "revenue" inside a generic disclosures paragraph).
    Prefer a match window that actually looks like it contains a dollar
    figure, thousands-grouped number, or percentage.
    """
    fallback = None
    for keyword in _search_phrases(query):
        for match in re.finditer(re.escape(keyword), text, flags=re.IGNORECASE):
            idx = match.start()
            start = max(0, idx - window // 2)
            candidate = text[start : start + window].strip()
            if fallback is None:
                fallback = candidate
            if _FINANCIAL_FIGURE_RE.search(candidate):
                return candidate
    return fallback


def search_live_sec_filings(query: str, top_k: int = 3) -> List[str]:
    """Search the real SEC EDGAR full-text search index and pull a matching
    excerpt from the actual 10-K filing document each hit points to."""
    try:
        params = urllib.parse.urlencode({"q": query, "forms": "10-K"})
        data = _fetch_json(f"{_FULL_TEXT_SEARCH_URL}?{params}")
        hits = data.get("hits", {}).get("hits", [])[:top_k]
    except Exception:
        return ["SEC EDGAR full-text search is temporarily unavailable."]

    if not hits:
        return ["No matching SEC EDGAR filings found."]

    results = []
    for hit in hits:
        source = hit.get("_source", {})
        company = (source.get("display_names") or ["Unknown filer"])[0]
        form = source.get("form", "10-K")
        filed = source.get("file_date", "unknown date")
        cik = (source.get("ciks") or [None])[0]
        accession = source.get("adsh")
        filename = hit.get("_id", "").split(":")[-1]

        snippet = None
        if cik and accession and filename:
            try:
                filing_text = _fetch_filing_text(cik, accession, filename)
                snippet = _extract_snippet(filing_text, query)
            except Exception:
                snippet = None

        results.append(
            f"Source: {company} -- {form} filed {filed}\n"
            f"Snippet: {snippet or 'query terms not found in the matched filing document'}"
        )

    return results
