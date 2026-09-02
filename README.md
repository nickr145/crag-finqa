# Financial CRAG (Corrective RAG for FinQA)

An implementation of Corrective RAG for financial question-answering over
[FinQA](https://github.com/czyssrs/FinQA) filings, built with LangGraph and
Claude. Instead of blindly feeding retrieved context to the generator,
the pipeline scores retrieval quality and routes to one of three
correction paths before answering.

This README reports real, reproducible numbers from this repo's own
scripts — including places where the results don't flatter the system.
See [Known Limitations](#known-limitations) for what's still rough.

## Architecture

```mermaid
graph TD
    A[retrieve] --> B[evaluate]
    B -->|mean score <= -0.5<br/>INCORRECT| C[fallback<br/>SEC EDGAR full-text search]
    B -->|mean score > -0.5<br/>CORRECT / AMBIGUOUS| D[refine<br/>top internal doc]
    C --> E[generate]
    D --> E[generate]
```

- **retrieve**: hybrid BM25 + dense search over the loaded FinQA corpus
- **evaluate**: Claude scores each retrieved document's relevance in a single batched call, `-1.0` to `1.0`
- **route**: mean score `>= 0.5` → CORRECT, `<= -0.5` → INCORRECT, otherwise AMBIGUOUS
- **fallback** (INCORRECT only): discards the internal context, searches SEC EDGAR's real full-text index instead
- **refine** (CORRECT/AMBIGUOUS): truncates the top retrieved document to 1500 chars
- **generate**: Claude answers from whichever context path was taken

Note the honest gap from the original design: AMBIGUOUS is meant to *merge*
internal and external context, but currently routes through the same
`refine` path as CORRECT — there's no merge step implemented yet.

## Technical components

**Hybrid retrieval** (`src/retrieval/hybrid.py`): BM25Okapi and dense
cosine similarity (`all-MiniLM-L6-v2`) are both computed on every query,
min-max normalized, and combined as `0.4 * bm25_norm + 0.6 * dense_norm`
— a real weighted-fusion step, not reciprocal rank fusion, and not one
retriever silently ignored.

**SEC EDGAR fallback** (`src/retrieval/sec_edgar.py`): queries EDGAR's
real full-text search API (`efts.sec.gov`), then fetches the actual
matched 10-K document from `sec.gov/Archives/edgar/...`. Strips the
hidden `<ix:header>` XBRL metadata block that inline-XBRL filings embed
ahead of the visible text, then extracts a snippet by phrase-matching
(bigrams like "net revenue" before single words) and preferring a match
window that looks like a real financial figure (`$X`, `X,XXX`, or `X%`)
over cover-page boilerplate. This is a full-text search heuristic, not
structured data extraction — it reliably finds the *right filing*, less
reliably the *exact right paragraph*.

**Async concurrency** (`src/workflow/graph.py`): `evaluate_node` and
`generate_node` are native async functions using `AsyncAnthropic`
throughout; the graph runs via `ainvoke()`. `main.py`'s benchmark runs
questions concurrently through `asyncio.gather` with a bounded semaphore.
Real measured speedup via `scripts/benchmark_concurrency.py`: **30.7s
sequential → 12.0s concurrent** for 5 questions at concurrency 4
(2.56x).

**Numeric tolerance metric** (`src/evaluation/metrics.py`): checks every
number extracted from the prediction against gold (not just the first —
free-text answers often restate a year before the actual value), parses
`million`/`billion`/`thousand`/`trillion` suffixes, and reconciles
percent-vs-fraction scale (`14.5%` vs `0.14464`). Non-numeric gold
answers (`yes`/`no`) match as a whole word within the prediction rather
than requiring exact full-string equality.

**Observability**: LangGraph auto-instruments every node for LangSmith
when `LANGSMITH_TRACING=true` — no extra code needed. Verified live:
traces for `retrieve`/`evaluate`/`route_action`/`fallback`/`generate`
all land in the configured project.

## Benchmark results

All numbers below are from real runs against the live Anthropic API on
the same 10-question FinQA sample (`num_samples=10`), using
`numeric_tolerance_match` for scoring. **This is a small, single-run
sample size** — see the caveats below before reading too much into the
exact percentages.

| Approach | Accuracy | Script |
|---|---|---|
| Naive RAG (top-1 doc, no correction) | 40.0% | `python -m scripts.naive_rag_benchmark` |
| Financial CRAG | 30.0% | `python main.py` |

Naive RAG scored higher on this run. Two honest reasons why, not spin:

1. **n=10 with non-pinned sampling temperature is noisy.** The CRAG score
   alone moved from 10% to 30% across two runs this session with zero
   code changes to `evaluate_node`/`generate_node` — a 3-question swing
   either way is within normal variance at this sample size, not a
   reliable signal.
2. **The INCORRECT branch is a real tradeoff, not a strict improvement.**
   When CRAG routes to `fallback`, it *discards* the internal retrieved
   doc entirely in favor of the SEC EDGAR search result. The EDGAR
   fallback finds the real, correct filing but — being a text-search
   heuristic — doesn't always land on the exact right paragraph (see
   above). Naive RAG always keeps whatever the internal retriever found,
   which is sometimes more useful than what replaces it.

What *did* hold up across runs, visible directly in the transcripts both
scripts print: when neither context source actually contains the answer,
CRAG's generation is more likely to say "I don't have sufficient data"
rather than confidently inventing a number. That's a real, qualitative
difference in failure mode — a more honest claim than an accuracy
delta this sample size can't actually support.

An earlier run (before the SEC EDGAR fallback was replaced — see below)
scored CRAG at 10.0% on this same slice, entirely because the fallback
was a generic DuckDuckGo web search returning irrelevant homepage
snippets instead of real filing data.

## Known limitations

- **AMBIGUOUS doesn't merge context.** Routes through the same path as
  CORRECT; the internal+external merge described in the original design
  isn't implemented.
- **EDGAR snippet extraction is a heuristic**, not semantic search or
  structured XBRL data extraction. It reliably identifies the correct
  company and filing; it doesn't reliably land on the exact relevant
  paragraph within a 100+ page document.
- **Benchmark sample size is 10 questions.** The percentages above are
  illustrative, not statistically meaningful — treat them as "the
  pipeline runs and produces real answers," not as a precision claim.
  A larger, fixed eval set (with `temperature=0`) would be needed for a
  trustworthy comparison.
- **Test coverage is unit-level plus one live integration test**, not
  full pipeline correctness on every input. See [Testing](#testing).

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in ANTHROPIC_API_KEY at minimum
```

`.env` variables:

| Variable | Required | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | yes | |
| `CLAUDE_MODEL` | no | defaults to `claude-sonnet-5` |
| `ANTHROPIC_WORKSPACE_ID` | only for identity-linked/SSO API keys | sent as the `anthropic-workspace-id` header |
| `LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT` | no | enables tracing when set |

## Running it

```bash
# fast unit tests (no network, no API cost) -- 24 tests, ~5s
pytest

# include the live integration test against the real API
pytest --run-live

# CLI benchmark over the FinQA sample (concurrent)
python main.py

# naive-RAG baseline for comparison
python -m scripts.naive_rag_benchmark

# sequential-vs-concurrent timing comparison
python -m scripts.benchmark_concurrency

# API server
python app.py          # http://localhost:8000/v1/query

# Streamlit demo UI (needs app.py running)
streamlit run frontend.py
```

## Testing

The suite (`tests/`) is split into fast unit tests that run by default
and one live test gated behind `pytest --run-live` so routine test runs
don't cost API credits:

- `test_metrics.py` — numeric tolerance, scale suffixes, percent/fraction
  reconciliation, yes/no matching
- `test_parser.py` — table-to-Markdown rendering, prose joining
- `test_sec_edgar.py` — phrase extraction and snippet-selection logic
- `test_state_schema.py` — regression lock on the LangGraph state schema
- `test_graph_async.py` — the graph requires `ainvoke()`, not `invoke()`,
  and returns full state including `confidence_scores`
- `test_workflow.py` (`@pytest.mark.live`) — one real end-to-end run
  against the live Anthropic API

## Project structure

```
crag-finqa/
├── config/settings.py           # pydantic-settings config from .env
├── src/
│   ├── data/
│   │   ├── loader.py             # FinQA loader
│   │   └── parser.py             # table + prose → Markdown context
│   ├── retrieval/
│   │   ├── hybrid.py             # BM25 + dense fusion
│   │   └── sec_edgar.py          # real EDGAR full-text search fallback
│   ├── evaluation/
│   │   ├── scorer.py             # batched relevance scoring
│   │   └── metrics.py            # numeric tolerance matching
│   └── workflow/
│       ├── state.py              # CRAGState TypedDict
│       └── graph.py              # LangGraph state machine
├── scripts/
│   ├── benchmark_concurrency.py  # sequential vs. concurrent timing
│   └── naive_rag_benchmark.py    # naive RAG baseline for comparison
├── tests/
├── app.py                        # FastAPI REST endpoint
├── main.py                       # CLI benchmark runner (concurrent)
├── frontend.py                   # Streamlit demo UI
└── conftest.py                   # pytest --run-live flag
```
