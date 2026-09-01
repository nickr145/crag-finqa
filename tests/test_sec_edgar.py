from src.retrieval.sec_edgar import _extract_snippet, _search_phrases

SAMPLE_TEXT = (
    "ANNUAL REPORT PURSUANT TO SECTION 13 OR 15(d) OF THE SECURITIES "
    "EXCHANGE ACT OF 1934. Commission File Number 001-11299. "
    "Results of Operations: 2015 net revenue was $5,829 million compared "
    "to $5,735 million in 2014, an increase of $94 million driven by "
    "retail electric price changes."
)


def test_search_phrases_prefers_bigrams_over_single_words():
    phrases = _search_phrases("what is the net change in net revenue during 2015?")
    assert "net revenue" in phrases
    # bigrams are listed before single words
    bigram_positions = [i for i, p in enumerate(phrases) if " " in p]
    single_word_positions = [i for i, p in enumerate(phrases) if " " not in p]
    assert max(bigram_positions) < min(single_word_positions)


def test_search_phrases_drops_stopwords():
    phrases = _search_phrases("what is the total revenue for 2015?")
    assert "the total" not in phrases
    assert "for 2015" not in phrases


def test_extract_snippet_prefers_window_with_real_financial_figure():
    # The keyword "SECTION" appears in the boilerplate cover-page text
    # first, ahead of "net revenue" in the actual financial content -- the
    # snippet should skip the boilerplate and land on the real figures.
    snippet = _extract_snippet(SAMPLE_TEXT, "net revenue 2015")
    assert snippet is not None
    assert "5,829" in snippet


def test_extract_snippet_falls_back_when_nothing_matches():
    assert _extract_snippet("no relevant content here", "totally unrelated query") is None


def test_extract_snippet_falls_back_to_first_match_if_no_figure_found():
    text = "revenue is discussed here without any numbers at all in this sentence."
    snippet = _extract_snippet(text, "revenue")
    assert snippet is not None
    assert "revenue is discussed" in snippet
