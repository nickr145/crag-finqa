from src.data.parser import parse_financial_markdown


def test_table_rendered_as_markdown():
    table = [["", "amount"], ["2015 net revenue", "$ 5829"]]
    result = parse_financial_markdown(["pre sentence ."], ["post sentence ."], table)
    assert "| " in result
    assert "---" in result
    assert "5829" in result


def test_pre_and_post_text_joined_as_prose():
    # Regression: pre_text/post_text used to be interpolated as raw Python
    # list reprs (e.g. "['sentence one .', 'sentence two .']") instead of
    # being joined into clean prose.
    result = parse_financial_markdown(
        ["this is sentence one .", "this is sentence two ."],
        ["this is a post sentence ."],
        [["h1", "h2"], ["r1", "r2"]],
    )
    assert "[" not in result
    assert "'" not in result
    assert "this is sentence one . this is sentence two ." in result
    assert "this is a post sentence ." in result


def test_empty_table_produces_no_table_block():
    result = parse_financial_markdown(["pre ."], ["post ."], [])
    assert "|" not in result
    assert "pre ." in result
    assert "post ." in result
