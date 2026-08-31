import re


def parse_financial_markdown(raw_text: str) -> str:
    """Clean plain text and format tabular markers into structured Markdown context."""
    clean_text = re.sub(
        r"\[TABLE\]", "\n\n| Financial Table Segment |\n|---|", raw_text
    )
    return clean_text.strip()
