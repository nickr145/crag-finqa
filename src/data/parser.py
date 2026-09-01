from typing import List


def _format_table_markdown(table: List[List[str]]) -> str:
    """Render a FinQA table (list of rows) as a Markdown table, preserving row/column layout."""
    if not table:
        return ""

    header, *rows = table
    lines = ["| " + " | ".join(str(cell) for cell in header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def parse_financial_markdown(pre_text: List[str], post_text: List[str], table: List[List[str]]) -> str:
    """Join narrative text around a layout-aware Markdown rendering of the financial table."""
    pre = " ".join(pre_text)
    post = " ".join(post_text)
    table_md = _format_table_markdown(table)
    return f"{pre}\n\n{table_md}\n\n{post}".strip()
