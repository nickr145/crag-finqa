import json
import urllib.request
import pandas as pd
from src.data.parser import parse_financial_markdown


def load_processed_corpus(num_samples: int = 35) -> pd.DataFrame:
    """Fetch raw FinQA records and apply layout-aware table formatting."""
    url = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json"
    with urllib.request.urlopen(url) as response:
        raw_data = json.loads(response.read().decode())[:num_samples]

    processed = []

    for item in raw_data:
        full_ctx = parse_financial_markdown(
            item["pre_text"], item["post_text"], item["table"]
        )
        processed.append(
            {
                "id": item.get("id", "unknown"),
                "question": item["qa"]["question"],
                "context": full_ctx,
                "answer": str(item["qa"]["exe_ans"]),
            }
        )

    return pd.DataFrame(processed)
