import json
import urllib.request
import pandas as pd
from typing import Dict, Any


def load_finqa_dataset(num_samples: int = 35) -> pd.DataFrame:
    """Fetch original FinQA test slice and reformat into standardized DataFrame."""
    url = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json"
    with urllib.request.urlopen(url) as response:
        raw_data = json.loads(response.read().decode())

    raw_data = raw_data[:num_samples]
    qa_pairs = []

    for example in raw_data:
        context = f"{example['pretext']}\n\n[TABLE]\n{example['post_text']}"
        qa_pairs.append(
            {
                "question": example["qa"]["question"],
                "context": context,
                "answer": str(example["qa"]["exe_ans"]),
                "source": example.get("id", "unknown"),
            }
        )

    return pd.DataFrame(qa_pairs)
