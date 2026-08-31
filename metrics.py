from typing import List


def compute_exact_match(predictions: List[str], gold: List[str]) -> float:
    matches = sum(
        1 for p, g in zip(predictions, gold) if p.lower().strip() == g.lower().strip()
    )
    return matches / len(predictions) if predictions else 0.0
