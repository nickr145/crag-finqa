import re
import math
from typing import List

_SCALE_WORDS = {
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
    "trillion": 1e12,
}

_NUMBER_RE = re.compile(
    r"([-+]?(?:\d*\.\d+|\d+))\s*(thousand|million|billion|trillion)?",
    re.IGNORECASE,
)


def _extract_numbers(text: str) -> List[float]:
    """Extract numeric values, scaling word suffixes like 'million'/'billion' into raw magnitude."""
    values = []
    for num_str, scale in _NUMBER_RE.findall(text.replace(",", "")):
        try:
            value = float(num_str)
        except ValueError:
            continue
        if scale:
            value *= _SCALE_WORDS[scale.lower()]
        values.append(value)
    return values


def numeric_tolerance_match(pred: str, gold: str, rel_tol: float = 1e-2) -> bool:
    """Evaluate financial numerical accuracy with relative tolerance matching."""
    pred_nums = _extract_numbers(pred)
    gold_nums = _extract_numbers(gold)

    if not pred_nums or not gold_nums:
        gold_norm = gold.lower().strip()
        pred_norm = pred.lower().strip()
        if gold_norm == pred_norm:
            return True
        # Short categorical answers (e.g. "yes"/"no") often appear inside a
        # full-sentence prediction rather than as the whole response.
        return bool(re.search(rf"\b{re.escape(gold_norm)}\b", pred_norm))

    val_gold = gold_nums[0]

    # Claude's free-text answer often restates other figures (e.g. a year)
    # before the actual value, so check every extracted number against gold
    # rather than assuming the first one is the answer. Also check the
    # percent-scale variants (0.145 vs "14.5%") since FinQA gold answers and
    # free-text predictions don't consistently agree on fraction vs percent.
    for candidate in pred_nums:
        for scaled in (candidate, candidate / 100, candidate * 100):
            if math.isclose(scaled, val_gold, rel_tol=rel_tol):
                return True
    return False
