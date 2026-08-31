import re
import math


def numeric_tolerance_match(pred: str, gold: str, rel_tol: float = 1e-2) -> bool:
    """Evaluate financial numerical accuracy with relative tolerance matching."""
    pred_nums = re.findall(r"[-+]?\d*\.\d+|\d+", pred.replace(",", ""))
    gold_nums = re.findall(r"[-+]?\d*\.\d+|\d+", gold.replace(",", ""))

    if not pred_nums or not gold_nums:
        return pred.lower().strip() == gold.lower().strip()

    try:
        val_pred = float(pred_nums[0])
        val_gold = float(gold_nums[0])
        return math.isclose(val_pred, val_gold, rel_tol=rel_tol)
    except ValueError:
        return False
