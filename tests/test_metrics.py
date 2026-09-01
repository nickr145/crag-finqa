from src.evaluation.metrics import numeric_tolerance_match


def test_exact_match():
    assert numeric_tolerance_match("94.0", "94.0")


def test_within_tolerance():
    assert numeric_tolerance_match("94.05", "94.0")


def test_outside_tolerance():
    assert not numeric_tolerance_match("100.0", "94.0")


def test_prefers_matching_number_over_first_number():
    # Regression: numeric_tolerance_match used to only check pred_nums[0],
    # missing the real answer whenever the model restated an unrelated
    # number (e.g. a year) before the actual value.
    assert numeric_tolerance_match(
        "In fiscal 2018, the operating income was 94.0.", "94.0"
    )


def test_scale_suffix_million():
    assert numeric_tolerance_match("$94.0 million", "94000000")


def test_scale_suffix_billion():
    assert numeric_tolerance_match("revenue grew to $1.2 billion", "1200000000")


def test_wrong_scaled_number_rejected():
    assert not numeric_tolerance_match("$50.0 million", "94000000")


def test_percent_vs_fraction_scale():
    assert numeric_tolerance_match("14.5%", "0.14464")


def test_percent_vs_fraction_scale_inverse():
    assert numeric_tolerance_match("111.97%", "1.1197")


def test_genuinely_different_number_is_not_a_scale_issue():
    assert not numeric_tolerance_match("8.61%", "0.06757")


def test_yes_no_substring_match():
    assert numeric_tolerance_match(
        "Based on the data, yes, Altria outperformed the S&P 500.", "yes"
    )


def test_yes_no_mismatch():
    assert not numeric_tolerance_match("No, it did not outperform.", "yes")


def test_unrelated_text_is_not_a_false_positive():
    assert not numeric_tolerance_match("completely unrelated text", "yes")
