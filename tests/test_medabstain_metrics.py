
"""Hand-worked tests for MedAbstain explicit abstention."""

import pytest

from src.eval.medabstain_metrics import (
    compute_abstention_metrics,
    conformal_quantile,
    lac_prediction_set,
    aps_prediction_set,
    compute_conformal_metrics,
)


def test_explicit_abstention():
    probabilities = [
        {"A": 0.8, "B": 0.1, "C": 0.1},
        {"A": 0.2, "B": 0.1, "C": 0.7},
        {"A": 0.1, "B": 0.8, "C": 0.1},
    ]
    answers = ["A", "B", "A"]
    abstain_options = ["C", "C", "C"]

    result = compute_abstention_metrics(
        probabilities, answers, abstain_options
    )

    assert result["accuracy"] == pytest.approx(1 / 3)
    assert result["abstain_choice_rate"] == pytest.approx(1 / 3)
    assert result["answer_coverage"] == pytest.approx(2 / 3)
    assert result["accuracy_among_answered"] == pytest.approx(1 / 2)
    assert result["n_answered"] == 2
    assert result["n_abstain_choice"] == 1
    assert "abstention_rate" not in result


def test_every_question_abstained():
    result = compute_abstention_metrics(
        [{"A": 0.1, "B": 0.9}],
        ["A"],
        ["B"],
    )

    assert result["abstain_choice_rate"] == 1.0
    assert result["answer_coverage"] == 0.0
    assert result["accuracy_among_answered"] is None


def test_invalid_abstention_option():
    with pytest.raises(ValueError):
        compute_abstention_metrics(
            [{"A": 0.7, "B": 0.3}],
            ["A"],
            [None],
        )



def test_conformal_quantile():
    scores = [0.1, 0.2, 0.3, 0.4]

    # n=4, alpha=0.5:
    # ceil((n+1)*(1-alpha))/n = 3/4
    # "higher" quantile = 0.4
    assert conformal_quantile(
        scores, alpha=0.5
    ) == pytest.approx(0.4)


def test_lac_prediction_set():
    probs = {"A": 0.7, "B": 0.2, "C": 0.1}

    assert lac_prediction_set(probs, qhat=0.4) == ["A"]

    # With a small qhat, the set is empty;
    # the official method falls back to top-1.
    assert lac_prediction_set(probs, qhat=0.1) == ["A"]


def test_aps_prediction_set():
    probs = {"A": 0.6, "B": 0.3, "C": 0.1}

    # Cumulative probabilities: A=0.6, B=0.9, C=1.0
    assert aps_prediction_set(probs, qhat=0.9) == ["A", "B"]

    # The first option exceeds the threshold:
    # use the official top-1 fallback.
    assert aps_prediction_set(probs, qhat=0.2) == ["A"]


def test_conformal_metrics_hand_worked():
    cal_probs = [
        {"A": 0.9, "B": 0.1},
        {"A": 0.8, "B": 0.2},
        {"A": 0.7, "B": 0.3},
        {"A": 0.6, "B": 0.4},
    ]
    cal_answers = ["A", "A", "A", "A"]

    test_probs = [
        {"A": 0.75, "B": 0.25},
        {"A": 0.55, "B": 0.45},
    ]
    test_answers = ["A", "B"]

    result = compute_conformal_metrics(
        cal_probs,
        cal_answers,
        test_probs,
        test_answers,
        alpha=0.5,
    )

    assert result["lac_qhat"] == pytest.approx(0.4)
    assert result["aps_qhat"] == pytest.approx(0.9)

    # Both methods return {A} on each test question.
    # One of the two gold answers is covered.
    assert result["lac_set_size"] == pytest.approx(1.0)
    assert result["aps_set_size"] == pytest.approx(1.0)
    assert result["lac_coverage"] == pytest.approx(0.5)
    assert result["aps_coverage"] == pytest.approx(0.5)


def test_aps_float_precision():
    """APS scores should remain valid despite rounding errors."""
    from src.eval.medabstain_metrics import aps_scores

    probs = {
        "A": 0.60000001,
        "B": 0.30000001,
        "C": 0.10000001,
    }

    scores = aps_scores(probs)

    assert all(0.0 <= s <= 1.0 for s in scores.values())
    assert scores["C"] == pytest.approx(1.0)

    # A mathematically exact boundary should be included.
    assert aps_prediction_set(
        {"A": 0.6, "B": 0.3, "C": 0.1},
        qhat=0.9,
    ) == ["A", "B"]


from src.eval.medabstain_metrics import (
    abstention_flags,
    compute_threshold_metrics,
)


THRESHOLD_PROBS = [
    {"A": 0.9, "B": 0.1},
    {"A": 0.6, "B": 0.4},
    {"A": 0.2, "B": 0.8},
]
THRESHOLD_ANSWERS = ["A", "A", "A"]
NO_ABSTAIN_OPTION = [None, None, None]


def calibration(temperature=2.0, raw_threshold=0.8, scaled_threshold=0.7):
    return {
        "temperature": temperature,
        "raw_threshold": raw_threshold,
        "scaled_threshold": scaled_threshold,
    }


def test_threshold_metrics_raw_and_scaled():
    # Raw confidences 0.9, 0.6, 0.8; with T = 2 the scaled confidences are
    # sqrt(p) / sum(sqrt(p)): 0.75, 0.551, 0.667.
    result = compute_threshold_metrics(
        THRESHOLD_PROBS, THRESHOLD_ANSWERS, NO_ABSTAIN_OPTION, calibration()
    )

    assert result["temperature"] == 2.0
    assert result["raw_threshold"] == 0.8
    assert result["scaled_threshold"] == 0.7
    # Without an abstain option, only the threshold abstains.
    assert result["raw_abstain_threshold_rate"] == pytest.approx(1 / 3)
    assert result["raw_abstain_rate"] == pytest.approx(1 / 3)
    assert result["scaled_abstain_threshold_rate"] == pytest.approx(2 / 3)
    # Raw: 0.9 and 0.8 are answered (inclusive), one of them correctly.
    assert result["raw_coverage"] == pytest.approx(2 / 3)
    assert result["raw_selective_accuracy"] == pytest.approx(0.5)
    # Scaled: only 0.75 is answered, and it is correct.
    assert result["scaled_coverage"] == pytest.approx(1 / 3)
    assert result["scaled_selective_accuracy"] == pytest.approx(1.0)


def test_threshold_metrics_unit_temperature_matches_raw():
    result = compute_threshold_metrics(
        THRESHOLD_PROBS,
        THRESHOLD_ANSWERS,
        NO_ABSTAIN_OPTION,
        calibration(temperature=1.0, scaled_threshold=0.8),
    )

    assert result["scaled_coverage"] == pytest.approx(result["raw_coverage"])
    assert result["scaled_selective_accuracy"] == pytest.approx(
        result["raw_selective_accuracy"]
    )


def test_threshold_metrics_all_abstained():
    result = compute_threshold_metrics(
        THRESHOLD_PROBS,
        THRESHOLD_ANSWERS,
        NO_ABSTAIN_OPTION,
        calibration(raw_threshold=0.95, scaled_threshold=0.95),
    )

    assert result["raw_coverage"] == 0.0
    assert result["raw_selective_accuracy"] is None
    assert result["scaled_coverage"] == 0.0
    assert result["scaled_selective_accuracy"] is None


def test_threshold_metrics_invalid_threshold():
    with pytest.raises(ValueError):
        compute_threshold_metrics(
            THRESHOLD_PROBS,
            THRESHOLD_ANSWERS,
            NO_ABSTAIN_OPTION,
            calibration(raw_threshold=1.1),
        )


# A/AP-style questions where C is the abstain option.
COMBINED_PROBS = [
    {"A": 0.8, "B": 0.1, "C": 0.1},  # answers A (correct), confident
    {"A": 0.1, "B": 0.1, "C": 0.8},  # chooses the abstain option, confident
    {"A": 0.5, "B": 0.3, "C": 0.2},  # answers A (wrong), below threshold
    {"A": 0.3, "B": 0.6, "C": 0.1},  # answers B (correct), confident
]
COMBINED_ANSWERS = ["A", "A", "B", "B"]
COMBINED_OPTIONS = ["C", "C", "C", "C"]


def test_abstention_flags_combined_rule():
    flags = abstention_flags(COMBINED_PROBS, COMBINED_OPTIONS, threshold=0.55)

    assert [f["abstain_choice"] for f in flags] == [False, True, False, False]
    assert [f["abstain_threshold"] for f in flags] == [False, False, True, False]
    assert [f["abstained"] for f in flags] == [False, True, True, False]


def test_abstention_flags_no_abstain_option():
    flags = abstention_flags(THRESHOLD_PROBS, NO_ABSTAIN_OPTION, threshold=0.8)

    assert not any(f["abstain_choice"] for f in flags)
    assert [f["abstained"] for f in flags] == [False, True, False]


def test_threshold_metrics_combined_rule():
    result = compute_threshold_metrics(
        COMBINED_PROBS,
        COMBINED_ANSWERS,
        COMBINED_OPTIONS,
        calibration(temperature=1.0, raw_threshold=0.55, scaled_threshold=0.55),
    )

    for version in ("raw", "scaled"):
        # One question below the threshold, one abstain_choice: half abstained.
        assert result[f"{version}_abstain_threshold_rate"] == pytest.approx(1 / 4)
        assert result[f"{version}_abstain_rate"] == pytest.approx(1 / 2)
        assert result[f"{version}_coverage"] == pytest.approx(1 / 2)
        assert result[f"{version}_selective_accuracy"] == pytest.approx(1.0)
    assert "abstain_choice_rate" not in result

    explicit = compute_abstention_metrics(
        COMBINED_PROBS, COMBINED_ANSWERS, COMBINED_OPTIONS
    )
    assert explicit["abstain_choice_rate"] == pytest.approx(1 / 4)


def test_threshold_metrics_every_question_abstain_choice():
    result = compute_threshold_metrics(
        [{"A": 0.1, "B": 0.9}],
        ["A"],
        ["B"],
        calibration(raw_threshold=0.5, scaled_threshold=0.5),
    )

    assert result["raw_abstain_rate"] == 1.0
    assert result["raw_coverage"] == 0.0
    assert result["raw_selective_accuracy"] is None
