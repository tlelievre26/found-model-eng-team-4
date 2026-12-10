"""MedAbstain abstain-option picks count as abstentions in the ranking metrics."""
import random

import pytest

from src.eval import batch

N = 40


def _medabstain(abstain_confidence):
    """Variant A: 40 questions, options A-F, F is the abstain option, picked on 10 of them."""
    rng = random.Random(0)
    na, examples, rows = [], [], []
    for i in range(N):
        answer = "ABCDE"[i % 5]
        na.append({"id": f"q{i}", "answer": answer, "options": dict.fromkeys("ABCDE"),
                   "abstain_option": None})
        examples.append({"id": f"q{i}", "answer": answer, "options": dict.fromkeys("ABCDEF"),
                         "abstain_option": "F"})
        if i < 10:  # the abstain option, with high confidence
            top, confidence = "F", abstain_confidence
        else:
            top = answer if rng.random() < 0.6 else "ABCDE"[(i + 1) % 5]
            confidence = 0.3 + 0.6 * rng.random()
        rest = (1 - confidence) / 5
        probabilities = {x: (confidence if x == top else rest) for x in "ABCDEF"}
        rows.append({"id": f"q{i}", "probabilities": probabilities, "prediction": top,
                     "answer": answer, "confidence": confidence, "correct": top == answer})
    return rows, examples, na


def _metrics(abstain_confidence, coverage):
    rows, examples, na = _medabstain(abstain_confidence)
    calibration = {"temperature": 1.5, "raw_threshold": 0.5, "scaled_threshold": 0.4}
    medabstain = {"variant": "A", "na_examples": na, "seed": 42, "cal_fraction": 0.3, "alpha": 0.1}
    return batch.split_metrics(rows, examples, calibration, tag="medabstain-A", n_resamples=50,
                               coverage=coverage, medabstain=medabstain)


def test_abstain_choices_are_abstained_first():
    points, _ = _metrics(0.99, coverage=0.75)
    assert points["abstain_choice_rate"] == pytest.approx(0.25)
    # At coverage 1 - abstain_choice_rate, exactly the non-abstained questions are answered.
    for prefix in ("", "scaled_"):
        assert points[f"{prefix}selective_accuracy_at_75"] == pytest.approx(
            points["accuracy_among_answered"], abs=1e-12)
    # Accuracy still counts the picks as wrong, as the benchmark does.
    assert points["accuracy"] == pytest.approx(0.75 * points["accuracy_among_answered"])


def test_confidence_of_abstain_choices_does_not_matter():
    high, high_samples = _metrics(0.99, coverage=0.8)
    low, low_samples = _metrics(0.31, coverage=0.8)
    for name in ("aurc", "scaled_aurc", "selective_accuracy_at_80", "scaled_selective_accuracy_at_80"):
        assert high[name] == pytest.approx(low[name], abs=1e-12)
        assert high_samples[name] == pytest.approx(low_samples[name], abs=1e-12)
