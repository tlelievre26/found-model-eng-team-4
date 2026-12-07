
"""Tests for MedAbstain stratified calibration/test splits."""

import pytest

from src.eval.medabstain_split import (
    make_stratified_split,
    apply_split,
)


def make_examples():
    return [
        {
            "id": f"medabstain-test-{i}",
            "answer": "A" if i < 10 else "B",
        }
        for i in range(20)
    ]


def test_split_ratio_and_stratification():
    examples = make_examples()
    cal_ids, test_ids = make_stratified_split(
        examples, cal_fraction=0.3, seed=42
    )

    assert len(cal_ids) == 6
    assert len(test_ids) == 14
    assert not cal_ids & test_ids

    calibration, evaluation = apply_split(
        examples, cal_ids, test_ids
    )
    assert len(calibration) == 6
    assert len(evaluation) == 14
    assert sum(ex["answer"] == "A" for ex in calibration) == 3
    assert sum(ex["answer"] == "B" for ex in calibration) == 3


def test_reproducibility():
    examples = make_examples()

    first = make_stratified_split(examples, seed=42)
    second = make_stratified_split(
        list(reversed(examples)), seed=42
    )

    assert first == second


def test_same_split_across_variants():
    na = make_examples()
    cal_ids, test_ids = make_stratified_split(na)

    # Simulate a variant where the answer letters change.
    ap = [
        {**ex, "answer": "C"}
        for ex in na
    ]

    calibration, evaluation = apply_split(
        ap, cal_ids, test_ids
    )

    assert {ex["id"] for ex in calibration} == cal_ids
    assert {ex["id"] for ex in evaluation} == test_ids


def test_reject_duplicate_ids():
    examples = make_examples()
    examples.append(examples[0].copy())

    with pytest.raises(ValueError, match="Duplicate ID"):
        make_stratified_split(examples)


def test_reject_inconsistent_variant():
    examples = make_examples()
    cal_ids, test_ids = make_stratified_split(examples)

    with pytest.raises(ValueError):
        apply_split(examples[:-1], cal_ids, test_ids)
