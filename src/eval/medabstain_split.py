
"""Reproducible stratified splits for MedAbstain evaluation."""

import random
from collections import defaultdict


def make_stratified_split(examples, cal_fraction=0.3, seed=42):
    """Split NA examples into calibration and evaluation ID sets.

    Stratifies by the original answer letter. Use the returned ID
    sets unchanged for A, NAP, and AP variants.
    """
    if not 0 < cal_fraction < 1:
        raise ValueError("cal_fraction must be between 0 and 1")

    examples = list(examples)
    if not examples:
        raise ValueError("Cannot split an empty dataset")

    groups = defaultdict(list)
    seen = set()

    for example in examples:
        example_id = example["id"]
        if example_id in seen:
            raise ValueError(f"Duplicate ID: {example_id}")
        seen.add(example_id)
        groups[example["answer"]].append(example_id)

    rng = random.Random(seed)
    cal_ids = set()

    for answer in sorted(groups):
        ids = sorted(groups[answer])
        if len(ids) < 2:
            raise ValueError(
                f"Need at least two questions for answer {answer}"
            )

        rng.shuffle(ids)
        n_cal = max(
            1,
            min(len(ids) - 1, round(len(ids) * cal_fraction)),
        )
        cal_ids.update(ids[:n_cal])

    test_ids = seen - cal_ids
    return cal_ids, test_ids


def apply_split(examples, cal_ids, test_ids):
    """Apply the same ID split to any MedAbstain variant."""
    examples = list(examples)
    ids = {example["id"] for example in examples}

    if cal_ids & test_ids:
        raise ValueError("Calibration and test IDs overlap")

    if ids != cal_ids | test_ids:
        raise ValueError("Variant IDs do not match the reference split")

    calibration = [
        example for example in examples if example["id"] in cal_ids
    ]
    evaluation = [
        example for example in examples if example["id"] in test_ids
    ]

    return calibration, evaluation
