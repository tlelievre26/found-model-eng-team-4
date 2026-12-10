"""Vectorized bootstrap metrics match the reference functions; interval sanity checks."""
import math
import random

import numpy as np
import pytest

from src.eval import bootstrap as bs
from src.eval.metrics import compute_metrics
from src.eval.selective import aurc, selective_accuracy_at_coverage, selective_at_threshold


def synthetic(seed, n=500, k=4, tie_share=0.3):
    """Letter probabilities with many exact ties at confidence 1.0, like the base model."""
    rng = random.Random(seed)
    rows, answers = [], []
    letters = "ABCDE"[:k]
    for _ in range(n):
        if rng.random() < tie_share:
            probs = {x: 0.0 for x in letters}
            probs[rng.choice(letters)] = 1.0
        else:
            weights = [rng.random() ** 3 for _ in letters]
            total = sum(weights)
            probs = {x: w / total for x, w in zip(letters, weights)}
        rows.append(probs)
        answers.append(rng.choice(letters) if rng.random() < 0.4 else max(probs, key=probs.get))
    prediction = [max(sorted(p), key=p.get) for p in rows]
    confidence = [p[x] for p, x in zip(rows, prediction)]
    correct = [x == a for x, a in zip(prediction, answers)]
    return rows, answers, confidence, correct


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("coverage", [0.8, 0.5, 0.333, 1.0])
def test_identity_index_reproduces_reference(seed, coverage):
    rows, answers, confidence, correct = synthetic(seed)
    idx = bs.identity_index(len(rows))
    reference = compute_metrics(rows, answers)
    assert bs.mean(correct, idx)[0] == pytest.approx(reference["accuracy"], abs=1e-12)
    gold = [p[a] for p, a in zip(rows, answers)]
    assert bs.mean(bs.nll_terms(gold), idx)[0] == pytest.approx(reference["nll"], abs=1e-9)
    assert bs.ece(confidence, correct, idx)[0] == pytest.approx(reference["ece"], abs=1e-12)
    area, at_coverage = bs.ranking_metrics(confidence, correct, idx, coverage)
    assert area[0] == pytest.approx(aurc(confidence, correct), abs=1e-12)
    assert at_coverage[0] == pytest.approx(
        selective_accuracy_at_coverage(confidence, correct, coverage), abs=1e-12)
    for threshold in (0.0, 0.5, 0.9, 1.0):
        point = selective_at_threshold(confidence, correct, threshold)
        cov, acc = bs.threshold_point(confidence, correct, threshold, idx)
        assert cov[0] == pytest.approx(point["coverage"], abs=1e-12)
        if point["selective_accuracy"] is None:
            assert math.isnan(acc[0])
        else:
            assert acc[0] == pytest.approx(point["selective_accuracy"], abs=1e-12)


def test_each_resample_matches_reference_on_resampled_questions():
    _, _, confidence, correct = synthetic(3, n=200)
    idx = bs.resample_indices(200, "medmcqa-test", n_resamples=5)
    area, at_coverage = bs.ranking_metrics(confidence, correct, idx)
    for b, row in enumerate(idx):
        conf = [confidence[i] for i in row]
        flags = [correct[i] for i in row]
        assert area[b] == pytest.approx(aurc(conf, flags), abs=1e-12)
        assert at_coverage[b] == pytest.approx(selective_accuracy_at_coverage(conf, flags), abs=1e-12)
        assert bs.ece(confidence, correct, idx)[b] == pytest.approx(
            bs.ece(conf, flags, bs.identity_index(200))[0], abs=1e-12)


def test_resamples_fixed_per_split_and_different_across_splits():
    a = bs.resample_indices(100, "medmcqa-test", n_resamples=10, seed=0)
    assert np.array_equal(a, bs.resample_indices(100, "medmcqa-test", n_resamples=10, seed=0))
    assert not np.array_equal(a, bs.resample_indices(100, "medqa-test", n_resamples=10, seed=0))
    assert not np.array_equal(a, bs.resample_indices(100, "medmcqa-test", n_resamples=10, seed=1))


def test_always_right_has_zero_width_intervals():
    correct = [True] * 300
    confidence = [0.9] * 150 + [0.6] * 150
    idx = bs.resample_indices(300, "x")
    assert bs.interval(bs.mean(correct, idx)) == (1.0, 1.0)
    area, at_coverage = bs.ranking_metrics(confidence, correct, idx)
    assert bs.interval(area) == (0.0, 0.0)
    assert bs.interval(at_coverage) == (1.0, 1.0)


def test_accuracy_interval_matches_normal_approximation():
    rng = np.random.default_rng(7)
    n, p = 2000, 0.7
    correct = rng.random(n) < p
    idx = bs.resample_indices(n, "normal-check", n_resamples=4000)
    low, high = bs.interval(bs.mean(correct, idx))
    observed = correct.mean()
    half = 1.96 * math.sqrt(observed * (1 - observed) / n)
    assert low == pytest.approx(observed - half, abs=0.003)
    assert high == pytest.approx(observed + half, abs=0.003)


def test_paired_difference_of_identical_models_is_zero():
    _, _, confidence, correct = synthetic(4, n=300)
    idx = bs.resample_indices(300, "paired")
    a = bs.ranking_metrics(confidence, correct, idx)[0]
    assert bs.interval(a - a) == (0.0, 0.0)


def test_undefined_values_are_skipped_in_intervals():
    assert bs.interval([np.nan, np.nan]) == (None, None)
    assert bs.interval([np.nan, 0.5, 0.5]) == (0.5, 0.5)
