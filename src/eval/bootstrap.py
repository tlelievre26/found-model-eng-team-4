"""Paired bootstrap over questions: vectorized metrics and 95% intervals (#26).

Draw the resample indices once per split with ``resample_indices`` and apply
the same matrix to every model, so differences between models are paired.

Each metric function takes per-question arrays and an index matrix ``idx`` of
shape (B, n), and returns B values, one per resample. With the identity index
(``identity_index(n)``) they reproduce the reference functions in metrics.py
and selective.py; tests check this. Selective accuracy at a threshold is NaN
in a resample that accepts no question (the reference returns None there).
"""
import zlib

import numpy as np

from .metrics import NLL_MIN_PROB

N_RESAMPLES = 1000


def resample_indices(n, key, *, n_resamples=N_RESAMPLES, seed=0):
    """(n_resamples, n) indices drawn with replacement; fixed by (seed, key).

    Use the split's name as ``key``, so each split has its own fixed resamples
    and every model evaluated on that split gets the same ones.
    """
    if n < 1 or n_resamples < 1:
        raise ValueError("Require at least one question and one resample")
    rng = np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])
    return rng.integers(0, n, size=(n_resamples, n))


def identity_index(n):
    """A (1, n) index that leaves the questions as they are: the point estimate."""
    return np.arange(n)[None, :]


def mean(values, idx):
    """Mean of per-question values (accuracy from 0/1 flags, NLL from losses)."""
    return np.asarray(values, dtype=float)[idx].mean(axis=1)


def nll_terms(gold_probabilities):
    """Per-question NLL, clipped as in compute_metrics."""
    return -np.log(np.maximum(np.asarray(gold_probabilities, dtype=float), NLL_MIN_PROB))


def ece(confidence, correct, idx, n_bins=15):
    """Equal-width ECE with compute_metrics' bins: (i/B, (i+1)/B], 0 in the first."""
    confidence = np.asarray(confidence, dtype=float)
    gap = np.asarray(correct, dtype=float) - confidence
    bins = np.clip(np.ceil(confidence * n_bins).astype(int) - 1, 0, n_bins - 1)
    b, n = idx.shape
    flat = (np.arange(b)[:, None] * n_bins + bins[idx]).ravel()
    per_bin = np.bincount(flat, weights=gap[idx].ravel(), minlength=b * n_bins)
    return np.abs(per_bin.reshape(b, n_bins)).sum(axis=1) / n


def ranking_metrics(confidence, correct, idx, coverage=0.8):
    """(AURC, selective accuracy at ``coverage``), tie-aware as in selective.py.

    Within a group of equal confidences, errors are spread at the group's error
    rate (uniform random tie breaking), exactly as aurc() and
    selective_accuracy_at_coverage() do.
    """
    if not 0 < coverage <= 1:
        raise ValueError("Coverage must be in (0, 1]")
    conf = np.asarray(confidence, dtype=float)[idx]
    wrong = (~np.asarray(correct, dtype=bool))[idx].astype(float)
    b, n = conf.shape
    order = np.argsort(-conf, axis=1, kind="stable")
    conf = np.take_along_axis(conf, order, axis=1)
    wrong = np.take_along_axis(wrong, order, axis=1)

    position = np.arange(n)
    new_group = np.ones((b, n), dtype=bool)
    new_group[:, 1:] = conf[:, 1:] != conf[:, :-1]
    # 0-based position where each question's tie group starts.
    start = np.maximum.accumulate(np.where(new_group, position, 0), axis=1)
    group = np.cumsum(new_group, axis=1) - 1
    flat = (group + np.arange(b)[:, None] * n).ravel()
    size = np.bincount(flat, minlength=b * n).reshape(b, n)
    errors = np.bincount(flat, weights=wrong.ravel(), minlength=b * n).reshape(b, n)
    rate = np.take_along_axis(errors, group, axis=1) / np.take_along_axis(size, group, axis=1)
    before = np.take_along_axis(np.cumsum(wrong, axis=1) - wrong, start, axis=1)

    k = position + 1
    expected = before + (k - start) * rate
    aurc = (expected / k).mean(axis=1)

    # The tie group holding position ceil(target) is the first whose end reaches target.
    target = coverage * n
    q = min(int(np.ceil(target)) - 1, n - 1)
    at_target = before[:, q] + (target - start[:, q]) * rate[:, q]
    return aurc, 1 - at_target / target


def threshold_point(confidence, correct, threshold, idx, answerable=None):
    """(coverage, selective accuracy) when answering confidence >= threshold.

    ``answerable`` (optional, per question) removes questions abstained on by
    another mechanism, for MedAbstain's combined rule. Accuracy is NaN where
    nothing is answered.
    """
    answered = np.asarray(confidence, dtype=float) >= threshold
    if answerable is not None:
        answered &= np.asarray(answerable, dtype=bool)
    answered = answered[idx]
    hits = (answered & np.asarray(correct, dtype=bool)[idx]).sum(axis=1)
    count = answered.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        accuracy = np.where(count > 0, hits / np.maximum(count, 1), np.nan)
    return count / idx.shape[1], accuracy


def ratio(numerator_flags, denominator_flags, idx):
    """Per-resample sum(numerator) / sum(denominator); NaN when the denominator is 0."""
    top = np.asarray(numerator_flags, dtype=float)[idx].sum(axis=1)
    bottom = np.asarray(denominator_flags, dtype=float)[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(bottom > 0, top / np.maximum(bottom, 1), np.nan)


def interval(samples, level=0.95):
    """Percentile interval of the finite resample values; (None, None) if none."""
    values = np.asarray(samples, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return None, None
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
