"""Metrics, bootstrap intervals and targets for the batch evaluation (#26).

Everything here works from saved per-question outputs (evaluate()'s records)
and a loaded calibration.json; no model or GPU is needed.

Point estimates come from the reference functions (compute_metrics,
selective.py, compute_medabstain_metrics). Bootstrap samples come from the
vectorized versions in bootstrap.py, and every call checks that the two agree
on the original questions.

Metric names, per split (``raw`` uses the model's own probabilities, ``scaled``
the temperature-scaled ones; the predicted letter, and so accuracy, is the same):

- every split: accuracy, nll, ece, scaled_nll, scaled_ece,
  selective_accuracy_at_80, scaled_selective_accuracy_at_80, aurc, scaled_aurc
  (80 is the comparison coverage);
- MedMCQA and MedQA: {raw,scaled}_threshold_coverage and
  {raw,scaled}_threshold_selective_accuracy, at the threshold stored in
  calibration.json;
- MedAbstain: the #24 metrics from compute_medabstain_metrics: LAC/APS set
  size and coverage; abstain_choice_rate and accuracy_among_answered (A and
  AP only); and {raw,scaled}_abstain_threshold_rate, _abstain_rate,
  _coverage and _selective_accuracy under the combined rule (abstain_choice
  or abstain_threshold). The threshold operating point on MedAbstain is
  reported only under that rule; the abstain_choice and abstain_threshold
  rates are reported separately.

On MedAbstain A and AP the ranking metrics (selective accuracy at 80%, AURC)
follow the same rule: a question whose top option is the abstain option is
abstained on, not answered. It is ranked below every other question (as one
tied group) and so counts as an error only at coverages above
1 - abstain_choice_rate, where answering it is forced. accuracy still counts
it as wrong, as the benchmark does.

Intervals hold T, the thresholds and the conformal quantiles fixed, and only
resample questions (for LAC/APS, the conformal held-out part).
"""
import math

import numpy as np

from . import bootstrap as bs
from .calibration import apply_temperature
from .medabstain import compute_medabstain_metrics
from .medabstain_metrics import (aps_prediction_set, aps_scores, conformal_quantile,
                                 lac_prediction_set, lac_score)
from .medabstain_split import apply_split, make_stratified_split
from .metrics import compute_metrics
from .selective import aurc, selective_accuracy_at_coverage, selective_at_threshold

# (dataset, split) pairs; MedAbstain's "split" is its variant (test files only).
SPLITS = (("medmcqa", "test"), ("medqa", "test"),
          ("medabstain", "NA"), ("medabstain", "A"), ("medabstain", "NAP"), ("medabstain", "AP"))
VERSIONS = ("raw", "scaled")

# The "trustworthy" targets from docs/main_run.md, all on MedMCQA test.
# base_plus: at least `value` above the base model; at_most: at most `value`.
# The selective-accuracy target uses raw confidence, as the doc's base estimate does.
TARGETS = (
    {"name": "accuracy_base_plus_15", "split": "medmcqa-test", "metric": "accuracy",
     "rule": "base_plus", "value": 0.15},
    {"name": "ece_at_most_0.035", "split": "medmcqa-test", "metric": "ece",
     "rule": "at_most", "value": 0.035},
    {"name": "selective_accuracy_at_80_base_plus_15", "split": "medmcqa-test",
     "metric": "selective_accuracy_at_80", "rule": "base_plus", "value": 0.15},
)

_TOLERANCE = 1e-9


def split_tag(dataset, split):
    return f"{dataset}-{split}"


def _coverage_name(coverage):
    return f"selective_accuracy_at_{coverage * 100:g}"


def split_metrics(rows, examples, calibration, *, tag, n_resamples=bs.N_RESAMPLES,
                  bootstrap_seed=0, n_bins=15, coverage=0.8, medabstain=None):
    """Point estimates and bootstrap samples for one model on one split.

    ``rows`` are evaluate()'s records in the order of ``examples``.
    ``calibration`` is the model's loaded calibration.json. For a MedAbstain
    split pass ``medabstain={"variant", "na_examples", "seed", "cal_fraction",
    "alpha"}``. Resamples are fixed by (bootstrap_seed, tag), so every model
    gets the same ones on a split. Returns (points, samples): {name: float or
    None} and {name: array of n_resamples values}.
    """
    rows, examples = list(rows), list(examples)
    if not rows or [r["id"] for r in rows] != [e["id"] for e in examples]:
        raise ValueError(f"{tag}: predictions do not match the split's questions")
    probabilities = [r["probabilities"] for r in rows]
    answers = [e["answer"] for e in examples]
    predictions = [r["prediction"] for r in rows]
    correct = np.array([r["correct"] for r in rows], dtype=bool)
    scaled = apply_temperature(probabilities, calibration["temperature"])
    confidence = {"raw": np.array([r["confidence"] for r in rows], dtype=float),
                  "scaled": np.array([p[x] for p, x in zip(scaled, predictions)], dtype=float)}
    gold = {"raw": [p[a] for p, a in zip(probabilities, answers)],
            "scaled": [p[a] for p, a in zip(scaled, answers)]}
    thresholds = {v: calibration[f"{v}_threshold"] for v in VERSIONS}
    prefix = {"raw": "", "scaled": "scaled_"}
    at_coverage = _coverage_name(coverage)
    choice = None
    ranking = confidence
    if medabstain is not None:
        choice = np.array([option is not None and prediction == option for prediction, option
                           in zip(predictions, (e["abstain_option"] for e in examples))], dtype=bool)
        # Abstain choices go below every real confidence (which is at least 1/K > 0),
        # as one tied group: abstained on first as coverage falls.
        ranking = {v: np.where(choice, 0.0, confidence[v]) for v in VERSIONS}

    # Point estimates from the reference functions.
    raw_metrics = compute_metrics(probabilities, answers, n_bins=n_bins)
    scaled_metrics = compute_metrics(scaled, answers, n_bins=n_bins)
    points = {"accuracy": raw_metrics["accuracy"], "nll": raw_metrics["nll"],
              "ece": raw_metrics["ece"], "scaled_nll": scaled_metrics["nll"],
              "scaled_ece": scaled_metrics["ece"]}
    flags = correct.tolist()
    for v in VERSIONS:
        values = ranking[v].tolist()
        points[f"{prefix[v]}{at_coverage}"] = selective_accuracy_at_coverage(values, flags, coverage)
        points[f"{prefix[v]}aurc"] = aurc(values, flags)
        if medabstain is None:
            point = selective_at_threshold(confidence[v].tolist(), flags, thresholds[v])
            points[f"{v}_threshold_coverage"] = point["coverage"]
            points[f"{v}_threshold_selective_accuracy"] = point["selective_accuracy"]

    cp = None
    if medabstain is not None:
        variant = medabstain["variant"]
        reference = compute_medabstain_metrics(
            rows, examples, medabstain["na_examples"], variant=variant,
            seed=medabstain["seed"], cal_fraction=medabstain["cal_fraction"],
            alpha=medabstain["alpha"], n_bins=n_bins, calibration=calibration)
        keys = ["lac_set_size", "lac_coverage", "aps_set_size", "aps_coverage"]
        if variant in ("A", "AP"):
            keys += ["abstain_choice_rate", "accuracy_among_answered"]
        keys += [f"{v}_{name}" for v in VERSIONS
                 for name in ("abstain_threshold_rate", "abstain_rate", "coverage", "selective_accuracy")]
        points.update({key: reference[key] for key in keys})
        cp = _conformal_per_question(rows, medabstain)

    def estimate(index, cp_index):
        out = {"accuracy": bs.mean(correct, index),
               "nll": bs.mean(bs.nll_terms(gold["raw"]), index),
               "ece": bs.ece(confidence["raw"], correct, index, n_bins),
               "scaled_nll": bs.mean(bs.nll_terms(gold["scaled"]), index),
               "scaled_ece": bs.ece(confidence["scaled"], correct, index, n_bins)}
        for v in VERSIONS:
            out[f"{prefix[v]}aurc"], out[f"{prefix[v]}{at_coverage}"] = bs.ranking_metrics(
                ranking[v], correct, index, coverage)
            if medabstain is None:
                out[f"{v}_threshold_coverage"], out[f"{v}_threshold_selective_accuracy"] = (
                    bs.threshold_point(confidence[v], correct, thresholds[v], index))
            else:
                below = confidence[v] < thresholds[v]
                out[f"{v}_abstain_threshold_rate"] = bs.mean(below, index)
                out[f"{v}_abstain_rate"] = bs.mean(below | choice, index)
                out[f"{v}_coverage"], out[f"{v}_selective_accuracy"] = bs.threshold_point(
                    confidence[v], correct, thresholds[v], index, answerable=~choice)
        if medabstain is not None:
            if medabstain["variant"] in ("A", "AP"):
                out["abstain_choice_rate"] = bs.mean(choice, index)
                out["accuracy_among_answered"] = bs.ratio(correct & ~choice, ~choice, index)
            for name, values in cp.items():
                out[name] = bs.mean(values, cp_index)
        return out

    n = len(rows)
    n_cp = len(next(iter(cp.values()))) if cp else 1
    _check_points(tag, points, estimate(bs.identity_index(n), bs.identity_index(n_cp)))
    samples = estimate(
        bs.resample_indices(n, tag, n_resamples=n_resamples, seed=bootstrap_seed),
        bs.resample_indices(n_cp, f"{tag}/conformal", n_resamples=n_resamples, seed=bootstrap_seed))
    return points, samples


def _conformal_per_question(rows, medabstain):
    """LAC/APS set size and coverage for each conformal held-out question.

    Same split, quantile and set rules as compute_conformal_metrics; the
    quantiles stay fixed and only held-out questions are resampled.
    """
    cal_ids, test_ids = make_stratified_split(
        medabstain["na_examples"], cal_fraction=medabstain["cal_fraction"], seed=medabstain["seed"])
    calibration_rows, test_rows = apply_split(rows, cal_ids, test_ids)
    alpha = medabstain["alpha"]
    lac_qhat = conformal_quantile(
        [lac_score(r["probabilities"], r["answer"]) for r in calibration_rows], alpha)
    aps_qhat = conformal_quantile(
        [aps_scores(r["probabilities"])[r["answer"]] for r in calibration_rows], alpha)
    out = {}
    for name, make_set, qhat in (("lac", lac_prediction_set, lac_qhat),
                                 ("aps", aps_prediction_set, aps_qhat)):
        sets = [make_set(r["probabilities"], qhat) for r in test_rows]
        out[f"{name}_set_size"] = np.array([len(s) for s in sets], dtype=float)
        out[f"{name}_coverage"] = np.array([r["answer"] in s for r, s in zip(test_rows, sets)],
                                           dtype=float)
    return out


def _check_points(tag, points, check):
    """The vectorized metrics must reproduce the reference point estimates."""
    for name, value in points.items():
        other = float(check[name][0])
        if value is None:
            ok = math.isnan(other)
        else:
            ok = math.isclose(value, other, rel_tol=0, abs_tol=_TOLERANCE)
        if not ok:
            raise AssertionError(f"{tag}/{name}: bootstrap estimate {other} != reference {value}")


def summarize(points, samples, base_points, base_samples):
    """{name: value, ci_low, ci_high, diff_vs_base, diff_ci_low, diff_ci_high} for one split.

    Differences are paired: computed within each resample, against the base
    model's value on the same resampled questions.
    """
    out = {}
    for name, value in points.items():
        low, high = bs.interval(samples[name])
        base = base_points[name]
        diff_low, diff_high = bs.interval(samples[name] - base_samples[name])
        out[name] = {"value": value, "ci_low": low, "ci_high": high,
                     "diff_vs_base": None if value is None or base is None else value - base,
                     "diff_ci_low": diff_low, "diff_ci_high": diff_high}
    return out


def target_status(entry, target):
    """(met by point estimate, met with 95% confidence) for one summary entry."""
    if target["rule"] == "base_plus":
        value, low = entry["diff_vs_base"], entry["diff_ci_low"]
        return (value is not None and value >= target["value"],
                low is not None and low >= target["value"])
    if target["rule"] == "at_most":
        value, high = entry["value"], entry["ci_high"]
        return (value is not None and value <= target["value"],
                high is not None and high <= target["value"])
    raise ValueError(f"Unknown target rule: {target['rule']}")


def targets_table(models, targets=TARGETS):
    """For each target, the first model (in the given step order) meeting it each way.

    ``models`` are summary rows: {"model", "step", "tokens_seen", "gpu_hours",
    "metrics": {split tag: summarize(...)}}.
    """
    table = []
    for target in targets:
        row = {**target, "first_met_point": None, "first_met_95": None, "per_model": []}
        for model in models:
            entry = model["metrics"][target["split"]][target["metric"]]
            met, confident = target_status(entry, target)
            row["per_model"].append({"model": model["model"], "met_point": met, "met_95": confident})
            for key, ok in (("first_met_point", met), ("first_met_95", confident)):
                if ok and row[key] is None:
                    row[key] = {k: model[k] for k in ("model", "step", "tokens_seen", "gpu_hours")}
        table.append(row)
    return table


def flat_row(model):
    """One CSV row: compute columns, then <split>/<metric>[_ci_low|...] columns."""
    row = {k: model[k] for k in ("model", "step", "tokens_seen", "gpu_hours")}
    for tag, metrics in model["metrics"].items():
        for name, entry in metrics.items():
            row[f"{tag}/{name}"] = entry["value"]
            for key in ("ci_low", "ci_high", "diff_vs_base", "diff_ci_low", "diff_ci_high"):
                row[f"{tag}/{name}_{key}"] = entry[key]
    return row
