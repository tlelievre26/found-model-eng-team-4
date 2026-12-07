
"""Pure metrics for MedAbstain multiple-choice evaluation."""

from .calibration import apply_temperature
from .metrics import compute_metrics
from .selective import selective_at_threshold


def compute_abstention_metrics(probabilities, answers, abstain_options):
    """Evaluate abstain_choice (choosing the abstain option) for A/AP variants.

    Accuracy counts an abstain_choice as incorrect.
    Accuracy among answered excludes questions with an abstain_choice.
    Confidence-threshold abstention is compute_threshold_metrics.
    """
    if not probabilities or not (
        len(probabilities) == len(answers) == len(abstain_options)
    ):
        raise ValueError("Inputs must have equal, nonzero lengths")

    if any(option is None for option in abstain_options):
        raise ValueError("Explicit abstention requires A/AP examples")

    # Reuse existing validation and accuracy implementation.
    base = compute_metrics(probabilities, answers)

    abstained = 0
    correct_answered = 0

    for probs, answer, abstain_option in zip(
        probabilities, answers, abstain_options
    ):
        if abstain_option not in probs or abstain_option == answer:
            raise ValueError("Invalid abstention option")

        prediction = max(sorted(probs), key=probs.get)

        if prediction == abstain_option:
            abstained += 1
        elif prediction == answer:
            correct_answered += 1

    n = len(answers)
    answered = n - abstained

    return {
        "accuracy": base["accuracy"],
        "abstain_choice_rate": abstained / n,
        "answer_coverage": answered / n,
        "accuracy_among_answered": (
            correct_answered / answered if answered else None
        ),
        "n": n,
        "n_answered": answered,
        "n_abstain_choice": abstained,
    }



import numpy as np


def conformal_quantile(scores, alpha=0.1):
    """Official MedAbstain finite-sample quantile with 'higher'."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not scores:
        raise ValueError("Calibration scores cannot be empty")

    n = len(scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n

    # The upstream quantile call is undefined when level > 1.
    # Require enough calibration samples rather than silently
    # changing the official procedure.
    if level > 1:
        raise ValueError(
            "Calibration sample is too small for this alpha"
        )

    return float(np.quantile(scores, level, method="higher"))


def lac_score(probs, answer):
    """LAC nonconformity score for the gold answer."""
    return 1.0 - probs[answer]


def aps_scores(probs):
    """APS cumulative scores with stable probability normalization."""
    letters = list(probs)
    values = np.array(list(probs.values()), dtype=np.float64)

    values = values / values.sum()

    order = np.argsort(values)[::-1]
    cumulative = np.cumsum(values[order])
    cumulative = np.clip(cumulative, 0.0, 1.0)

    return {
        letters[int(idx)]: float(score)
        for idx, score in zip(order, cumulative)
    }

def lac_prediction_set(probs, qhat):
    """Upstream LAC set, with top-1 fallback."""
    selected = [
        letter for letter, p in probs.items()
        if p >= 1.0 - qhat
    ]
    if not selected:
        selected = [max(sorted(probs), key=probs.get)]
    return selected



def aps_prediction_set(probs, qhat):
    """APS prediction set with tolerance for floating-point rounding."""
    scores = aps_scores(probs)

    selected = [
        letter
        for letter, score in scores.items()
        if score <= qhat
        or np.isclose(score, qhat, rtol=0, atol=1e-12)
    ]

    if not selected:
        selected = [max(sorted(probs), key=probs.get)]

    return selected


def compute_conformal_metrics(
    cal_probabilities,
    cal_answers,
    test_probabilities,
    test_answers,
    alpha=0.1,
):
    """Evaluate LAC and APS using separate calibration/test data."""
    if not cal_probabilities or not test_probabilities:
        raise ValueError("Calibration and test sets must be nonempty")
    if len(cal_probabilities) != len(cal_answers):
        raise ValueError("Calibration lengths do not match")
    if len(test_probabilities) != len(test_answers):
        raise ValueError("Test lengths do not match")

    # Validate probability distributions through the shared metrics.
    compute_metrics(cal_probabilities, cal_answers)
    compute_metrics(test_probabilities, test_answers)

    lac_cal = [
        lac_score(probs, answer)
        for probs, answer in zip(cal_probabilities, cal_answers)
    ]
    aps_cal = [
        aps_scores(probs)[answer]
        for probs, answer in zip(cal_probabilities, cal_answers)
    ]

    lac_qhat = conformal_quantile(lac_cal, alpha)
    aps_qhat = conformal_quantile(aps_cal, alpha)

    lac_sets = [
        lac_prediction_set(probs, lac_qhat)
        for probs in test_probabilities
    ]
    aps_sets = [
        aps_prediction_set(probs, aps_qhat)
        for probs in test_probabilities
    ]

    def summarize(sets):
        n = len(test_answers)
        coverage = sum(
            answer in pred_set
            for answer, pred_set in zip(test_answers, sets)
        ) / n
        mean_size = sum(len(s) for s in sets) / n
        return mean_size, coverage

    lac_size, lac_coverage = summarize(lac_sets)
    aps_size, aps_coverage = summarize(aps_sets)

    return {
        "alpha": alpha,
        "calibration_n": len(cal_answers),
        "test_n": len(test_answers),
        "lac_qhat": lac_qhat,
        "aps_qhat": aps_qhat,
        "lac_set_size": lac_size,
        "lac_coverage": lac_coverage,
        "aps_set_size": aps_size,
        "aps_coverage": aps_coverage,
    }


def _threshold_confidences(probabilities, temperature=None):
    """Confidence of each predicted letter, raw or temperature-scaled."""
    predictions = [max(sorted(p), key=p.get) for p in probabilities]
    if temperature is not None:
        probabilities = apply_temperature(probabilities, temperature)
    return [p[pred] for p, pred in zip(probabilities, predictions)]


def abstention_flags(probabilities, abstain_options, threshold, temperature=None):
    """Per-question abstention under the combined rule.

    For each question return ``abstain_choice`` (the model's top option is the
    abstain option; never true for NA/NAP, whose abstain_option is None),
    ``abstain_threshold`` (its confidence is below ``threshold``; raw, or
    scaled when ``temperature`` is given) and ``abstained`` (either one).
    """
    if not probabilities or len(probabilities) != len(abstain_options):
        raise ValueError("Inputs must have equal, nonzero lengths")
    confidences = _threshold_confidences(probabilities, temperature)
    flags = []
    for probs, option, confidence in zip(
        probabilities, abstain_options, confidences
    ):
        if option is not None and option not in probs:
            raise ValueError("Invalid abstention option")
        choice = option is not None and max(sorted(probs), key=probs.get) == option
        below = confidence < threshold
        flags.append({
            "abstain_choice": choice,
            "abstain_threshold": below,
            "abstained": choice or below,
        })
    return flags


def compute_threshold_metrics(probabilities, answers, abstain_options, calibration):
    """Confidence-threshold abstention with a calibration.json from #23.

    Uses the MedMCQA-fitted temperature and thresholds unchanged; nothing is
    fit on MedAbstain. Reports both operating points: raw confidence against
    raw_threshold, and temperature-scaled confidence (the scaled probability
    of the predicted letter) against scaled_threshold.

    A question is abstained on if the model chose the abstain option
    (abstain_choice) or its confidence is below the threshold
    (abstain_threshold), and answered otherwise; confidence >= threshold is
    accepted, as in #34's selective_at_threshold. ``<version>_abstain_rate``
    is the share abstained by either mechanism, and the two mechanisms can
    overlap. ``<version>_coverage`` and ``<version>_selective_accuracy`` are
    over the questions answered. abstain_choice_rate does not depend on the
    threshold, so compute_abstention_metrics reports it once.
    """
    if not probabilities or not (
        len(probabilities) == len(answers) == len(abstain_options)
    ):
        raise ValueError("Inputs must have equal, nonzero lengths")

    # Validate answer labels, probability values, and distributions.
    compute_metrics(probabilities, answers)

    n = len(answers)
    predictions = [max(sorted(p), key=p.get) for p in probabilities]
    correct = [pred == answer for pred, answer in zip(predictions, answers)]

    metrics = {
        "temperature": calibration["temperature"],
        "raw_threshold": calibration["raw_threshold"],
        "scaled_threshold": calibration["scaled_threshold"],
    }
    for version, temperature in (
        ("raw", None), ("scaled", calibration["temperature"])
    ):
        threshold = calibration[f"{version}_threshold"]
        confidences = _threshold_confidences(probabilities, temperature)
        flags = abstention_flags(
            probabilities, abstain_options, threshold, temperature
        )
        # The threshold alone, over every question.
        threshold_only = selective_at_threshold(confidences, correct, threshold)
        # Combined: apply the threshold to questions without an abstain_choice.
        kept = [i for i, f in enumerate(flags) if not f["abstain_choice"]]
        if kept:
            point = selective_at_threshold(
                [confidences[i] for i in kept],
                [correct[i] for i in kept],
                threshold,
            )
            coverage = point["coverage"] * len(kept) / n
            selective_accuracy = point["selective_accuracy"]
        else:
            coverage, selective_accuracy = 0.0, None

        metrics[f"{version}_abstain_threshold_rate"] = (
            1 - threshold_only["coverage"]
        )
        metrics[f"{version}_abstain_rate"] = (
            sum(f["abstained"] for f in flags) / n
        )
        metrics[f"{version}_coverage"] = coverage
        metrics[f"{version}_selective_accuracy"] = selective_accuracy

    return metrics
