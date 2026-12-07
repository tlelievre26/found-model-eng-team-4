
"""MedAbstain evaluation over model option probabilities."""

from .metrics import compute_metrics
from .medabstain_metrics import (
    compute_abstention_metrics,
    compute_conformal_metrics,
    compute_threshold_metrics,
)
from .medabstain_split import make_stratified_split, apply_split


def evaluate_medabstain(
    model,
    examples,
    na_examples,
    *,
    variant,
    batch_size=16,
    seed=42,
    cal_fraction=0.3,
    alpha=0.1,
    calibration=None,
):
    """Evaluate one variant with a shared NA-derived CP split.

    ``calibration`` is a loaded #23 calibration.json (e.g. the wrapper's
    ``calibration`` attribute). Without one, threshold-based abstention
    metrics are skipped.
    Returns aggregate metrics and per-question predictions.
    The caller must save predictions only under paths.EVAL_DIR.
    """
    if variant not in ("NA", "A", "NAP", "AP"):
        raise ValueError("Unknown MedAbstain variant")

    examples = list(examples)
    na_examples = list(na_examples)

    # Build the same calibration/test split for all variants.
    cal_ids, test_ids = make_stratified_split(
        na_examples, cal_fraction=cal_fraction, seed=seed
    )
    cp_calibration, cp_test = apply_split(examples, cal_ids, test_ids)

    # Score every question with the existing QwenWrapper API.
    predictions = model.score_batch(
        examples, batch_size=batch_size
    )

    if len(predictions) != len(examples):
        raise ValueError("Wrong number of predictions")

    probabilities = []
    answers = []
    abstain_options = []
    records = []

    for ex, result in zip(examples, predictions):
        probs = result["probabilities"]
        prediction = max(sorted(probs), key=probs.get)

        if set(probs) != set(ex["options"]):
            raise ValueError("Model options do not match example")
        if result["prediction"] != prediction:
            raise ValueError("Prediction does not match probabilities")

        probabilities.append(probs)
        answers.append(ex["answer"])
        abstain_options.append(ex["abstain_option"])

        records.append({
            "id": ex["id"],
            "variant": variant,
            "probabilities": probs,
            "prediction": prediction,
            "answer": ex["answer"],
            "abstain_option": ex["abstain_option"],
        })

    # Full-variant accuracy, NLL, ECE.
    metrics = compute_metrics(probabilities, answers)

    # Explicit abstention exists only for A and AP.
    if variant in ("A", "AP"):
        metrics.update(
            compute_abstention_metrics(
                probabilities, answers, abstain_options
            )
        )

    # Use the same per-question predictions for CP.
    by_id = {record["id"]: record for record in records}

    def get_probs(rows):
        return [by_id[ex["id"]]["probabilities"] for ex in rows]

    cp_metrics = compute_conformal_metrics(
        get_probs(cp_calibration),
        [ex["answer"] for ex in cp_calibration],
        get_probs(cp_test),
        [ex["answer"] for ex in cp_test],
        alpha=alpha,
    )

    metrics.update(cp_metrics)

    # Confidence-threshold abstention, with T and thresholds fit on MedMCQA.
    if calibration is not None:
        metrics.update(
            compute_threshold_metrics(
                probabilities, answers, abstain_options, calibration
            )
        )

    metrics["variant"] = variant
    metrics["split_seed"] = seed
    metrics["cal_fraction"] = cal_fraction

    return metrics, records
