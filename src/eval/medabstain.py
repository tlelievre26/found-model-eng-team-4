
"""MedAbstain evaluation over model option probabilities."""

from .evaluate import evaluate
from .metrics import compute_metrics
from .medabstain_metrics import (
    compute_abstention_metrics,
    compute_conformal_metrics,
    compute_threshold_metrics,
)
from .medabstain_split import make_stratified_split, apply_split
from .predictions import load_predictions


def evaluate_medabstain(
    model,
    examples,
    na_examples,
    *,
    variant,
    output_path,
    metadata=None,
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
    Per-question outputs are written by evaluate() to ``output_path`` (JSONL
    plus its .meta.json sidecar); keep it under paths.EVAL_DIR.
    Returns aggregate metrics and the saved per-question rows.
    """
    if variant not in ("NA", "A", "NAP", "AP"):
        raise ValueError("Unknown MedAbstain variant")

    examples = list(examples)

    # Score every question with the shared evaluator and output format.
    evaluate(
        model, examples, batch_size,
        output_path=output_path, metadata=metadata,
    )
    rows, _ = load_predictions(output_path, expected_examples=examples)

    metrics = compute_medabstain_metrics(
        rows,
        examples,
        na_examples,
        variant=variant,
        seed=seed,
        cal_fraction=cal_fraction,
        alpha=alpha,
        calibration=calibration,
    )
    return metrics, rows


def compute_medabstain_metrics(
    rows,
    examples,
    na_examples,
    *,
    variant,
    seed=42,
    cal_fraction=0.3,
    alpha=0.1,
    n_bins=15,
    calibration=None,
):
    """Aggregate metrics for one variant from evaluate()'s saved rows.

    ``rows`` must be in the order of ``examples`` (the loader's records,
    which supply each question's abstain_option). Needs no model, so the
    batch evaluation (#26) can call it on saved outputs.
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

    if [row["id"] for row in rows] != [ex["id"] for ex in examples]:
        raise ValueError("Predictions do not match the variant's questions")

    probabilities = []
    answers = []
    abstain_options = []
    records = []

    for ex, result in zip(examples, rows):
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
    metrics = compute_metrics(probabilities, answers, n_bins=n_bins)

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

    return metrics
