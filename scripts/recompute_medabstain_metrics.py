
"""Recompute MedAbstain metrics from saved predictions without model inference."""

import argparse
import json
from pathlib import Path

from src.data.medabstain.data import load_medabstain
from src.eval.metrics import compute_metrics
from src.eval.medabstain_metrics import (
    compute_abstention_metrics,
    compute_conformal_metrics,
)
from src.eval.medabstain_split import (
    make_stratified_split,
    apply_split,
)


def load_predictions(path):
    """Load per-question predictions from an existing JSONL file."""
    records = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            required = {
                "id",
                "variant",
                "probabilities",
                "answer",
                "abstain_option",
            }
            missing = required - set(record)
            if missing:
                raise ValueError(
                    f"Line {line_number}: missing fields {sorted(missing)}"
                )

            records.append(record)

    if not records:
        raise ValueError("Prediction file is empty")

    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question IDs in prediction file")

    return records


def recompute_metrics(
    records,
    na_examples,
    *,
    variant,
    seed=42,
    cal_fraction=0.3,
    alpha=0.1,
):
    """Recompute aggregate and conformal metrics from saved probabilities."""

    if variant not in ("NA", "A", "NAP", "AP"):
        raise ValueError(f"Unknown variant: {variant}")

    if any(record["variant"] != variant for record in records):
        raise ValueError("Prediction file contains mismatched variants")

    # Verify that the saved predictions cover exactly the NA reference IDs.
    reference_ids = {ex["id"] for ex in na_examples}
    record_ids = {record["id"] for record in records}

    if reference_ids != record_ids:
        raise ValueError(
            "Prediction IDs do not match the NA reference dataset: "
            f"{len(reference_ids - record_ids)} missing, "
            f"{len(record_ids - reference_ids)} unexpected"
        )

    probabilities = [r["probabilities"] for r in records]
    answers = [r["answer"] for r in records]

    # Recompute full-dataset metrics for consistency.
    metrics = compute_metrics(probabilities, answers)

    if variant in ("A", "AP"):
        metrics.update(
            compute_abstention_metrics(
                probabilities,
                answers,
                [r["abstain_option"] for r in records],
            )
        )

    # Recreate the exact NA-derived stratified split.
    cal_ids, test_ids = make_stratified_split(
        na_examples,
        cal_fraction=cal_fraction,
        seed=seed,
    )

    calibration, test = apply_split(records, cal_ids, test_ids)

    # Use the updated LAC/APS implementation.
    cp_metrics = compute_conformal_metrics(
        [r["probabilities"] for r in calibration],
        [r["answer"] for r in calibration],
        [r["probabilities"] for r in test],
        [r["answer"] for r in test],
        alpha=alpha,
    )

    metrics.update(cp_metrics)
    metrics["variant"] = variant
    metrics["split_seed"] = seed
    metrics["cal_fraction"] = cal_fraction

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Recompute MedAbstain metrics from saved prediction JSONL "
            "without loading a model."
        )
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Existing per-question prediction JSONL file",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional MedAbstain dataset directory",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cal-fraction", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=0.1)

    args = parser.parse_args()

    input_path = args.predictions.resolve()
    if not input_path.is_file():
        parser.error(f"Prediction file does not exist: {input_path}")

    # Load the existing NA reference for split reconstruction only.
    # Do not download or rebuild the dataset.
    load_kwargs = {"split": "test"}
    if args.data_dir is not None:
        load_kwargs["data_dir"] = args.data_dir

    na_examples = list(load_medabstain("NA", **load_kwargs))
    records = load_predictions(input_path)

    variant = records[0]["variant"]

    metrics = recompute_metrics(
        records,
        na_examples,
        variant=variant,
        seed=args.seed,
        cal_fraction=args.cal_fraction,
        alpha=args.alpha,
    )

    # Save alongside the original file; never overwrite original metrics.
    output_path = input_path.with_name(
        input_path.stem + ".recomputed.metrics.json"
    )

    summary = {
        "source_predictions": input_path.name,
        "config": {
            "variant": variant,
            "seed": args.seed,
            "cal_fraction": args.cal_fraction,
            "alpha": args.alpha,
        },
        "metrics": metrics,
    }

    with output_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    print(json.dumps(metrics, indent=2, allow_nan=False))
    print(f"\nSaved recalculated metrics to: {output_path}")


if __name__ == "__main__":
    main()
