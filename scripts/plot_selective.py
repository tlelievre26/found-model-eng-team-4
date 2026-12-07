"""Compare saved MedMCQA hp_dev predictions; no model inference is performed."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.calibration import apply_temperature, load_calibration
from src.eval.predictions import load_predictions, save_json
from src.eval.selective import (aurc, selective_accuracy_at_coverage,
                                selective_at_threshold, plot_risk_coverage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True,
                        help="Base and sweep hp_dev JSONL files from evaluate()")
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--calibrations", type=Path, nargs="+",
                        help="One calibration.json per prediction file; plot raw and scaled")
    parser.add_argument("--coverage", type=float, default=0.8)
    parser.add_argument("--output", type=Path, required=True, help="New PNG path")
    args = parser.parse_args(argv)
    if len(args.labels) != len(args.predictions) or len(set(args.labels)) != len(args.labels):
        parser.error("Provide one unique label per predictions file")
    if args.calibrations and len(args.calibrations) != len(args.predictions):
        parser.error("Provide one calibration per predictions file")
    summary_path = args.output.with_suffix(".json")
    if args.output.exists() or summary_path.exists():
        raise FileExistsError("Refusing to overwrite an existing plot or summary")
    models, summaries, reference_ids, reference_answers = {}, {}, None, None
    for i, (label, prediction_path) in enumerate(zip(args.labels, args.predictions)):
        rows, info = load_predictions(prediction_path, expected_metadata={"dataset": "medmcqa", "split": "hp_dev"})
        ids, answers = [r["id"] for r in rows], [r["answer"] for r in rows]
        if reference_ids is None:
            reference_ids, reference_answers = ids, answers
        elif ids != reference_ids or answers != reference_answers:
            raise ValueError("Models must use the same hp_dev IDs, order and gold answers")
        correct = [r["correct"] for r in rows]
        calibration = load_calibration(args.calibrations[i]) if args.calibrations else None
        if calibration:
            metadata = info["metadata"]
            # Match available identity fields; old hp_dev outputs may omit the manifest hash.
            for key in ("model_id", "model_revision", "adapter_path", "prompt_version", "data_manifest_sha256"):
                if key in metadata and key in calibration and metadata[key] != calibration[key]:
                    raise ValueError(f"Calibration identity mismatch for {label}: {key}")
        variants = {"raw": ([r["confidence"] for r in rows],
                            calibration["raw_threshold"] if calibration else None)}
        if calibration:
            scaled = apply_temperature([r["probabilities"] for r in rows], calibration["temperature"])
            variants["scaled"] = ([p[r["prediction"]] for p, r in zip(scaled, rows)],
                                   calibration["scaled_threshold"])
        for version, (confidences, threshold) in variants.items():
            name = f"{label} ({version})"
            models[name] = {"confidences": confidences, "correct": correct, "threshold": threshold}
            summary = {"n": len(rows), "comparison_coverage": args.coverage,
                       "selective_accuracy": selective_accuracy_at_coverage(confidences, correct, args.coverage),
                       "aurc": aurc(confidences, correct), "predictions_path": str(prediction_path)}
            if threshold is not None:
                summary.update(threshold=threshold, operating_point=selective_at_threshold(confidences, correct, threshold))
            summaries[name] = summary
    plot_risk_coverage(models, args.output, coverage=args.coverage)
    save_json(summary_path, {"dataset": "medmcqa", "split": "hp_dev", "models": summaries,
                             "aurc_convention": "mean expected risk at k/n; uniform random ties"})
    print(json.dumps(summaries, indent=2))
    return summaries


if __name__ == "__main__":
    main()
