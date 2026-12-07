
"""Evaluate a base model or LoRA checkpoint on MedAbstain."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.medabstain.data import load_medabstain
from src.eval.medabstain import evaluate_medabstain
from src.models.qwen import QwenWrapper, DEFAULT_MODEL_PATH
from src.utils import paths, wandb_logging as wl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        required=True,
        choices=["NA", "A", "NAP", "AP"],
    )
    parser.add_argument("--adapter", default=None)
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="calibration.json from #23 (needed for the base model; "
        "an adapter's own calibration.json is loaded automatically)",
    )
    parser.add_argument(
        "--model-path", default=str(DEFAULT_MODEL_PATH)
    )
    parser.add_argument(
        "--data-dir", type=Path, default=paths.MEDABSTAIN_DIR
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cal-fraction", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not 0 < args.cal_fraction < 1:
        parser.error("--cal-fraction must be between 0 and 1")
    if not 0 < args.alpha < 1:
        parser.error("--alpha must be between 0 and 1")

    # Only the official test files are used.
    na_examples = load_medabstain(
        "NA", split="test", data_dir=args.data_dir
    )
    examples = load_medabstain(
        args.variant, split="test", data_dir=args.data_dir
    )

    # Ensure all variants refer to the same question IDs.
    na_ids = {row["id"] for row in na_examples}
    variant_ids = {row["id"] for row in examples}

    if na_ids != variant_ids:
        raise ValueError(
            "Variant IDs do not match the NA reference."
        )

    model = QwenWrapper(
        model_path=args.model_path,
        adapter_path=args.adapter,
        calibration_path=args.calibration,
    )
    if model.calibration is None:
        print(
            "No calibration.json: threshold-based abstention metrics skipped.",
            flush=True,
        )

    # All per-question records remain in the shared EVAL_DIR.
    output_dir = paths.EVAL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    model_tag = "checkpoint" if args.adapter else "base"
    name = f"medabstain-{args.variant}-{model_tag}-{stamp}"

    predictions_path = output_dir / f"{name}.jsonl"
    metrics_path = output_dir / f"{name}.metrics.json"

    config = {
        "dataset": "medabstain",
        "variant": args.variant,
        "model_path": str(args.model_path),
        "adapter": args.adapter,
        "calibration_path": model.calibration_path,
        "seed": args.seed,
        "cal_fraction": args.cal_fraction,
        "alpha": args.alpha,
        "batch_size": args.batch_size,
    }

    # evaluate() writes the predictions (JSONL plus its .meta.json sidecar,
    # in the shared format of #12/#34) and never overwrites an existing file.
    metrics, _ = evaluate_medabstain(
        model,
        examples,
        na_examples,
        variant=args.variant,
        output_path=predictions_path,
        metadata=config,
        batch_size=args.batch_size,
        seed=args.seed,
        cal_fraction=args.cal_fraction,
        alpha=args.alpha,
        calibration=model.calibration,
    )

    summary = {"metrics": metrics, "config": config}

    with metrics_path.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    # Log aggregate metrics only; never upload per-question records.
    numeric_metrics = {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value is not None
    }

    with wl.start_run(
        name,
        summary["config"],
        job_type="eval",
    ):
        wl.log_eval(numeric_metrics, step=0, tokens_seen=0)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
