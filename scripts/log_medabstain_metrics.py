
"""Log previously computed MedAbstain aggregate metrics to W&B."""

import argparse
import json
import math
from pathlib import Path

from src.utils import wandb_logging as wl


def load_aggregate_metrics(path):
    """Read aggregate metrics only, without opening prediction JSONL files."""
    if path.suffix != ".json" or not path.name.endswith(".metrics.json"):
        raise ValueError("Expected a .metrics.json file")

    with path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    if not isinstance(summary, dict):
        raise ValueError("Invalid metrics summary")

    metrics = summary.get("metrics")
    config = summary.get("config")

    if not isinstance(metrics, dict) or not isinstance(config, dict):
        raise ValueError("Expected metrics and config dictionaries")

    allowed_metrics = {
        "accuracy",
        "nll",
        "ece",
        "n",
        "alpha",
        "calibration_n",
        "test_n",
        "lac_qhat",
        "aps_qhat",
        "lac_set_size",
        "aps_set_size",
        "lac_coverage",
        "aps_coverage",
        "abstain_choice_rate",
        "answer_coverage",
        "accuracy_among_answered",
        "n_answered",
        "n_abstain_choice",
        "split_seed",
        "cal_fraction",
        "temperature",
        "raw_threshold",
        "scaled_threshold",
        "raw_abstain_threshold_rate",
        "raw_abstain_rate",
        "raw_coverage",
        "raw_selective_accuracy",
        "scaled_abstain_threshold_rate",
        "scaled_abstain_rate",
        "scaled_coverage",
        "scaled_selective_accuracy",
    }

    numeric_metrics = {
        key: value
        for key, value in metrics.items()
        if key in allowed_metrics
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    }

    if not numeric_metrics:
        raise ValueError("No valid aggregate metrics found")

    # Explicitly restrict run config to non-sensitive metadata.
    safe_config = {
        key: config[key]
        for key in (
            "variant",
            "seed",
            "cal_fraction",
            "alpha",
            "batch_size",
            "model_tag",
            "checkpoint",
            "model_revision",
            "prompt_version",
            "git_commit",
        )
        if key in config
    }

    return safe_config, numeric_metrics


def main():
    parser = argparse.ArgumentParser(
        description="Log saved MedAbstain aggregate metrics to W&B."
    )
    parser.add_argument(
        "--metrics",
        required=True,
        type=Path,
        help="Path to a saved .metrics.json summary",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print metrics without contacting W&B",
    )
    args = parser.parse_args()

    config, metrics = load_aggregate_metrics(args.metrics)

    variant = config.get("variant", "unknown")
    model_tag = config.get("model_tag", "unknown")
    name = f"medabstain-{variant}-{model_tag}-recomputed"
    # Plot at the checkpoint's training compute; the base model is 0.
    compute = config.get("checkpoint") or {"step": 0, "tokens_seen": 0}

    if args.dry_run:
        print(json.dumps({
            "run_name": name,
            "config": config,
            "metrics": metrics,
        }, indent=2))
        return

    with wl.start_run(name, config, job_type="eval"):
        wl.log_eval(
            metrics,
            step=compute["step"],
            tokens_seen=compute["tokens_seen"],
        )

    print(f"Logged aggregate metrics for {variant} to W&B")


if __name__ == "__main__":
    main()
