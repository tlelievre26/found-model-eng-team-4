"""Risk–coverage curves on the held-out test sets over the first epoch of training.

One panel each for MedMCQA test, MedQA test and MedAbstain NA. Each panel shows
the base model and the checkpoints at 1/4, 1/2, 3/4 and 1 epoch (picked by
training tokens). Confidence is temperature-scaled with each model's own
temperature, as in the core metrics plot. The curves come from the saved
per-question predictions through src/eval/selective.py (#25), the same tie-aware
code as the batch-eval summary; each curve's AURC and selective accuracy at the
comparison coverage are checked against the summary before plotting. Circles are
each model's scaled-threshold operating point (chosen for 80% coverage on
MedMCQA thresh, then applied unchanged to each test set).

    python scripts/plotting/plot_risk_coverage.py             # newest main-answer-only summary
    python scripts/plotting/plot_risk_coverage.py --summary <summary.json> --output <file.png>
"""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.plotting import common
from src.eval.calibration import apply_temperature
from src.eval.predictions import load_predictions
from src.eval.selective import (aurc, risk_coverage_curve, selective_accuracy_at_coverage,
                                selective_at_threshold)
from src.utils import paths

QUARTERS = (0.25, 0.5, 0.75, 1.0)  # epochs of the checkpoints shown
EPOCH_TOLERANCE = 0.01  # a checkpoint counts as epoch q if within this many epochs of it
BASE_COLOR = common.TEXT_SECONDARY  # base model: neutral gray, dashed
QUARTER_COLORS = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")  # one blue ramp, light -> dark (ordinal)
CHECK_TOLERANCE = 1e-9  # recomputed metrics must match the summary to this
MIN_COVERAGE_FOR_YLIM = 0.1  # the y range ignores the noisy first 10% of coverage


def select_models(summary):
    """[(label, model)]: the base model, then the checkpoint nearest each quarter epoch."""
    per_epoch = common.epoch_tokens(summary)
    if not per_epoch:
        raise ValueError("epoch_tokens is missing from the checkpoints' metadata.json")
    models = summary["models"]
    base = next((m for m in models if m["step"] == 0), None)
    if base is None:
        raise ValueError("The summary has no base model (step 0)")
    selected = [("Base model", base)]
    for quarter in QUARTERS:
        nearest = min((m for m in models if m["step"] > 0),
                      key=lambda m: abs(m["tokens_seen"] / per_epoch - quarter), default=None)
        if nearest is None or abs(nearest["tokens_seen"] / per_epoch - quarter) > EPOCH_TOLERANCE:
            raise ValueError(f"No checkpoint within {EPOCH_TOLERANCE} epochs of epoch {quarter}")
        name = "1 epoch" if quarter == 1 else f"{quarter:g} epoch"
        selected.append((f"{name} (step {nearest['step']:,})", nearest))
    return selected


def predictions_path(summary, model, tag):
    """evaluate()'s JSONL for one model and split, where scripts/evaluate_checkpoints.py saves it."""
    folder = (paths.EVAL_DIR / "base-model" if model["step"] == 0
              else paths.EVAL_DIR / summary["config"]["run_name"] / f"step-{model['step']:06d}")
    return folder / f"{tag}.jsonl"


def threshold_metric(tag, quantity):
    """Summary name of the scaled-threshold operating point (MedAbstain uses the combined rule)."""
    return f"scaled_{quantity}" if tag.startswith("medabstain") else f"scaled_threshold_{quantity}"


def coverage_metric(summary):
    return f"scaled_selective_accuracy_at_{round(summary['config']['coverage'] * 100)}"


def missing_inputs(summary):
    """Every missing input of this figure, as readable strings (empty if complete)."""
    try:
        selected = select_models(summary)
    except ValueError as exc:
        return [f"risk-coverage: {exc}"]
    problems = []
    for _, model in selected:
        if "scaled_threshold" not in model.get("calibration", {}):
            problems.append(f"risk-coverage: {model['model']} has no calibration scaled_threshold in the summary")
        for tag, _ in common.DATASETS:
            path = predictions_path(summary, model, tag)
            for needed in (path, path.with_suffix(path.suffix + ".meta.json")):
                if not needed.is_file():
                    problems.append(f"risk-coverage: missing predictions file {needed}")
            for metric in ("scaled_aurc", coverage_metric(summary), threshold_metric(tag, "coverage")):
                problem = common.missing_metric(model, tag, metric, keys=("value",))
                if problem:
                    problems.append(f"risk-coverage: {problem}")
    return problems


def curve(summary, model, tag):
    """Coverage and risk points, and the threshold operating point, checked against the summary."""
    dataset, split = tag.split("-", 1)
    rows, _ = load_predictions(predictions_path(summary, model, tag),
                               expected_metadata={"dataset": dataset, "split": split})
    scaled = apply_temperature([r["probabilities"] for r in rows], model["calibration"]["temperature"])
    confidence = [p[r["prediction"]] for p, r in zip(scaled, rows)]
    correct = [r["correct"] for r in rows]
    metrics = model["metrics"][tag]
    checks = {"scaled_aurc": aurc(confidence, correct),
              coverage_metric(summary): selective_accuracy_at_coverage(
                  confidence, correct, summary["config"]["coverage"])}
    point = selective_at_threshold(confidence, correct, model["calibration"]["scaled_threshold"])
    checks[threshold_metric(tag, "coverage")] = point["coverage"]
    for metric, value in checks.items():
        if not math.isclose(value, metrics[metric]["value"], rel_tol=0, abs_tol=CHECK_TOLERANCE):
            raise ValueError(f"{model['model']} / {tag}: {metric} from the predictions is {value}, "
                             f"but the summary says {metrics[metric]['value']}; they come from different runs")
    coverages, risks = risk_coverage_curve(confidence, correct)
    risk_at_threshold = None if point["selective_accuracy"] is None else 1 - point["selective_accuracy"]
    return coverages, risks, point["coverage"], risk_at_threshold


def plot(summary):
    selected = select_models(summary)
    colors = (BASE_COLOR, *QUARTER_COLORS)
    coverage = summary["config"]["coverage"]
    plt = common.style()
    fig, axes = plt.subplots(1, len(common.DATASETS), figsize=(16, 4.8), constrained_layout=True)
    for ax, (tag, title) in zip(axes, common.DATASETS):
        top = 0
        for (label, model), color in zip(selected, colors):
            coverages, risks, point_coverage, point_risk = curve(summary, model, tag)
            base = model["step"] == 0
            ax.plot(coverages, risks, color=color, linestyle="--" if base else "-", linewidth=2)
            if point_risk is not None:  # ringed in the surface colour so it stands off the lines
                ax.plot(point_coverage, point_risk, linestyle="none", marker="o", markersize=8,
                        color=color, markeredgecolor="white", markeredgewidth=1.5, zorder=4)
            top = max([top] + [r for c, r in zip(coverages, risks) if c >= MIN_COVERAGE_FOR_YLIM])
        ax.axvline(coverage, color=common.TEXT_SECONDARY, linestyle=":", linewidth=1, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, top * 1.1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Coverage (share of questions answered)")
        ax.grid(axis="x", visible=False)  # horizontal grid lines only
    axes[0].set_ylabel("Risk (1 − selective accuracy)", labelpad=10)

    handles = [plt.Line2D([], [], color=color, linestyle="--" if model["step"] == 0 else "-", label=label)
               for (label, model), color in zip(selected, colors)]
    handles += [plt.Line2D([], [], linestyle="none", marker="o", markersize=8, color=common.TEXT_SECONDARY,
                           markeredgecolor="white", markeredgewidth=1.5, label="Scaled-threshold operating point"),
                plt.Line2D([], [], color=common.TEXT_SECONDARY, linestyle=":", linewidth=1,
                           label=f"{coverage:.0%} comparison coverage")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=9)
    fig.suptitle("Risk–Coverage on Held-out Test Sets, First Epoch (temperature-scaled)", fontsize=14,
                 fontweight="bold", color=common.TEXT)
    fig.get_layout_engine().set(h_pad=0.1)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, help="batch-eval summary.json (default: newest for --run)")
    parser.add_argument("--run", default="main-answer-only", help="Run name under paths.EVAL_DIR")
    parser.add_argument("--output", type=Path, help="PNG path (default: plots/risk_coverage.png)")
    args = parser.parse_args(argv)
    summary = common.load_summary(args.summary or common.latest_summary(args.run))
    path = common.save(plot(summary), "risk_coverage", args.output)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
