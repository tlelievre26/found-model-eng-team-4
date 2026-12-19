"""Generate the report's figures from saved evaluation outputs; no model is run.

Every input of every figure is checked first. If anything is missing, nothing is
drawn and the script exits with one error listing all of it. Figures:

- core_metrics.png: accuracy, ECE, selective accuracy and coverage against
  training tokens (scripts/plotting/plot_core_metrics.py)
- medabstain_bars_step004943_scaled.png: MedAbstain outcomes at the end of epoch 1
  and the perturbation effect across training (scripts/plotting/plot_medabstain_bars.py)
- risk_coverage.png: risk-coverage curves of the base model and the 1/4, 1/2, 3/4
  and 1 epoch checkpoints (scripts/plotting/plot_risk_coverage.py)
- training_curves.png: training loss and hp_dev accuracy, NLL and ECE during
  training (scripts/plotting/plot_training_curves.py)

Inputs: the batch-eval summary.json (scripts/evaluate_checkpoints.py), the
per-question test predictions it was computed from (under paths.EVAL_DIR), and
the run's folder under paths.CHECKPOINTS_DIR: the checkpoints' metadata.json,
evals.jsonl, config.json, DONE and train_loss.csv (exported once from W&B with
scripts/plotting/plot_training_curves.py --export-loss).

    python scripts/generate_plots.py                        # newest main-answer-only summary, into plots/
    python scripts/generate_plots.py --summary <summary.json> --output-dir <dir>
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plotting import (common, plot_core_metrics, plot_medabstain_bars, plot_risk_coverage,
                              plot_training_curves)

MEDABSTAIN_STEP = 4943  # the end of epoch 1
MEDABSTAIN_VERSION = "scaled"


class MissingPlotInputs(Exception):
    """Raised with every missing input listed, before any figure is drawn."""


def figures(summary):
    """(file name, missing-input check, plot function) for each figure."""
    medabstain_name = f"medabstain_bars_step{MEDABSTAIN_STEP:06d}_{MEDABSTAIN_VERSION}"
    run = summary["config"]["run_name"]
    return (
        ("core_metrics", lambda: plot_core_metrics.missing_inputs(summary),
         lambda: plot_core_metrics.plot(summary)),
        (medabstain_name,
         lambda: plot_medabstain_bars.missing_inputs(summary, MEDABSTAIN_STEP, MEDABSTAIN_VERSION),
         lambda: plot_medabstain_bars.plot(summary, MEDABSTAIN_STEP, MEDABSTAIN_VERSION)),
        ("risk_coverage", lambda: plot_risk_coverage.missing_inputs(summary),
         lambda: plot_risk_coverage.plot(summary)),
        ("training_curves", lambda: plot_training_curves.missing_inputs(run),
         lambda: plot_training_curves.plot(run)),
    )


def resolve_summary(summary_path, run):
    path = Path(summary_path) if summary_path else None
    if path is None:
        try:
            path = common.latest_summary(run)
        except FileNotFoundError as exc:
            raise MissingPlotInputs(str(exc)) from exc
    if not path.is_file():
        raise MissingPlotInputs(f"Missing batch-eval summary {path}")
    return path


def generate(summary_path=None, run="main-answer-only", output_dir=None):
    """Check every input, then draw every figure. Returns the saved paths."""
    path = resolve_summary(summary_path, run)
    summary = common.load_summary(path)
    print(f"Using {path}")
    plan = figures(summary)
    problems = [problem for _, check, _ in plan for problem in check()]
    if problems:
        raise MissingPlotInputs(f"{len(problems)} missing input(s); no figure was drawn:\n  "
                                + "\n  ".join(problems))
    plt = common.style()
    saved = []
    for name, _, draw in plan:
        output = Path(output_dir) / f"{name}.png" if output_dir else None
        figure = draw()
        saved.append(common.save(figure, name, output))
        plt.close(figure)
        print(f"Saved {saved[-1]}")
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, help="batch-eval summary.json (default: newest for --run)")
    parser.add_argument("--run", default="main-answer-only", help="Run name under paths.EVAL_DIR")
    parser.add_argument("--output-dir", type=Path, help="Folder for the PNGs (default: plots/ in the repo)")
    args = parser.parse_args(argv)
    try:
        generate(args.summary, args.run, args.output_dir)
    except (MissingPlotInputs, ValueError) as exc:  # ValueError: inputs present but inconsistent
        parser.exit(1, f"generate_plots: {exc}\n")


if __name__ == "__main__":
    main()
