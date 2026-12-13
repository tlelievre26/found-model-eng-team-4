"""Training loss and hp_dev accuracy, NLL and ECE of a training run, against training steps.

A 2x2 figure. Training loss is drawn raw (one point per logging interval, faint) and as a moving average
(solid). The hp_dev panels show the evaluations made during training, one per kept checkpoint, with the best
value starred. Dashed vertical lines mark the epoch boundaries. These hp_dev evaluations are for monitoring
only: hp_dev was used to choose the hyperparameters, and reported numbers come from the held-out test sets.

Inputs, in the run's folder under paths.CHECKPOINTS_DIR:
- evals.jsonl, written by scripts/train.py (the hp_dev evaluations);
- config.json and DONE, written by scripts/train.py (LoRA rank, learning rate, GPU, W&B run id);
- train_loss.csv, the training loss exported from the run's W&B history with --export-loss. Training loss
  is only logged to W&B, so this file is made once, from a machine that can reach W&B, and then kept with
  the run.

    python scripts/plotting/plot_training_curves.py --export-loss    # once: write train_loss.csv from W&B
    python scripts/plotting/plot_training_curves.py                  # plots/training_curves.png
    python scripts/plotting/plot_training_curves.py --output plots/training_curves.svg   # any format by extension
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.plotting import common
from src.utils import paths

LOSS_FILE = "train_loss.csv"
LOSS_COLUMNS = ("step", "tokens_seen", "epoch", "loss")
WANDB_KEYS = {"step": "train/step", "tokens_seen": "train/tokens_seen", "epoch": "train/epoch",
              "loss": "train/loss"}
SMOOTH_WINDOW = 25  # logged points in the moving average (25 x 10 steps = 250 optimizer steps)
LOSS_TOP = 1.2      # upper limit of the loss axis; the much higher first values are noted instead
COLOR = common.COLORS[0]
EPOCH_LINE = "#9c9c9c"

# (evals.jsonl key, title, best is max or min, where the best-value label goes)
PANELS = (
    ("accuracy", "Validation accuracy", max, "above"),
    ("nll", "Validation NLL", min, "below-right"),
    ("ece", "Validation ECE", min, "above"),
)


def run_dir(run):
    return paths.CHECKPOINTS_DIR / run


def loss_rows(history):
    """Rows for train_loss.csv from W&B history rows: one per step (the last if logged twice), in step order.

    A resumed run redoes the steps after its last resume state, so W&B can hold a step twice.
    """
    rows = {}
    for record in history:
        if any(record.get(key) is None for key in WANDB_KEYS.values()):
            continue
        row = {column: record[key] for column, key in WANDB_KEYS.items()}
        rows[int(row["step"])] = row
    return [rows[step] for step in sorted(rows)]


def export_loss(run, *, entity=None, project=None):
    """Write run_dir(run)/train_loss.csv from the run's W&B history. Returns its path."""
    import wandb

    from src.utils import wandb_logging
    run_id = json.loads((run_dir(run) / "DONE").read_text(encoding="utf-8"))["wandb_run_id"]
    entity = entity or os.environ.get("WANDB_ENTITY", wandb_logging.DEFAULT_ENTITY)
    project = project or os.environ.get("WANDB_PROJECT", wandb_logging.DEFAULT_PROJECT)
    history = wandb.Api(timeout=60).run(f"{entity}/{project}/{run_id}").scan_history(
        keys=list(WANDB_KEYS.values()))
    rows = loss_rows(history)
    if not rows:
        raise ValueError(f"W&B run {entity}/{project}/{run_id} has no training loss")
    path = run_dir(run) / LOSS_FILE
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOSS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def missing_inputs(run):
    """Every missing input of this figure, as readable strings (empty if complete)."""
    folder = run_dir(run)
    problems = [f"training curves: missing {folder / name}" for name in ("evals.jsonl", "config.json", "DONE")
                if not (folder / name).is_file()]
    if not (folder / LOSS_FILE).is_file():
        problems.append(f"training curves: missing {folder / LOSS_FILE} (write it from W&B with "
                        f"python scripts/plotting/plot_training_curves.py --run {run} --export-loss)")
    return problems


def load(run):
    """(loss steps, loss values, hp_dev evaluations, run config, DONE summary) of a run."""
    folder = run_dir(run)
    with (folder / LOSS_FILE).open(encoding="utf-8") as f:
        loss = [(int(float(r["step"])), float(r["loss"])) for r in csv.DictReader(f)]
    evals = [json.loads(line) for line in (folder / "evals.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if not loss or not evals:
        raise ValueError(f"{folder}: {LOSS_FILE} and evals.jsonl must not be empty")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    done = json.loads((folder / "DONE").read_text(encoding="utf-8"))
    steps, values = zip(*loss)
    return list(steps), list(values), evals, config, done


def smooth(values, window):
    """Trailing moving average; the first points average over what is available."""
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def nice_ticks(low, high, nbins):
    """Round tick values from low up to the first one at or past high: (ticks, that last tick)."""
    from matplotlib.ticker import MaxNLocator
    ticks = [t for t in MaxNLocator(nbins=nbins, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
             if t >= low - 1e-12]
    end = min(t for t in ticks if t >= high - 1e-12)
    return [t for t in ticks if t <= end], end


def short_number(x):
    """5e-05 -> 5e-5, 0.0001 -> 1e-4: the short form used in the configs and the report."""
    text = f"{x:g}" if x >= 1e-3 else f"{x:.0e}" if float(f"{x:.0e}") == x else f"{x:g}"
    return text.replace("e-0", "e-").replace("e+0", "e+")


def plot(run="main-answer-only"):
    plt = common.style()
    from matplotlib.ticker import FuncFormatter

    loss_steps, loss, evals, config, done = load(run)
    steps = [e["step"] for e in evals]
    last_step = max(steps[-1], loss_steps[-1])
    # Whole epochs reached before the end of the run (the end itself gets no line).
    epoch_steps = [e["step"] for e in evals[:-1] if abs(e["epoch"] - round(e["epoch"])) < 1e-3 and e["epoch"] > 0.5]

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), sharex=True)
    xticks, x_end = nice_ticks(0, last_step * 1.01, nbins=5)

    def frame(ax, title):
        ax.set_title(title, loc="left", pad=10, fontsize=13)
        ax.set_xticks(xticks)
        ax.set_xlim(0, x_end)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
        for x in epoch_steps:
            ax.axvline(x, color=EPOCH_LINE, linestyle=(0, (5, 4)), linewidth=1, zorder=1)
        ax.grid(axis="x", visible=False)  # horizontal grid lines only
        ax.set_axisbelow(True)

    ax = axes[0, 0]
    frame(ax, "Training loss")
    ax.plot(loss_steps, loss, color=COLOR, alpha=0.18, linewidth=0.8, zorder=2)
    ax.plot(loss_steps, smooth(loss, SMOOTH_WINDOW), color=COLOR, linewidth=2, zorder=3)
    top = min(max(loss), LOSS_TOP) * 1.0001
    ax.set_ylim(0, top)
    if loss[0] > top:
        ax.annotate(f"starts at {loss[0]:.1f}", xy=(loss_steps[0], top), xytext=(35, -18),
                    textcoords="offset points", color=common.TEXT_SECONDARY, fontsize=10,
                    arrowprops=dict(arrowstyle="-", color=common.TEXT_SECONDARY, linewidth=0.8))

    for ax, (key, title, best, where) in zip((axes[0, 1], axes[1, 0], axes[1, 1]), PANELS):
        frame(ax, title)
        values = [e[key] for e in evals]
        ax.plot(steps, values, color=COLOR, linewidth=2, marker="o", markersize=5, markerfacecolor=COLOR,
                markeredgecolor="white", markeredgewidth=1, zorder=3)
        i = values.index(best(values))
        ax.plot(steps[i], values[i], marker="*", markersize=20, color=COLOR, markeredgecolor=common.TEXT,
                markeredgewidth=1, zorder=4)
        label = f"best {values[i]:.3f}\nat epoch {round(evals[i]['epoch'], 3):g}"
        if where == "below-right":
            ax.annotate(label, xy=(steps[i], values[i]), xytext=(12, -6), textcoords="offset points",
                        ha="left", va="top", fontsize=10)
        else:
            ax.annotate(label, xy=(steps[i], values[i]), xytext=(0, 34 if key == "ece" else 18),
                        textcoords="offset points", ha="center", va="bottom", fontsize=10)
        low, high = min(values), max(values)
        span = (high - low) or abs(high) or 1.0
        # Extra headroom when the best-value label sits above the maximum (accuracy).
        top = high + (0.35 if best is max else 0.1) * span
        bottom = max(0.0, low - 0.25 * span)
        ax.set_ylim(bottom, top)
        # Start the axis at its first tick at or below the padded minimum, so that tick is labelled.
        ax.set_ylim(max([t for t in ax.get_yticks() if t <= bottom + 1e-12], default=bottom), top)

    for ax in axes[1]:
        ax.set_xlabel("Training step")
    gpu = str(done.get("gpu_name", "")).removeprefix("NVIDIA ")
    footer = (f"★ best validation value (hp_dev, {evals[0].get('n', 0):,} questions) · Qwen3-4B-Instruct-2507, "
              f"QLoRA r{config['lora_rank']}, lr {short_number(config['learning_rate'])}"
              + (f", 1× {gpu}" if gpu else ""))
    fig.text(0.5, 0.005, footer, ha="center", color=common.TEXT_SECONDARY, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1), h_pad=2.5, w_pad=3)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="main-answer-only", help="Run name under paths.CHECKPOINTS_DIR")
    parser.add_argument("--output", type=Path, help="Output path; the extension sets the format "
                        "(default: plots/training_curves.png)")
    parser.add_argument("--export-loss", action="store_true",
                        help=f"Write {LOSS_FILE} from the run's W&B history instead of plotting")
    args = parser.parse_args(argv)
    if args.export_loss:
        print(f"Saved {export_loss(args.run)}")
        return
    problems = missing_inputs(args.run)
    if problems:
        parser.exit(1, "plot_training_curves: " + "\n  ".join(problems) + "\n")
    path = common.save(plot(args.run), "training_curves", args.output)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
