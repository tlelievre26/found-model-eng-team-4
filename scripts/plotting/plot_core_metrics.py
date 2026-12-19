"""Accuracy, ECE, selective accuracy and coverage against training tokens.

ECE is drawn both temperature-scaled (solid) and unscaled (dashed). Selective
accuracy and coverage are temperature-scaled only: the operating point at each
model's stored scaled threshold (chosen for 80% coverage on MedMCQA thresh, then
applied unchanged to each test split). Accuracy is the same either way.

MedMCQA test, MedQA test and MedAbstain NA share each panel in fixed colours.
Shaded bands are 95% bootstrap intervals. The base model is the point at 0 tokens.

    python scripts/plotting/plot_core_metrics.py              # newest main-answer-only summary
    python scripts/plotting/plot_core_metrics.py --summary <summary.json> --output <file.png>
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.plotting import common

SCALE = 1e6  # tokens per x-axis unit
BAND_ALPHA = 0.2  # opacity of the 95% interval bands


def at_threshold(quantity):
    """Metric name of the scaled threshold operating point for a split.

    MedAbstain reports it under the combined rule (#32), which for NA (no abstain
    option) is the threshold alone; MedMCQA/MedQA name it scaled_threshold_*.
    """
    return lambda tag: (f"scaled_{quantity}" if tag.startswith("medabstain")
                        else f"scaled_threshold_{quantity}")


# (title, metric name for a split tag, unscaled metric name for a split tag or None)
PANELS = (
    ("Accuracy", lambda tag: "accuracy", None),
    ("ECE", lambda tag: "scaled_ece", lambda tag: "ece"),
    ("Selective accuracy", at_threshold("selective_accuracy"), None),
    ("Coverage", at_threshold("coverage"), None),
)


def missing_inputs(summary):
    """Every missing input of this figure, as readable strings (empty if complete)."""
    problems = []
    if not common.epoch_tokens(summary):
        problems.append("core metrics: epoch_tokens is missing from the checkpoints' metadata.json")
    for model in summary["models"]:
        for tag, _ in common.DATASETS:
            for _, metric, unscaled in PANELS:
                for name in (metric(tag), unscaled(tag) if unscaled else None):
                    problem = name and common.missing_metric(model, tag, name)
                    if problem:
                        problems.append(f"core metrics: {problem}")
    return problems


def draw_line(ax, summary, tag, metric, color, *, dashed=False):
    tokens, value, low, high = common.series(summary, tag, metric)
    x = tokens / SCALE
    ax.fill_between(x, low, high, color=color, alpha=BAND_ALPHA, linewidth=0)
    ax.plot(x, value, color=color, linestyle="--" if dashed else "-",
            marker=None if dashed else "o", markersize=3.5)


def plot(summary):
    plt = common.style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True, constrained_layout=True)
    axes = axes.ravel()
    for ax, (title, metric, unscaled) in zip(axes, PANELS):
        for (tag, _), color in zip(common.DATASETS, common.COLORS):
            draw_line(ax, summary, tag, metric(tag), color)
            if unscaled:
                draw_line(ax, summary, tag, unscaled(tag), color, dashed=True)
        common.mark_epochs(ax, summary, SCALE)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)  # horizontal grid lines only
        ax.tick_params(labelbottom=True)  # keep tick labels on the top row too
    for ax in axes[2:]:
        ax.set_xlabel("Training tokens (millions)")
    last = max(m["tokens_seen"] for m in summary["models"]) / SCALE
    axes[0].set_xlim(0, last * 1.06)  # shared by all panels; room for the last epoch label

    handles = [plt.Line2D([], [], color=c, marker="o", markersize=3.5, label=l)
               for (_, l), c in zip(common.DATASETS, common.COLORS)]
    handles += [plt.Line2D([], [], color=common.TEXT_SECONDARY, marker="o", markersize=3.5,
                           label="Temperature-scaled"),
                plt.Line2D([], [], color=common.TEXT_SECONDARY, linestyle="--",
                           label="Unscaled (ECE only)")]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=common.TEXT_SECONDARY, alpha=BAND_ALPHA,
                                 label="95% bootstrap CI"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=9)
    fig.suptitle("Held-out Evaluation Performance Metrics", fontsize=14, fontweight="bold",
                 color=common.TEXT)
    fig.get_layout_engine().set(h_pad=0.1)  # space between the title and the panels
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, help="batch-eval summary.json (default: newest for --run)")
    parser.add_argument("--run", default="main-answer-only", help="Run name under paths.EVAL_DIR")
    parser.add_argument("--output", type=Path, help="PNG path (default: plots/core_metrics.png)")
    args = parser.parse_args(argv)
    summary = common.load_summary(args.summary or common.latest_summary(args.run))
    path = common.save(plot(summary), "core_metrics", args.output)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
