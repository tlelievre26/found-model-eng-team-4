"""Accuracy, ECE and selective accuracy against training tokens, one panel each.

MedMCQA test, MedQA test and MedAbstain NA share each panel in fixed colours.
Shaded bands are 95% bootstrap intervals. ECE and selective accuracy are drawn
raw (solid) and temperature-scaled (dashed); accuracy is the same either way.
The base model is the point at 0 tokens.

    python scripts/plotting/plot_core_metrics.py              # newest main-answer-only summary
    python scripts/plotting/plot_core_metrics.py --summary <summary.json> --output <file.png>
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.plotting import common

SCALE = 1e6  # tokens per x-axis unit
BAND_ALPHA = {"raw": 0.35, "scaled": 0.2}  # opacity of the 95% interval bands
PANELS = (
    ("Accuracy", "accuracy", None),
    ("ECE (15 bins)", "ece", "scaled_ece"),
    ("Selective accuracy at 80% coverage", "selective_accuracy_at_80", "scaled_selective_accuracy_at_80"),
)


def draw_line(ax, summary, tag, metric, color, *, dashed=False):
    tokens, value, low, high = common.series(summary, tag, metric)
    x = tokens / SCALE
    ax.fill_between(x, low, high, color=color, alpha=BAND_ALPHA["scaled" if dashed else "raw"], linewidth=0)
    ax.plot(x, value, color=color, linestyle="--" if dashed else "-",
            marker=None if dashed else "o", markersize=3.5)
    return x, value


def plot(summary):
    plt = common.style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    for ax, (title, raw, scaled) in zip(axes, PANELS):
        for (tag, _), color in zip(common.DATASETS, common.COLORS):
            draw_line(ax, summary, tag, raw, color)
            if scaled:
                draw_line(ax, summary, tag, scaled, color, dashed=True)
        common.mark_epochs(ax, summary, SCALE)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Training tokens (millions)")
    last = max(m["tokens_seen"] for m in summary["models"]) / SCALE
    for ax in axes:
        ax.set_xlim(0, last * 1.06)  # room for the last epoch label

    handles = [plt.Line2D([], [], color=c, marker="o", markersize=3.5, label=l)
               for (_, l), c in zip(common.DATASETS, common.COLORS)]
    handles += [plt.Line2D([], [], color=common.TEXT_SECONDARY, label="raw"),
                plt.Line2D([], [], color=common.TEXT_SECONDARY, linestyle="--", label="temperature-scaled"),
                plt.Rectangle((0, 0), 1, 1, color=common.TEXT_SECONDARY, alpha=BAND_ALPHA["raw"],
                              label="95% bootstrap CI")]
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
