"""Accuracy, ECE, and the threshold operating point against training tokens.

Four panels: accuracy, ECE, and the selective accuracy and coverage at each
model's stored abstention threshold (chosen for 80% coverage on MedMCQA
thresh, then applied unchanged to each test split). MedMCQA test, MedQA test
and MedAbstain NA share each panel in fixed colours. Shaded bands are 95%
bootstrap intervals. Everything except accuracy is drawn raw (solid) and
temperature-scaled (dashed, against the scaled threshold); accuracy is the same
either way. The base model is the point at 0 tokens.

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
THRESH_COVERAGE = 0.8  # coverage the threshold was chosen for, on MedMCQA thresh


def at_threshold(quantity):
    """Metric name of the threshold operating point for each version (raw/scaled) and split.

    MedAbstain reports it under the combined rule (#32), which for NA (no abstain
    option) is the threshold alone; MedMCQA/MedQA name it <version>_threshold_*.
    """
    return lambda tag, version: (f"{version}_{quantity}" if tag.startswith("medabstain")
                                 else f"{version}_threshold_{quantity}")


# (title, metric name for (split tag, version), whether there is a scaled version)
PANELS = (
    ("Accuracy", lambda tag, version: "accuracy", False),
    ("ECE (15 bins)", lambda tag, version: "ece" if version == "raw" else "scaled_ece", True),
    ("Selective accuracy at the threshold", at_threshold("selective_accuracy"), True),
    ("Coverage at the threshold", at_threshold("coverage"), True),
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
    fig, axes = plt.subplots(1, len(PANELS), figsize=(21, 4.6), constrained_layout=True)
    for ax, (title, metric, has_scaled) in zip(axes, PANELS):
        for (tag, _), color in zip(common.DATASETS, common.COLORS):
            draw_line(ax, summary, tag, metric(tag, "raw"), color)
            if has_scaled:
                draw_line(ax, summary, tag, metric(tag, "scaled"), color, dashed=True)
        common.mark_epochs(ax, summary, SCALE)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Training tokens (millions)")
    last = max(m["tokens_seen"] for m in summary["models"]) / SCALE
    for ax in axes:
        ax.set_xlim(0, last * 1.06)  # room for the last epoch label
    coverage_ax = axes[-1]
    coverage_ax.axhline(THRESH_COVERAGE, color=common.TEXT_SECONDARY, linestyle="-.", linewidth=1, zorder=0)
    coverage_ax.annotate("80% on thresh", (0.97, THRESH_COVERAGE),
                         xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                         ha="right", fontsize=8, color=common.TEXT_SECONDARY)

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
