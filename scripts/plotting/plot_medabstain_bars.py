"""MedAbstain outcome breakdown: one 100% stacked bar per variant for one model.

Each question is one of: answered correctly, answered incorrectly, abstained
because its confidence is below the calibration threshold (Thresh), or
abstained by choosing the abstain option (Choice; A and AP only). A question
that does both counts as Choice. Uses the combined-rule metrics from the
batch-eval summary; temperature-scaled by default (the deployed model).

    python scripts/plotting/plot_medabstain_bars.py                 # step 4943, scaled threshold
    python scripts/plotting/plot_medabstain_bars.py --step 0 --version raw
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.plotting import common

# Bars, left to right: (variant, tick label, x position). Grouped by whether the
# abstain option exists; within a group, the original then the perturbed question.
BARS = (("NA", "Original", 0.0), ("NAP", "Perturbed", 1.0),
        ("A", "Original", 2.6), ("AP", "Perturbed", 3.6))
GROUPS = (("Threshold Only", 0.5), ("Abstention Answer Choice", 3.1))
SEGMENTS = (  # (label, colour), bottom to top
    ("Correct", "#257de0"),
    ("Incorrect", "#d64545"),
    ("Abstained (Thresh)", "#9ad9a6"),
    ("Abstained (Choice)", "#1a7f37"),
)


def outcome_shares(metrics, version):
    """Shares of correct, incorrect, threshold-abstained and choice-abstained questions."""
    value = lambda key: metrics[key]["value"]
    choice = value("abstain_choice_rate") if "abstain_choice_rate" in metrics else 0.0
    coverage = value(f"{version}_coverage")
    correct = coverage * (value(f"{version}_selective_accuracy") or 0.0)
    shares = np.array([correct, coverage - correct, value(f"{version}_abstain_rate") - choice, choice])
    if not np.isclose(shares.sum(), 1, atol=1e-9):
        raise ValueError(f"Outcome shares do not sum to 1: {shares}")
    return shares


def plot(summary, step, version):
    model = next((m for m in summary["models"] if m["step"] == step), None)
    if model is None:
        raise ValueError(f"No model at step {step}; steps are {[m['step'] for m in summary['models']]}")
    shares = np.array([outcome_shares(model["metrics"][f"medabstain-{v}"], version)
                       for v, _, _ in BARS]) * 100
    x = np.array([position for _, _, position in BARS])

    plt = common.style()
    fig, ax = plt.subplots(figsize=(8.5, 6.2), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.2)
    bottom = np.zeros(len(BARS))
    for i, (label, color) in enumerate(SEGMENTS):
        bars = ax.bar(x, shares[:, i], bottom=bottom, width=0.7, color=color, label=label,
                      edgecolor="white", linewidth=1.5)
        for bar, share, base in zip(bars, shares[:, i], bottom):
            if share >= 4:  # label segments big enough to hold text
                ax.text(bar.get_x() + bar.get_width() / 2, base + share / 2, f"{share:.1f}%", ha="center",
                        va="center", fontsize=9, color="white" if i != 2 else common.TEXT)
        bottom += shares[:, i]
    ax.set_ylim(0, 100)
    ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
    ax.set_xticks(x, [label for _, label, _ in BARS], fontsize=10)
    ax.tick_params(axis="x", length=0, pad=8)
    for name, center in GROUPS:  # group label under each pair of bars
        ax.annotate(name, (center, 0), xycoords=("data", "axes fraction"), xytext=(0, -34),
                    textcoords="offset points", ha="center", va="top", fontsize=11, fontweight="bold",
                    color=common.TEXT)
    ax.set_ylabel("Share of questions (%)", labelpad=10)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    fig.suptitle("MedAbstain Perturbed Question Benchmark", fontsize=14, fontweight="bold", color=common.TEXT)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside right center", fontsize=9)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, help="batch-eval summary.json (default: newest for --run)")
    parser.add_argument("--run", default="main-answer-only", help="Run name under paths.EVAL_DIR")
    parser.add_argument("--step", type=int, default=4943, help="Checkpoint step (0 = base model); default: end of epoch 1")
    parser.add_argument("--version", choices=("scaled", "raw"), default="scaled", help="Threshold and confidence")
    parser.add_argument("--output", type=Path, help="PNG path (default: plots/medabstain_bars_step<N>_<version>.png)")
    args = parser.parse_args(argv)
    summary = common.load_summary(args.summary or common.latest_summary(args.run))
    path = common.save(plot(summary, args.step, args.version),
                       f"medabstain_bars_step{args.step:06d}_{args.version}", args.output)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
