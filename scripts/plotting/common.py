"""Shared helpers for plots of the batch evaluation (#26) summary.

Plots read a summary.json written by scripts/evaluate_checkpoints.py and save
PNGs to the repo-level plots/ folder (gitignored) unless told otherwise.
"""
import json
from pathlib import Path

import numpy as np

from src.utils import paths

REPO_ROOT = Path(__file__).resolve().parents[2]
PLOTS_DIR = REPO_ROOT / "plots"

# Benchmarks drawn in a fixed colour order (validated categorical palette, light mode).
DATASETS = (
    ("medmcqa-test", "MedMCQA"),
    ("medqa-test", "MedQA"),
    ("medabstain-NA", "MedAbstain (NA)"),
)
COLORS = ("#257de0", "#f47230", "#00b894")
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def latest_summary(run_name="main-answer-only"):
    """The newest batch-eval summary.json for a run under paths.EVAL_DIR."""
    candidates = sorted((paths.EVAL_DIR / run_name / "batch-eval").glob("*/summary.json"))
    if not candidates:
        raise FileNotFoundError(f"No batch-eval summary for {run_name} under {paths.EVAL_DIR}")
    return candidates[-1]


def load_summary(path):
    summary = json.loads(Path(path).read_text(encoding="utf-8"))
    summary["models"] = sorted(summary["models"], key=lambda m: m["step"])
    return summary


def epoch_tokens(summary):
    """Tokens in one epoch, from a checkpoint's metadata.json, or None if unavailable.

    Reads the run under this machine's paths.CHECKPOINTS_DIR, not the absolute run_dir
    stored in the summary, so a summary copied from another machine still works.
    """
    run_dir = paths.CHECKPOINTS_DIR / summary["config"]["run_name"]
    for metadata in sorted(run_dir.glob("step-*/metadata.json")):
        value = json.loads(metadata.read_text(encoding="utf-8")).get("epoch_tokens")
        if value:
            return value
    return None


def missing_metric(model, tag, metric, keys=("value", "ci_low", "ci_high")):
    """None if the summary has model's metric for split tag with every key, else what is missing."""
    metrics = model.get("metrics", {})
    if tag not in metrics:
        return f"{model['model']} has no {tag} metrics"
    if metric not in metrics[tag]:
        return f"{model['model']} / {tag} has no {metric}"
    absent = [key for key in keys if key not in metrics[tag][metric]]
    return f"{model['model']} / {tag} / {metric} has no {', '.join(absent)}" if absent else None


def series(summary, tag, metric):
    """(tokens, value, ci_low, ci_high) arrays over models in step order; None becomes NaN."""
    def column(key):
        return np.array([np.nan if m["metrics"][tag][metric][key] is None
                         else m["metrics"][tag][metric][key] for m in summary["models"]], dtype=float)
    tokens = np.array([m["tokens_seen"] for m in summary["models"]], dtype=float)
    return tokens, column("value"), column("ci_low"), column("ci_high")


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "lines.linewidth": 2, "legend.frameon": False,
    })
    return plt


def mark_epochs(ax, summary, scale=1e6):
    """Dotted vertical lines at each whole epoch, labelled along the top."""
    per_epoch = epoch_tokens(summary)
    if not per_epoch:
        return
    last = max(m["tokens_seen"] for m in summary["models"])
    epoch = 1
    while epoch * per_epoch <= last * 1.001:
        x = epoch * per_epoch / scale
        ax.axvline(x, color=TEXT_SECONDARY, linestyle=":", linewidth=1, zorder=0)
        ax.annotate(f"epoch {epoch}", (x, 1), xycoords=("data", "axes fraction"), xytext=(3, -3),
                    textcoords="offset points", ha="left", va="top", fontsize=8, color=TEXT_SECONDARY)
        epoch += 1


def save(fig, name, output=None):
    path = Path(output) if output else PLOTS_DIR / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    return path
