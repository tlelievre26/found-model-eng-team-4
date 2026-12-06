"""Tie-aware selective-prediction metrics from saved per-question outputs."""
import math
from itertools import groupby
from pathlib import Path


def _groups(confidences, correct):
    confidences, correct = list(confidences), list(correct)
    if not confidences or len(confidences) != len(correct):
        raise ValueError("Require equal nonempty confidences and correctness flags")
    if any(not math.isfinite(c) or not 0 <= c <= 1 for c in confidences):
        raise ValueError("Confidences must be finite and in [0, 1]")
    if any(flag not in (True, False, 0, 1) for flag in correct):
        raise ValueError("Correctness flags must be boolean or 0/1")
    ordered = sorted(zip(confidences, correct), key=lambda x: x[0], reverse=True)
    groups = []
    for confidence, rows in groupby(ordered, key=lambda x: x[0]):
        flags = [flag for _, flag in rows]
        groups.append((confidence, len(flags), sum(not flag for flag in flags)))
    return groups, len(confidences)


def risk_coverage_curve(confidences, correct):
    """Return achievable positive coverage/risk points at whole tie groups.

    Zero coverage has undefined risk and is omitted. In particular, a constant
    confidence yields one point (1, error_rate), not an input-order-dependent curve.
    """
    groups, n = _groups(confidences, correct)
    coverages, risks = [], []
    count = errors = 0
    for _, size, wrong in groups:
        count += size
        errors += wrong
        coverages.append(count / n)
        risks.append(errors / count)
    return coverages, risks


def selective_accuracy_at_coverage(confidences, correct, coverage=0.8):
    """Accuracy at exact coverage, using expected counts within a tied group.

    If a tie straddles the requested coverage, select its members uniformly at
    random. Interpolate the number of errors, not the endpoint risk values.
    This is a comparison metric, not a deployable deterministic threshold.
    """
    groups, n = _groups(confidences, correct)
    if isinstance(coverage, bool) or not math.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError("Coverage must be in (0, 1]")
    target = coverage * n
    count = errors = 0
    for _, size, wrong in groups:
        if target <= count + size:
            expected_errors = errors + (target - count) * wrong / size
            return 1 - expected_errors / target
        count += size
        errors += wrong
    raise AssertionError("Coverage exceeds the number of examples")


def aurc(confidences, correct):
    """Mean expected risk at coverages k/n, k=1..n (right-endpoint area).

    Within a tie, use expected errors under uniform random tie breaking. This
    preserves the usual discrete AURC for distinct confidences and makes AURC
    permutation-invariant. Constant confidence gives AURC = overall error rate.
    """
    groups, n = _groups(confidences, correct)
    count = errors = 0
    risks = []
    for _, size, wrong in groups:
        rate = wrong / size
        risks.extend((errors + offset * rate) / (count + offset)
                     for offset in range(1, size + 1))
        count += size
        errors += wrong
    return math.fsum(risks) / n


def selective_at_threshold(confidences, correct, threshold):
    """Actual operating point when accepting confidence >= a fixed threshold.

    Return None for accuracy if no questions are accepted; accuracy is undefined
    in that case, not zero. Ties at the threshold are all accepted.
    """
    groups, n = _groups(confidences, correct)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and in [0, 1]")
    accepted = [(size, wrong) for confidence, size, wrong in groups if confidence >= threshold]
    count = sum(size for size, _ in accepted)
    errors = sum(wrong for _, wrong in accepted)
    return {"coverage": count / n,
            "selective_accuracy": 1 - errors / count if count else None}


def plot_risk_coverage(models, output_path, *, coverage=0.8):
    """Save a PNG for {name: {confidences, correct, threshold (optional)}}.

    Circles show thresholds selected on thresh and applied to this plot's split.
    The dashed line is only the common comparison coverage, never a fitted cutoff.
    Lines show expected-risk interpolation within ties; dots are attainable whole-
    group operating points. matplotlib is imported only by this plotting helper.
    """
    if not models or not math.isfinite(coverage) or not 0 < coverage <= 1:
        raise ValueError("Require models and comparison coverage in (0, 1]")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    try:
        for name, model in models.items():
            groups, n = _groups(model["confidences"], model["correct"])
            xs, ys, endpoints_x, endpoints_y = [], [], [], []
            count = errors = 0
            for _, size, wrong in groups:
                for offset in range(1, size + 1):
                    xs.append((count + offset) / n)
                    ys.append((errors + offset * wrong / size) / (count + offset))
                count += size
                errors += wrong
                endpoints_x.append(count / n)
                endpoints_y.append(errors / count)
            # Extend the first group's constant expected risk to zero for display.
            line, = ax.plot([0] + xs, [ys[0]] + ys, label=name)
            ax.scatter(endpoints_x, endpoints_y, color=line.get_color(), s=8)
            if model.get("threshold") is not None:
                point = selective_at_threshold(model["confidences"], model["correct"], model["threshold"])
                if point["selective_accuracy"] is not None:
                    ax.scatter(point["coverage"], 1 - point["selective_accuracy"],
                               color=line.get_color(), marker="o", s=65, edgecolors="black", zorder=4)
        ax.axvline(coverage, color="gray", linestyle="--", label=f"{coverage:.0%} comparison coverage")
        ax.set(xlabel="Coverage", ylabel="Risk (1 - selective accuracy)", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize="small")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="png", dpi=180)
    finally:
        plt.close(fig)
    return path
