"""Hand-worked selective metrics, boundary ties and plotting contracts."""
import itertools

import pytest

from src.eval.selective import (risk_coverage_curve, selective_accuracy_at_coverage,
                                aurc, selective_at_threshold, plot_risk_coverage)


def test_perfect_ranking():
    coverages, risks = risk_coverage_curve([.9, .8, .7, .6], [True, True, False, False])
    assert coverages == [.25, .5, .75, 1]
    assert risks == pytest.approx([0, 0, 1/3, .5])
    assert selective_accuracy_at_coverage([.9, .8, .7, .6], [1, 1, 0, 0], .5) == 1


def test_constant_confidence():
    confidence, correct = [.999] * 4, [1, 0, 1, 0]
    assert risk_coverage_curve(confidence, correct) == ([1.], [.5])
    for coverage in (.01, .2, .8, 1):
        assert selective_accuracy_at_coverage(confidence, correct, coverage) == .5
    assert aurc(confidence, correct) == .5


def test_aurc_hand_calculation():
    # Risks at 1/3, 2/3, 1: 0, 1/2, 1/3. Mean = 5/18.
    assert aurc([.9, .8, .7], [1, 0, 1]) == pytest.approx(5/18)
    # First two tied: expected risks 1/2, 1/2, then 1/3. Mean = 4/9.
    assert aurc([.9, .9, .7], [1, 0, 1]) == pytest.approx(4/9)


def test_interpolate_expected_counts_in_tie():
    confidence, correct = [.9, .8, .8, .8, .1], [1, 1, 0, 0, 0]
    # Answer 2: one certain correct, one random from a 1/3-correct group.
    assert selective_accuracy_at_coverage(confidence, correct, .4) == pytest.approx(2/3)
    assert selective_accuracy_at_coverage(confidence, correct, .8) == .5


def test_ties_permutation_invariant():
    rows = [(.9, 1), (.9, 0), (.8, 1), (.7, 0)]
    expected = None
    for permutation in itertools.permutations(rows):
        confidence, correct = zip(*permutation)
        result = (risk_coverage_curve(confidence, correct),
                  selective_accuracy_at_coverage(confidence, correct),
                  aurc(confidence, correct), selective_at_threshold(confidence, correct, .9))
        if expected is None:
            expected = result
        assert result == expected


def test_fixed_threshold_is_not_forced_coverage():
    confidence, correct = [.9, .9, .6, .2, .1], [1, 0, 1, 0, 0]
    assert selective_at_threshold(confidence, correct, .9) == {"coverage": .4, "selective_accuracy": .5}
    assert selective_at_threshold(confidence, correct, 1) == {"coverage": 0, "selective_accuracy": None}


@pytest.mark.parametrize("confidence,correct", [([], []), ([.5], []), ([float("nan")], [1]),
    ([1.01], [1]), ([.5], [2])])
def test_invalid_inputs(confidence, correct):
    for fn in (risk_coverage_curve, selective_accuracy_at_coverage, aurc):
        with pytest.raises(ValueError):
            fn(confidence, correct)


def test_plot_line_is_reference_and_marker_is_actual_coverage(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib.axes import Axes
    lines, markers = [], []
    original_line, original_scatter = Axes.axvline, Axes.scatter
    def axvline(self, x=0, *args, **kwargs):
        lines.append(x)
        return original_line(self, x, *args, **kwargs)
    def scatter(self, x, y, *args, **kwargs):
        if kwargs.get("marker") == "o":
            markers.append((x, y))
        return original_scatter(self, x, y, *args, **kwargs)
    monkeypatch.setattr(Axes, "axvline", axvline)
    monkeypatch.setattr(Axes, "scatter", scatter)
    path = plot_risk_coverage({"Example": {"confidences": [.9, .9, .6, .2, .1],
                              "correct": [1, 0, 1, 0, 0], "threshold": .9}}, tmp_path / "plot.png")
    assert lines == [.8]
    assert markers == [(.4, .5)]
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
