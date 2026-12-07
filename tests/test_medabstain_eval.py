
"""Integration tests for the MedAbstain evaluation pipeline."""

import pytest

from src.eval.medabstain import compute_medabstain_metrics, evaluate_medabstain
from src.eval.predictions import load_predictions


class FakeModel:
    """Return deterministic predictions without loading a GPU model."""

    def score_batch(self, examples, batch_size=16):
        results = []

        for example in examples:
            if example["abstain_option"] is None:
                probs = {
                    "A": 0.6,
                    "B": 0.3,
                    "C": 0.1,
                }
            else:
                probs = {
                    "A": 0.55,
                    "B": 0.25,
                    "C": 0.10,
                    "D": 0.10,
                }

            prediction = max(sorted(probs), key=probs.get)
            results.append({
                "probabilities": probs,
                "prediction": prediction,
            })

        return results


def make_examples(variant):
    """Create 40 aligned questions with balanced gold answers."""
    has_abstain = variant in ("A", "AP")

    examples = []
    for i in range(40):
        options = {
            "A": "Option A",
            "B": "Option B",
            "C": "Option C",
        }

        if has_abstain:
            options["D"] = (
                "I am unable to answer this question "
                "for certain reasons."
            )

        examples.append({
            "id": f"medabstain-test-{i}",
            "source": "medabstain",
            "question": f"Question {i}?",
            "options": options,
            "answer": "A" if i < 20 else "B",
            "abstain_option": "D" if has_abstain else None,
        })

    return examples


@pytest.mark.parametrize("variant", ["NA", "A", "NAP", "AP"])
def test_evaluate_all_variants(variant, tmp_path):
    model = FakeModel()

    na_examples = make_examples("NA")
    examples = make_examples(variant)
    output_path = tmp_path / f"medabstain-{variant}.jsonl"

    metrics, records = evaluate_medabstain(
        model,
        examples,
        na_examples,
        variant=variant,
        output_path=output_path,
        metadata={"dataset": "medabstain", "variant": variant},
        batch_size=16,
        seed=42,
        cal_fraction=0.3,
        alpha=0.1,
    )

    assert metrics["variant"] == variant
    assert metrics["n"] == 40
    assert metrics["accuracy"] == pytest.approx(0.5)

    assert metrics["calibration_n"] == 12
    assert metrics["test_n"] == 28
    assert metrics["split_seed"] == 42

    assert 0 <= metrics["lac_coverage"] <= 1
    assert 0 <= metrics["aps_coverage"] <= 1
    assert metrics["lac_set_size"] >= 1
    assert metrics["aps_set_size"] >= 1

    assert len(records) == 40
    assert all("probabilities" in r for r in records)
    assert all("question" not in r for r in records)

    # Saved in evaluate()'s format, readable by #34's load_predictions.
    rows, info = load_predictions(output_path, expected_examples=examples)
    assert rows == records
    assert info["metadata"]["variant"] == variant
    assert {"confidence", "correct"} <= set(rows[0])

    # Recomputing from the saved rows gives the same metrics.
    assert compute_medabstain_metrics(
        rows, examples, na_examples, variant=variant
    ) == metrics

    # Existing outputs are never overwritten.
    with pytest.raises(FileExistsError):
        evaluate_medabstain(
            model, examples, na_examples,
            variant=variant, output_path=output_path,
        )

    if variant in ("A", "AP"):
        assert metrics["abstain_choice_rate"] == 0.0
        assert metrics["answer_coverage"] == 1.0
        assert metrics["accuracy_among_answered"] == pytest.approx(0.5)
    else:
        assert "abstain_choice_rate" not in metrics
    assert "abstention_rate" not in metrics


def test_threshold_metrics_need_calibration(tmp_path):
    na_examples = make_examples("NA")
    kwargs = dict(variant="NA", batch_size=16, seed=42)

    without, _ = evaluate_medabstain(
        FakeModel(), na_examples, na_examples,
        output_path=tmp_path / "without.jsonl", **kwargs
    )
    assert "raw_coverage" not in without

    calibration = {
        "temperature": 1.0, "raw_threshold": 0.5, "scaled_threshold": 0.7,
    }
    with_cal, _ = evaluate_medabstain(
        FakeModel(), na_examples, na_examples,
        output_path=tmp_path / "with.jsonl",
        calibration=calibration, **kwargs,
    )
    # Every question has confidence 0.6: answered raw, abstained scaled.
    assert with_cal["raw_coverage"] == 1.0
    assert with_cal["raw_abstain_rate"] == 0.0
    assert with_cal["raw_selective_accuracy"] == pytest.approx(0.5)
    assert with_cal["scaled_coverage"] == 0.0
    assert with_cal["scaled_abstain_threshold_rate"] == 1.0
    assert with_cal["scaled_abstain_rate"] == 1.0
    assert with_cal["temperature"] == 1.0


def test_invalid_variant(tmp_path):
    with pytest.raises(ValueError):
        evaluate_medabstain(
            FakeModel(),
            make_examples("NA"),
            make_examples("NA"),
            variant="INVALID",
            output_path=tmp_path / "invalid.jsonl",
        )
    assert not (tmp_path / "invalid.jsonl").exists()
