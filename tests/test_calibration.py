"""Calibration and wrapper regressions using synthetic data and CPU models."""
import json
import math

import pytest

from src.eval.calibration import apply_temperature, coverage_threshold, fit_temperature, load_calibration
from src.eval.metrics import compute_metrics
from src.eval import evaluate
from src.models.qwen import QwenWrapper
from test_qwen import Model, Tokenizer, example


def test_calibrated_temperature_is_one():
    probabilities = [{"A": .7, "B": .3}] * 100
    assert fit_temperature(probabilities, ["A"] * 70 + ["B"] * 30) == pytest.approx(1, abs=1e-6)


def test_overconfidence_temperature_and_ece():
    probabilities = [{"A": .99, "B": .01}] * 100
    answers = ["A"] * 70 + ["B"] * 30
    temperature = fit_temperature(probabilities, answers)
    assert temperature > 1
    assert temperature == pytest.approx(math.log(99) / math.log(7/3))
    before = compute_metrics(probabilities, answers)
    after = compute_metrics(apply_temperature(probabilities, temperature), answers)
    assert after["ece"] < before["ece"]
    assert after["nll"] < before["nll"]
    assert after["accuracy"] == before["accuracy"]


@pytest.mark.parametrize("temperature", [.001, .1, 1, 3, 1000])
def test_scaling_preserves_predictions_options_and_input(temperature):
    probabilities = [{"A": .8, "B": .1, "C": .1},
                     {"A": 0., "B": .1, "C": .2, "D": .3, "E": .4, "F": 0.},
                     {"A": .5, "B": .5}]
    snapshot = json.dumps(probabilities)
    scaled = apply_temperature(probabilities, temperature)
    for raw, result in zip(probabilities, scaled):
        assert max(sorted(raw), key=raw.get) == max(sorted(result), key=result.get)
        assert set(raw) == set(result)
        assert sum(result.values()) == pytest.approx(1)
    assert json.dumps(probabilities) == snapshot


def test_single_distribution_and_uninformative_fit():
    assert apply_temperature({"A": .5, "B": .5}, 3) == {"A": .5, "B": .5}
    assert fit_temperature([{"A": .5, "B": .5}], ["B"]) == 1


def test_distinct_and_tied_coverage():
    confidence = [.1, .2, .3, .4, .5]
    threshold = coverage_threshold(confidence)
    assert sum(c >= threshold for c in confidence) / len(confidence) == .8
    tied = [.9] * 5
    assert sum(c >= coverage_threshold(tied) for c in tied) / len(tied) == 1
    assert coverage_threshold([.1, .2, .3], .5) == .2
    assert coverage_threshold(confidence, 1) == .1


@pytest.mark.parametrize("temperature", [0, -1, float("inf"), float("nan"), True])
def test_invalid_temperature(temperature):
    with pytest.raises(ValueError):
        apply_temperature({"A": .8, "B": .2}, temperature)


@pytest.mark.parametrize("coverage", [0, -1, 1.1, float("nan"), True])
def test_invalid_coverage(coverage):
    with pytest.raises(ValueError):
        coverage_threshold([.5], coverage)


def artifact(tmp_path, **updates):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"temperature": 3., "raw_threshold": .9,
                                "scaled_threshold": .8, **updates}))
    return path


def test_wrapper_raw_output_and_evaluation_unchanged(tmp_path):
    kwargs = {"prompt_fn": lambda ex: [{"role": "user", "content": ex["question"]}]}
    raw = QwenWrapper(model=Model(), tokenizer=Tokenizer(), **kwargs)
    calibrated = QwenWrapper(model=Model(), tokenizer=Tokenizer(),
                              calibration_path=artifact(tmp_path), **kwargs)
    examples = [{**example(n, str(n)), "id": str(n), "answer": "A"} for n in (4, 6)]
    for before, after in zip(raw.score_batch(examples), calibrated.score_batch(examples)):
        assert before == {k: after[k] for k in before}
        assert set(after) == {"probabilities", "prediction", "scaled_probabilities", "scaled_confidence", "abstain"}
        assert after["scaled_confidence"] == after["scaled_probabilities"][after["prediction"]]
        assert after["abstain"] == (after["scaled_confidence"] < .8)
    raw_path, scaled_path = tmp_path / "raw.jsonl", tmp_path / "scaled.jsonl"
    assert evaluate(raw, examples, output_path=raw_path) == evaluate(calibrated, examples, output_path=scaled_path)
    assert raw_path.read_bytes() == scaled_path.read_bytes()


def test_wrapper_inclusive_threshold_and_early_validation(tmp_path):
    w = QwenWrapper(model=Model(), tokenizer=Tokenizer(), calibration_path=artifact(tmp_path, scaled_threshold=0))
    assert w.score(example())["abstain"] is False
    path = artifact(tmp_path, temperature=-1)
    with pytest.raises(ValueError, match="temperature"):
        QwenWrapper(model_path="missing", calibration_path=path)


def test_adapter_autoload_real_peft(tmp_path):
    import torch
    peft = pytest.importorskip("peft")
    from test_qwen_peft import tiny_model
    torch.manual_seed(42)
    trained = peft.get_peft_model(tiny_model(), peft.LoraConfig(r=2, lora_alpha=4,
        target_modules=["q_proj"], task_type="CAUSAL_LM"))
    trained.save_pretrained(tmp_path)
    artifact(tmp_path)
    w = QwenWrapper(model=tiny_model(), tokenizer=Tokenizer(), adapter_path=tmp_path)
    assert w.calibration["temperature"] == 3
    assert isinstance(w.score(example())["abstain"], bool)


@pytest.mark.parametrize("updates", [{"temperature": "3"}, {"raw_threshold": 1.1},
                                     {"scaled_threshold": None}, {"temperature": True}])
def test_invalid_artifact(tmp_path, updates):
    with pytest.raises(ValueError):
        load_calibration(artifact(tmp_path, **updates))
