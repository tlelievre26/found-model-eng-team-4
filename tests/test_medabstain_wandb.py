
"""Ensure MedAbstain logs aggregate metrics only."""

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from scripts import evaluate_medabstain as cli
from src.eval import evaluate


CHECKPOINT = {"run_name": "main-answer-only", "step": 620,
              "tokens_seen": 1483886, "gpu_hours": 0.41}


@pytest.mark.parametrize("checkpoint", [False, True])
def test_wandb_logs_aggregate_only(monkeypatch, tmp_path, checkpoint):
    calls = {}

    # Fake dataset: no real MedAbstain files required.
    examples = [
        {
            "id": "question-1",
            "question": "PRIVATE QUESTION TEXT",
            "options": {"A": "Yes", "B": "No"},
            "answer": "A",
            "abstain_option": None,
        }
    ]

    monkeypatch.setattr(
        cli,
        "load_medabstain",
        lambda *args, **kwargs: examples,
    )

    # Prevent loading the actual Qwen model.
    monkeypatch.setattr(
        cli,
        "QwenWrapper",
        lambda **kwargs: SimpleNamespace(
            calibration=None, calibration_path=None
        ),
    )

    class FakeScorer:
        def score_batch(self, examples, batch_size=16):
            return [{"probabilities": {"A": 0.8, "B": 0.2}, "prediction": "A"}
                    for _ in examples]

    metrics = {
        "accuracy": 1.0,
        "nll": 0.223,
        "lac_coverage": 0.9,
        "variant": "NA",
        "accuracy_among_answered": None,
    }

    def fake_evaluate_medabstain(model, examples, na_examples, *,
                                 output_path, metadata, **kwargs):
        # Write per-question outputs exactly as the real path does.
        evaluate(FakeScorer(), examples, output_path=output_path,
                 metadata=metadata)
        return metrics, []

    monkeypatch.setattr(
        cli, "evaluate_medabstain", fake_evaluate_medabstain
    )

    # Use a temporary output directory.
    monkeypatch.setattr(
        cli.paths, "EVAL_DIR", tmp_path / "eval"
    )

    # No real data or checkpoint files: stub their provenance.
    monkeypatch.setattr(
        cli, "data_provenance",
        lambda data_dir, variant: {"medabstain_provenance_sha256": "abc"},
    )
    monkeypatch.setattr(
        cli, "checkpoint_info", lambda adapter, revision: CHECKPOINT
    )
    adapter = tmp_path / "main-answer-only" / "step-000620"

    @contextmanager
    def fake_start_run(name, config, **kwargs):
        calls["config"] = config
        calls["job_type"] = kwargs.get("job_type")
        calls["gpu_hourly_usd"] = kwargs.get("gpu_hourly_usd")
        calls["name"] = name
        yield SimpleNamespace(run=SimpleNamespace(summary={}))

    def fake_log_eval(logged_metrics, **kwargs):
        calls["metrics"] = logged_metrics
        calls["log_kwargs"] = kwargs

    monkeypatch.setattr(
        cli.wl, "start_run", fake_start_run
    )
    monkeypatch.setattr(
        cli.wl, "log_eval", fake_log_eval
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_medabstain.py", "--variant", "NA", "--gpu-hourly-usd", "0"]
        + (["--adapter", str(adapter)] if checkpoint else []),
    )

    cli.main()

    # W&B receives only aggregate numeric metrics, at the model's compute.
    assert calls["job_type"] == "eval"
    assert calls["gpu_hourly_usd"] == 0
    if checkpoint:
        assert calls["log_kwargs"] == {"step": 620, "tokens_seen": 1483886}
        assert "-main-answer-only-step000620-" in calls["name"]
    else:
        assert calls["log_kwargs"] == {"step": 0, "tokens_seen": 0}
        assert "-base-" in calls["name"]
    assert calls["metrics"] == {
        "accuracy": 1.0,
        "nll": 0.223,
        "lac_coverage": 0.9,
    }

    # No question-level data is sent to W&B.
    sent = json.dumps({
        "config": calls["config"],
        "metrics": calls["metrics"],
    })

    assert "PRIVATE QUESTION TEXT" not in sent
    assert "question-1" not in sent
    assert "probabilities" not in sent

    # Predictions are saved locally, separately.
    files = list((tmp_path / "eval").glob("*.jsonl"))
    assert len(files) == 1

    saved = json.loads(files[0].read_text().strip())
    assert saved["id"] == "question-1"
    assert saved["probabilities"]["A"] == 0.8

    # The evaluate() sidecar records the model and data identity.
    sidecar = files[0].with_suffix(".jsonl.meta.json")
    metadata = json.loads(sidecar.read_text())["metadata"]
    assert metadata["variant"] == "NA"
    assert metadata["prompt_version"]
    assert "git_commit" in metadata
