
"""Ensure MedAbstain logs aggregate metrics only."""

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

from scripts import evaluate_medabstain as cli


def test_wandb_logs_aggregate_only(monkeypatch, tmp_path):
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

    records = [
        {
            "id": "question-1",
            "probabilities": {"A": 0.8, "B": 0.2},
            "answer": "A",
            "prediction": "A",
        }
    ]

    metrics = {
        "accuracy": 1.0,
        "nll": 0.223,
        "lac_coverage": 0.9,
        "variant": "NA",
        "accuracy_among_answered": None,
    }

    monkeypatch.setattr(
        cli,
        "evaluate_medabstain",
        lambda *args, **kwargs: (metrics, records),
    )

    # Use a temporary output directory.
    monkeypatch.setattr(
        cli.paths, "EVAL_DIR", tmp_path / "eval"
    )

    @contextmanager
    def fake_start_run(name, config, **kwargs):
        calls["config"] = config
        calls["job_type"] = kwargs.get("job_type")
        yield object()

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
        ["evaluate_medabstain.py", "--variant", "NA"],
    )

    cli.main()

    # W&B receives only aggregate numeric metrics.
    assert calls["job_type"] == "eval"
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
