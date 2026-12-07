"""Synthetic on-disk end-to-end checks; real loaders, evaluator and disabled W&B."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import calibrate as cli
from scripts import plot_selective
from src.data.medqa_datasets import data, PROMPT_VERSION
from src.eval import evaluate
from src.eval.predictions import load_predictions, save_json
from test_eval import _checkpoint_metadata


class FakeWrapper:
    calls = []
    def __init__(self, **kwargs):
        self.calls.append(kwargs)

    def score_batch(self, examples, batch_size):
        return [{"probabilities": {"A": .99, "B": .01}, "prediction": "A"}
                for _ in examples]


def setup_run(monkeypatch, tmp_path, *, checkpoints=True):
    root, model, eval_dir = tmp_path / "data", tmp_path / "model", tmp_path / "eval"
    (root / "splits").mkdir(parents=True)
    (root / "processed").mkdir()
    (model / ".cache/huggingface/download").mkdir(parents=True)
    (model / ".cache/huggingface/download/config.json.metadata").write_text("rev-a\netag\n")
    rows, splits = [], {}
    for split in data.split_names("medmcqa"):
        examples = [{"id": f"{split}-{i}", "source": "medmcqa", "question": "Synthetic question",
                     "options": {"A": "Yes", "B": "No"}, "answer": "A" if i < 7 else "B"}
                    for i in range(10)]
        rows.extend(examples)
        splits[split] = [e["id"] for e in examples]
    files = {"splits/medmcqa.json": json.dumps(splits),
             "splits/stats.json": json.dumps({"config": data.current_config()}),
             "processed/medmcqa.jsonl": "".join(json.dumps(e) + "\n" for e in rows)}
    for name, content in files.items():
        (root / name).write_text(content)
    (root / "manifest.json").write_text(json.dumps({"sha256": {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}}))
    run_dir = tmp_path / "checkpoints" / "main-answer-only"
    if checkpoints:
        for step in (20, 10):
            adapter = run_dir / f"step-{step:06d}"
            adapter.mkdir(parents=True)
            meta = _checkpoint_metadata(step=step, data_manifest_sha256=cli.sha256(root / "manifest.json"))
            (adapter / "metadata.json").write_text(json.dumps(meta))
    FakeWrapper.calls = []
    monkeypatch.setattr(cli, "QwenWrapper", FakeWrapper)
    monkeypatch.setattr(cli.paths, "EVAL_DIR", eval_dir)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    args = SimpleNamespace(data_dir=root, model_path=model, run_dir=run_dir if checkpoints else None,
                           adapter=None, skip_base=False, batch_size=16, n_bins=15,
                           coverage=.8, gpu_hourly_usd=0)
    return args, eval_dir


def test_full_base_and_checkpoints_then_skip(monkeypatch, tmp_path):
    args, eval_dir = setup_run(monkeypatch, tmp_path)
    outputs = cli.run(args)
    assert [p.parent.name for p in outputs] == ["base-model", "step-000010", "step-000020"]
    assert len(FakeWrapper.calls) == 3
    snapshots = [p.read_bytes() for p in outputs]
    for path in outputs:
        result = json.loads(path.read_text())
        assert result["temperature"] > 1
        assert result["calib_metrics"]["scaled"]["ece"] < result["calib_metrics"]["raw"]["ece"]
        assert result["achieved_coverage"] == {"raw": 1., "scaled": 1.}
        assert result["n"] == {"calib": 10, "thresh": 10}
        assert result["data_manifest_sha256"] == cli.sha256(args.data_dir / "manifest.json")
        assert result["git_commit"]
        assert result["prompt_version"] == PROMPT_VERSION
        assert result["batch_size"] == 16
    assert len(list(eval_dir.rglob("*.jsonl"))) == 6
    assert cli.run(args) == outputs
    assert len(FakeWrapper.calls) == 3
    assert [p.read_bytes() for p in outputs] == snapshots


def test_resume_fits_saved_outputs_without_gpu(monkeypatch, tmp_path):
    args, _ = setup_run(monkeypatch, tmp_path, checkpoints=False)
    path, = cli.run(args)
    path.unlink()
    def no_inference(**kwargs):
        raise AssertionError("Complete cached predictions must not trigger inference")
    monkeypatch.setattr(cli, "QwenWrapper", no_inference)
    assert cli.run(args) == [path]
    assert path.is_file()


def test_reject_mismatched_artifact_settings(monkeypatch, tmp_path):
    args, _ = setup_run(monkeypatch, tmp_path, checkpoints=False)
    cli.run(args)
    args.coverage = .9
    with pytest.raises(ValueError, match="incompatible provenance/settings"):
        cli.run(args)


def test_reject_changed_data_before_inference(monkeypatch, tmp_path):
    args, _ = setup_run(monkeypatch, tmp_path)
    (args.data_dir / "processed/medmcqa.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="frozen manifest"):
        cli.run(args)
    assert not FakeWrapper.calls


def test_reject_checkpoint_manifest_mismatch(monkeypatch, tmp_path):
    args, _ = setup_run(monkeypatch, tmp_path)
    args.skip_base = True
    path = args.run_dir / "step-000010/metadata.json"
    metadata = json.loads(path.read_text())
    metadata["data_manifest_sha256"] = "wrong-build"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="training manifest"):
        cli.run(args)


def test_partial_and_stale_prediction_cache_rejected(monkeypatch, tmp_path):
    args, eval_dir = setup_run(monkeypatch, tmp_path, checkpoints=False)
    artifact, = cli.run(args)
    artifact.unlink()
    path = eval_dir / "base-model/medmcqa-calib.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="Incomplete prediction cache"):
        cli.run(args)


def test_plot_demo_uses_hp_dev_and_saved_temperature(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    args, _ = setup_run(monkeypatch, tmp_path, checkpoints=False)
    calibration, = cli.run(args)
    examples = data.load_splits("medmcqa", args.data_dir)["hp_dev"]
    prediction = tmp_path / "hp_dev.jsonl"
    evaluate(FakeWrapper(), examples, output_path=prediction,
             metadata={"dataset": "medmcqa", "split": "hp_dev"})
    out = tmp_path / "demo.png"
    result = plot_selective.main(["--predictions", str(prediction), "--labels", "Synthetic",
                                  "--calibrations", str(calibration), "--output", str(out)])
    assert set(result) == {"Synthetic (raw)", "Synthetic (scaled)"}
    assert result["Synthetic (raw)"]["selective_accuracy"] == pytest.approx(.7)
    assert result["Synthetic (raw)"]["operating_point"]["coverage"] == 1
    assert out.is_file() and out.with_suffix(".json").is_file()
    with pytest.raises(ValueError, match="metadata mismatch"):
        load_predictions(prediction, expected_metadata={"split": "test"})


def test_atomic_json_never_overwrites(tmp_path):
    path = tmp_path / "result.json"
    save_json(path, {"original": True})
    with pytest.raises(FileExistsError):
        save_json(path, {"original": False})
    assert json.loads(path.read_text()) == {"original": True}
    assert not list(tmp_path.glob(".pending-*"))
