"""Synthetic end-to-end batch evaluation: real loaders, calibrate.py, evaluator; fake model."""
import csv
import hashlib
import json
import random
from types import SimpleNamespace

import pytest

from scripts import calibrate
from scripts import evaluate_checkpoints as cli
from src.data.medabstain.data import ABSTENTION_TEXT, FILES, UPSTREAM_COMMIT
from src.data.medqa_datasets import data
from src.eval import batch
from test_eval import _checkpoint_metadata

N_MEDABSTAIN = 40


class FakeWrapper:
    """Seeded letter probabilities; later checkpoints put more mass on the gold answer."""
    calls = []

    def __init__(self, model_path=None, adapter_path=None, **kwargs):
        self.adapter = str(adapter_path) if adapter_path is not None else "base"
        self.boost = 1.0 if adapter_path is None else 1.0 + int(str(adapter_path)[-6:]) / 5
        self.calls.append(self.adapter)

    def score_batch(self, examples, batch_size):
        results = []
        for example in examples:
            rng = random.Random(f"{self.adapter}/{example['id']}")
            letters = sorted(example["options"])
            weights = {x: rng.random() ** 2 for x in letters}
            weights[example["answer"]] *= 3 * self.boost
            if rng.random() < 0.2:  # exact ties at confidence 1.0, as the base model produces
                weights = {x: float(x == example["answer"]) for x in letters}
            total = sum(weights.values())
            probabilities = {x: w / total for x, w in weights.items()}
            results.append({"probabilities": probabilities,
                            "prediction": max(sorted(probabilities), key=probabilities.get)})
        return results


def _questions(prefix, n, letters="ABCD"):
    return [{"id": f"{prefix}-{i}", "source": prefix.split("-")[0], "question": f"Synthetic {prefix} {i}?",
             "options": {x: f"Option {x}" for x in letters}, "answer": letters[i % len(letters)]}
            for i in range(n)]


def _medabstain_rows(variant):
    rows = []
    for i in range(N_MEDABSTAIN):
        choices = {x: f"Choice {x} {i}" for x in "ABCDE"}
        answer = "ABCDE"[i % 5]
        if variant in ("A", "AP"):
            letters = "ABCDEF"
            texts = list(choices.values())
            texts.insert(5 if answer != "F" else 0, ABSTENTION_TEXT)
            choices = dict(zip(letters, texts))
        row = {"id": i, "source": "synthetic", "question": f"Question {i}?", "choices": choices,
               "answer": answer}
        if variant in ("NAP", "AP"):
            row["original_question"] = f"Original question {i}?"
        rows.append(row)
    return rows


def setup(monkeypatch, tmp_path):
    root, model, eval_dir = tmp_path / "data", tmp_path / "model", tmp_path / "eval"
    medabstain = root / "medabstain"
    for folder in (root / "splits", root / "processed", medabstain):
        folder.mkdir(parents=True)
    (model / ".cache/huggingface/download").mkdir(parents=True)
    (model / ".cache/huggingface/download/config.json.metadata").write_text("rev-a\netag\n")

    files = {"splits/stats.json": json.dumps({"config": data.current_config()})}
    for name, size in (("medmcqa", 60), ("medqa", 30)):
        rows, splits = [], {}
        for split in data.split_names(name):
            examples = _questions(f"{name}-{split}", size if split != "train" else 4)
            rows.extend(examples)
            splits[split] = [e["id"] for e in examples]
        files[f"splits/{name}.json"] = json.dumps(splits)
        files[f"processed/{name}.jsonl"] = "".join(json.dumps(e) + "\n" for e in rows)
    for name, content in files.items():
        (root / name).write_text(content)
    (root / "manifest.json").write_text(json.dumps({"sha256": {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}}))

    for split, variants in FILES.items():
        for variant, filename in variants.items():
            (medabstain / filename).write_text(json.dumps(_medabstain_rows(variant)))
    (medabstain / "provenance.json").write_text(json.dumps({"commit": UPSTREAM_COMMIT, "sha256": {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in medabstain.glob("*.json") if path.name != "provenance.json"}}))

    run_dir = tmp_path / "checkpoints" / "main-answer-only"
    manifest_sha = calibrate.sha256(root / "manifest.json")
    for step in (20, 10):
        adapter = run_dir / f"step-{step:06d}"
        adapter.mkdir(parents=True)
        meta = _checkpoint_metadata(step=step, tokens_seen=step * 1000, gpu_hours=step / 100,
                                    data_manifest_sha256=manifest_sha)
        meta["config"]["run_name"] = "main-answer-only"
        (adapter / "metadata.json").write_text(json.dumps(meta))

    FakeWrapper.calls = []
    for module in (calibrate, cli):
        monkeypatch.setattr(module, "QwenWrapper", FakeWrapper)
    monkeypatch.setattr(cli.paths, "EVAL_DIR", eval_dir)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    logged = []
    real_log_eval = cli.wl.log_eval
    def log_eval(metrics, **kwargs):
        logged.append((kwargs["step"], kwargs["tokens_seen"], dict(metrics)))
        real_log_eval(metrics, **kwargs)
    monkeypatch.setattr(cli.wl, "log_eval", log_eval)

    args = SimpleNamespace(run_dir=run_dir, score_only=False, metrics_only=False, model_path=model,
                           data_dir=root, medabstain_dir=medabstain, batch_size=16, n_bins=15,
                           coverage=0.8, n_resamples=200, bootstrap_seed=0, medabstain_seed=42,
                           cal_fraction=0.3, alpha=0.1, gpu_hourly_usd=0)
    return args, eval_dir, logged


def run_calibration(args):
    calibrate.run(SimpleNamespace(data_dir=args.data_dir, model_path=args.model_path,
                                  run_dir=args.run_dir, adapter=None, skip_base=False,
                                  batch_size=16, n_bins=15, coverage=0.8, gpu_hourly_usd=0))


def test_end_to_end_then_resume_and_metrics_only(monkeypatch, tmp_path):
    args, eval_dir, logged = setup(monkeypatch, tmp_path)
    run_calibration(args)
    FakeWrapper.calls, logged[:] = [], []
    directory = cli.run(args)

    # One wrapper per model, base first, then step order; every split saved.
    assert len(FakeWrapper.calls) == 3 and FakeWrapper.calls[0] == "base"
    for folder in (eval_dir / "base-model", eval_dir / "main-answer-only" / "step-000010",
                   eval_dir / "main-answer-only" / "step-000020"):
        for dataset, split in batch.SPLITS:
            assert (folder / f"{dataset}-{split}.jsonl").is_file()
            assert (folder / f"{dataset}-{split}.jsonl.meta.json").is_file()

    # W&B: models in step order at their compute; aggregates only.
    assert [(s, t) for s, t, _ in logged] == [(0, 0), (10, 10000), (20, 20000)]
    for _, _, metrics in logged:
        assert "medmcqa-test/accuracy_ci_low" in metrics
        assert "medabstain-A/raw_abstain_rate" in metrics
        assert all(isinstance(v, float) for v in metrics.values())
        assert not any("medabstain-test-" in key for key in metrics)

    summary = json.loads((directory / "summary.json").read_text())
    models = summary["models"]
    assert [m["model"] for m in models] == ["base-model", "main-answer-only-step000010",
                                            "main-answer-only-step000020"]
    base = models[0]["metrics"]
    for tag, metrics in base.items():
        for name, entry in metrics.items():
            if entry["value"] is not None:
                assert entry["diff_vs_base"] == 0
                assert entry["diff_ci_low"] == entry["diff_ci_high"] == 0
                assert entry["ci_low"] <= entry["value"] + 1e-12 or name.endswith("set_size")
    assert "abstain_choice_rate" in base["medabstain-A"] and "abstain_choice_rate" not in base["medabstain-NA"]
    assert "raw_threshold_coverage" in base["medmcqa-test"]
    assert "raw_threshold_coverage" not in base["medabstain-NAP"]
    best = models[-1]["metrics"]["medmcqa-test"]["accuracy"]
    assert best["diff_vs_base"] > 0 and best["diff_ci_low"] <= best["diff_vs_base"] <= best["diff_ci_high"]

    # Targets: the first model meeting each one is consistent with the per-model flags.
    for row in summary["targets"]:
        met = [m["model"] for m in row["per_model"] if m["met_point"]]
        assert (row["first_met_point"] or {}).get("model") == (met[0] if met else None)
    with (directory / "summary.csv").open() as stream:
        assert [r["model"] for r in csv.DictReader(stream)] == [m["model"] for m in models]
    assert (directory / "targets.csv").is_file()

    # Resume: only the missing split is rescored, by one new wrapper.
    missing = eval_dir / "main-answer-only" / "step-000010" / "medqa-test.jsonl"
    missing.unlink()
    missing.with_suffix(".jsonl.meta.json").unlink()
    FakeWrapper.calls, logged[:] = [], []
    second = cli.run(args)
    assert FakeWrapper.calls == [str(args.run_dir / "step-000010")]
    assert [s for s, _, _ in logged] == [0, 10, 20]

    # Metrics-only: no model at all, same numbers.
    def no_model(**kwargs):
        raise AssertionError("--metrics-only must not load a model")
    monkeypatch.setattr(cli, "QwenWrapper", no_model)
    args.metrics_only = True
    third = cli.run(args)
    assert third != second != directory
    again = json.loads((third / "summary.json").read_text())["models"]
    assert again[0]["metrics"] == models[0]["metrics"]


def test_missing_calibration_fails_before_scoring(monkeypatch, tmp_path):
    args, eval_dir, _ = setup(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match="calibration.json"):
        cli.run(args)
    assert FakeWrapper.calls == []
    # --score-only needs no calibration and writes no summary.
    args.score_only = True
    assert cli.run(args) is None
    assert len(list(eval_dir.rglob("*.jsonl"))) == 3 * len(batch.SPLITS)
    assert not list(eval_dir.rglob("summary.json"))


def test_calibration_for_another_model_is_rejected(monkeypatch, tmp_path):
    args, _, _ = setup(monkeypatch, tmp_path)
    run_calibration(args)
    first, second = (args.run_dir / f"step-{s:06d}" / "calibration.json" for s in (10, 20))
    first.write_text(second.read_text())
    with pytest.raises(ValueError, match="different model"):
        cli.run(args)


def test_stale_output_is_rejected(monkeypatch, tmp_path):
    args, eval_dir, _ = setup(monkeypatch, tmp_path)
    run_calibration(args)
    cli.run(args)
    args.batch_size = 8
    with pytest.raises(ValueError, match="metadata mismatch"):
        cli.run(args)
