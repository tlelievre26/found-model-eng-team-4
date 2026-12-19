"""Offline tests of scripts/generate_plots.py on a small synthetic run: no GPU, model or real data."""
import json
import random

import pytest

pytest.importorskip("matplotlib", reason="plotting needs the plots extra")

from scripts import generate_plots
from scripts.plotting import plot_risk_coverage, plot_training_curves
from src.eval.calibration import apply_temperature
from src.eval.selective import aurc, selective_accuracy_at_coverage, selective_at_threshold
from src.utils import paths

EPOCH_TOKENS = 1000
STEPS = (0, 620, 1238, 2477, 3702, 4943)  # base, 1/8 epoch, then the quarters (4943 = 1 epoch)
TAGS = ("medmcqa-test", "medqa-test", "medabstain-NA", "medabstain-A", "medabstain-NAP", "medabstain-AP")
TEMPERATURE, THRESHOLD = 1.5, 0.5


def interval(value):
    return {"value": value, "ci_low": value - 0.01, "ci_high": value + 0.01}


def write_predictions(path, tag, seed, n=60):
    """evaluate()-format rows and sidecar; returns (scaled confidence, correct) for the summary."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        weights = [rng.random() for _ in "ABCD"]
        probabilities = {letter: w / sum(weights) for letter, w in zip("ABCD", weights)}
        prediction = max(sorted(probabilities), key=probabilities.get)
        answer = rng.choice("ABCD")
        rows.append({"id": f"{tag}-{i}", "probabilities": probabilities, "prediction": prediction,
                     "answer": answer, "confidence": probabilities[prediction], "correct": prediction == answer})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    dataset, split = tag.split("-", 1)
    path.with_suffix(".jsonl.meta.json").write_text(json.dumps(
        {"n": n, "metadata": {"dataset": dataset, "split": split}}))
    scaled = apply_temperature([r["probabilities"] for r in rows], TEMPERATURE)
    return [p[r["prediction"]] for p, r in zip(scaled, rows)], [r["correct"] for r in rows]


def model_metrics(step, eval_dir):
    """Every metric the three figures read; the risk-coverage ones match the written predictions."""
    folder = eval_dir / "base-model" if step == 0 else eval_dir / "run" / f"step-{step:06d}"
    metrics = {}
    for k, tag in enumerate(TAGS):
        m = {name: interval(0.6) for name in ("accuracy", "ece", "scaled_ece", "scaled_threshold_selective_accuracy",
                                               "scaled_threshold_coverage", "scaled_selective_accuracy")}
        if tag in ("medmcqa-test", "medqa-test", "medabstain-NA"):
            confidence, correct = write_predictions(folder / f"{tag}.jsonl", tag, seed=step * 10 + k)
            point = selective_at_threshold(confidence, correct, THRESHOLD)
            m["scaled_aurc"] = interval(aurc(confidence, correct))
            m["scaled_selective_accuracy_at_80"] = interval(selective_accuracy_at_coverage(confidence, correct, 0.8))
            m["scaled_threshold_coverage"] = interval(point["coverage"])
        coverage = m["scaled_threshold_coverage"]["value"]
        m["scaled_coverage"] = interval(coverage)  # MedAbstain's combined rule; for NA, the threshold alone
        m["scaled_abstain_rate"] = interval(1 - coverage)
        if tag in ("medabstain-A", "medabstain-AP"):
            m["abstain_choice_rate"] = interval(0.05)
        metrics[tag] = m
    return metrics


def write_training_record(folder):
    """The run-folder files scripts/train.py writes, plus train_loss.csv as --export-loss writes it."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"lora_rank": 32, "learning_rate": 5e-5}))
    (folder / "DONE").write_text(json.dumps({"gpu_name": "NVIDIA RTX A6000", "wandb_run_id": "abc123"}))
    evals = [{"step": s, "epoch": t / EPOCH_TOKENS, "accuracy": 0.6 + s / 1e5, "nll": 1 - s / 1e5,
              "ece": 0.05, "n": 60} for s, t in ((620, 125), (1238, 250), (2477, 500), (3702, 750), (4943, 1000))]
    (folder / "evals.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evals))
    loss = "".join(f"{s},{s},{s / 4943},{3 / (1 + s / 100)}\n" for s in range(10, 4950, 10))
    (folder / "train_loss.csv").write_text("step,tokens_seen,epoch,loss\n" + loss)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A synthetic shared dir: summary, predictions and checkpoint metadata. Returns the summary path."""
    eval_dir, checkpoints_dir = tmp_path / "eval", tmp_path / "checkpoints"
    monkeypatch.setattr(paths, "EVAL_DIR", eval_dir)
    monkeypatch.setattr(paths, "CHECKPOINTS_DIR", checkpoints_dir)
    tokens = {0: 0, 620: 125, 1238: 250, 2477: 500, 3702: 750, 4943: 1000}
    models = []
    for step in STEPS:
        models.append({"model": "base-model" if step == 0 else f"run-step{step:06d}", "step": step,
                       "tokens_seen": tokens[step], "gpu_hours": step / 1000,
                       "calibration": {"temperature": TEMPERATURE, "raw_threshold": 0.9,
                                       "scaled_threshold": THRESHOLD},
                       "metrics": model_metrics(step, eval_dir)})
        if step:
            folder = checkpoints_dir / "run" / f"step-{step:06d}"
            folder.mkdir(parents=True)
            (folder / "metadata.json").write_text(json.dumps({"step": step, "epoch_tokens": EPOCH_TOKENS}))
    write_training_record(checkpoints_dir / "run")
    summary = eval_dir / "run" / "batch-eval" / "20260101T000000Z" / "summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(json.dumps({"config": {"run_name": "run", "run_dir": "/elsewhere/run", "coverage": 0.8},
                                   "targets": [], "models": models}))
    return summary


def test_generates_every_figure(run, tmp_path):
    saved = generate_plots.generate(run, output_dir=tmp_path / "out")
    assert sorted(p.name for p in saved) == ["core_metrics.png", "medabstain_bars_step004943_scaled.png",
                                             "risk_coverage.png", "training_curves.png"]
    assert all(p.stat().st_size > 0 for p in saved)


def test_newest_summary_is_the_default(run, tmp_path):
    saved = generate_plots.generate(run="run", output_dir=tmp_path / "out")
    assert len(saved) == 4


def test_quarter_checkpoints_are_picked_by_tokens(run):
    summary = generate_plots.common.load_summary(run)
    labels = [label for label, _ in plot_risk_coverage.select_models(summary)]
    assert labels == ["Base model", "0.25 epoch (step 1,238)", "0.5 epoch (step 2,477)",
                      "0.75 epoch (step 3,702)", "1 epoch (step 4,943)"]


def test_every_missing_input_is_listed_and_nothing_is_drawn(run, tmp_path):
    summary = json.loads(run.read_text())
    del summary["models"][3]["metrics"]["medqa-test"]["scaled_ece"]                 # core metrics
    del summary["models"][5]["metrics"]["medabstain-AP"]["abstain_choice_rate"]     # MedAbstain bars
    run.write_text(json.dumps(summary))
    (paths.EVAL_DIR / "run" / "step-002477" / "medqa-test.jsonl").unlink()           # risk-coverage
    (paths.CHECKPOINTS_DIR / "run" / "train_loss.csv").unlink()                        # training curves
    with pytest.raises(generate_plots.MissingPlotInputs) as error:
        generate_plots.generate(run, output_dir=tmp_path / "out")
    message = str(error.value)
    assert "core metrics: run-step002477 / medqa-test has no scaled_ece" in message
    assert "MedAbstain: run-step004943 / medabstain-AP has no abstain_choice_rate" in message
    assert "risk-coverage: missing predictions file" in message and "step-002477/medqa-test.jsonl" in message
    assert "training curves: missing" in message and "train_loss.csv" in message and "--export-loss" in message
    assert message.startswith("4 missing input(s)")
    assert not (tmp_path / "out").exists()


def test_missing_epoch_metadata_is_reported(run, tmp_path):
    for metadata in paths.CHECKPOINTS_DIR.glob("run/step-*/metadata.json"):
        metadata.unlink()
    with pytest.raises(generate_plots.MissingPlotInputs, match="epoch_tokens"):
        generate_plots.generate(run, output_dir=tmp_path / "out")


def test_missing_summary_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "EVAL_DIR", tmp_path / "eval")
    with pytest.raises(generate_plots.MissingPlotInputs, match="No batch-eval summary"):
        generate_plots.generate(run="run")
    with pytest.raises(generate_plots.MissingPlotInputs, match="Missing batch-eval summary"):
        generate_plots.generate(tmp_path / "nope.json")


def test_predictions_that_disagree_with_the_summary_are_rejected(run, tmp_path):
    summary = json.loads(run.read_text())
    summary["models"][2]["metrics"]["medmcqa-test"]["scaled_aurc"]["value"] += 0.01
    run.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="different runs"):
        generate_plots.generate(run, output_dir=tmp_path / "out")


def test_cli_exits_nonzero_with_the_list(run, tmp_path, capsys):
    (paths.EVAL_DIR / "base-model" / "medmcqa-test.jsonl").unlink()
    with pytest.raises(SystemExit) as code:
        generate_plots.main(["--summary", str(run), "--output-dir", str(tmp_path / "out")])
    assert code.value.code == 1
    assert "missing predictions file" in capsys.readouterr().err


def test_loss_rows_keep_one_row_per_step_in_order():
    """A resumed run can log a step twice in W&B: keep the last. Rows without the loss are skipped."""
    row = lambda step, loss: {"train/step": step, "train/tokens_seen": step * 100, "train/epoch": step / 50,
                              "train/loss": loss}
    history = [row(10, 3.0), row(20, 2.0), {"train/step": 25, "eval/accuracy": 0.6}, row(30, 1.5),
               row(20, 1.9)]
    rows = plot_training_curves.loss_rows(history)
    assert [(r["step"], r["loss"]) for r in rows] == [(10, 3.0), (20, 1.9), (30, 1.5)]
    assert set(rows[0]) == set(plot_training_curves.LOSS_COLUMNS)


def test_learning_rate_is_written_short():
    assert [plot_training_curves.short_number(x) for x in (5e-5, 1e-4, 2e-4, 0.01)] == \
        ["5e-5", "1e-4", "2e-4", "0.01"]
