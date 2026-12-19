"""Offline tests of scripts/check_outputs.py against a synthetic shared directory."""
import json

import pytest

from scripts import check_outputs as co
from src.utils import paths


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """An empty shared directory; every path the checks read points into it."""
    for name in ("DATA_DIR", "CHECKPOINTS_DIR", "EVAL_DIR", "BENCHMARKS_DIR"):
        monkeypatch.setattr(paths, name, tmp_path / name.lower().removesuffix("_dir"))
    monkeypatch.setattr(paths, "MEDABSTAIN_DIR", tmp_path / "data" / "medabstain")
    monkeypatch.setattr(paths, "SHARED_DIR", tmp_path)
    return tmp_path


def touch(path, text="{}"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def make_main_run(n_checkpoints, metadata=None):
    run_name, run_dir, _ = co.main_run()
    for f in ("config.json", "evals.jsonl", "DONE", "train_loss.csv"):
        touch(run_dir / f)
    for i in range(1, n_checkpoints + 1):
        step = run_dir / f"step-{i:06d}"
        touch(step / "adapter_model.safetensors", "")
        touch(step / "adapter_config.json")
        touch(step / "metadata.json", json.dumps(metadata or {k: 1 for k in co.COMPUTE_KEYS}))
    return run_name, run_dir


def test_empty_shared_directory_misses_every_item(shared, capsys):
    results = co.check_outputs()
    assert [name for name, _ in co.CHECKS] == list(results)
    assert all(results.values()), {k: v for k, v in results.items() if not v}
    assert co.main([]) == 1
    assert "9 of 9 items missing" in capsys.readouterr().out


def test_main_run_counts_checkpoints_and_compute_records(shared):
    _, _, expected = co.main_run()
    make_main_run(expected)
    assert co.check_main_run() == []
    (co.main_run()[1] / "train_loss.csv").unlink()
    assert any("train_loss.csv" in p and "--export-loss" in p for p in co.check_main_run())
    make_main_run(expected + 1, metadata={"step": 1})          # one too many, and records missing
    problems = co.check_main_run()
    assert any(f"expected {expected}" in p for p in problems)
    assert any("has no tokens_seen" in p and "gpu_hours" in p for p in problems)


def test_calibration_needs_every_model(shared):
    run_name, run_dir = make_main_run(2)
    problems = co.check_calibration()
    assert any(p.endswith("base-model/calibration.json") for p in problems)
    assert any("step-000002/calibration.json" in p for p in problems)
    assert any(f"{run_name}/step-000001/medmcqa-thresh.jsonl.meta.json" in p for p in problems)


def test_heldout_and_targets(shared):
    from src.eval.batch import SPLITS, TARGETS, split_tag
    run_name, run_dir = make_main_run(2)
    folder = paths.EVAL_DIR / run_name / "batch-eval" / "20260101T000000Z"
    touch(folder / "summary.json", json.dumps({"models": [{"step": 0}, {"step": 1}]}))  # step 2 missing
    touch(folder / "summary.csv", "")
    for scored in (paths.EVAL_DIR / "base-model", paths.EVAL_DIR / run_name / "step-000001",
                   paths.EVAL_DIR / run_name / "step-000002"):
        for dataset, split in SPLITS:
            for path in co.predictions(scored, split_tag(dataset, split)):
                touch(path)
    assert co.check_heldout() == [f"{folder / 'summary.json'} has no results for steps [2]"]
    touch(folder / "targets.csv", "target,split\n" + "".join(f"{t['name']},x\n" for t in TARGETS[1:]))
    assert co.check_targets() == [f"{folder / 'targets.csv'} has no row for {TARGETS[0]['name']}"]
    touch(folder / "targets.csv", "target,split\n" + "".join(f"{t['name']},x\n" for t in TARGETS))
    assert co.check_targets() == []


def test_benchmarks_need_an_l4_result_and_the_full_serving_run(shared):
    touch(paths.BENCHMARKS_DIR / "training-throughput-A6000-1" / "result.json")
    assert co.check_l4_training()                                   # an A6000 result does not count
    touch(paths.BENCHMARKS_DIR / "training-throughput-L4-1" / "result.json")
    assert co.check_l4_training() == []
    touch(paths.BENCHMARKS_DIR / "serving-L4-1" / "result.json", json.dumps({"workload_kind": "smoke"}))
    assert "smoke run(s) only" in co.check_l4_serving()[0]
    touch(paths.BENCHMARKS_DIR / "serving-L4-2" / "result.json", json.dumps({"workload_kind": "acceptance"}))
    assert co.check_l4_serving() == []


def test_canary_result(shared):
    assert co.check_canary()
    touch(paths.EVAL_DIR / co.CANARY_RUN / "canary" / "result.json")
    assert co.check_canary() == []


def test_malformed_output_is_reported_not_raised(shared):
    run_name, _, _ = co.main_run()
    touch(paths.EVAL_DIR / run_name / "batch-eval" / "x" / "summary.json", "not json")
    problems = co.check_outputs()["Held-out evaluation"]
    assert problems and problems[0].startswith("could not check: JSONDecodeError")
