"""CPU tests of workload selection, synchronized timing and benchmark handoff."""

from argparse import Namespace
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark_serving as bench


class FakeCuda:
    def __init__(self):
        self.events = []
        self.allocated = self.reserved = 0

    def synchronize(self):
        self.events.append("sync")

    def empty_cache(self):
        self.events.append("empty_cache")

    def reset_peak_memory_stats(self):
        self.events.append("reset")
        self.allocated, self.reserved = 2 * bench.GIB, 3 * bench.GIB

    def max_memory_allocated(self):
        return self.allocated

    def max_memory_reserved(self):
        return self.reserved

    def is_available(self):
        return True

    def device_count(self):
        return 1

    def get_device_name(self):
        return "NVIDIA L4"

    def is_bf16_supported(self):
        return True


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now


class Scorer:
    def __init__(self, cuda, clock):
        self.cuda, self.clock, self.calls = cuda, clock, []

    def score_batch(self, rows, batch_size):
        self.calls.append((batch_size, [row["id"] for row in rows]))
        self.clock.now += len(rows) * (0.125 if batch_size == 1 else 0.03125)
        self.cuda.allocated = max(self.cuda.allocated, (2 if batch_size == 1 else 4) * bench.GIB)
        self.cuda.reserved = max(self.cuda.reserved, (3 if batch_size == 1 else 5) * bench.GIB)
        return [{"probabilities": {"A": 0.8, "B": 0.2}, "prediction": "A", "abstain": False}
                for _ in rows]

    def count_tokens(self, rows, batch_size):
        # 10 tokens per question; batching pads to 12 per question.
        self.calls.append(("count", batch_size))
        return {"n": len(rows), "batch_size": batch_size, "prompt_tokens": 10 * len(rows),
                "padded_tokens": (10 if batch_size == 1 else 12) * len(rows)}


def test_fixed_workload_uses_string_ids_without_mutating_loader_order():
    rows = [{"id": value} for value in ("q-2", "q-1", "q-10")]
    assert [row["id"] for row in bench.select_workload(rows, 2)] == ["q-1", "q-10"]
    assert rows[0]["id"] == "q-2"
    with pytest.raises(ValueError, match="unique"):
        bench.select_workload([{"id": "x"}, {"id": "x"}], 1)
    with pytest.raises(ValueError, match="Requested"):
        bench.select_workload(rows, 4)


@pytest.mark.parametrize("n", [0, -1, True, 1.5])
def test_invalid_workload_size(n):
    with pytest.raises(ValueError):
        bench.select_workload([{"id": "q"}], n)


def test_percentiles_and_normalized_cost():
    assert bench.percentile([40, 10, 30, 20], .5) == 25
    assert bench.percentile([40, 10, 30, 20], .95) == pytest.approx(38.5)
    assert bench.percentile([12], .95) == 12
    assert bench.cost_per_1000(360, 1000, .71) == pytest.approx(.071)
    assert bench.cost_per_1000(36, 100, .71) == pytest.approx(.071)


@pytest.mark.parametrize("seconds,n,hourly", [(0, 1000, .71), (1, 0, .71), (float("nan"), 1000, .71),
                                            (10, 1000, -1), (10, 1000, float("inf"))])
def test_invalid_cost_inputs(seconds, n, hourly):
    with pytest.raises(ValueError):
        bench.cost_per_1000(seconds, n, hourly)


def test_timing_synchronizes_before_both_clock_reads():
    cuda = FakeCuda()
    def clock():
        cuda.events.append("clock")
        return len(cuda.events)
    bench.timed_call(lambda: cuda.events.append("score"), cuda, clock)
    assert cuda.events == ["sync", "clock", "score", "sync", "clock"]


def test_warmup_load_time_cost_and_batch_memory_are_separate():
    cuda, clock = FakeCuda(), Clock()
    scorer = Scorer(cuda, clock)
    def factory():
        clock.now += 7
        cuda.allocated, cuda.reserved = 6 * bench.GIB, 7 * bench.GIB
        return scorer
    # 19 questions exercises a partial final bulk batch and warm-up larger than the workload.
    rows = [{"id": str(i)} for i in range(19)]
    result = bench.measure_serving(factory, rows, cuda, .71, clock)
    assert result["cold_start"]["seconds"] == 7
    assert result["batch_1"]["seconds"] == 19 * .125
    assert result["batch_1"]["latency_p50_ms"] == 125
    assert result["batch_1"]["latency_p95_ms"] == 125
    assert result["batch_16"]["questions_per_second"] == 32
    assert result["batch_16"]["cost_per_1000_usd"] == pytest.approx(1000 / 32 / 3600 * .71)
    assert result["batch_1"]["prompt_tokens"] == result["batch_1"]["padded_tokens"] == 190
    assert result["batch_1"]["tokens_per_second"] == result["batch_1"]["padded_tokens_per_second"] == 80
    assert (result["batch_16"]["prompt_tokens"], result["batch_16"]["padded_tokens"]) == (190, 228)
    assert result["batch_16"]["tokens_per_second"] == 320
    assert result["batch_16"]["padded_tokens_per_second"] == 384
    # Token counting happens once per batch size, before any warm-up or timed scoring.
    assert scorer.calls[:2] == [("count", 1), ("count", 16)]
    scorer.calls = scorer.calls[2:]
    assert result["batch_1"]["peak_allocated_gib"] == 2
    assert result["batch_16"]["peak_allocated_gib"] == 4
    assert result["peak_memory"]["peak_allocated_gib"] == 6
    assert scorer.calls[0][0] == 1 and len(scorer.calls[0][1]) == 20
    assert scorer.calls[-2][0] == 16 and len(scorer.calls[-2][1]) == 20
    assert scorer.calls[-1] == (16, [row["id"] for row in rows])
    assert cuda.events.count("reset") == 3


def test_raw_or_incomplete_scoring_is_rejected():
    class Raw:
        def score_batch(self, rows, batch_size):
            return [{} for _ in rows]
    with pytest.raises(RuntimeError, match="abstain"):
        bench.score_checked(Raw(), [{"id": "q"}], 1)
    class Short:
        def score_batch(self, rows, batch_size):
            return []
    with pytest.raises(RuntimeError, match="number"):
        bench.score_checked(Short(), [{"id": "q"}], 1)


@pytest.mark.parametrize("counts", [
    {"n": 2, "batch_size": 16, "prompt_tokens": 20, "padded_tokens": 24},   # wrong workload size
    {"n": 1, "batch_size": 1, "prompt_tokens": 20, "padded_tokens": 24},    # wrong batch size
    {"n": 1, "batch_size": 16, "prompt_tokens": 0, "padded_tokens": 0},     # empty
    {"n": 1, "batch_size": 16, "prompt_tokens": 24, "padded_tokens": 20},   # fewer padded than prompt
])
def test_inconsistent_token_counts_are_rejected(counts):
    class Counter:
        def count_tokens(self, rows, batch_size):
            return counts
    with pytest.raises(RuntimeError):
        bench.count_tokens_checked(Counter(), [{"id": "q"}], 16)


def test_current_wrapper_without_calibration_loader_is_rejected():
    class RawWrapper:
        def __init__(self, model_path=None, adapter_path=None):
            pass
    with pytest.raises(RuntimeError, match="#23"):
        bench.require_calibration_api(RawWrapper)


@pytest.fixture
def handoff(tmp_path):
    adapter, model, data = [tmp_path / name for name in ("adapter", "model", "data")]
    for folder in (adapter, model, data):
        folder.mkdir()
    (data / "manifest.json").write_text('{"config": "frozen"}')
    (adapter / "adapter_config.json").write_text('{"peft_type": "LORA"}')
    (adapter / "adapter_model.safetensors").write_bytes(b"test adapter")
    (adapter / "calibration.json").write_text('{"temperature": 1.5}')
    (adapter / "metadata.json").write_text(json.dumps({
        "step": 10, "prompt_version": "test-prompt", "model_revision": "revision-a",
        "data_manifest_sha256": bench.sha256(data / "manifest.json"),
    }))
    revision = model / ".cache/huggingface/download/config.json.metadata"
    revision.parent.mkdir(parents=True)
    revision.write_text("revision-a\netag\n0")
    cuda, clock = FakeCuda(), Clock()
    constructed, runs, split_calls = [], [], []
    class Wrapper(Scorer):
        def __init__(self, model_path, adapter_path, calibration_path):
            constructed.append((model_path, adapter_path, calibration_path))
            clock.now += 3
            super().__init__(cuda, clock)
    @contextmanager
    def start(name, config, **kwargs):
        run = SimpleNamespace(id="test-run", log=lambda metrics: runs.append(metrics), summary={})
        runs.append({"name": name, "config": config, **kwargs})
        yield SimpleNamespace(run=run)
    def splits(name, data_dir):
        split_calls.append((name, data_dir))
        return {"train": [{"id": "train-do-not-use"}], "test": [
            {"id": "q-2", "question": "private question", "answer": "B"},
            {"id": "q-1", "question": "private question", "answer": "A"},
        ]}
    paths = SimpleNamespace(MODELS_DIR=model.parent, DATA_DIR=data, BENCHMARKS_DIR=tmp_path / "benchmarks")
    wl = SimpleNamespace(start_run=start, DEFAULT_GPU_HOURLY_USD=.71, _git_commit=lambda: "abc",
                         _git_dirty=lambda: False)
    torch = SimpleNamespace(cuda=cuda, __version__="test", version=SimpleNamespace(cuda="test"))
    args = Namespace(adapter=adapter, calibration_path=None, model_path=model, n=2,
                     output=tmp_path / "result.json")
    return SimpleNamespace(args=args, cuda=cuda, clock=clock, constructed=constructed, runs=runs,
                           split_calls_loader=splits,
                           split_calls=split_calls, paths=paths, wl=wl, wrapper=Wrapper, torch=torch)


def run_handoff(h):
    return bench.run_benchmark(h.args, torch=h.torch, wrapper_class=h.wrapper,
                               load_splits=h.split_calls_loader, wl=h.wl, paths=h.paths,
                               prompt_version="test-prompt", clock=h.clock)


def test_checkpoint_calibration_test_split_logging_and_json_handoff(handoff, monkeypatch):
    h = handoff
    monkeypatch.setenv("WANDB_MODE", "disabled")
    result = run_handoff(h)
    assert h.constructed == [(h.args.model_path, h.args.adapter, h.args.adapter / "calibration.json")]
    assert h.split_calls == [("medmcqa", h.paths.DATA_DIR)]
    assert h.runs[0]["job_type"] == "serving"
    assert h.runs[0]["tags"] == ["L4", "serving", "smoke"]
    assert result["workload_kind"] == "smoke" and result["wandb_run_id"] == "test-run"
    assert json.loads(h.args.output.read_text()) == result
    assert "private question" not in h.args.output.read_text()
    assert "prediction" not in h.args.output.read_text()
    assert "serving/batch_16/questions_per_second" in h.runs[1]
    assert "serving/batch_16/padded_tokens_per_second" in h.runs[1]
    assert "padded_tokens_per_second" in result["token_scope"]
    with pytest.raises(FileExistsError):
        run_handoff(h)
    assert len(h.constructed) == 1


def test_full_workload_gets_acceptance_tag_and_fixed_id_hash(handoff):
    import hashlib
    h = handoff
    h.args.n = 1000
    rows = [{"id": f"q-{i:04d}"} for i in range(1100)]
    h.split_calls_loader = lambda *a, **k: {"test": list(reversed(rows))}
    result = run_handoff(h)
    expected = hashlib.sha256(json.dumps([r["id"] for r in rows[:1000]], separators=(",", ":")).encode()).hexdigest()
    assert result["config"]["workload_ids_sha256"] == expected
    assert result["workload_kind"] == "acceptance"
    assert result["batch_1"]["n"] == result["batch_16"]["n"] == 1000
    assert h.runs[0]["tags"][-1] == "acceptance"


@pytest.mark.parametrize("problem", ["missing_calibration", "wrong_manifest", "wrong_prompt", "wrong_revision",
                                     "wrong_gpu", "multiple_gpus", "missing_weights"])
def test_invalid_handoff_fails_before_model_load(handoff, problem):
    h = handoff
    h.split_calls_loader = lambda *a, **k: pytest.fail("Data should not be loaded")
    if problem == "missing_calibration":
        (h.args.adapter / "calibration.json").unlink()
    elif problem == "wrong_manifest":
        (h.paths.DATA_DIR / "manifest.json").write_text('{"changed": true}')
    elif problem in ("wrong_prompt", "wrong_revision"):
        path = h.args.adapter / "metadata.json"
        value = json.loads(path.read_text())
        value["prompt_version" if problem == "wrong_prompt" else "model_revision"] = "different"
        path.write_text(json.dumps(value))
    elif problem == "wrong_gpu":
        h.cuda.get_device_name = lambda: "NVIDIA RTX A6000"
    elif problem == "multiple_gpus":
        h.cuda.device_count = lambda: 2
    else:
        (h.args.adapter / "adapter_model.safetensors").unlink()
    with pytest.raises((OSError, ValueError, RuntimeError)):
        run_handoff(h)
    assert not h.constructed and not h.args.output.exists()


def test_result_file_is_never_overwritten(tmp_path):
    path = tmp_path / "result.json"
    bench.save_result(path, {"first": True})
    with pytest.raises(FileExistsError):
        bench.save_result(path, {"second": True})
    assert json.loads(path.read_text()) == {"first": True}


def test_shared_logger_with_wandb_disabled(monkeypatch):
    pytest.importorskip("torch", reason="shared W&B helper imports torch")
    pytest.importorskip("wandb", reason="W&B is not installed")
    from src.utils import wandb_logging as wl
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(wl.torch.cuda, "is_available", lambda: False)
    result = {phase: {"seconds": 1.0} for phase in ("cold_start", "batch_1", "batch_16", "peak_memory")}
    with wl.start_run("serving-disabled-test", {}, job_type="serving", tags=["L4", "serving"]) as logger:
        bench.log_result(logger, result)
        assert logger.run.summary["serving/batch_1/seconds"] == 1.0
