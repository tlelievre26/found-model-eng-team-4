import pytest

from scripts.benchmarks.training_throughput import convert_run, steady_rate


def test_steady_rate_skips_warmup():
    # (seconds, step, tokens): the first interval is slow (warm-up), then 100 tokens/s.
    points = [(0.0, 10, 0), (30.0, 20, 1000), (40.0, 30, 2000), (50.0, 40, 3000), (60.0, 50, 4000)]
    r = steady_rate(points, warmup_steps=20)
    assert (r["from_step"], r["to_step"], r["steps"], r["tokens"]) == (20, 50, 30, 3000)
    assert r["tokens_per_sec"] == pytest.approx(100.0)
    assert r["seconds_per_step"] == pytest.approx(1.0)


def test_steady_rate_needs_two_points():
    with pytest.raises(ValueError):
        steady_rate([(0.0, 10, 0), (5.0, 20, 100)], warmup_steps=20)


def test_convert_run():
    metas = [{"step": 20, "epoch": 0.5, "tokens_seen": 7200, "gpu_name": "NVIDIA RTX A6000", "train_hours": 0.001},
             {"step": 10, "epoch": 0.25, "tokens_seen": 3600, "gpu_name": "NVIDIA RTX A6000", "train_hours": 0.0005}]
    rows = convert_run(metas, tokens_per_sec=1.0, usd_per_hour=0.71)
    assert [r["step"] for r in rows] == [10, 20]
    assert rows[0]["train_hours"] == pytest.approx(1.0)
    assert rows[1]["usd"] == pytest.approx(1.42)
    assert convert_run(metas, 2.0, None)[0]["usd"] is None
