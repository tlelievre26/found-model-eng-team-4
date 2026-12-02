
import pytest

from src.utils.compute import (
    tokens_to_cost,
    cost_to_tokens,
    count_tokens,
)


def test_tokens_to_cost():
    result = tokens_to_cost(360_000, 100)
    assert result["gpu_hours"] == pytest.approx(1.0)
    assert result["usd"] == pytest.approx(0.71)


def test_round_trip():
    tokens = 1_000_000
    cost = tokens_to_cost(tokens, 500)

    assert cost_to_tokens(
        gpu_hours=cost["gpu_hours"], tokens_per_sec=500
    ) == pytest.approx(tokens, abs=1)

    assert cost_to_tokens(
        usd=cost["usd"], tokens_per_sec=500
    ) == pytest.approx(tokens, abs=1)


def test_invalid_input():
    with pytest.raises(ValueError):
        tokens_to_cost(100, 0)

    with pytest.raises(ValueError):
        cost_to_tokens(tokens_per_sec=500)


def test_count_tokens():
    class FakeTokenizer:
        def __call__(self, text, **kwargs):
            words = text.split()
            return {
                "input_ids": list(range(len(words))),
                "attention_mask": [1] * len(words),
            }

    examples = [{"text": "one two three"}, {"text": "four five"}]

    result = count_tokens(
        examples,
        FakeTokenizer(),
        format_example=lambda x: x["text"],
    )

    assert result["total_tokens"] == 5
    assert result["mean_tokens"] == 2.5
    assert result["num_examples"] == 2
