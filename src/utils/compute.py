
"""Token-based GPU-hour and cost estimates, for training and evaluation.

Pair a token count with a throughput measured the same way: training `tokens_seen` with training tokens/s
(scripts/benchmarks/training_throughput.py), or an evaluation set's padded tokens
(QwenWrapper.count_tokens at batch 16) with the serving benchmark's batch_16.padded_tokens_per_second.
"""

from src.utils.wandb_logging import DEFAULT_GPU_HOURLY_USD


def tokens_to_cost(
    tokens: int,
    tokens_per_sec: float,
    gpu_hourly_usd: float = DEFAULT_GPU_HOURLY_USD,
) -> dict:
    """Estimate single-GPU hours and dollars for `tokens` processed at `tokens_per_sec`."""
    if tokens < 0 or tokens_per_sec <= 0 or gpu_hourly_usd < 0:
        raise ValueError("Invalid tokens, throughput, or GPU price")

    hours = tokens / tokens_per_sec / 3600
    return {"gpu_hours": hours, "usd": hours * gpu_hourly_usd}


def cost_to_tokens(
    gpu_hours: float | None = None,
    usd: float | None = None,
    *,
    tokens_per_sec: float,
    gpu_hourly_usd: float = DEFAULT_GPU_HOURLY_USD,
) -> int:
    """Estimate the maximum whole tokens within a compute budget."""
    if (gpu_hours is None) == (usd is None):
        raise ValueError("Provide exactly one of gpu_hours or usd")
    if tokens_per_sec <= 0 or gpu_hourly_usd <= 0:
        raise ValueError("Throughput and GPU price must be positive")
    if gpu_hours is not None and gpu_hours < 0:
        raise ValueError("GPU-hours must be nonnegative")
    if usd is not None and usd < 0:
        raise ValueError("USD must be nonnegative")

    hours = gpu_hours if gpu_hours is not None else usd / gpu_hourly_usd
    return int(hours * 3600 * tokens_per_sec)
