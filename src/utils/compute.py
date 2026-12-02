
"""Training token and GPU cost estimates."""

import ast
from pathlib import Path


def _load_default_gpu_price() -> float:
    """Read the GPU price without importing training dependencies."""
    path = Path(__file__).with_name("wandb_logging.py")
    tree = ast.parse(path.read_text())

    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name)
                and target.id == "DEFAULT_GPU_HOURLY_USD"
                for target in node.targets
            ):
                return float(ast.literal_eval(node.value))

    raise RuntimeError("GPU hourly price constant not found")


DEFAULT_GPU_HOURLY_USD = _load_default_gpu_price()


def tokens_to_cost(
    tokens: int,
    tokens_per_sec: float,
    gpu_hourly_usd: float = DEFAULT_GPU_HOURLY_USD,
) -> dict:
    """Estimate single-GPU training hours and dollars."""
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


def count_tokens(examples, tokenizer, format_example):
    """Count non-padding tokens using the shared training formatter.

    format_example should produce the exact tokenizable training input.
    """
    total = 0
    count = 0

    for example in examples:
        formatted = format_example(example)
        if isinstance(formatted, str):
            encoded = tokenizer(
                formatted,
                padding=False,
                truncation=False,
            )
        else:
            # Chat-message representation used by a chat template.
            encoded = tokenizer.apply_chat_template(
                formatted,
                tokenize=True,
                add_generation_prompt=False,
            )

        if isinstance(encoded, dict):
            if "attention_mask" in encoded:
                n = sum(encoded["attention_mask"])
            else:
                n = len(encoded["input_ids"])
        else:
            n = len(encoded)

        total += n
        count += 1

    return {
        "total_tokens": total,
        "mean_tokens": total / count if count else 0.0,
        "num_examples": count,
    }
