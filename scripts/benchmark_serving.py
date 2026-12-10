"""Measure calibrated Qwen serving latency, throughput, memory and cost on one L4."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WARMUP_QUESTIONS = 20
BULK_BATCH_SIZE = 16
GIB = 1024**3


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value:
        raise ValueError(f"Expected a nonempty JSON object: {path}")
    return value


def select_workload(rows, n: int) -> list:
    """Use the first n test questions by string id, independent of loader order."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if len(rows) < n:
        raise ValueError(f"Requested {n} questions, but the test split has {len(rows)}")
    ids = [row["id"] for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("The test split must contain unique, nonempty string ids")
    return sorted(rows, key=lambda row: row["id"])[:n]


def percentile(values, q: float) -> float:
    """Linear interpolation at (n - 1) * q, matching NumPy's default percentile."""
    if not values or not 0 <= q <= 1:
        raise ValueError("A percentile needs samples and q between 0 and 1")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def cost_per_1000(seconds: float, n: int, hourly_usd: float) -> float:
    if n < 1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Elapsed time and question count must be positive")
    if not math.isfinite(hourly_usd) or hourly_usd < 0:
        raise ValueError("Hourly cost must be finite and nonnegative")
    return seconds * (1000 / n) / 3600 * hourly_usd


def require_calibration_api(wrapper_class) -> None:
    """Require the shared calibration loader from #23, rather than timing raw scores."""
    if "calibration_path" not in inspect.signature(wrapper_class).parameters:
        raise RuntimeError(
            "QwenWrapper does not yet accept calibration_path. Install the #23 wrapper changes "
            "before running this benchmark; uncalibrated scoring is not a serving result."
        )


def validate_artifacts(adapter: Path, calibration: Path) -> dict:
    """Check local inputs before allocating GPU memory."""
    config = read_object(adapter / "adapter_config.json")
    if config.get("peft_type") != "LORA":
        raise ValueError("--adapter must point to a saved LoRA adapter")
    if not any((adapter / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        raise FileNotFoundError(f"No adapter weights found in {adapter}")
    metadata = read_object(adapter / "metadata.json")
    read_object(calibration)  # QwenWrapper owns the calibration schema and its validation.
    return metadata


def peak_memory(cuda) -> dict:
    return {"peak_allocated_gib": cuda.max_memory_allocated() / GIB,
            "peak_reserved_gib": cuda.max_memory_reserved() / GIB}


def timed_call(call, cuda, clock):
    # Synchronize on both sides so asynchronous GPU work is included in elapsed time.
    cuda.synchronize()
    start = clock()
    value = call()
    cuda.synchronize()
    seconds = clock() - start
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("The timer returned a nonpositive or nonfinite duration")
    return value, seconds


def score_checked(wrapper, rows, batch_size):
    output = wrapper.score_batch(rows, batch_size=batch_size)
    if len(output) != len(rows):
        raise RuntimeError("QwenWrapper returned the wrong number of results")
    if any(not isinstance(row.get("abstain"), bool) for row in output):
        raise RuntimeError("Calibrated scoring must return the boolean 'abstain' flag from #23")
    return output


def count_tokens_checked(wrapper, rows, batch_size):
    """Prompt and padded token counts of the workload, batched as score_batch batches it."""
    counts = wrapper.count_tokens(rows, batch_size=batch_size)
    if counts.get("n") != len(rows) or counts.get("batch_size") != batch_size:
        raise RuntimeError("QwenWrapper counted tokens for the wrong workload")
    if not 0 < counts["prompt_tokens"] <= counts["padded_tokens"]:
        raise RuntimeError("Token counts must be positive, with padded tokens at least the prompt tokens")
    return counts


def measure_serving(factory, examples, cuda, hourly_usd: float, clock=time.perf_counter) -> dict:
    """Time the full scoring path, including tokenization, transfers and calibration."""
    if not examples:
        raise ValueError("The serving workload is empty")
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    wrapper, load_seconds = timed_call(factory, cuda, clock)
    result = {"cold_start": {"seconds": load_seconds, **peak_memory(cuda)}}
    # Count on the CPU before any measurement, so counting adds nothing to timings or scoring peaks.
    tokens = {size: count_tokens_checked(wrapper, examples, size) for size in (1, BULK_BATCH_SIZE)}
    # Reuse the fixed workload for warm-up; none of these calls enter the latency samples.
    warmup = [examples[i % len(examples)] for i in range(WARMUP_QUESTIONS)]
    phases = {}
    for batch_size in (1, BULK_BATCH_SIZE):
        cuda.empty_cache()
        score_checked(wrapper, warmup, batch_size)
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        if batch_size == 1:
            latencies = []
            for example in examples:
                _, elapsed = timed_call(lambda: score_checked(wrapper, [example], 1), cuda, clock)
                latencies.append(elapsed)
            seconds = sum(latencies)
            latency = {"latency_p50_ms": percentile(latencies, 0.50) * 1000,
                       "latency_p95_ms": percentile(latencies, 0.95) * 1000}
        else:
            _, seconds = timed_call(lambda: score_checked(wrapper, examples, batch_size), cuda, clock)
            latency = {}
        phases[f"batch_{batch_size}"] = {
            "batch_size": batch_size, "n": len(examples), "warmup_questions": WARMUP_QUESTIONS,
            "seconds": seconds, "questions_per_second": len(examples) / seconds,
            "cost_per_1000_usd": cost_per_1000(seconds, len(examples), hourly_usd),
            "prompt_tokens": tokens[batch_size]["prompt_tokens"],
            "padded_tokens": tokens[batch_size]["padded_tokens"],
            "tokens_per_second": tokens[batch_size]["prompt_tokens"] / seconds,
            "padded_tokens_per_second": tokens[batch_size]["padded_tokens"] / seconds,
            **latency, **peak_memory(cuda),
        }
    result.update(phases)
    result["peak_memory"] = {
        key: max(result[phase][key] for phase in ("cold_start", "batch_1", "batch_16"))
        for key in ("peak_allocated_gib", "peak_reserved_gib")
    }
    return result


def log_result(logger, result: dict) -> None:
    """Write aggregate benchmark metrics without questions, answers or predictions."""
    metrics = {f"serving/{phase}/{key}": value
               for phase in ("cold_start", "batch_1", "batch_16", "peak_memory")
               for key, value in result[phase].items() if isinstance(value, (int, float))}
    logger.run.log(metrics)
    logger.run.summary.update(metrics)


def save_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


def run_benchmark(args, *, torch, wrapper_class, load_splits, wl, paths,
                  prompt_version, clock=time.perf_counter):
    """Load one checkpoint, run both batch sizes and save the aggregate result."""
    require_calibration_api(wrapper_class)
    adapter = args.adapter.expanduser().resolve()
    calibration = (args.calibration_path or adapter / "calibration.json").expanduser().resolve()
    metadata = validate_artifacts(adapter, calibration)
    model_path = (args.model_path or paths.MODELS_DIR / "Qwen3-4B-Instruct-2507").expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local base model directory missing: {model_path}")
    manifest_path = paths.DATA_DIR / "manifest.json"
    manifest_sha = sha256(manifest_path)
    trained_manifest = metadata.get("data_manifest_sha256")
    if trained_manifest and trained_manifest != manifest_sha:
        raise ValueError("The data manifest differs from the checkpoint's training manifest")
    if metadata.get("prompt_version") != prompt_version:
        raise ValueError("The checkpoint's prompt version differs from the current shared prompt")
    revision_file = model_path / ".cache/huggingface/download/config.json.metadata"
    revision = revision_file.read_text().split()[0] if revision_file.is_file() else None
    if revision and metadata.get("model_revision") and revision != metadata["model_revision"]:
        raise ValueError("The local base model revision differs from the checkpoint's model revision")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU for this benchmark")
    gpu = torch.cuda.get_device_name()
    if "L4" not in gpu.split():
        raise RuntimeError(f"This benchmark requires an NVIDIA L4, found {gpu!r}")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The shared NF4/bf16 model requires bf16 support")
    examples = select_workload(load_splits("medmcqa", data_dir=paths.DATA_DIR)["test"], args.n)
    ids_sha = hashlib.sha256(json.dumps([e["id"] for e in examples], separators=(",", ":")).encode()).hexdigest()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or paths.BENCHMARKS_DIR / f"serving-L4-{stamp}" / "result.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    config = {
        "dataset": "medmcqa", "split": "test", "n": args.n,
        "workload": "first n by sorted string id", "workload_ids_sha256": ids_sha,
        "batch_sizes": [1, BULK_BATCH_SIZE], "warmup_questions_per_batch_size": WARMUP_QUESTIONS,
        "model_path": str(model_path), "model_revision": revision,
        "adapter_path": str(adapter), "checkpoint_step": metadata.get("step"),
        "checkpoint_metadata_sha256": sha256(adapter / "metadata.json"),
        "adapter_config_sha256": sha256(adapter / "adapter_config.json"),
        "calibration_path": str(calibration), "calibration_sha256": sha256(calibration),
        "data_manifest_sha256": manifest_sha, "prompt_version": prompt_version,
        "output": str(output),
    }
    # W&B initialization and data loading stay outside all scoring measurements.
    with wl.start_run(f"serving-L4-{stamp}", config, job_type="serving", group="benchmarks",
                      tags=["L4", "serving", "acceptance" if args.n == 1000 else "smoke"],
                      gpu_hourly_usd=wl.DEFAULT_GPU_HOURLY_USD) as logger:
        factory = lambda: wrapper_class(model_path=model_path, adapter_path=adapter,
                                        calibration_path=calibration)
        measurements = measure_serving(factory, examples, torch.cuda, wl.DEFAULT_GPU_HOURLY_USD, clock)
        result = {
            "benchmark": "serving", "utc": stamp, "gpu_name": gpu,
            "workload_kind": "acceptance" if args.n == 1000 else "smoke",
            "gpu_hourly_usd": wl.DEFAULT_GPU_HOURLY_USD,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "git_commit": wl._git_commit(), "git_dirty": wl._git_dirty(),
            "wandb_run_id": logger.run.id, "config": config,
            "timing_scope": "wrapper scoring including tokenization, transfers and calibration; no generation",
            "cost_scope": "steady scoring only; cold start and warm-up are excluded",
            "token_scope": ("prompt tokens as QwenWrapper tokenizes them, counted outside timing; padded tokens "
                            "are rows x longest prompt per batch. Estimate evaluation cost from an eval set's "
                            "QwenWrapper.count_tokens(...)['padded_tokens'] at batch 16 and "
                            "batch_16.padded_tokens_per_second"),
            **measurements,
        }
        save_result(output, result)
        log_result(logger, result)
    print(json.dumps(result, indent=2))
    print(f"Saved {output}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True, help="Chosen checkpoint's step-* folder")
    parser.add_argument("--calibration-path", type=Path, help="Defaults to calibration.json next to the adapter")
    parser.add_argument("--model-path", type=Path, help="Defaults to the shared local Qwen model")
    parser.add_argument("--n", type=int, default=1000, help="Use 1000 for reported results; smaller values are smoke tests")
    parser.add_argument("--output", type=Path, help="New JSON file; existing results are never overwritten")
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be positive")
    import torch
    from src.data.medqa_datasets import load_splits, PROMPT_VERSION
    from src.models.qwen import QwenWrapper
    from src.utils import paths, wandb_logging as wl
    try:
        run_benchmark(args, torch=torch, wrapper_class=QwenWrapper, load_splits=load_splits,
                      wl=wl, paths=paths, prompt_version=PROMPT_VERSION)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Serving benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
