"""Measure training throughput and peak memory on this GPU with the main run's settings (issue #27).

    python scripts/benchmarks/training_throughput.py
    python scripts/benchmarks/training_throughput.py --epochs 0.02 gpu_hourly_usd=0   # quick test on a non-L4 GPU

Meant for the team VM's L4; see scripts/benchmarks/README.md. Two parts, both using the real training code
(src/training/train.py) with configs/main.yaml:

1. Worst-case memory: one optimizer step on the 4 longest training questions in a single micro-batch, the widest
   batch a real run can contain.
2. Throughput: a short training run (0.05 epoch by default, about 250 optimizer steps). Tokens per second are
   measured after the first `--warmup-steps` steps (CUDA initialization, the optimizer's first allocations),
   counting non-padding tokens as `tokens_seen` does.

The throughput then converts each checkpoint of a finished run (by default main-answer-only) from tokens to
hours of training on this GPU, and dollars at the L4 VM price when the GPU is an L4. Results are printed and saved
as JSON under paths.BENCHMARKS_DIR. Adapters trained by the benchmark are deleted afterwards.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# The same allocator setting as scripts/train.py, so memory matches a real run.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from src.utils import paths  # noqa: E402
from src.utils import wandb_logging as wl  # noqa: E402

GIB = 1024**3


def steady_rate(points: list[tuple[float, int, int]], warmup_steps: int) -> dict:
    """Throughput between the first log point at or after `warmup_steps` and the last log point.

    `points` are (time in seconds, step, tokens_seen) at each training log point, in order.
    """
    steady = [p for p in points if p[1] >= warmup_steps]
    if len(steady) < 2:
        raise ValueError(f"Need at least two log points at or after step {warmup_steps}; got {len(steady)}. "
                         "Train for longer (--epochs) or lower --warmup-steps.")
    (t0, s0, k0), (t1, s1, k1) = steady[0], steady[-1]
    seconds = t1 - t0
    return {"from_step": s0, "to_step": s1, "steps": s1 - s0, "tokens": k1 - k0, "seconds": seconds,
            "tokens_per_sec": (k1 - k0) / seconds, "seconds_per_step": seconds / (s1 - s0)}


def convert_run(metadatas: list[dict], tokens_per_sec: float, usd_per_hour: float | None) -> list[dict]:
    """Training hours (and dollars) on the benchmarked GPU for each checkpoint's tokens_seen."""
    rows = []
    for m in sorted(metadatas, key=lambda m: m["step"]):
        hours = m["tokens_seen"] / tokens_per_sec / 3600
        rows.append({"step": m["step"], "epoch": m["epoch"], "tokens_seen": m["tokens_seen"],
                     "train_hours": hours, "usd": None if usd_per_hour is None else hours * usd_per_hour,
                     "measured_on": m.get("gpu_name"), "measured_train_hours": m.get("train_hours")})
    return rows


def longest_examples(cfg: dict, n: int) -> tuple[list[dict], list[int]]:
    """The n training questions with the most tokens (as training formats them), and their token counts."""
    from transformers import AutoTokenizer

    from src.models.qwen import DEFAULT_MODEL_PATH
    from src.training import data as td

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"] or DEFAULT_MODEL_PATH)
    examples = td.load_train_examples(cfg["train_datasets"])
    items = td.tokenize_examples(examples, tokenizer, cfg["max_seq_len"])
    order = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]), reverse=True)
    return [examples[i] for i in order[:n]], [len(items[i]["input_ids"]) for i in order[:n]]


def worst_case_memory(cfg: dict, work_dir: Path) -> dict:
    """Peak memory of one optimizer step on the widest possible micro-batch (W&B is off for this part)."""
    import torch

    from src.training.train import train

    examples, lengths = longest_examples(cfg, cfg["micro_batch_size"])
    probe = {**cfg, "run_name": "bench-worst-case", "output_dir": str(work_dir / "worst-case"), "epochs": 1.0,
             "train_limit": None, "eval_split": None, "eval_every_epochs": None, "checkpoints_per_epoch": 0,
             "resume_every_minutes": 1e9}
    mode = os.environ.get("WANDB_MODE")
    os.environ["WANDB_MODE"] = "disabled"
    try:
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        train(probe, train_examples=examples)
        seconds = time.perf_counter() - start
    finally:
        if mode is None:
            os.environ.pop("WANDB_MODE", None)
        else:
            os.environ["WANDB_MODE"] = mode
    return {"micro_batch": f"{len(lengths)} x {max(lengths)} tokens", "lengths": lengths,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
            "seconds_including_model_load": seconds}


def throughput(cfg: dict, work_dir: Path, epochs: float, warmup_steps: int) -> dict:
    """A short real training run; records (time, step, tokens) at every training log point."""
    import torch

    from src.training.train import train

    run = {**cfg, "run_name": "bench-training-throughput", "output_dir": str(work_dir / "throughput"),
           "epochs": epochs, "eval_split": None, "eval_every_epochs": None, "checkpoints_per_epoch": 0,
           "resume_every_minutes": 1e9, "wandb_group": "benchmarks",
           "wandb_tags": [*cfg["wandb_tags"], "benchmark", "training-throughput"]}
    points = []
    original = wl.log_train

    def recording(step, tokens_seen, **metrics):
        torch.cuda.synchronize()
        points.append((time.perf_counter(), step, tokens_seen))
        return original(step, tokens_seen, **metrics)

    wl.log_train = recording  # train() calls wl.log_train every log_every_steps steps
    try:
        summary = train(run)
    finally:
        wl.log_train = original
    return {"epochs": epochs, "warmup_steps": warmup_steps, "log_every_steps": cfg["log_every_steps"],
            "total_steps": summary["steps"], "total_tokens": summary["tokens_seen"],
            "steady": steady_rate(points, warmup_steps),
            "whole_run_tokens_per_sec": summary["train_tokens_per_sec"],
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
            "wandb_run_id": summary["wandb_run_id"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--epochs", type=float, default=0.05, help="length of the throughput run (default 0.05)")
    parser.add_argument("--warmup-steps", type=int, default=50, help="steps excluded from the throughput")
    parser.add_argument("--run-dir", type=Path, default=paths.CHECKPOINTS_DIR / "main-answer-only",
                        help="finished run whose checkpoints are converted to hours on this GPU")
    parser.add_argument("--skip-worst-case", action="store_true")
    parser.add_argument("--keep-adapters", action="store_true", help="keep the benchmark's training outputs")
    parser.add_argument("overrides", nargs="*", help="key=value config overrides, e.g. gpu_hourly_usd=0")
    args = parser.parse_args()

    import torch

    from src.training.config import load_config
    from src.training.train import gpu_tag, resolve_gpu_hourly_usd

    if not torch.cuda.is_available():
        sys.exit("This benchmark needs a CUDA GPU")
    cfg = load_config(args.config, args.overrides)
    gpu = wl._gpu_name()
    tag = gpu_tag(gpu)
    resolve_gpu_hourly_usd(cfg, gpu)  # fail now, not after the worst-case part, if the price is missing
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    work_dir = paths.BENCHMARKS_DIR / f"training-throughput-{tag}-{stamp}"
    work_dir.mkdir(parents=True)

    result = {"benchmark": "training-throughput", "gpu_name": gpu, "utc": stamp, "config": args.config,
              "overrides": args.overrides, "lora_rank": cfg["lora_rank"],
              "batch": f"{cfg['micro_batch_size']} x {cfg['grad_accum_steps']}",
              "torch": torch.__version__, "cuda": torch.version.cuda, "git_commit": wl._git_commit(),
              "git_dirty": wl._git_dirty()}
    try:
        if not args.skip_worst_case:
            result["worst_case"] = worst_case_memory(cfg, work_dir)
            print(f"[bench] worst case: {json.dumps(result['worst_case'])}")
        result["throughput"] = throughput(cfg, work_dir, args.epochs, args.warmup_steps)
    finally:
        if not args.keep_adapters:
            for sub in ("worst-case", "throughput"):
                shutil.rmtree(work_dir / sub, ignore_errors=True)

    rate = result["throughput"]["steady"]["tokens_per_sec"]
    usd = wl.DEFAULT_GPU_HOURLY_USD if "L4" in gpu.split() else None
    metas = [json.loads((d / "metadata.json").read_text()) for d in sorted(args.run_dir.glob("step-??????"))]
    result["conversion"] = {
        "run_dir": str(args.run_dir), "tokens_per_sec": rate, "usd_per_hour": usd,
        "note": "Training time only (no evaluation, loading or saving); dollars only when measured on the L4.",
        "checkpoints": convert_run(metas, rate, usd)}

    out = work_dir / "result.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    t = result["throughput"]
    print(f"\n[bench] {gpu}: {rate:,.0f} tokens/s after warm-up (steps {t['steady']['from_step']}-"
          f"{t['steady']['to_step']}, {t['steady']['seconds_per_step']:.2f} s/step); "
          f"whole run {t['whole_run_tokens_per_sec']:,.0f} tokens/s")
    print(f"[bench] peak memory: training {t['peak_allocated_gib']:.1f} GiB allocated / "
          f"{t['peak_reserved_gib']:.1f} GiB reserved", end="")
    if "worst_case" in result:
        w = result["worst_case"]
        print(f"; worst case ({w['micro_batch']}) {w['peak_allocated_gib']:.1f} / {w['peak_reserved_gib']:.1f} GiB")
    else:
        print()
    if metas:
        last = result["conversion"]["checkpoints"][-1]
        cost = "" if usd is None else f", ${last['usd']:.2f} at ${usd}/h"
        print(f"[bench] {args.run_dir.name}: {last['tokens_seen']:,} tokens = {last['train_hours']:.1f} h of "
              f"training on this GPU{cost}")
    print(f"[bench] saved {out}")


if __name__ == "__main__":
    main()
