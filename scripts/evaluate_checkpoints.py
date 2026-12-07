"""Batch evaluation of a training run: the base model plus every checkpoint (#26).

Phase 1 (GPU, resumable): score each model, base first and then in step order,
on MedMCQA test, MedQA test and MedAbstain NA/A/NAP/AP. Per-question outputs
are saved as evaluate() writes them, under paths.EVAL_DIR/base-model/ and
paths.EVAL_DIR/<run>/<step-folder>/ (the folders scripts/calibrate.py uses).
Complete outputs are skipped, so a re-run after a crash or time limit picks up
where it stopped.

Phase 2 (CPU, from saved outputs only): every metric, raw and temperature-
scaled, with paired 95% bootstrap intervals, using each model's
calibration.json from scripts/calibrate.py. Writes a summary table and the
targets table under paths.EVAL_DIR/<run>/batch-eval/<timestamp>/, and logs
one fresh W&B run, model by model in step order, so re-running never
duplicates or reorders W&B points. Aggregate metrics only: per-question
outputs (MedAbstain is CC-BY-NC) never leave the shared folder.
"""
import argparse
import csv
import gc
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.calibrate import model_jobs, sha256
from scripts.evaluate import model_revision
from src.data.medabstain.data import check_checksums, load_medabstain
from src.data.medqa_datasets import load_splits, PROMPT_VERSION
from src.eval import batch, evaluate
from src.eval.bootstrap import N_RESAMPLES
from src.eval.calibration import load_calibration
from src.eval.predictions import load_predictions, save_json
from src.models.qwen import QwenWrapper, DEFAULT_MODEL_PATH, MODEL_ID
from src.utils import paths, wandb_logging as wl

DATA_FILES = ("splits/medmcqa.json", "splits/medqa.json", "splits/stats.json",
              "processed/medmcqa.jsonl", "processed/medqa.jsonl")
# Identity fields a model's calibration.json must share with the model being evaluated.
CALIBRATION_IDENTITY = ("model_id", "model_revision", "adapter_path",
                        "checkpoint_metadata_sha256", "prompt_version", "data_manifest_sha256")


def data_provenance(data_dir, medabstain_dir):
    """Verify the frozen MedMCQA/MedQA build and the MedAbstain files; return fingerprints."""
    manifest_path = data_dir / "manifest.json"
    checksums = json.loads(manifest_path.read_text(encoding="utf-8")).get("sha256", {})
    missing = [name for name in DATA_FILES if name not in checksums]
    if missing:
        raise ValueError(f"Data manifest is missing checksums for {missing}")
    for name in DATA_FILES:
        if sha256(data_dir / name) != checksums[name]:
            raise ValueError(f"Data file differs from the frozen manifest: {name}")
    check_checksums(medabstain_dir)
    return {"medmcqa": {"data_manifest_sha256": sha256(manifest_path)},
            "medqa": {"data_manifest_sha256": sha256(manifest_path)},
            "medabstain": {"medabstain_provenance_sha256": sha256(medabstain_dir / "provenance.json")}}


def load_data(args):
    """{(dataset, split): examples} for every split in batch.SPLITS."""
    data = {("medmcqa", "test"): load_splits("medmcqa", data_dir=args.data_dir)["test"],
            ("medqa", "test"): load_splits("medqa", data_dir=args.data_dir)["test"]}
    for dataset, variant in batch.SPLITS[2:]:
        data[(dataset, variant)] = load_medabstain(variant, split="test", data_dir=args.medabstain_dir)
    reference = {e["id"] for e in data[("medabstain", "NA")]}
    for dataset, variant in batch.SPLITS[2:]:
        if {e["id"] for e in data[(dataset, variant)]} != reference:
            raise ValueError(f"MedAbstain {variant} questions differ from NA")
    return data


def model_identity(args, revision, adapter):
    return {"model_id": MODEL_ID, "model_path": str(args.model_path), "model_revision": revision,
            "adapter_path": str(adapter) if adapter is not None else None,
            "checkpoint_metadata_sha256": sha256(adapter / "metadata.json") if adapter is not None else None,
            "prompt_version": PROMPT_VERSION, "batch_size": args.batch_size}


def expected_metadata(identity, provenance, dataset, split):
    return {**identity, **provenance[dataset], "dataset": dataset, "split": split}


def output_path(output_dir, dataset, split):
    return output_dir / f"{dataset}-{split}.jsonl"


def model_label(checkpoint):
    return "base-model" if checkpoint is None else f"{checkpoint['run_name']}-step{checkpoint['step']:06d}"


def calibration_path(adapter, output_dir):
    """Where scripts/calibrate.py saves calibration.json for this model."""
    return (adapter if adapter is not None else output_dir) / "calibration.json"


def load_model_calibration(path, identity, manifest_sha):
    """Load a calibration.json and check it was fit for this model and data build."""
    calibration = load_calibration(path)
    expected = {**identity, "data_manifest_sha256": manifest_sha}
    wrong = [k for k in CALIBRATION_IDENTITY if calibration.get(k) != expected.get(k)]
    if wrong:
        raise ValueError(f"{path} was fit for a different model or data build: {wrong}")
    return calibration


def score(args, jobs, data, provenance, revision):
    """Phase 1: save evaluate() outputs for every model and split; skip complete ones."""
    for adapter, checkpoint, output_dir in jobs:
        identity = model_identity(args, revision, adapter)
        label = model_label(checkpoint)
        wrapper = None
        try:
            for dataset, split in batch.SPLITS:
                path = output_path(output_dir, dataset, split)
                examples = data[(dataset, split)]
                expected = expected_metadata(identity, provenance, dataset, split)
                sidecar = path.with_suffix(path.suffix + ".meta.json")
                if not path.exists() and not sidecar.exists():
                    if wrapper is None:
                        wrapper = QwenWrapper(model_path=args.model_path, adapter_path=adapter)
                    print(f"Scoring {label} / {dataset}-{split} ({len(examples)} questions)", flush=True)
                    evaluate(wrapper, examples, args.batch_size, n_bins=args.n_bins, output_path=path,
                             metadata={**expected, "git_commit": wl._git_commit()})
                else:
                    print(f"Skipping complete {label} / {dataset}-{split}", flush=True)
                # Rejects partial, stale or mismatched outputs; move them aside to rescore.
                load_predictions(path, expected_metadata=expected, expected_examples=examples)
        finally:
            del wrapper
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def compute_metrics_and_log(args, jobs, data, provenance, revision, calibrations, logger):
    """Phase 2: metrics with intervals for every model, logged in step order."""
    na_examples = data[("medabstain", "NA")]
    models, base_points, base_samples = [], None, None
    for adapter, checkpoint, output_dir in jobs:
        identity = model_identity(args, revision, adapter)
        calibration = calibrations[output_dir]
        label = model_label(checkpoint)
        points, samples = {}, {}
        for dataset, split in batch.SPLITS:
            examples = data[(dataset, split)]
            rows, _ = load_predictions(output_path(output_dir, dataset, split),
                                       expected_metadata=expected_metadata(identity, provenance, dataset, split),
                                       expected_examples=examples)
            tag = batch.split_tag(dataset, split)
            medabstain = None
            if dataset == "medabstain":
                medabstain = {"variant": split, "na_examples": na_examples, "seed": args.medabstain_seed,
                              "cal_fraction": args.cal_fraction, "alpha": args.alpha}
            points[tag], samples[tag] = batch.split_metrics(
                rows, examples, calibration, tag=tag, n_resamples=args.n_resamples,
                bootstrap_seed=args.bootstrap_seed, n_bins=args.n_bins, coverage=args.coverage,
                medabstain=medabstain)
        if base_points is None:  # model_jobs puts the base model first
            base_points, base_samples = points, samples
        compute = checkpoint or {"step": 0, "tokens_seen": 0, "gpu_hours": 0.0}
        model = {"model": label, "step": compute["step"], "tokens_seen": compute["tokens_seen"],
                 "gpu_hours": compute["gpu_hours"],
                 "calibration": {"path": str(calibration_path(adapter, output_dir)),
                                 **{k: calibration[k] for k in ("temperature", "raw_threshold",
                                                                "scaled_threshold")}},
                 "metrics": {tag: batch.summarize(points[tag], samples[tag], base_points[tag],
                                                  base_samples[tag]) for tag in points}}
        models.append(model)
        wl.log_eval(wandb_metrics(model), step=model["step"], tokens_seen=model["tokens_seen"])
        print(f"Computed metrics for {label}", flush=True)
    targets = batch.targets_table(models)
    for row in targets:
        for key in ("first_met_point", "first_met_95"):
            first = row[key]
            logger.run.summary[f"targets/{row['name']}/{key}_step"] = first["step"] if first else None
    return models, targets


def wandb_metrics(model):
    """Point estimates and 95% intervals only; no per-question data."""
    out = {"checkpoint/gpu_hours": model["gpu_hours"],
           "calibration/temperature": model["calibration"]["temperature"]}
    for tag, metrics in model["metrics"].items():
        for name, entry in metrics.items():
            for suffix, key in (("", "value"), ("_ci_low", "ci_low"), ("_ci_high", "ci_high")):
                if entry[key] is not None:
                    out[f"{tag}/{name}{suffix}"] = float(entry[key])
    return out


def write_summary(directory, config, models, targets):
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / "summary.json", {"config": config, "targets": targets, "models": models})
    rows = [batch.flat_row(model) for model in models]
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (directory / "targets.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["target", "split", "metric", "rule", "value",
                         "first_met_point", "first_met_point_step", "first_met_95", "first_met_95_step"])
        for row in targets:
            point, confident = row["first_met_point"], row["first_met_95"]
            writer.writerow([row["name"], row["split"], row["metric"], row["rule"], row["value"],
                             point and point["model"], point and point["step"],
                             confident and confident["model"], confident and confident["step"]])


def run(args):
    if args.batch_size < 1 or args.n_bins < 1 or args.n_resamples < 1:
        raise ValueError("Batch size, bin count and resample count must be positive")
    if not math.isfinite(args.coverage) or not 0 < args.coverage <= 1:
        raise ValueError("Coverage must be in (0, 1]")
    if not math.isfinite(args.gpu_hourly_usd) or args.gpu_hourly_usd < 0:
        raise ValueError("GPU hourly cost must be finite and nonnegative")
    args.data_dir = args.data_dir.expanduser().resolve()
    args.medabstain_dir = args.medabstain_dir.expanduser().resolve()
    args.model_path = args.model_path.expanduser().resolve()
    args.run_dir = args.run_dir.expanduser().resolve()
    provenance = data_provenance(args.data_dir, args.medabstain_dir)
    manifest_sha = provenance["medmcqa"]["data_manifest_sha256"]
    data = load_data(args)
    revision = model_revision(args.model_path)
    jobs = model_jobs(SimpleNamespace(skip_base=False, adapter=None, run_dir=args.run_dir), revision)
    for adapter, _, _ in jobs:
        if adapter is not None:
            trained = json.loads((adapter / "metadata.json").read_text()).get("data_manifest_sha256")
            if trained and trained != manifest_sha:
                raise ValueError(f"Checkpoint was trained on a different data build: {adapter}")

    calibrations = {}
    if not args.score_only:
        # Fail before any GPU work if phase 2 could not run.
        missing = [calibration_path(a, d) for a, _, d in jobs if not calibration_path(a, d).is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing calibration.json (run scripts/calibrate.py first, or pass --score-only): "
                + ", ".join(map(str, missing)))
        for adapter, _, output_dir in jobs:
            calibrations[output_dir] = load_model_calibration(
                calibration_path(adapter, output_dir), model_identity(args, revision, adapter), manifest_sha)

    run_name = args.run_dir.name
    config = {"run_dir": str(args.run_dir), "run_name": run_name, "model_id": MODEL_ID,
              "model_path": str(args.model_path), "model_revision": revision,
              "prompt_version": PROMPT_VERSION, "batch_size": args.batch_size, "n_bins": args.n_bins,
              "coverage": args.coverage, "n_resamples": args.n_resamples,
              "bootstrap_seed": args.bootstrap_seed, "medabstain_seed": args.medabstain_seed,
              "cal_fraction": args.cal_fraction, "alpha": args.alpha,
              "splits": [batch.split_tag(*s) for s in batch.SPLITS],
              "models": [model_label(c) for _, c, _ in jobs], **provenance,
              "phases": "score" if args.score_only else "metrics" if args.metrics_only else "score+metrics"}
    suffix = "-scoring" if args.score_only else ""
    with wl.start_run(f"batch-eval-{run_name}{suffix}", config, job_type="eval", group="batch-eval",
                      gpu_hourly_usd=args.gpu_hourly_usd) as logger:
        if not args.metrics_only:
            score(args, jobs, data, provenance, revision)
        if args.score_only:
            return None
        models, targets = compute_metrics_and_log(args, jobs, data, provenance, revision,
                                                  calibrations, logger)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = paths.EVAL_DIR / run_name / "batch-eval" / stamp
        write_summary(directory, {**config, "wandb_run_id": logger.run.id, "git_commit": wl._git_commit(),
                                  "git_dirty": wl._git_dirty()}, models, targets)
    print(f"Saved {directory}", flush=True)
    for row in targets:
        print(f"{row['name']}: first met (point) {row['first_met_point'] and row['first_met_point']['model']}, "
              f"first met (95%) {row['first_met_95'] and row['first_met_95']['model']}", flush=True)
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="Training run with step-* checkpoints")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--score-only", action="store_true",
                       help="Phase 1 only (no calibration needed yet)")
    phase.add_argument("--metrics-only", action="store_true",
                       help="Phase 2 only, from saved outputs; no GPU")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=paths.DATA_DIR)
    parser.add_argument("--medabstain-dir", type=Path, default=paths.MEDABSTAIN_DIR)
    parser.add_argument("--batch-size", type=int, default=16, help="Keep 16 for reported numbers")
    parser.add_argument("--n-bins", type=int, default=15)
    parser.add_argument("--coverage", type=float, default=0.8, help="Comparison coverage")
    parser.add_argument("--n-resamples", type=int, default=N_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--medabstain-seed", type=int, default=42, help="Conformal split seed (#24)")
    parser.add_argument("--cal-fraction", type=float, default=0.3, help="Conformal calibration share (#24)")
    parser.add_argument("--alpha", type=float, default=0.1, help="Conformal miscoverage (#24)")
    parser.add_argument("--gpu-hourly-usd", type=float, default=wl.DEFAULT_GPU_HOURLY_USD)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
