"""Score MedMCQA calib/thresh, then fit temperature and rejection thresholds."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.evaluate import checkpoint_info, model_revision
from src.data.medqa_datasets import load_splits, PROMPT_VERSION
from src.eval import evaluate, compute_metrics
from src.eval.calibration import (fit_temperature, apply_temperature, coverage_threshold,
                                  load_calibration, MIN_TEMPERATURE, MAX_TEMPERATURE)
from src.eval.predictions import load_predictions, save_json
from src.eval.selective import selective_at_threshold
from src.models.qwen import QwenWrapper, DEFAULT_MODEL_PATH, MODEL_ID
from src.utils import paths, wandb_logging as wl


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_provenance(data_dir):
    """Verify the frozen build's checksums without rebuilding or downloading it."""
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checksums = manifest.get("sha256", {})
    required = {"splits/medmcqa.json", "splits/stats.json", "processed/medmcqa.jsonl"}
    if not required <= checksums.keys():
        raise ValueError("Data manifest is missing MedMCQA checksums")
    for name in required:
        if sha256(data_dir / name) != checksums[name]:
            raise ValueError(f"Data file differs from the frozen manifest: {name}")
    return sha256(manifest_path)


def model_jobs(args, revision):
    """Return the base followed by adapters in numeric metadata step order."""
    jobs = []
    if not args.skip_base:
        jobs.append((None, None, paths.EVAL_DIR / "base-model"))
    if args.adapter is not None:
        adapters = [args.adapter.expanduser().resolve()]
    elif args.run_dir is not None:
        run_dir = args.run_dir.expanduser().resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Training run directory missing: {run_dir}")
        adapters = list(run_dir.glob("step-*"))
        if not adapters:
            raise ValueError(f"No step-* checkpoints in {run_dir}")
    else:
        adapters = []
    checked = [(adapter, checkpoint_info(adapter, revision)) for adapter in adapters]
    checked.sort(key=lambda pair: pair[1]["step"])
    steps = [meta["step"] for _, meta in checked]
    if len(steps) != len(set(steps)):
        raise ValueError("Duplicate checkpoint steps in the requested run")
    for adapter, meta in checked:
        output_dir = paths.EVAL_DIR / adapter.parent.name / adapter.name
        jobs.append((adapter, meta, output_dir))
    if not jobs:
        raise ValueError("No models requested")
    return jobs


def fit_artifact(calib_rows, thresh_rows, *, coverage=0.8, n_bins=15):
    """Fit only on calib; choose both cutoffs only on thresh."""
    calib_probs = [r["probabilities"] for r in calib_rows]
    calib_answers = [r["answer"] for r in calib_rows]
    thresh_probs = [r["probabilities"] for r in thresh_rows]
    temperature = fit_temperature(calib_probs, calib_answers)
    scaled_calib = apply_temperature(calib_probs, temperature)
    scaled_thresh = apply_temperature(thresh_probs, temperature)
    raw_conf = [max(p.values()) for p in thresh_probs]
    scaled_conf = [p[r["prediction"]] for p, r in zip(scaled_thresh, thresh_rows)]
    correct = [r["correct"] for r in thresh_rows]
    raw_threshold = coverage_threshold(raw_conf, coverage)
    scaled_threshold = coverage_threshold(scaled_conf, coverage)
    raw_point = selective_at_threshold(raw_conf, correct, raw_threshold)
    scaled_point = selective_at_threshold(scaled_conf, correct, scaled_threshold)
    return {
        "schema_version": 1, "temperature": temperature,
        "raw_threshold": raw_threshold, "scaled_threshold": scaled_threshold,
        "target_coverage": coverage,
        "achieved_coverage": {"raw": raw_point["coverage"], "scaled": scaled_point["coverage"]},
        "calib_metrics": {"raw": compute_metrics(calib_probs, calib_answers, n_bins),
                          "scaled": compute_metrics(scaled_calib, calib_answers, n_bins)},
        "n": {"calib": len(calib_rows), "thresh": len(thresh_rows)},
        "n_bins": n_bins,
        "temperature_bounds": [MIN_TEMPERATURE, MAX_TEMPERATURE],
        "temperature_at_boundary": temperature in (MIN_TEMPERATURE, MAX_TEMPERATURE),
        "threshold_policy": "accept confidence >= threshold; include all boundary ties; round count up",
    }


def run(args):
    if args.batch_size < 1 or args.n_bins < 1:
        raise ValueError("Batch size and bin count must be positive")
    if not math.isfinite(args.coverage) or not 0 < args.coverage <= 1:
        raise ValueError("Coverage must be in (0, 1]")
    if not math.isfinite(args.gpu_hourly_usd) or args.gpu_hourly_usd < 0:
        raise ValueError("GPU hourly cost must be finite and nonnegative")
    args.data_dir = args.data_dir.expanduser().resolve()
    args.model_path = args.model_path.expanduser().resolve()
    manifest_sha = data_provenance(args.data_dir)
    splits = load_splits("medmcqa", data_dir=args.data_dir)
    calib_ids = {e["id"] for e in splits["calib"]}
    thresh_ids = {e["id"] for e in splits["thresh"]}
    if not calib_ids or not thresh_ids or calib_ids & thresh_ids:
        raise ValueError("calib and thresh must be nonempty and disjoint")
    if any((calib_ids | thresh_ids) & {e["id"] for e in splits[name]}
           for name in ("train", "hp_dev", "test")):
        raise ValueError("Calibration/threshold IDs overlap another split")
    revision = model_revision(args.model_path)
    jobs = model_jobs(args, revision)
    results = []
    for adapter, checkpoint, output_dir in jobs:
        tag = "base-model" if adapter is None else f"{adapter.parent.name}/{adapter.name}"
        identity = {
            "model_id": MODEL_ID, "model_path": str(args.model_path), "model_revision": revision,
            "adapter_path": str(adapter) if adapter is not None else None,
            "checkpoint_metadata_sha256": sha256(adapter / "metadata.json") if adapter is not None else None,
            "data_manifest_sha256": manifest_sha, "prompt_version": PROMPT_VERSION,
            "batch_size": args.batch_size,
        }
        if adapter is not None:
            metadata = json.loads((adapter / "metadata.json").read_text(encoding="utf-8"))
            trained_manifest = metadata.get("data_manifest_sha256")
            if trained_manifest and trained_manifest != manifest_sha:
                raise ValueError(f"Checkpoint training manifest differs: {adapter}")
        artifact_path = (adapter if adapter is not None else output_dir) / "calibration.json"
        if artifact_path.exists():
            artifact = load_calibration(artifact_path)
            expected = {**identity, "target_coverage": args.coverage, "n_bins": args.n_bins,
                        "n": {"calib": len(splits["calib"]), "thresh": len(splits["thresh"])}}
            if any(artifact.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Existing calibration has incompatible provenance/settings: {artifact_path}")
            results.append(artifact_path)
            print(f"Skipping completed {tag}: {artifact_path}", flush=True)
            continue
        wrapper = None
        try:
            rows_by_split, raw_outputs = {}, {}
            config = {**identity, "checkpoint": checkpoint, "target_coverage": args.coverage,
                      "n_bins": args.n_bins, "git_commit": wl._git_commit()}
            with wl.start_run(f"calibrate-{tag.replace('/', '-')}", config, job_type="eval",
                              group="calibration", gpu_hourly_usd=args.gpu_hourly_usd) as logger:
                for split in ("calib", "thresh"):
                    path = output_dir / f"medmcqa-{split}.jsonl"
                    expected = {**identity, "dataset": "medmcqa", "split": split}
                    if not path.exists() and not path.with_suffix(path.suffix + ".meta.json").exists():
                        if wrapper is None:
                            wrapper = QwenWrapper(model_path=args.model_path, adapter_path=adapter)
                        print(f"Scoring {tag} / {split} ({len(splits[split])} questions)", flush=True)
                        evaluate(wrapper, splits[split], args.batch_size, n_bins=args.n_bins,
                                 output_path=path, metadata={**expected, "git_commit": wl._git_commit()})
                    rows, _ = load_predictions(path, expected_metadata=expected, expected_examples=splits[split])
                    rows_by_split[split] = rows
                    raw_outputs[split] = str(path)
                artifact = fit_artifact(rows_by_split["calib"], rows_by_split["thresh"],
                                        coverage=args.coverage, n_bins=args.n_bins)
                artifact.update(config)
                artifact.update(git_dirty=wl._git_dirty(), raw_outputs=raw_outputs,
                                wandb_run_id=logger.run.id)
                metrics = {f"calib/{version}/{key}": value
                           for version, values in artifact["calib_metrics"].items()
                           for key, value in values.items()}
                metrics.update(temperature=artifact["temperature"], raw_threshold=artifact["raw_threshold"],
                               scaled_threshold=artifact["scaled_threshold"],
                               raw_coverage=artifact["achieved_coverage"]["raw"],
                               scaled_coverage=artifact["achieved_coverage"]["scaled"])
                compute = checkpoint or {"step": 0, "tokens_seen": 0}
                wl.log_eval(metrics, step=compute["step"], tokens_seen=compute["tokens_seen"])
                # Publish last: a completed artifact means scoring and fitting succeeded.
                save_json(artifact_path, artifact)
            results.append(artifact_path)
            print(f"Saved {artifact_path}", flush=True)
        finally:
            del wrapper
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--run-dir", type=Path, help="Include every step-* checkpoint in this run")
    selection.add_argument("--adapter", type=Path, help="Include just one adapter, for acceptance testing")
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--data-dir", type=Path, default=paths.DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-bins", type=int, default=15)
    parser.add_argument("--coverage", type=float, default=0.8)
    parser.add_argument("--gpu-hourly-usd", type=float, default=wl.DEFAULT_GPU_HOURLY_USD)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
