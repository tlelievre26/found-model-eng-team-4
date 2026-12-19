"""Check that every experimental output of the project exists, before writing up or plotting.

Each item below is one result the report relies on. The script prints one line per item (OK or MISSING),
lists every problem under the missing ones, and exits 1 if anything is missing. It only reads files under
the shared directory (FME_SHARED_DIR, /shared on the VM); nothing is run and nothing is written. Run it
where all outputs have been gathered: the L4 benchmarks are produced on the team VM, the training and
evaluation runs on Insomnia.

| Item | Produced by | Checked |
|---|---|---|
| Data build | scripts/build_all_datasets.py | the build matches its manifest.json (the --verify-only check) |
| Hyperparameter sweep | scripts/run_sweep.py configs/sweep.yaml | baseline eval, summary, every trial finished |
| Main training run | scripts/train.py configs/main.yaml | finished, every kept checkpoint with adapter weights and compute records, training loss exported from W&B (train_loss.csv) |
| Calibration | scripts/calibrate.py | calibration.json and calib/thresh predictions for the base model and every checkpoint |
| Held-out evaluation | scripts/evaluate_checkpoints.py | newest batch-eval summary covers every model; test predictions for every model and split |
| Trustworthy targets | scripts/evaluate_checkpoints.py | targets.csv with every target from docs/main_run.md |
| L4 training benchmark | scripts/benchmarks/training_throughput.py | a result.json from an L4 |
| L4 serving benchmark | scripts/benchmark_serving.py | a result.json of the full 1,000-question (acceptance) run |
| Canary memorization | scripts/canary_memorization.py | the canary result.json |

Optional extensions (explanation SFT, abstention-aware SFT, retrieval, the A100 serving reference) are not
checked.

    python scripts/check_outputs.py
"""
import csv
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.utils import paths

CONFIGS = REPO_ROOT / "configs"
CANARY_RUN = "canary-memorization"  # run_name in configs/canary.yaml
# Compute and cost records every kept checkpoint's metadata.json must carry (CLAUDE.md: GPU type,
# wall-clock time, GPU-hours; peak memory and the rest are in each run's W&B record).
COMPUTE_KEYS = ("step", "tokens_seen", "epoch_tokens", "gpu_name", "gpu_hours", "train_hours", "wall_clock_hours")


def missing_files(*files):
    return [f"missing {f}" for f in files if not Path(f).is_file()]


def predictions(folder, tag):
    """An evaluate() output and its sidecar."""
    path = Path(folder) / f"{tag}.jsonl"
    return [path, path.with_suffix(".jsonl.meta.json")]


def main_run():
    """(run name, run folder, expected number of kept checkpoints) from configs/main.yaml."""
    from src.training.config import load_config
    from src.training.train import output_dir
    cfg = load_config(CONFIGS / "main.yaml")
    return cfg["run_name"], output_dir(cfg), round(cfg["epochs"] * cfg["checkpoints_per_epoch"])


def checkpoints(run_dir):
    return sorted(Path(run_dir).glob("step-*"))


def check_data():
    from scripts.build_all_datasets import verify_build
    return verify_build(paths.DATA_DIR)


def check_sweep():
    from scripts.run_sweep import sweep_trials
    _, sweep_dir, trials = sweep_trials(CONFIGS / "sweep.yaml")
    problems = missing_files(sweep_dir / "baseline_eval.json", sweep_dir / "summary.json")
    for name, _ in trials:
        problems += missing_files(*(sweep_dir / name / f for f in ("config.json", "evals.jsonl", "DONE")))
    return problems


def check_main_run():
    _, run_dir, expected = main_run()
    problems = missing_files(*(run_dir / f for f in ("config.json", "evals.jsonl", "DONE")))
    if not (run_dir / "train_loss.csv").is_file():  # only in W&B until exported; the training-curves figure needs it
        problems.append(f"missing {run_dir / 'train_loss.csv'} (export it with "
                        "python scripts/plotting/plot_training_curves.py --export-loss)")
    found = checkpoints(run_dir)
    if len(found) != expected:
        problems.append(f"{run_dir}: {len(found)} kept checkpoints, expected {expected}")
    for step in found:
        problems += missing_files(*(step / f for f in ("adapter_model.safetensors", "adapter_config.json")))
        metadata = step / "metadata.json"
        if not metadata.is_file():
            problems.append(f"missing {metadata}")
            continue
        absent = [k for k in COMPUTE_KEYS if k not in json.loads(metadata.read_text(encoding="utf-8"))]
        if absent:
            problems.append(f"{metadata} has no {', '.join(absent)}")
    return problems


def check_calibration():
    run_name, run_dir, _ = main_run()
    base = paths.EVAL_DIR / "base-model"
    problems = missing_files(base / "calibration.json", *predictions(base, "medmcqa-calib"),
                             *predictions(base, "medmcqa-thresh"))
    for step in checkpoints(run_dir):
        scored = paths.EVAL_DIR / run_name / step.name
        problems += missing_files(step / "calibration.json", *predictions(scored, "medmcqa-calib"),
                                  *predictions(scored, "medmcqa-thresh"))
    return problems


def newest_batch_eval(run_name):
    """The newest batch-eval folder of a run, or None."""
    found = sorted((paths.EVAL_DIR / run_name / "batch-eval").glob("*/summary.json"))
    return found[-1].parent if found else None


def check_heldout():
    from src.eval.batch import SPLITS, split_tag
    run_name, run_dir, _ = main_run()
    folder = newest_batch_eval(run_name)
    if folder is None:
        return [f"no batch-eval summary under {paths.EVAL_DIR / run_name / 'batch-eval'}"]
    problems = missing_files(folder / "summary.csv")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    steps = {m["step"] for m in summary["models"]}
    expected = {0} | {int(step.name.split("-")[1]) for step in checkpoints(run_dir)}
    if expected - steps:
        problems.append(f"{folder / 'summary.json'} has no results for steps {sorted(expected - steps)}")
    tags = [split_tag(dataset, split) for dataset, split in SPLITS]
    for step in sorted(expected):
        scored = paths.EVAL_DIR / "base-model" if step == 0 else paths.EVAL_DIR / run_name / f"step-{step:06d}"
        for tag in tags:
            problems += missing_files(*predictions(scored, tag))
    return problems


def check_targets():
    from src.eval.batch import TARGETS
    run_name, _, _ = main_run()
    folder = newest_batch_eval(run_name)
    if folder is None:
        return [f"no batch-eval summary under {paths.EVAL_DIR / run_name / 'batch-eval'}"]
    path = folder / "targets.csv"
    if not path.is_file():
        return [f"missing {path}"]
    with path.open(encoding="utf-8", newline="") as stream:
        present = {row["target"] for row in csv.DictReader(stream)}
    absent = [t["name"] for t in TARGETS if t["name"] not in present]
    return [f"{path} has no row for {', '.join(absent)}"] if absent else []


def benchmark_results(prefix):
    return sorted(paths.BENCHMARKS_DIR.glob(f"{prefix}-*/result.json"))


def check_l4_training():
    if benchmark_results("training-throughput-L4"):
        return []
    return [f"no {paths.BENCHMARKS_DIR}/training-throughput-L4-*/result.json"]


def check_l4_serving():
    results = benchmark_results("serving-L4")
    if any(json.loads(r.read_text(encoding="utf-8")).get("workload_kind") == "acceptance" for r in results):
        return []
    detail = f" ({len(results)} smoke run(s) only)" if results else ""
    return [f"no {paths.BENCHMARKS_DIR}/serving-L4-*/result.json from the full 1,000-question run{detail}"]


def check_canary():
    return missing_files(paths.EVAL_DIR / CANARY_RUN / "canary" / "result.json")


CHECKS = (
    ("Data build", check_data),
    ("Hyperparameter sweep", check_sweep),
    ("Main training run", check_main_run),
    ("Calibration", check_calibration),
    ("Held-out evaluation", check_heldout),
    ("Trustworthy targets", check_targets),
    ("L4 training benchmark", check_l4_training),
    ("L4 serving benchmark", check_l4_serving),
    ("Canary memorization", check_canary),
)


def check_outputs():
    """{item: [problems]} for every item; an empty list means the item is complete."""
    results = {}
    for name, check in CHECKS:
        try:
            results[name] = check()
        except (OSError, ValueError, KeyError) as exc:  # unreadable or malformed outputs count as missing
            results[name] = [f"could not check: {type(exc).__name__}: {exc}"]
    return results


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    print(f"Checking outputs under {paths.SHARED_DIR}")
    results = check_outputs()
    width = max(map(len, results))
    for name, problems in results.items():
        print(f"{'OK' if not problems else 'MISSING':8} {name:{width}}"
              + (f"  ({len(problems)} problem{'s' * (len(problems) != 1)})" if problems else ""))
        for problem in problems[:20]:
            print(f"           - {problem}")
        if len(problems) > 20:
            print(f"           ... and {len(problems) - 20} more")
    missing = [name for name, problems in results.items() if problems]
    if missing:
        print(f"\n{len(missing)} of {len(results)} items missing: {', '.join(missing)}")
        return 1
    print(f"\nAll {len(results)} items present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
