"""Planted-canary memorization test: generate canaries, train with them, score, report.

    python scripts/canary_memorization.py --config configs/canary.yaml [key=value ...]
    sbatch scripts/slurm/canary.sbatch configs/canary.yaml            # on Insomnia

Steps (src/eval/canary.py has the details):
1. Generate the synthetic patients (planted / held out) and their questions from the canary_* settings.
2. Build the training set: the first canary_data_epochs of one epoch of the train data, exactly as a run
   with that budget and `seed` would see it, with the canary training questions mixed in at random
   positions. Check that every canary copy is in the training plan.
3. Train 1 epoch over that set with the standard trainer. Re-running the command resumes the run; a
   finished run is not trained again.
4. Score the canary test questions and the planted training questions with the final adapter and with
   the base model (raw probabilities). Report (a) mean probability of the true blood type and accuracy
   for planted vs held-out patients on the test questions, and (b) whether the planted training answers
   were learned at all: the change from base to trained in loss and accuracy on the training questions.

Outputs: canaries.json (the manifest) in the run's checkpoint folder; result.json (report and per-question
scores, synthetic data only) in $EVAL_DIR/<run_name>/canary/. The report also goes to a W&B eval run.
"""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from src.eval import canary  # noqa: E402
from src.training.config import load_config  # noqa: E402


def canary_settings(cfg):
    keys = ("canary_patients", "canary_planted", "canary_train_copies", "canary_seed", "canary_data_epochs")
    missing = [k for k in keys if cfg.get(k) is None]
    if missing:
        raise ValueError(f"Set {missing} (see configs/canary.yaml)")
    if cfg["train_limit"] is not None:
        raise ValueError("train_limit must be null: the subset is canary_data_epochs of the full train data")
    if cfg["epochs"] != 1.0:
        raise ValueError("epochs must be 1.0 so every canary copy is trained on exactly once")
    return {k: cfg[k] for k in keys}


def write_manifest(path, manifest):
    """Save the manifest, or check it matches the one saved when the run started."""
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
            raise RuntimeError(f"{path} differs from the canaries these settings generate; use a new run_name")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def build_training_set(cfg, settings, train_questions, tokenizer):
    """The subset with the canaries mixed in, after checking every canary copy is in the plan once."""
    from src.training import data as td
    rows = td.load_train_examples(cfg["train_datasets"])
    lengths = [len(x["input_ids"]) for x in td.tokenize_examples(rows, tokenizer, cfg["max_seq_len"])]
    subset = canary.data_subset(rows, lengths, settings["canary_data_epochs"], cfg["seed"])
    examples = canary.mix_in(subset, train_questions, settings["canary_seed"])
    plan = td.build_plan([len(x["input_ids"]) for x in td.tokenize_examples(examples, tokenizer,
                                                                             cfg["max_seq_len"])], cfg)
    canary_ids = {q["id"] for q in train_questions}
    indices = [i for i, ex in enumerate(examples) if ex["id"] in canary_ids]
    counts = canary.plan_counts(plan, indices)
    if len(indices) != len(train_questions) or any(c != 1 for c in counts.values()):
        raise RuntimeError("Not every canary training question is in the training plan exactly once")
    first, last = min(indices), max(indices)
    print(f"[canary] training set: {len(subset):,} train rows ({settings['canary_data_epochs']} epoch) + "
          f"{len(indices)} canary questions at positions {first}..{last} of {len(examples):,}; "
          f"all {len(indices)} appear once in the {len(plan)}-step plan", flush=True)
    return examples


def final_adapter(out):
    """The final checkpoint folder of a finished run."""
    for folder in sorted(out.glob("step-??????"), reverse=True):
        if json.loads((folder / "metadata.json").read_text()).get("final"):
            return folder
    raise FileNotFoundError(f"No final checkpoint in {out}")


def score_model(model_path, adapter, questions, batch_size):
    import torch
    from src.models.qwen import QwenWrapper
    wrapper = QwenWrapper(model_path=model_path, adapter_path=adapter)
    try:
        return canary.score_questions(wrapper, questions, batch_size)
    finally:
        del wrapper
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def flat_fit_metrics(fit, prefix):
    return {f"{prefix}/{metric}/{key}": value for metric, values in fit["metrics"].items()
            for key, value in values.items()}


def flat_metrics(report, prefix):
    out = {}
    for group, values in report["groups"].items():
        for key, value in values.items():
            out[f"{prefix}/{group}/{key}"] = value
    for metric, values in report["difference"].items():
        for key, value in values.items():
            out[f"{prefix}/difference/{metric}/{key}"] = value
    return out


def run(cfg):
    from transformers import AutoTokenizer

    from src.eval.predictions import save_json
    from src.models.qwen import DEFAULT_MODEL_PATH
    from src.training.train import RunAlreadyComplete, is_done, output_dir, resolve_gpu_hourly_usd, train
    from src.utils import paths
    from src.utils import wandb_logging as wl

    settings = canary_settings(cfg)
    result_path = paths.EVAL_DIR / cfg["run_name"] / "canary" / "result.json"
    if result_path.exists():
        print(f"[canary] already scored: {result_path}")
        saved = json.loads(result_path.read_text())
        print(json.dumps({k: saved.get(k) for k in ("report", "training_fit")}, indent=2))
        return

    patients = canary.generate_patients(settings["canary_patients"], settings["canary_planted"],
                                        settings["canary_seed"])
    train_questions, test_questions = canary.generate_questions(patients, settings["canary_train_copies"],
                                                                settings["canary_seed"])
    manifest = canary.manifest(patients, train_questions, test_questions, settings)
    out = output_dir(cfg)
    write_manifest(out / "canaries.json", manifest)

    model_path = Path(cfg["model_path"] or DEFAULT_MODEL_PATH)
    if not is_done(cfg):
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        examples = build_training_set(cfg, settings, train_questions, tokenizer)
        try:
            train(cfg, train_examples=examples)
        except RunAlreadyComplete:
            pass
    adapter = final_adapter(out)

    batch_size = cfg["eval_batch_size"]
    print(f"[canary] scoring {len(test_questions)} test and {len(train_questions)} planted training questions "
          f"with {adapter} and with the base model", flush=True)
    n_test = len(test_questions)
    both = {"trained": score_model(model_path, adapter, test_questions + train_questions, batch_size),
            "base": score_model(model_path, None, test_questions + train_questions, batch_size)}
    scored = {name: rows[:n_test] for name, rows in both.items()}
    train_scored = {name: rows[n_test:] for name, rows in both.items()}
    reports = {name: canary.canary_report(rows, manifest) for name, rows in scored.items()}
    fit = canary.training_fit_report(train_scored["base"], train_scored["trained"], manifest)
    metadata = json.loads((adapter / "metadata.json").read_text())
    result = {"run_name": cfg["run_name"], "adapter": str(adapter), "step": metadata["step"],
              "tokens_seen": metadata["tokens_seen"], "settings": settings,
              "report": reports["trained"], "base_model_report": reports["base"], "training_fit": fit,
              "scores": scored, "train_scores": train_scored, "manifest": manifest,
              "note": "Synthetic canaries in one fixed template; raw (not temperature-scaled) probabilities."}
    save_json(result_path, result)

    with wl.start_run(f"{cfg['run_name']}-canary-eval", {**cfg, "adapter": str(adapter)}, job_type="eval",
                      group=cfg["wandb_group"], tags=[*cfg["wandb_tags"], "canary-eval"],
                      gpu_hourly_usd=resolve_gpu_hourly_usd(cfg, wl._gpu_name())) as logger:
        logger.run.summary.update({**flat_metrics(reports["trained"], "canary"),
                                   **flat_metrics(reports["base"], "canary_base"),
                                   **flat_fit_metrics(fit, "canary_training_fit")})
    print(json.dumps({"report": reports["trained"], "base_model_report": reports["base"],
                      "training_fit": fit}, indent=2))
    print(f"[canary] saved {result_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML config, e.g. configs/canary.yaml")
    parser.add_argument("overrides", nargs="*", help="key=value overrides")
    args = parser.parse_args()
    run(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
