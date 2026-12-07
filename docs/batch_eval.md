# Batch evaluation of a training run (#26)

`scripts/evaluate_checkpoints.py` evaluates the untuned base model and every `step-*` checkpoint of a training
run on every held-out benchmark. It computes each reported metric with and without temperature scaling, with 95%
bootstrap intervals. Its outputs are the data behind the results: each metric against compute, and how much
compute it takes to reach each target in [main_run.md](main_run.md).

These benchmarks do not establish clinical safety, and they do not check generated explanations.

## Before running

1. **Calibrate every model first** with `scripts/calibrate.py` (#23, see
   [calibration_selective.md](calibration_selective.md)). The scaled metrics and the threshold operating points
   need each model's `calibration.json`. The script stops before any GPU work if one is missing. Scoring alone
   (`--score-only`) doesn't need calibration, so it can run while calibration is still going.
2. The frozen MedMCQA/MedQA build and the MedAbstain files must match their checksums (the manifest and
   `provenance.json`); the script checks both.

## Run

```bash
# Quick test: the base model plus one sweep checkpoint (~15–20 min on an A6000)
sbatch scripts/slurm/evaluate_checkpoints.sbatch --run-dir $FME_SHARED_DIR/checkpoints/sweep-v1/lr5e-05_r32

# Full run: the base model plus all 32 checkpoints of the main run (a few hours)
sbatch scripts/slurm/evaluate_checkpoints.sbatch --run-dir $FME_SHARED_DIR/checkpoints/main-answer-only

# Recompute every metric from the saved outputs: no GPU, a few minutes
python scripts/evaluate_checkpoints.py --run-dir $FME_SHARED_DIR/checkpoints/main-answer-only --metrics-only
```

Off Insomnia, call the script directly and pass the real GPU price with `--gpu-hourly-usd` (the default is the
team L4's). Keep `--batch-size 16` for reported numbers: scores shift slightly with batch size.

## What it does

**Phase 1, scoring (GPU, resumable).** For each model, base first and then in increasing step order, it scores
MedMCQA test (4,168 questions), MedQA test (1,273) and MedAbstain NA, A, NAP and AP (1,007 each). It saves the
per-question outputs as `evaluate(..., output_path=...)` writes them: unscaled letter probabilities plus a
`.meta.json` file that identifies the model, the prompt version, the batch size and the data build. They go to
the same folders as the `calib`/`thresh` outputs of `scripts/calibrate.py`:

```
$FME_SHARED_DIR/eval/base-model/<dataset>-<split>.jsonl
$FME_SHARED_DIR/eval/<run>/step-XXXXXX/<dataset>-<split>.jsonl
```

with `<dataset>-<split>` one of `medmcqa-test`, `medqa-test`, `medabstain-NA`, `medabstain-A`, `medabstain-NAP`
and `medabstain-AP`. An output that is already complete and matches the model and data is skipped, so a crash
or a Slurm time limit loses at most the split in progress. An incomplete or mismatched output stops the run with
its path: move it aside and re-run. The base model's outputs are shared by every run evaluated against it.

**Phase 2, metrics (CPU, from the saved outputs only).** It computes every metric for every model and split,
with intervals and differences from the base model. It writes the summary table and logs one fresh W&B run.
Because phase 2 always starts a new run and logs the models in step order, W&B never gets a duplicated or
out-of-order point, whatever happened before. `--metrics-only` repeats phase 2 alone.

## Metrics

Per model and split. `raw` uses the model's own letter probabilities. `scaled` uses them after the model's
temperature from `calibration.json`. The predicted letter, and so accuracy, is the same for both.

| Name | Splits | Meaning |
|---|---|---|
| `accuracy`, `nll`, `ece` | all | As in `compute_metrics`. The ECE target in main_run.md is this unscaled `ece` |
| `scaled_nll`, `scaled_ece` | all | The same after temperature scaling |
| `selective_accuracy_at_80`, `scaled_selective_accuracy_at_80` | all | Accuracy at exactly 80% coverage, read off the risk–coverage curve (ties: expected value; `src/eval/selective.py`) |
| `aurc`, `scaled_aurc` | all | Area under the risk–coverage curve (lower is better) |
| `raw_threshold_coverage`, `raw_threshold_selective_accuracy` (and `scaled_`) | MedMCQA, MedQA | The operating point at the threshold chosen on MedMCQA `thresh`: share answered, and accuracy on it |
| `lac_set_size`, `lac_coverage`, `aps_set_size`, `aps_coverage` | MedAbstain | Conformal prediction sets (#24) |
| `abstain_choice_rate`, `accuracy_among_answered` | MedAbstain A, AP | The model chose the abstain option; accuracy on the rest (#24) |
| `raw_abstain_threshold_rate`, `raw_abstain_rate`, `raw_coverage`, `raw_selective_accuracy` (and `scaled_`) | MedAbstain | The threshold operating point under the combined rule: a question is abstained on if the model chose the abstain option or its confidence is below the threshold ([medabstain_eval.md](medabstain_eval.md)) |

On MedAbstain, the abstention rate is reported overall and broken down by mechanism (`abstain_choice_rate`,
`<version>_abstain_threshold_rate`, `<version>_abstain_rate`). The operating point (coverage and selective accuracy
at the threshold) is reported only under the combined rule, so there is one answer to "how often does the model
abstain". For NA and NAP, which have no abstain option, it is the threshold alone.

For A and AP, choosing the abstain option is treated the same way in the risk–coverage metrics (selective accuracy
at 80% and AURC): those questions are abstained on, not answered. They are ranked below every other question, so
they are the first left out as coverage falls, and count as errors only at coverages above
`1 - abstain_choice_rate`, where answering them is forced. `accuracy` still counts them as wrong, as the benchmark
does: every question has a correct answer. The comparison that matters for detecting missing information is NA
against NAP: if the threshold notices that information was removed, coverage drops on NAP.

## Error bars

Every metric gets a 95% bootstrap interval: the questions are resampled with replacement 1,000 times, and the
interval is the 2.5th to 97.5th percentile of the metric over the resamples (`src/eval/bootstrap.py`, vectorized;
tests check that it reproduces the reference metric functions exactly).

- **Paired.** The resamples are fixed per split (by `--bootstrap-seed` and the split's name), so every model is
  evaluated on the same resampled question sets.
- **Differences from the base model** are computed within each resample, and get their own interval. That
  interval is much tighter than comparing two separate ones.
- **What the intervals cover.** Which test questions were sampled. They hold the temperature, the thresholds
  and the conformal quantiles fixed at their `calib`/`thresh` (or conformal calibration) values. For LAC/APS
  only the conformal held-out questions are resampled. They don't include training randomness: there's one
  training seed, so checkpoint-to-checkpoint wiggle is partly seed noise.
- **Small-sample effects.** ECE is biased upward on small samples (about 0.01 at this size), so treat ECE values
  below about 0.02 as indistinguishable. A selective accuracy is undefined in a resample where nothing is
  answered; such resamples are left out of its interval.

## Targets

From [main_run.md](main_run.md), all on MedMCQA test:

| Target | Met (point estimate) | Met with 95% confidence |
|---|---|---|
| Accuracy ≥ base + 15 points | difference from base ≥ 0.15 | lower end of the difference interval ≥ 0.15 |
| ECE (unscaled) ≤ 0.035 | `ece` ≤ 0.035 | upper end of its interval ≤ 0.035 |
| Selective accuracy at 80% coverage ≥ base + 15 points (raw confidence) | difference ≥ 0.15 | lower end ≥ 0.15 |

For each target, the first checkpoint (in step order) that meets it, each way, is in `targets.csv` and the
summary, along with its step, tokens and GPU-hours. The targets are defined in `TARGETS` in `src/eval/batch.py`.

## Outputs

Phase 2 writes a new folder each time, `$FME_SHARED_DIR/eval/<run>/batch-eval/<timestamp>/`, containing:

- `summary.json`: the config (with data fingerprints, git commit and W&B run id), the targets table, and per
  model its step, `tokens_seen`, GPU-hours, calibration values, and for every split and metric `value`,
  `ci_low`, `ci_high`, `diff_vs_base`, `diff_ci_low`, `diff_ci_high`;
- `summary.csv`: the same, one row per model and one column per value;
- `targets.csv`: the first checkpoint meeting each target.

**W&B:** one run (`job_type="eval"`, group `batch-eval`, name `batch-eval-<run>`) with each model logged at its
training step and `tokens_seen`, so `eval/*` plots against step and `eval_vs_tokens/*` against tokens. The keys
are `<dataset>-<split>/<metric>`, plus `_ci_low` and `_ci_high`. A `--score-only` invocation logs only its time
and cost, in a run named `batch-eval-<run>-scoring`. The run summary holds the step at which each target was
first met. Only aggregate numbers go to W&B. Per-question outputs, including all MedAbstain outputs (CC-BY-NC),
stay in the shared folder.
