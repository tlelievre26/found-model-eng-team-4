# Main answer-only run: settings and targets

The settings for the main QLoRA run and the "trustworthy" targets it is measured against. The targets were set
after the hyperparameter sweep (`sweep-v1`, hp_dev only) and before the main run and before any test-set
numbers. The pipeline itself is described in [tuning_setup.md](tuning_setup.md).

## Hyperparameters

**`learning_rate: 5e-5`, `lora_rank: 32`** (`lora_alpha` 64). This was the sweep trial with the best hp_dev NLL
after 1/4 epoch: accuracy 0.683, NLL 0.791, ECE 0.029, against the base model's 0.603 / 3.89 / 0.352. The top
four trials were within 0.014 NLL of each other. Of those, the lower learning rate is the safer choice for a long
run at a constant rate. All other settings are the `configs/base.yaml` defaults used in the sweep.

## Training schedule

| Setting | Value |
|---|---|
| Budget | `epochs: 4` (47.4M training tokens, about 19,800 optimizer steps) |
| Kept checkpoints | `checkpoints_per_epoch: 8`: 32 checkpoints, one every 1/8 epoch of tokens |
| hp_dev evaluation | `eval_every_epochs: 0.125`: at the same steps as the checkpoints |
| Expected time (A6000) | about 13–14 hours of training plus about 20 minutes of evaluation |
| Disk | about 8.5 GB of adapters (about 264 MB each at rank 32) |

The budget is 4 epochs because the model is expected to converge within that time. The sweep reached most of
its gain within a quarter of an epoch. Eight checkpoints per epoch keep that early part of the curve resolved.

The hp_dev evaluations during training are for monitoring only. Reported numbers come from evaluating every
kept checkpoint (and the base model) on the held-out test sets afterwards. Temperature is fit on `calib` and the
abstention threshold is chosen on `thresh`.

**Sanity check:** the first 1/4 epoch uses the same settings and seed as the sweep trial `lr5e-05_r32`. The
1/4-epoch hp_dev evaluation should land close to that trial's accuracy 0.683 and NLL 0.791. (It landed at 0.672
and 0.802: close, though not identical.)

## Run statistics

The run `main-answer-only` finished on 2026-12-02 in one Slurm job on an NVIDIA RTX A6000 (W&B run `2mvmtb6m`,
commit `8c90b9c`, clean working tree, no resumes). The figures come from the final checkpoint's `metadata.json`,
the training log and `sacct`.

| | Value |
|---|---|
| Training data | 4 epochs: 19,772 optimizer steps, 632,584 examples, 47,445,804 tokens (11.86M per epoch) |
| Slurm job, start to end | 12 h 18 min |
| GPU-hours (training process) | 12.29 |
| Training only | 11.81 hours (about 2.95 hours per epoch) |
| Everything else | 0.48 hours: model loading, 32 hp_dev evaluations, checkpoint saving |
| Throughput (A6000, training time only) | **1,116 tokens/s**, about 14.9 questions/s, 0.47 optimizer steps/s |
| Peak GPU memory | 20.10 GB |
| Kept checkpoints | 32, one every 1/8 epoch; the last is the final checkpoint at step 19,772 |
| Checkpoint size | 264 MB each (252 MiB), almost all of it the rank-32 adapter. 8.46 GB in total (7.9 GiB) |

Throughput is non-padding tokens divided by training time, the same definition as `tokens_seen`. It was faster
than the sweep's 950–1,030 tokens/s on the same kind of GPU. These are A6000 numbers. The L4 equivalent needs
the throughput measured on the L4 (#27): L4-hours = tokens ÷ L4 tokens/s ÷ 3600.

The rolling resume state (`resume.pt`, about 380 MB) is deleted at the end of the run and is not included above.

## Targets

All targets are measured on the MedMCQA test set (the official validation set). "+15" means 15 percentage points
above the untuned base model measured the same way on the same split.

| Metric | Target | Estimate from hp_dev |
|---|---|---|
| Accuracy | base model + 15 points | base 0.603 → about 0.75 |
| ECE (15 bins, before temperature scaling) | ≤ 0.035 | sweep trial: 0.029 at 1/4 epoch |
| Selective accuracy at 80% coverage | base model + 15 points | base 0.669 → about 0.82 |

**Rationale.**
- **Accuracy.** The sweep gained 8 points in a quarter of an epoch, so 15 points is a reasonable goal for a
  4-epoch run.
- **ECE.** The sweep trial was already at 0.029 after a quarter of an epoch. Calibration can get worse as
  training continues, so the goal is for ECE to stay near that level. The target allows 0.006 above the sweep
  value as a margin for sampling noise (see Notes). ECE after temperature scaling is reported alongside it.
- **Selective accuracy.** The same +15 points as accuracy. The 80% coverage level was chosen arbitrarily. It is
  read off the risk–coverage curve at exactly 80% coverage, so every model is compared at the same coverage.
  Selective accuracy and coverage when the threshold is chosen on `thresh` are reported separately.

**Notes.**
- The hp_dev estimates are a guide only. The test targets use the base model's test numbers, which are not
  measured yet. The base model's selective accuracy at 80% coverage on hp_dev (0.669, raw confidence) comes
  from `scripts/evaluate.py --split hp_dev --output ...`.
- With about 4,200 test questions, ECE has a noise floor of roughly 0.01. A checkpoint near 0.035 may still
  fall on either side of the target by chance.
- These benchmarks do not establish clinical safety.

## Launch

From an up-to-date, clean `main` on Insomnia:

```bash
sbatch scripts/slurm/train.sbatch configs/main.yaml
```

Outputs go to `$CHECKPOINTS_DIR/main-answer-only/`. Re-running the same command resumes the run.
