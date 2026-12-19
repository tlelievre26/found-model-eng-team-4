# found-model-eng-team-4
A trustworthy small model for medical question answering (Foundation Model Engineering, Team 4, topic #22).

We fine-tune `Qwen/Qwen3-4B-Instruct-2507` with answer-only QLoRA on public data (MedMCQA train), on a single
GPU. We then measure, at 32 checkpoints evenly spaced in training tokens, how accuracy, calibration (ECE, before
and after temperature scaling), selective accuracy and abstention change with compute. Evaluation uses MedMCQA
(held-out test), MedQA (cross-dataset transfer) and MedAbstain (abstention). Serving cost and memorization are
also measured. These benchmarks do not establish clinical safety, and they do not check generated explanations.

- [Setup](#setup): environment, base model, datasets
- [Reproducing the results](#reproducing-the-results): one command per table and figure, and which need a GPU
- [Data, model weights and results: links](#data-model-weights-and-results-links): nothing large is committed

## Data, model weights and results: links

No model weights, datasets, checkpoints, predictions or credentials are committed to this repo. Each is
downloaded from its source or kept outside git:

| What | Where | Notes |
|---|---|---|
| Base model | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), revision `cdbee75f17c01a7cc42f958dc650907174af0554` | Apache-2.0. Downloaded in [Setup](#3-download-the-base-model) |
| MedMCQA | [openlifescienceai/medmcqa](https://huggingface.co/datasets/openlifescienceai/medmcqa), revision `91c6572c454088bf71b679ad90aa8dffcd0d5868` | Apache-2.0. Training data and held-out test set. Downloaded by the dataset build |
| MedQA (4 options, English) | [GBaker/MedQA-USMLE-4-options](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options), revision `0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18`; original: [jind11/MedQA](https://github.com/jind11/MedQA) | MIT. Cross-dataset transfer. Downloaded by the dataset build |
| MedAbstain | [sravanthi6m/MedAbstain](https://github.com/sravanthi6m/MedAbstain), at the fixed revision in `scripts/download_medabstain.py` | **CC-BY-NC 4.0: never re-uploaded or redistributed by us.** Downloaded from upstream by the dataset build |
| Trained LoRA adapters, per-question predictions, benchmark results | The team's shared storage (`FME_SHARED_DIR`), not published | 32 main-run adapters at about 264 MB each. Available to the teaching staff on request |
| Run logs and aggregate metrics | W&B project [`tjl2152-columbia-university/FME-project`](https://forge.coreweave.com/wandb/tjl2152-columbia-university/FME-project) | Every training, evaluation and benchmark run, with GPU type, wall-clock time and peak memory |

## Setup

Python 3.11+ and, for anything that runs the model, a CUDA GPU with bf16 support and at least 24 GB of memory
(see [Which results need a GPU](#which-results-need-a-gpu)).

### 1. Clone and install

```bash
git clone git@github.com:tlelievre26/found-model-eng-team-4.git
cd found-model-eng-team-4
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev,plots]"
```

Install torch from PyTorch's CUDA 12.6 index first, as above. `pyproject.toml` pins the version but can't choose the CUDA build, and the default PyPI wheel may need a newer NVIDIA driver than some machines have (Insomnia's A6000 nodes support CUDA up to 12.9). The CUDA 12.6 build runs on both the L4 VM and Insomnia. Check with `nvidia-smi` and `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

`-e` installs the package in editable mode, so your code changes take effect without reinstalling. Dependencies are pinned to exact versions in [`pyproject.toml`](pyproject.toml) — change them only through a PR so everyone stays on the same stack. The `plots` extra (matplotlib) is only needed for the figures.

### 2. Choose the shared directory

Every input and output (model, data, checkpoints, predictions, benchmark results) lives under one folder outside
git, set by `FME_SHARED_DIR` (default `/shared`, the team VM's folder). Anywhere else, point it at an empty folder:

```bash
export FME_SHARED_DIR=~/fme_shared
export HF_HOME=$FME_SHARED_DIR/models
```

```
$FME_SHARED_DIR/
  models/        # base model weights (HF_HOME points here so nobody re-downloads)
  data/          # raw downloads + processed splits + manifest.json
  checkpoints/   # training run outputs: LoRA adapters, metadata.json, calibration.json
  eval/          # per-question predictions and batch-evaluation summaries
  benchmarks/    # L4 training and serving benchmark results
```

### 3. Download the base model

At the pinned revision, into the folder the code loads it from (`src/models/qwen.py`). Training and evaluation
check the revision and stop on a mismatch.

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --local-dir "$FME_SHARED_DIR/models/Qwen3-4B-Instruct-2507"
```

### 4. Build the datasets

Downloads MedMCQA, MedQA and MedAbstain at their pinned revisions, builds the deduplicated splits (including
MedMCQA `hp_dev`, `calib` and `thresh`) and records checksums in `data/manifest.json`. CPU only, needs network
access. Details are in [Building the datasets](#building-the-datasets).

```bash
python -m scripts.build_all_datasets
```

### 5. Set up your API keys
Keys live in your own `~/.bashrc` — **never commit them**. Run each command below and paste your key when prompted. The key isn't shown on screen or saved to your shell history.

```bash
read -rsp "W&B API key: " key && echo "export WANDB_API_KEY=$key" >> ~/.bashrc && unset key && echo
```

```bash
read -rsp "Hugging Face token: " key && echo "export HF_TOKEN=$key" >> ~/.bashrc && unset key && echo
```

Then reload your shell:

```bash
source ~/.bashrc
```

Get your keys from https://wandb.ai/authorize and https://huggingface.co/settings/tokens. Without a W&B account,
set `WANDB_MODE=disabled` (or `offline`): every script still runs and writes its results to `FME_SHARED_DIR`.

### 6. Check it works

```bash
python -c "from src.utils import paths; print(paths.MODELS_DIR, paths.DATA_DIR, paths.CHECKPOINTS_DIR)"
pytest                          # CPU only, a few minutes
```

### On the team VM and on Insomnia

- **Team VM (GCP `g2-standard-4`, one NVIDIA L4).** `/shared` already holds the model and data, so skip steps 2–4.
  Connect with `gcloud compute ssh <vm-name> --zone <zone>` (VM setup is tracked in #2), clone into your own
  home directory, and set `HF_HOME` once:
  ```bash
  echo 'export HF_HOME=/shared/models' >> ~/.bashrc && source ~/.bashrc
  ```
- **Insomnia (Columbia HPC, Slurm).** GPU work goes through the wrappers in `scripts/slurm/`, which request one
  RTX A6000 on `pmg1`, set `FME_SHARED_DIR` and `HF_HOME`, activate the team environment and pass
  `gpu_hourly_usd=0`. Submit them from the repo root with `sbatch`.

## Reproducing the results

Run the steps in order: each uses the outputs of the ones before it. Every step writes under `FME_SHARED_DIR`.
Re-running a step's command resumes it or skips the finished parts. `python scripts/check_outputs.py` checks
that every output exists (see [Checking that every result exists](#checking-that-every-result-exists)).

| # | Result (table or figure) | Command | GPU? | Our run: hardware and time | Output under `FME_SHARED_DIR` |
|---|---|---|---|---|---|
| 1 | Dataset splits and sizes | `python -m scripts.build_all_datasets` | No | CPU | `data/manifest.json` |
| 2 | Hyperparameter sweep: base model and 9 trials on MedMCQA `hp_dev` ([tuning_setup.md](docs/tuning_setup.md)) | `python scripts/run_sweep.py --sweep configs/sweep.yaml` | Yes | RTX A6000, 7.4 GPU-hours | `checkpoints/sweep-v1/summary.json`, `baseline_eval.json` |
| 3 | Main run statistics ([main_run.md](docs/main_run.md)) | `python scripts/train.py --config configs/main.yaml` | Yes, ≥ 24 GB | RTX A6000, 12.3 GPU-hours, peak 20.1 GB | `checkpoints/main-answer-only/step-*/` (32 adapters, `metadata.json`) |
| 4 | Temperature and abstention threshold per model ([calibration_selective.md](docs/calibration_selective.md)) | `python scripts/calibrate.py --run-dir "$FME_SHARED_DIR/checkpoints/main-answer-only"` | Yes | RTX A6000, about 2 min per model (about 1 hour) | `calibration.json` per checkpoint, `eval/base-model/calibration.json` |
| 5 | Results per checkpoint on MedMCQA test, MedQA test and MedAbstain, with 95% bootstrap intervals; trustworthy targets ([batch_eval.md](docs/batch_eval.md)) | `python scripts/evaluate_checkpoints.py --run-dir "$FME_SHARED_DIR/checkpoints/main-answer-only"` | Yes (scoring) | RTX A6000, 4.1 hours | `eval/main-answer-only/batch-eval/<time>/summary.csv`, `targets.csv` |
| 5b | The same tables, recomputed from the saved predictions | add `--metrics-only` to step 5 | **No** | CPU, a few minutes | a new `batch-eval/<time>/` folder |
| 6 | Figures: core metrics against tokens, MedAbstain outcomes, risk–coverage curves, training curves | `python scripts/generate_plots.py` (once before it, from a machine with W&B access: `python scripts/plotting/plot_training_curves.py --export-loss`) | **No** | CPU, under a minute | `plots/*.png` in the repo (gitignored); the export writes `checkpoints/main-answer-only/train_loss.csv` |
| 7 | Planted-canary memorization | `python scripts/canary_memorization.py --config configs/canary.yaml` | Yes | RTX A6000, 0.8 GPU-hours of training, then scoring | `eval/canary-memorization/canary/result.json` |
| 8 | L4 training throughput and peak memory ([benchmarks](scripts/benchmarks/README.md)) | `python scripts/benchmarks/training_throughput.py` | Yes, **an L4** | NVIDIA L4, 30–45 min | `benchmarks/training-throughput-L4-<time>/result.json` |
| 9 | L4 serving: latency, peak memory, cost per 1,000 questions ([benchmarks](scripts/benchmarks/README.md)) | `python scripts/benchmark_serving.py --adapter "$FME_SHARED_DIR/checkpoints/main-answer-only/step-004943" --n 1000` | Yes, **an L4** | NVIDIA L4, a few minutes | `benchmarks/serving-L4-<time>/result.json` |
| 10 | MedAbstain base-model results ([medabstain_eval.md](docs/medabstain_eval.md)) | `python scripts/evaluate_medabstain.py --variant <NA\|A\|NAP\|AP> --calibration "$FME_SHARED_DIR/eval/base-model/calibration.json"` | Yes | RTX A6000 | `eval/base-model/medabstain-*.jsonl` (also covered by step 5) |

The reported numbers come from the batch evaluation `eval/main-answer-only/batch-eval/20261207T201135683872Z/`.
Step 6 draws the report's figures from it with
`python scripts/generate_plots.py --summary "$FME_SHARED_DIR/eval/main-answer-only/batch-eval/20261207T201135683872Z/summary.json"`
(see [Reproducing the figures](#reproducing-the-figures)).

On Insomnia, steps 2–5 and 7 have Slurm wrappers that take the same arguments:

```bash
sbatch scripts/slurm/sweep.sbatch configs/sweep.yaml
sbatch scripts/slurm/train.sbatch configs/main.yaml
sbatch scripts/slurm/calibrate.sbatch --run-dir "$FME_SHARED_DIR/checkpoints/main-answer-only"
sbatch scripts/slurm/evaluate_checkpoints.sbatch --run-dir "$FME_SHARED_DIR/checkpoints/main-answer-only"
sbatch scripts/slurm/canary.sbatch configs/canary.yaml
```

### Which results need a GPU

- **No GPU:** the dataset build (step 1), every table recomputed from saved predictions (step 5b), all figures
  (step 6), `scripts/check_outputs.py` and the test suite (`pytest`). With a copy of our shared directory, the
  per-checkpoint results, the targets and all figures can be recomputed this way without running the model, and
  the other tables read from the saved `summary.json`, `metadata.json` and `result.json` files.
- **Any CUDA GPU with bf16 and at least 24 GB:** training, calibration, scoring and the canary test (steps 2–5,
  7, 10). Training peaks at 20.1 GB; scoring at about 5 GB. Our runs used an RTX A6000 (48 GB) on Insomnia. On
  an L4 expect training to take about 1.75 times as long (636 tokens/s against the main run's 1,116).
- **Specifically an NVIDIA L4:** the two hardware benchmarks (steps 8 and 9), because they measure the L4 that the
  proposal's budget is priced on. Run them with no other process on the GPU.
- **GPU price.** Runs log an estimated dollar cost at the L4's $0.71/hour. On any other GPU, pass the real price,
  or 0 for unbilled time: `gpu_hourly_usd=0` for `train.py`, `run_sweep.py`, `canary_memorization.py` and the
  training benchmark, and `--gpu-hourly-usd 0` for `calibrate.py` and `evaluate_checkpoints.py`. Training refuses
  to start on a non-L4 GPU without it. The Slurm wrappers already pass 0.
- Scores shift slightly with the batch size, so keep the default evaluation batch size of 16 for reported numbers.

## Shared directory

### Rules for `/shared`
- **Don't delete or overwrite files you didn't create.** Ask the owner on Slack first.
- **Never re-upload MedAbstain anywhere.** Its license is CC-BY-NC; it stays in `/shared/data` only.
- **Point `HF_HOME` at `/shared/models`** so Hugging Face loads the shared copy of the base model (`Qwen/Qwen3-4B-Instruct-2507`) instead of downloading it again.

### Using `paths.py`
[`src/utils/paths.py`](src/utils/paths.py) is the **only** place shared paths are defined. Never hard-code `/shared/...` anywhere else — import from `paths` instead:

```python
from src.utils import paths

paths.SHARED_DIR       # /shared
paths.MODELS_DIR       # /shared/models
paths.DATA_DIR         # /shared/data
paths.CHECKPOINTS_DIR  # /shared/checkpoints
```

The shared root comes from the `FME_SHARED_DIR` environment variable and defaults to `/shared`. On the VM you don't need to set anything. To run the code on another machine (e.g. your laptop), point it at a local folder with the same layout:

```bash
export FME_SHARED_DIR=~/fme_shared
```

If you need a new shared location (e.g. a new subfolder), add it to `paths.py` in a PR rather than building the path inline.

## Building the datasets

[`scripts/build_all_datasets.py`](scripts/build_all_datasets.py) builds every dataset in one go: it downloads MedAbstain, builds the MedMCQA and MedQA splits (excluding the MedAbstain test questions), validates the result and records it in `/shared/data/manifest.json` (git commit, library versions, dataset revisions, settings, file checksums, split sizes).

- **For the team, it is run once, on the team VM, from a clean `main`, into `/shared/data`.** Everyone else uses that build. **Team members don't run it themselves**: one build means everyone works with the same splits. To reproduce the project from scratch elsewhere, run it once into your own `FME_SHARED_DIR` ([Setup](#4-build-the-datasets)).
  ```bash
  python -m scripts.build_all_datasets
  ```
- **Other machines** (e.g. Insomnia) copy `/shared/data` into `$FME_SHARED_DIR/data` and check the copy against the manifest. A non-zero exit means the copy differs:
  ```bash
  FME_SHARED_DIR=/path/to/shared python -m scripts.build_all_datasets --verify-only
  ```
- **Rebuild only when a build setting changes** (the settings block in `src/data/medqa_datasets/data.py`, or the pinned dataset revisions), and **never once tuning has started**: a rebuild can change which questions are in each split. The script refuses to overwrite an existing build unless `--force` is given.

Details are in [`src/data/medqa_datasets/README.md`](src/data/medqa_datasets/README.md).

## Logging runs to W&B

Every training and eval run should log to the shared W&B project through [`src/utils/wandb_logging.py`](src/utils/wandb_logging.py). It records the full config, git commit, GPU type, wall-clock time, peak GPU memory, and estimated cost (hours × $0.71/hr for the L4 VM).

```python
from src.utils import wandb_logging as wl

with wl.start_run("lora-r16-lr2e-4", config):          # config: dict or dataclass
    tokens_seen = 0
    for step, batch in enumerate(loader, start=1):
        loss = train_step(batch)
        tokens_seen += int(batch["attention_mask"].sum())   # real tokens, not padding
        if step % 10 == 0:
            wl.log_train(step, tokens_seen, loss=loss, lr=scheduler.get_last_lr()[0])
        if step % 500 == 0:
            wl.log_eval({"accuracy": evaluate(model)})
# leaving the block logs the time / memory / cost summary, even if training crashes
```

For an eval-only script, use `wl.start_run(name, config, job_type="eval")` and call `wl.log_eval(...)`. You can also call `wl.start_run(...)` and `wl.finish_run()` yourself instead of using `with`.

What shows up in W&B:
- `train/*` and `eval/*`: your metrics plotted against optimizer step.
- `train_vs_tokens/*` and `eval_vs_tokens/*`: the same metrics plotted against tokens processed, so runs with different batch sizes or sequence lengths can be compared by compute.
- `perf/*`: GPU memory (allocated / reserved / peak), tokens per second, elapsed hours, running cost.
- Run summary: `gpu_name`, `wall_clock_hours`, `peak_gpu_mem_gb`, `est_cost_usd`, `final_step`, `total_tokens_seen`.

To check your setup, run the dummy script:

```bash
python scripts/wandb_smoke_test.py                       # logs a run to W&B
WANDB_MODE=disabled python scripts/wandb_smoke_test.py   # W&B off, prints the summary only
```

Use `WANDB_MODE=disabled` for quick local tests. Runs go to the `FME-project` project in the `tjl2152-columbia-university` team by default. To log somewhere else (e.g. a personal sandbox), set `WANDB_ENTITY` and/or `WANDB_PROJECT`, or pass `entity=` / `project=` to `start_run`.

## Training and the hyperparameter sweep

Answer-only QLoRA training (`scripts/train.py`) and the sequential sweep (`scripts/run_sweep.py`) share one
training function and the configs in `configs/` (`base.yaml`, `smoke.yaml`, `sweep.yaml`, `main.yaml`, and `canary.yaml` for the canary test). Any
config key can be overridden per run as `key=value`. Re-running the same command resumes an interrupted run.

```bash
python scripts/train.py --config configs/smoke.yaml                    # end-to-end check, a few minutes
python scripts/train.py --config configs/smoke.yaml run_name=smoke-r32 lora_rank=32
python scripts/run_sweep.py --sweep configs/sweep.yaml                 # baseline eval + 9 trials
```

On Insomnia, submit the same through Slurm from the repo root (one A6000 on `pmg1`):

```bash
sbatch scripts/slurm/train.sbatch configs/smoke.yaml [key=value ...]
sbatch scripts/slurm/sweep.sbatch configs/sweep.yaml
```

- [`docs/tuning_setup.md`](docs/tuning_setup.md): the grid, the fixed settings and why, the data budget,
  checkpoints, resume, hardware, and how to convert to L4 GPU-hours.
- [`docs/wandb_metrics.md`](docs/wandb_metrics.md): every metric the pipeline logs and what to look for.
- [`docs/medabstain_eval.md`](docs/medabstain_eval.md): MedAbstain evaluation: abstention and conformal metrics, how to run it, and base-model results.
- [`docs/batch_eval.md`](docs/batch_eval.md): batch evaluation of a run's base model and every checkpoint on all benchmarks, with bootstrap intervals and the compute needed to reach each target.

## MedMCQA Training Compute Estimate (Issue #13)

These numbers were computed after the fact, as part of #13, separately from the training pipeline (#7). The sweep and main-run budgets in `configs/` were set before them and did not use them.

Token counts were computed using the deduplicated MedMCQA training split, the shared `build_messages(ex, include_answer=True)` formatter, and the Qwen3-4B-Instruct-2507 tokenizer.

| Metric | Value |
|---|---:|
| Training examples | 158,146 |
| Total tokens per epoch | 11,861,451 |
| Mean tokens per example | 75.00 |
| Maximum tokens per example | 472 |
| Benchmark GPU | NVIDIA RTX A6000 |
| Derived training throughput | ~1,029 tokens/sec |
| Derived effective throughput | ~977 tokens/sec |
| Estimated training time per epoch | ~3.20 hours |
| Estimated GPU-hours per epoch (including overhead) | ~3.37 hours |
| Illustrative GPU price | $0.71/hour |
| Estimated cost per epoch | ~$2.39 |

### Methodology

Token counts include the question, answer options, assistant answer, and Qwen chat template tokens, without padding or truncation.

Throughput estimates are derived from the `lr5e-05_r32` sweep checkpoint, which processed 2,965,496 tokens in 0.80074 training hours and recorded 0.84311 GPU-hours.

The cost estimate assumes $0.71 per GPU-hour. The benchmark was performed on an NVIDIA RTX A6000, not the team's GCP NVIDIA L4. These values are illustrative and should not be interpreted as actual A6000 billing costs or measured L4 performance. L4-specific budgeting requires its own throughput benchmark.

## Checking that every result exists

Before writing up or plotting, check that every experimental output the report relies on is in the shared
directory. Nothing is run or written; it exits 1 and lists what is missing if anything is:

```bash
python scripts/check_outputs.py
```

| Item | Produced by |
|---|---|
| Data build (matches its `manifest.json`) | `scripts/build_all_datasets.py` |
| Hyperparameter sweep (baseline eval, summary, all 9 trials) | `scripts/run_sweep.py configs/sweep.yaml` |
| Main training run (all 32 kept checkpoints with compute records) | `scripts/train.py configs/main.yaml` |
| Calibration (temperature and threshold for the base model and every checkpoint) | `scripts/calibrate.py` |
| Held-out evaluation (test predictions and summary for every model) | `scripts/evaluate_checkpoints.py` |
| Trustworthy targets (`targets.csv`) | `scripts/evaluate_checkpoints.py` |
| L4 training benchmark | `scripts/benchmarks/training_throughput.py` |
| L4 serving benchmark (the full 1,000-question run) | `scripts/benchmark_serving.py` |
| Canary memorization result | `scripts/canary_memorization.py` |

Run it where all outputs have been gathered: the L4 benchmarks are produced on the team VM, the training and
evaluation runs on Insomnia. Optional extensions are not checked.

## Reproducing the figures

All four results figures are drawn from saved outputs by one command; no model is run. It needs
the plotting extra and, under the shared directory (`FME_SHARED_DIR`, `/shared` on the VM):

- the batch evaluation of the main run (`scripts/evaluate_checkpoints.py`, #26): its
  `eval/main-answer-only/batch-eval/<timestamp>/summary.json` and the per-question test predictions in
  `eval/base-model/` and `eval/main-answer-only/step-*/`;
- the run's checkpoint `metadata.json` files in `checkpoints/main-answer-only/step-*/` (for tokens per epoch);
- the run's `evals.jsonl` (hp_dev evaluations during training), `config.json` and `DONE` in
  `checkpoints/main-answer-only/`, written by `scripts/train.py`;
- the run's training loss, `checkpoints/main-answer-only/train_loss.csv`. Training loss is only logged to W&B, so
  export it once from a machine that can reach W&B, and keep the file with the run:

  ```bash
  python scripts/plotting/plot_training_curves.py --export-loss   # reads the run id from DONE
  ```

```bash
pip install -e ".[dev,plots]"
python scripts/generate_plots.py                  # newest batch-eval summary of main-answer-only, into plots/

# the exact summary behind the report's figures
python scripts/generate_plots.py \
  --summary "$FME_SHARED_DIR/eval/main-answer-only/batch-eval/20261207T201135683872Z/summary.json"
```

The script checks every input of every figure first. If anything is missing, it draws nothing and exits with
an error that lists all of it. It also recomputes each risk–coverage curve's AURC and selective accuracy at
80% coverage from the predictions and stops if they don't match the summary. Use `--output-dir <dir>` to write
elsewhere. The PNGs go to `plots/` (gitignored):

| File | Figure | Script for just this figure |
|---|---|---|
| `core_metrics.png` | Accuracy, ECE, selective accuracy and coverage against training tokens, on MedMCQA test, MedQA test and MedAbstain NA, with 95% bootstrap intervals | `scripts/plotting/plot_core_metrics.py` |
| `medabstain_bars_step004943_scaled.png` | MedAbstain outcomes at the end of epoch 1 (step 4,943) for the four variants, and the change in abstention rate under perturbation across training | `scripts/plotting/plot_medabstain_bars.py` |
| `risk_coverage.png` | Risk–coverage curves on the three test sets for the base model and the ¼, ½, ¾ and 1 epoch checkpoints | `scripts/plotting/plot_risk_coverage.py` |
| `training_curves.png` | Training loss and MedMCQA `hp_dev` accuracy, NLL and ECE during the main run, against training steps, with the best hp_dev value of each starred | `scripts/plotting/plot_training_curves.py` (`--output <file>.svg` or `.pdf` for a vector copy) |

In the held-out figures, confidence is temperature-scaled throughout (one temperature per model, fit on MedMCQA
`calib`; the ECE panel also shows unscaled ECE), and abstention uses the threshold chosen on MedMCQA `thresh`.
Neither split appears in any figure. The training-curves figure shows the hp_dev evaluations made during training,
unscaled; hp_dev was used to choose the hyperparameters, so those curves are for monitoring, not reported results.
These are benchmark results; they do not establish clinical safety.

## Team usage rules
- **Work on a branch.** Everyone works in their **own** clone in their home directory — never edit someone else's checkout. Create a branch for your work, and merge into `main` through a pull request.
- **Large files go in `/shared`, never in git.** This includes data, model weights, and checkpoints. MedAbstain's license (CC-BY-NC) means we must not re-upload it.
- **There is one GPU — share it.**
  - Check `nvidia-smi` before starting anything.
  - Run long jobs inside `tmux` so they survive disconnects (`tmux new -s <name>`, detach with `Ctrl-b d`, reattach with `tmux attach -t <name>`).
  - If the GPU is unavailable, please message in the Slack to coordinate.
- **Don't delete or overwrite files in `/shared` that you didn't create.**
- **API keys stay out of the repo.** Keep W&B and Hugging Face keys in your own environment or a git-ignored `.env`.
- **Stop the VM when you're done** and nobody else is using it — it costs money while running.

## Repo layout

```
src/              # importable package (import as `src`, e.g. `from src.utils import paths`)
  data/           # dataset loading + prompt formatting
  models/         # model wrapper
  training/       # training script(s)
  eval/           # evaluation + metrics
  utils/          # W&B logging, paths, misc helpers
configs/          # YAML config files for runs
scripts/          # entry points you run from the command line
tests/            # quick checks (pytest)
```
