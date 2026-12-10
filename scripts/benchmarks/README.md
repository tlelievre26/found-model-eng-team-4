# Hardware benchmarks

## Serving latency, memory and cost on the L4 (#28)

`scripts/benchmark_serving.py` measures the chosen LoRA checkpoint through `QwenWrapper`, using the local
4-bit base model and its calibration file. It uses the first 1,000 MedMCQA `test` questions by sorted string ID.
It measures scoring only; no text is generated and no accuracy is computed.

### Before running

- Use an NVIDIA L4 with no other GPU jobs. Check `nvidia-smi` and coordinate with the training benchmark (#27).
- Use the checkpoint agreed on by the team. The last training checkpoint is not automatically selected.
- The shared wrapper must support `calibration_path` from #23 and return its boolean `abstain` flag.
  The current wrapper without that feature is rejected before model loading.
- The checkpoint folder needs its adapter weights, `adapter_config.json`, `metadata.json` and
  `calibration.json`. Model weights, data and checkpoints stay in the shared directories.
- Use the frozen data build and the same base-model revision and prompt as training.

From your clone on the VM, after activating the team's environment:

```bash
nvidia-smi
python -m scripts.build_all_datasets --verify-only
wandb login

# Set this to the checkpoint selected by the team.
CHECKPOINT=/shared/checkpoints/main-answer-only/step-XXXXXX
python scripts/benchmark_serving.py --adapter "$CHECKPOINT" --n 1000
```

Optional arguments:

- `--calibration-path /path/to/calibration.json`: load a calibration file outside the checkpoint folder.
  It must belong to that checkpoint; the shared wrapper validates its contents.
- `--model-path /path/to/Qwen3-4B-Instruct-2507`: override the shared local base-model directory.
- `--n 32`: a short smoke run. Results with `n != 1000` are marked `smoke` and are not the reported benchmark.
- `--output /path/to/new-result.json`: choose a new aggregate result file. Existing files are preserved.

For a run without W&B uploads:

```bash
WANDB_MODE=disabled python scripts/benchmark_serving.py --adapter "$CHECKPOINT" --n 32
```

### Measurements and output

- **Cold start:** model, adapter and calibration loading through a fresh wrapper, with CUDA synchronized
  before and after. This measures model loading into the process/GPU, without flushing OS disk caches.
  Imports, data loading, input checks and W&B initialization are outside this measurement.
- **Batch 1:** 20 warm-up questions, then one timed scoring call for each question. p50 and p95 use linear
  interpolation. Timings include prompt formatting, tokenization, transfers, scoring and calibration.
- **Batch 16:** another 20 warm-up questions, then the same full workload scored at batch size 16, including
  any partial final batch. Throughput is the number of questions divided by elapsed seconds.
- **Memory:** allocated and reserved peaks in GiB for loading and each measured batch size. Warm-up is
  excluded from the scoring peaks; those counters retain the model's current allocation. The overall peak
  is the maximum of loading and the two measured scoring phases.
- **Cost:** `seconds / n * 1000 / 3600 * DEFAULT_GPU_HOURLY_USD`, separately for batch 1 and batch 16.
  Batch 1 uses the sum of all per-question durations, not p50 or p95. Cold start and warm-up are reported
  separately from steady scoring cost. The hourly price is the team's existing default.
- **Tokens:** for each batch size, `prompt_tokens` (non-padding, the project's token definition) and
  `padded_tokens` (rows × longest prompt in each batch, summed: what the forward passes compute), with
  `tokens_per_second` and `padded_tokens_per_second`. They are counted with `QwenWrapper.count_tokens`,
  which tokenizes and batches exactly as `score_batch` does, once before warm-up, so counting is outside
  every timing. At batch 1 the two counts are equal.

### Estimating evaluation cost on the L4

Use `batch_16.padded_tokens_per_second`: `evaluate()` scores at batch 16, and the GPU computes the padding
too. Questions per second do not transfer between datasets, because MedQA and MedAbstain prompts are about
three times longer than MedMCQA's. Padded tokens also capture how much of each batch is padding, which differs
between sets: batches are not grouped by length, and padding adds 59–89% to the prompt tokens of our eval sets
(65% for the benchmark workload). For any set of questions:

```python
from src.utils.compute import tokens_to_cost

counts = wrapper.count_tokens(examples, batch_size=16)   # CPU only; no forward pass
estimate = tokens_to_cost(counts["padded_tokens"], result["batch_16"]["padded_tokens_per_second"])
# estimate == {"gpu_hours": ..., "usd": ...} at DEFAULT_GPU_HOURLY_USD
```

Add `cold_start.seconds` once per model load (each checkpoint evaluated in a fresh process). The rate is
measured on short MedMCQA prompts. A 4B model's cost is close to linear in tokens at these lengths, but not
exactly, so treat estimates for long-prompt sets as approximate. Evaluating the base model without an adapter
is slightly faster than the benchmark, which loads one.

Results are saved to `paths.BENCHMARKS_DIR / serving-L4-<UTC time> / result.json`. The W&B run uses
`job_type="serving"`, group `benchmarks`, and the `L4` and `serving` tags. Metrics have the `serving/` prefix.
The result includes the checkpoint and calibration identity, workload ID hash, data manifest hash, code
revision, GPU and library versions. Only aggregate measurements are saved; questions and predictions are
not written or uploaded.

### Results

Actual L4 measurements are pending the selected checkpoint, #23 calibration support and VM access.
After the full run, replace the pending entries below using `result.json` and add the W&B run link.

| Measurement | L4 result |
|---|---|
| Checkpoint / calibration SHA-256 | Pending |
| Date / W&B run | Pending |
| Questions | 1,000 MedMCQA test questions, sorted by ID |
| Cold start (seconds) | Pending |
| Batch 1 latency p50 / p95 (ms) | Pending |
| Batch 1 questions/s / USD per 1,000 | Pending |
| Batch 16 questions/s / USD per 1,000 | Pending |
| Batch 16 padded tokens/s (for eval cost estimates) / prompt tokens/s | Pending |
| Batch 16 padded / prompt tokens of the workload | Pending |
| Batch 1 peak allocated / reserved (GiB) | Pending |
| Batch 16 peak allocated / reserved (GiB) | Pending |
| Overall peak allocated / reserved (GiB) | Pending |

### Tests

```bash
python -m pytest -q -rs tests/test_serving_benchmark.py
```

The CPU tests cover workload selection, synchronized timing, exclusion of warm-up and loading from scoring
cost, token counts and token throughput, batch memory accounting, checkpoint handoff, logging and output preservation. A shared W&B disabled-mode
test runs when the project's `torch` and `wandb` dependencies are installed. These tests do not replace the
real L4 run or integration with the completed #23 wrapper.

## Training throughput and peak memory on the L4 (#27)

The main run trained on an A6000 on Insomnia. The proposal's budget is in L4-hours and dollars. This benchmark
measures how fast the same training runs on the team VM's L4, so every checkpoint's `tokens_seen` can be
converted to L4-hours and dollars. It also confirms that training fits in the L4's 24 GB.

`training_throughput.py` uses the real training code (`src/training/train.py`) with `configs/main.yaml`
(rank 32, batch 4 × 8, the same data and seed). It has two parts:

1. **Worst-case memory:** one optimizer step on the 4 longest training questions in a single micro-batch
   (4 × 472 tokens), the widest batch a real run can see. W&B is off for this part.
2. **Throughput:** a short training run of 0.05 epoch, about 250 optimizer steps. It counts tokens per second
   from step 50 to the end. The first 50 steps are skipped as warm-up. Tokens are non-padding tokens, the same
   definition as `tokens_seen`. The run is logged to W&B (group `benchmarks`, tagged `training-throughput`).

At the end it converts each checkpoint of `main-answer-only` from tokens to hours of training on this GPU, and
to dollars at $0.71/h on an L4. It prints a summary and saves everything to
`/shared/benchmarks/training-throughput-L4-<UTC time>/result.json`. The adapters the benchmark trains are deleted
afterwards.

**Expected time on the L4:** about 30–45 minutes, under $0.60. The A6000 took 15 minutes in total. The L4 has
about 40% of the A6000's memory bandwidth, which this workload mostly depends on, so expect it to be 2–3× slower.

### Commands on the VM

Before starting, check:
- You have write access to `/shared`.
- The data and the main run's checkpoints are in `/shared` (`/shared/checkpoints/main-answer-only` has 32 `step-*`
  folders).
- The model is at revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- **Nobody else is using the GPU.** A second process on the L4 makes the numbers meaningless.

```bash
tmux new -s bench                         # the run takes about half an hour; detach with Ctrl-b d
cd <your clone of the repo>
git checkout main && git pull && git status    # clean
source .venv/bin/activate                 # the environment from the top-level README
nvidia-smi                                # should show an NVIDIA L4 with no other processes
python -m scripts.build_all_datasets --verify-only
wandb login                               # once per user, if you haven't already

python scripts/benchmarks/training_throughput.py
```

Nothing needs to be overridden on the L4. `gpu_hourly_usd` stays `null`, which means the L4 price. On any other
GPU, the script refuses to run unless you pass a price, e.g. `gpu_hourly_usd=0`.

Useful options:
- `--epochs 0.02`: a shorter run, for a quick check that everything works. Keep the default for the real number.
- `--skip-worst-case`: throughput only.
- `lora_rank=8` or any other `key=value` config override, to measure another setting.
- `--run-dir /shared/checkpoints/<run>`: convert a different run's checkpoints.

### What it prints

```
[bench] NVIDIA L4: <N> tokens/s after warm-up (steps 50-248, <s> s/step); whole run <N> tokens/s
[bench] peak memory: training <a> GiB allocated / <r> GiB reserved; worst case (4 x 472 tokens) <a> / <r> GiB
[bench] main-answer-only: 47,445,804 tokens = <h> h of training on this GPU, $<d> at $0.71/h
[bench] saved /shared/benchmarks/training-throughput-L4-<UTC time>/result.json
```

`result.json` also holds the conversion for every checkpoint (`conversion.checkpoints`: step, epoch,
`tokens_seen`, L4 training hours, dollars).

If the worst-case part runs out of memory, that is a result too: training as configured doesn't fit on the L4.
Note it in #27. The fallback is `gradient_checkpointing=true`, which on the A6000 cut the worst case to 3.8 GiB
at 1.5× the step time.

### After running

Record these in a PR (#27, and the throughput default for #13):
- `docs/tuning_setup.md`: the L4 tokens/s, seconds per step and peak memory (training and worst case) next to the
  A6000 numbers in "Measured memory and throughput". Remove the "still has to be confirmed" note.
- `docs/main_run.md`, "Run statistics": the main run's L4-equivalent training hours and dollars (the last line
  of the summary).
- The `wandb_run_id` from `result.json`.

These are training hours only. Evaluation, model loading and checkpoint saving come on top, and get measured
separately (evaluation on the L4: #28).

### Reference: A6000 (Insomnia)

Same command, on an RTX A6000, run while this benchmark was being developed:

| | ins089 | ins088 (the main run's node) |
|---|---|---|
| Throughput after warm-up | 861 tokens/s (2.77 s/step) | 1,052 tokens/s (2.26 s/step) |
| Peak memory, training | 13.4 GiB allocated / 13.9 GiB reserved | 13.4 GiB / 13.9 GiB |
| Peak memory, worst case (4 × 472 tokens) | 19.8 GiB allocated / 20.3 GiB reserved | (not run) |

The main run itself trained at 1,077–1,136 tokens/s on ins088 throughout, from its first 1/8 epoch to its last.
On the same node, the benchmark comes within about 5% of that: the short run is representative of the long one.
The ins089 result is lower because that node is slower, not because of the benchmark. Throughput varies about 20%
between Insomnia's A6000 nodes. On the VM there is one dedicated L4, so this doesn't apply, but note the GPU and
the date next to any number you record.
