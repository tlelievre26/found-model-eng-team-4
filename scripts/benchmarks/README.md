# Hardware benchmarks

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
