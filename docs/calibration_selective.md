# Calibration and selective evaluation (#23 and #25)

`scripts/calibrate.py` scores the frozen MedMCQA `calib` and `thresh` splits using
the existing evaluator at batch size 16. It fits temperature only on `calib` and
selects separate raw/scaled thresholds only on `thresh`. It never fits on hp_dev
or test. No training is required.

## Run calibration

Use the team's existing environment, local base model and verified data build.
Set `FME_SHARED_DIR` before launching Python. On Insomnia, use the Slurm wrapper
(which sets the shared root and records zero billed GPU cost).

```bash
# Acceptance: base model plus one sweep checkpoint.
python scripts/calibrate.py \
  --adapter "$FME_SHARED_DIR/checkpoints/sweep-v1/lr5e-05_r32/step-001236" \
  --gpu-hourly-usd 0

# Full run: base model plus every step-* checkpoint in numeric step order.
sbatch scripts/slurm/calibrate.sbatch \
  --run-dir "$FME_SHARED_DIR/checkpoints/main-answer-only"
```

Omit `--gpu-hourly-usd 0` on the billed L4; the default uses the shared L4 rate.
Omit both `--adapter` and `--run-dir` to process only the base. `--skip-base`
processes only the requested adapters. `--model-path` and `--data-dir` override
the defaults. There is no partial-data mode for published calibration artifacts.

Raw outputs are saved as `medmcqa-calib.jsonl` and `medmcqa-thresh.jsonl`, with
the evaluator's metadata sidecars, under `paths.EVAL_DIR/base-model/` for the
base, or `paths.EVAL_DIR/<run-name>/<step-folder>/` for adapters. Completed caches
are checked against model/data identity, batch size, question IDs/order and gold
labels before reuse. Incomplete or incompatible caches produce an error; inspect
and move aside the affected JSONL/sidecar pair before rerunning. No data is rebuilt.

Each adapter gets `calibration.json` in its checkpoint folder. The base gets
`paths.EVAL_DIR/base-model/calibration.json`. Valid completed artifacts are skipped;
incompatible artifacts are rejected rather than silently reused or overwritten.
One aggregate-only W&B run per newly calibrated model records timing, GPU memory
and cost. Prediction files remain local to shared storage.

## Shared artifact and wrapper API

The artifact contains `schema_version`, `temperature`, `raw_threshold`,
`scaled_threshold`, `target_coverage`, `achieved_coverage` (`raw`/`scaled`),
`calib_metrics` (`raw`/`scaled`, each with accuracy/NLL/ECE/n), split counts `n`,
`n_bins`, data-manifest SHA-256, model revision/path, adapter identity, checkpoint
metadata checksum, prompt version, git commit/dirty state and raw output paths.

Temperature is fit with a monotone derivative search in inverse temperature,
bounded to T in [0.001, 1000]. Boundary fits are explicitly flagged. Probabilities
are clipped at the existing `NLL_MIN_PROB` before taking logs. Saved probabilities
cannot recover logits lost to floating-point underflow; the floor is documented
in the existing NLL metric as well.

```python
from src.models.qwen import QwenWrapper
from src.eval.calibration import apply_temperature, load_calibration
from src.eval.selective import selective_at_threshold

# Adapter: automatically loads calibration.json beside the saved adapter.
model = QwenWrapper(adapter_path=checkpoint_path)

# Base: explicitly provide its artifact. Explicit paths also override adapter defaults.
model = QwenWrapper(calibration_path=base_calibration_path)
result = model.score_batch(examples, batch_size=16)[0]
# Existing fields are unchanged: probabilities, prediction.
# Added fields: scaled_probabilities, scaled_confidence, abstain (bool).
# abstain means scaled_confidence < scaled_threshold.

# Saved-output integration for #24/#26:
cal = load_calibration(calibration_path)
scaled = apply_temperature(probabilities, cal["temperature"])
raw_confidence = [max(p.values()) for p in probabilities]
scaled_confidence = [p[label] for p, label in zip(scaled, predictions)]
raw_point = selective_at_threshold(raw_confidence, correct, cal["raw_threshold"])
scaled_point = selective_at_threshold(scaled_confidence, correct, cal["scaled_threshold"])
```

`evaluate()` still consumes raw probabilities, so its existing metrics and saved
records are unchanged. Call `compute_metrics(scaled, answers)` separately for
scaled NLL/ECE. MedAbstain's explicit abstention option is distinct from this
confidence-threshold policy; #24 retains responsibility for its benchmark metrics.

## Selective metrics and ties

All metric functions in `src/eval/selective.py` take confidences and correctness
flags, require no model and work on raw or scaled confidence:

- `risk_coverage_curve`: emits positive-coverage points at complete equal-confidence
  groups. Zero coverage has undefined risk and is omitted.
- `selective_accuracy_at_coverage(..., coverage=0.8)`: compares at exactly 80%.
  Inside a tied group, interpolate expected error counts, equivalent to uniformly
  selecting tied examples. This is a comparison metric, not a deterministic policy.
- `aurc`: mean expected risk at k/n for k=1..n (right-endpoint discrete area), with
  uniform random selection within ties. Constant confidence gives the overall error
  rate; no input-order-dependent tie breaking is used.
- `selective_at_threshold`: accepts confidence >= threshold, keeping all boundary
  ties. Returns actual coverage and selective accuracy, or `None` for accuracy if
  no examples are accepted.

Threshold selection rounds the requested accepted count up and includes every
boundary tie, so even on `thresh` the achieved coverage may exceed 80%. On another
split it may be higher or lower. Report achieved coverage, never force test coverage
to 80% by refitting. Temperature can change confidence ordering across multiclass
questions even though it preserves each question's predicted letter.

## hp_dev demo and plot

Install the pinned optional plotting dependency with `pip install -e ".[dev,plots]"`.
Use existing base/sweep hp_dev outputs, or create them using `scripts/evaluate.py
--dataset medmcqa --split hp_dev --output ...` (add `--adapter ...` for the sweep).
The plotting command performs no inference and rejects non-hp_dev inputs.

```bash
python scripts/plot_selective.py \
  --predictions "$FME_SHARED_DIR/eval/base-hp_dev.jsonl" \
                "$FME_SHARED_DIR/eval/sweep-hp_dev.jsonl" \
  --labels Base Sweep \
  --calibrations "$FME_SHARED_DIR/eval/base-model/calibration.json" \
                 "$FME_SHARED_DIR/checkpoints/sweep-v1/lr5e-05_r32/step-001236/calibration.json" \
  --output "$FME_SHARED_DIR/eval/hp_dev-risk-coverage.png"
```

The PNG shows raw/scaled curves, a dashed 80% comparison line, and circle markers
at the actual operating points of thresholds selected on `thresh`. Lines use
expected risk within ties; small dots show attainable whole-group points. An
all-abstained operating point has undefined risk and gets no marker. A JSON
summary beside the PNG records selective accuracy, AURC and operating points.
Without `--calibrations`, only raw curves and exact-coverage metrics are produced.

## Verification and remaining acceptance runs

CPU tests cover calibrated and overconfident synthetic distributions, invariant
raw outputs, 4/6-option scoring, real tiny-Qwen/PEFT adapter autoload, hand-worked
AURC, input-order invariance, actual plot markers, frozen-data guards and resumed
base/checkpoint calibration through real loaders/evaluation with a mocked model.

Real Qwen3-4B base/sweep calibration, all 32 main checkpoints and the real hp_dev
demo still need the team's model, frozen data, saved predictions and GPU access.
Synthetic tests are not real medical QA results. These benchmarks do not establish
clinical safety. Bootstrap intervals and full test evaluation remain in #26.
