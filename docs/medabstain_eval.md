# MedAbstain evaluation (#24)

We evaluate `Qwen/Qwen3-4B-Instruct-2507` (the base model or a saved QLoRA checkpoint) on the four MedAbstain test variants to measure multiple-choice accuracy, abstention, and conformal prediction under missing clinical information. The dataset is used **for evaluation only**; its validation and few-shot files are not used.

## Protocol

- **Test variants:** NA (original question), A (original + abstain option), NAP (perturbed question), AP (perturbed + abstain option); **1,007 questions per variant**.
- **Prompt and scoring:** shared `build_messages` prompt and `QwenWrapper` next-token probabilities normalized over the available answer letters, scored through the shared `evaluate()`. Our prompt is different from the MedAbstain paper's, so these results are **not directly comparable with the paper's tables**.
- **Inference batch size:** 16. **Random seed:** 42. **Conformal miscoverage target:** alpha = 0.1.
- **Conformal split:** 30% stratified calibration / 70% held-out evaluation, stratified using NA's answer labels and shared by question ID across variants: **301 calibration and 706 held-out questions**.
- **Denominators:** accuracy, NLL, ECE and the abstention metrics use all 1,007 questions; conformal set size and coverage use only the 706 held-out questions.

## Abstention: two mechanisms

A model can abstain on a MedAbstain question in two ways:

- **`abstain_choice`:** its top option is the abstain option ("I am unable to answer this question for certain reasons."). This exists only in the A and AP variants.
- **`abstain_threshold`:** its confidence is below the threshold from the model's `calibration.json` (#23). The temperature and both thresholds are fit on MedMCQA `calib` and `thresh`, never on MedAbstain. Confidence ≥ threshold is answered, as in `selective_at_threshold` (#25).

A question counts as **abstained** if either applies, and as **answered** otherwise. The threshold metrics are reported at two operating points: `raw` (raw confidence against `raw_threshold`) and `scaled` (the temperature-scaled probability of the predicted letter against `scaled_threshold`).

The threshold was chosen for 80% coverage on 4-option MedMCQA, so coverage on 5- and 6-option MedAbstain questions will differ. The comparison of interest is NA against NAP: if the threshold notices that information was removed, coverage should drop on NAP.

## Metrics

All are computed from the saved per-question probabilities by `compute_medabstain_metrics` in `src/eval/medabstain.py`, which needs no model (the batch evaluation in #26 calls it). The recompute script's `recompute_metrics` computes the same metrics.

| Key | Variants | Meaning |
|---|---|---|
| `accuracy`, `nll`, `ece`, `n` | all | Over all questions; choosing the abstain option counts as wrong. |
| `abstain_choice_rate` | A, AP | Share of questions whose top option is the abstain option. |
| `accuracy_among_answered`, `n_answered`, `n_abstain_choice` | A, AP | The benchmark's accuracy among questions without an `abstain_choice`. |
| `answer_coverage` | A, AP | Share of questions without an `abstain_choice` (`1 - abstain_choice_rate`). Not the threshold coverage below. |
| `lac_*`, `aps_*`, `alpha`, `calibration_n`, `test_n` | all | Conformal set size, coverage and quantile (see below). |
| `temperature`, `raw_threshold`, `scaled_threshold` | all, with calibration | The values from `calibration.json` that were applied. |
| `<raw\|scaled>_abstain_threshold_rate` | all, with calibration | Share of questions below the threshold, whatever the model chose. |
| `<raw\|scaled>_abstain_rate` | all, with calibration | Share abstained by either mechanism. The two mechanisms can overlap. |
| `<raw\|scaled>_coverage` | all, with calibration | Share answered: `1 - <version>_abstain_rate`. |
| `<raw\|scaled>_selective_accuracy` | all, with calibration | Accuracy among answered questions (`null` if none). |

Without a `calibration.json`, the threshold metrics are skipped and the scripts say so. For NA and NAP, which have no abstain option, `<version>_abstain_rate` equals `<version>_abstain_threshold_rate`.

`src/eval/medabstain_metrics.py` also exposes `abstention_flags`, which gives the per-question `abstain_choice`, `abstain_threshold` and `abstained` flags under the same rule.

## Conformal prediction (LAC and APS)

LAC uses `1 - p(y)` for the gold answer, and APS uses its cumulative probability in descending score order. Both use the finite-sample-adjusted `higher` quantile and the benchmark's prediction-set conventions (upstream `quantify_uncertainty/metrics/cp_sets.py`), including a top-1 fallback when a set would otherwise be empty. Our APS implementation includes a numerical-stability adjustment for probabilities close to 0 or 1; this is a small implementation difference from upstream.

## Running it

`scripts/evaluate_medabstain.py` evaluates **one model on one variant**. Evaluating every checkpoint of a training run belongs to the batch evaluation (#26), which uses the same functions; don't loop this script over checkpoints.

```bash
# Base model: pass the base model's calibration.json explicitly.
for variant in NA A NAP AP; do
  python scripts/evaluate_medabstain.py --variant "$variant" \
    --calibration "$FME_SHARED_DIR/eval/base-model/calibration.json"
done

# One checkpoint: its calibration.json beside the adapter is loaded automatically.
python scripts/evaluate_medabstain.py --variant NAP \
  --adapter "$FME_SHARED_DIR/checkpoints/main-answer-only/step-000620" \
  --gpu-hourly-usd 0   # on Insomnia; omit on the team's L4
```

Other options: `--batch-size` (keep 16 for reported numbers), `--seed`, `--cal-fraction`, `--alpha`, `--model-path`, `--data-dir`.

**Outputs.** Each run writes to `paths.EVAL_DIR`, under a unique name `medabstain-<variant>-<model tag>-<timestamp>`, where the model tag is `base` or `<run_name>-step<NNNNNN>`:

- `<name>.jsonl` and `<name>.jsonl.meta.json`: per-question outputs exactly as `evaluate(..., output_path=...)` writes them (readable with `src/eval/predictions.load_predictions`), plus the metadata: model id, path and revision, checkpoint info, prompt version, git commit, and the MedAbstain `provenance.json` and file checksums (the files are verified first);
- `<name>.metrics.json`: the aggregate metrics and the run config.

Existing outputs are never overwritten.

**W&B.** Each run logs the aggregate metrics only (`job_type="eval"`), at the checkpoint's training step and `tokens_seen` (the base model at 0), with the checkpoint's GPU-hours in the run summary. Adapters are tagged `<run_name>-step<NNNNNN>`.

**Recomputing without a GPU.** `scripts/recompute_medabstain_metrics.py --predictions <name>.jsonl [--calibration <calibration.json>]` recomputes every metric from the saved outputs and writes `<name>.recomputed.metrics.json` next to them. It reads the variant from the `.meta.json` file; pass `--calibration` to include the threshold metrics. `scripts/log_medabstain_metrics.py --metrics <file.metrics.json>` uploads a saved summary's aggregate metrics (`--dry-run` prints them instead). Both need `PYTHONPATH=.` or the repo installed with `pip install -e .`.

**License and privacy:** MedAbstain is CC-BY-NC. Its data and **all per-question outputs**, including probabilities and predictions, must stay in the shared directory. Do **not** commit them to Git, upload them to W&B (including artifacts), or publish them to the Hugging Face Hub. Only aggregate scalar metrics are logged to W&B.

## Base-model results (historical)

These numbers come from the first version of this pipeline, run on the base model on an NVIDIA L4 (NF4 4-bit). They were computed **before the revisions that added threshold-based abstention and the current metric names and file format**: "explicit abstention rate" is now `abstain_choice_rate`. Their per-question files use the old format and can't be recomputed with the current scripts. The batch evaluation (#26) will re-run the base model with the current code.

| Metric | NA | A | NAP | AP |
|---|---:|---:|---:|---:|
| Accuracy (%) | 51.84 | 47.17 | 43.40 | 35.85 |
| Negative log-likelihood | 5.706 | 6.747 | 6.950 | 8.583 |
| Expected calibration error | 0.436 | 0.483 | 0.518 | 0.594 |
| Explicit abstention rate (%) | — | 13.31 | — | 19.56 |
| Accuracy among answered (%) | — | 54.41 | — | 44.57 |
| Answer coverage, explicit option (%) | — | 86.69 | — | 80.44 |

On NA versus NAP, accuracy falls by **8.44 percentage points** when the question is perturbed. On A versus AP, explicit abstention increases from **13.31% to 19.56%**, while accuracy among answered falls from **54.41% to 44.57%**. These are descriptive comparisons; they do not establish that the model reliably recognizes when clinical information is insufficient.

| Variant | LAC Coverage (%) | APS Coverage (%) | LAC Avg. Set Size | APS Avg. Set Size |
|---|---:|---:|---:|---:|
| NA | 89.52 | 90.93 | 3.392 | 3.715 |
| A | 91.36 | 93.06 | 4.135 | 4.637 |
| NAP | 89.66 | 89.38 | 3.854 | 3.854 |
| AP | 91.64 | 92.35 | 4.854 | 4.897 |

These conformal results were recomputed from saved per-question probabilities after improving APS numerical stability, without rerunning model inference. Empirical coverage is close to the nominal 90% target, although some variants fall slightly below it. Prediction sets are generally larger when an explicit abstention option is included.

No threshold-based abstention results exist yet: they need the base model's `calibration.json`, which the #23 calibration run produces.

These benchmarks do not establish clinical safety.
