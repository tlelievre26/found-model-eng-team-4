#!/bin/bash
# Batch-evaluate a training run (base model + every checkpoint) on an Insomnia A6000. Submit from the repo root,
# with the same arguments as scripts/evaluate_checkpoints.py:
#   sbatch scripts/slurm/evaluate_checkpoints.sbatch --run-dir $FME_SHARED_DIR/checkpoints/main-answer-only
# Re-submitting the same command skips every saved output and continues. Run scripts/calibrate.py first
# (or pass --score-only). See docs/batch_eval.md.
# Logs: $FME_PROJECT/fme_scratch_train/logs/ (override with sbatch -o).
#SBATCH --job-name=fme-batch-eval
#SBATCH --account=pmg
#SBATCH --partition=pmg1
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=/insomnia001/depts/pmg/users/tjl2152/FME_project/fme_scratch_train/logs/%x-%j.out
set -euo pipefail

FME_PROJECT=${FME_PROJECT:-/insomnia001/depts/pmg/users/tjl2152/FME_project}
export FME_SHARED_DIR=${FME_SHARED_DIR:-$FME_PROJECT/fme_shared}
export HF_HOME=$FME_SHARED_DIR/models
export TMPDIR=$FME_PROJECT/fme_scratch_train/tmp   # /var/tmp is small and node-local
export WANDB_DIR=$FME_PROJECT/fme_scratch_train
mkdir -p "$TMPDIR"
source "$FME_PROJECT/envs/fme/bin/activate"
cd "${SLURM_SUBMIT_DIR:-.}"
export PYTHONPATH=$PWD
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# gpu_hourly_usd=0: Insomnia GPU time is not billed to the team, and L4 prices don't apply to an A6000.
exec python scripts/evaluate_checkpoints.py --gpu-hourly-usd 0 "$@"
