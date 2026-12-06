#!/bin/bash
# Submit from the repository root. Pass the same arguments as scripts/calibrate.py.
# Example: sbatch scripts/slurm/calibrate.sbatch --run-dir /path/to/main-answer-only
#SBATCH --job-name=fme-calibrate
#SBATCH --account=pmg
#SBATCH --partition=pmg1
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=fme-calibrate-%j.out
set -euo pipefail

FME_PROJECT=${FME_PROJECT:-/insomnia001/depts/pmg/users/tjl2152/FME_project}
export FME_SHARED_DIR=${FME_SHARED_DIR:-$FME_PROJECT/fme_shared}
export HF_HOME=$FME_SHARED_DIR/models
export TMPDIR=$FME_PROJECT/fme_scratch_train/tmp
export WANDB_DIR=$FME_PROJECT/fme_scratch_train
mkdir -p "$TMPDIR"
source "$FME_PROJECT/envs/fme/bin/activate"
cd "${SLURM_SUBMIT_DIR:-.}"
export PYTHONPATH=$PWD
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Insomnia time is not billed; L4 cost must not be assigned to an A6000 run.
exec python scripts/calibrate.py --gpu-hourly-usd 0 "$@"
