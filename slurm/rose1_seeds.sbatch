#!/bin/bash
# ROSE-1 seed retraining: 5 variants x raw/prep x 3 seeds = 30 tasks. One array task = one config (5 folds).
# Check the array range matches:   python scripts/rose1_seeds.py --list-tasks
# Submit from the repo root, after:  mkdir -p logs
#   Test one task first:  sbatch --array=0 slurm/rose1_seeds.sbatch
#   Then the rest:        sbatch slurm/rose1_seeds.sbatch
#SBATCH -J rose1_seeds
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH --array=0-29%8
#SBATCH -o logs/%x-%A_%a.out
#SBATCH -e logs/%x-%A_%a.err
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=edward_gottfried@brown.edu

set -eo pipefail
export PYTHONUNBUFFERED=1
source /users/egottfri/miniconda3/etc/profile.d/conda.sh
conda activate octa-seg
cd /users/egottfri/code/octa-segmentation

echo "host=$(hostname) commit=$(git rev-parse --short HEAD) job=${SLURM_ARRAY_JOB_ID} task=${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python scripts/rose1_seeds.py --task-id "${SLURM_ARRAY_TASK_ID}"
