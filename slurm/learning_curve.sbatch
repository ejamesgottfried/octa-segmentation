#!/bin/bash
# Learning curve: res_unet on nested training subsets (OCTA-500 6 mm LV + ROSE-1). One array task = one model.
# Check the array range matches:   python scripts/learning_curve.py --list-tasks
# Submit from the repo root, after:  mkdir -p logs
#   Test one task first:  sbatch --array=0 slurm/learning_curve.sbatch   (task 0 = 200 images, the slowest)
#   Then the rest:        sbatch slurm/learning_curve.sbatch
#SBATCH -J learning_curve
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH --array=0-34%8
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

python scripts/learning_curve.py --task-id "${SLURM_ARRAY_TASK_ID}"
