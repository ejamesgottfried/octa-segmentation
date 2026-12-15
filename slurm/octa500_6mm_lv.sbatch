#!/bin/bash
# OCTA-500 6 mm large-vessel res_unet for ARIAS: 2 training sets x 3 seeds = 6 tasks (5 folds each).
# Check the array range matches:   python scripts/octa500_6mm_lv.py --list-tasks
# Submit from the repo root, after:  mkdir -p logs
#   Test one task first:   sbatch --array=0 slurm/octa500_6mm_lv.sbatch
#   6 mm only, rest:       sbatch --array=1-2 slurm/octa500_6mm_lv.sbatch
#   Optional 6 mm + 3 mm:  sbatch --array=3-5 slurm/octa500_6mm_lv.sbatch
#SBATCH -J octa500_6mm_lv
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH --array=0-2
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

python scripts/octa500_6mm_lv.py --task-id "${SLURM_ARRAY_TASK_ID}"
