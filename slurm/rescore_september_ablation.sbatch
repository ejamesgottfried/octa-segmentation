#!/bin/bash
# Re-score the September unseeded ROSE-1 ablation checkpoints with the current evaluator.
# Writes reports/rose1_ablation_rescored/{per_image,summary,comparison}.csv.
# Submit from the repo root, after:  mkdir -p logs
#   sbatch slurm/rescore_september_ablation.sbatch
#SBATCH -J rescore_september
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=edward_gottfried@brown.edu

set -eo pipefail
export PYTHONUNBUFFERED=1
source /users/egottfri/miniconda3/etc/profile.d/conda.sh
conda activate octa-seg
cd /users/egottfri/code/octa-segmentation

echo "host=$(hostname) commit=$(git rev-parse --short HEAD) job=${SLURM_JOB_ID}"
python scripts/rescore_september_ablation.py
