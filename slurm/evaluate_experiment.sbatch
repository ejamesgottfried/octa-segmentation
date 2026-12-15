#!/bin/bash
# Test-set evaluation of every finished config of one experiment (scripts/evaluate_experiment.py).
# Writes reports/<experiment>/{per_image,summary,summary_across_seeds}.csv.
# Submit from the repo root, after:  mkdir -p logs
#   sbatch slurm/evaluate_experiment.sbatch rose1_seeds
#SBATCH -J evaluate_experiment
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

EXPERIMENT="${1:?usage: sbatch slurm/evaluate_experiment.sbatch <experiment>}"
echo "host=$(hostname) commit=$(git rev-parse --short HEAD) job=${SLURM_JOB_ID} experiment=${EXPERIMENT}"
python scripts/evaluate_experiment.py "${EXPERIMENT}"
