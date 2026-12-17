#!/bin/bash
# ARIAS large-vessel segmentation + sanity checks (deck pipeline A, steps 2 and 4).
# One job, CPU only (inference of ~75 scans; reading the .h5 volumes is the slow part).
# Needs a finished model: results/octa500_6mm_lv/dataset-octa500_6mm_lv__model-res_unet__seed-0/
# Submit from the repo root, after:  mkdir -p logs
#   sbatch slurm/arias_segment.sbatch
# Another model:  sbatch slurm/arias_segment.sbatch <model_dir> <tag>
# Extra options:  sbatch slurm/arias_segment.sbatch <model_dir> <tag> --codes 2 6
# Every per-scan output goes to private/arias_out/<tag>/ (gitignored). Only the
# aggregate CSVs in reports/arias_lv/<tag>/ may be committed.
#SBATCH -J arias_segment
#SBATCH -p batch
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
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

MODEL_DIR=${1:-results/octa500_6mm_lv/dataset-octa500_6mm_lv__model-res_unet__seed-0}
TAG=${2:-6mm_res_unet_seed0}

EXTRA="${@:3}"   # anything after the tag goes to arias_segment.py, e.g. --codes 2 6
python scripts/arias_segment.py --model-dir "$MODEL_DIR" --tag "$TAG" $EXTRA

# Use the de-identified table's exclude column if it has been copied to Oscar.
EXCL=""
if [ -f private/arias_subjects_deid.csv ]; then
    EXCL="--exclude-csv private/arias_subjects_deid.csv"
fi
python scripts/arias_sanity.py --tag "$TAG" $EXCL
python scripts/arias_reliability.py --tag "$TAG"
