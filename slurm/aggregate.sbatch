#!/bin/bash
#SBATCH -p CPU-cluster
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --job-name=honey_aggregate
#SBATCH --output=runs/logs/%j.aggregate.out
#SBATCH --error=runs/logs/%j.aggregate.err

set -euo pipefail

CONDA_SH=${CONDA_SH:-/home/dongw/opt/Miniconda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-TuringModel}
PROJECT_PATH=${PROJECT_PATH:-$PWD}

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_PATH"

export PYTHONPATH="$PROJECT_PATH/src:${PYTHONPATH:-}"

MANIFEST=${1:?manifest csv required}

python -m honeycomb_dynamics.cli aggregate-scan "$MANIFEST"
python -m honeycomb_dynamics.cli classify-scan "$MANIFEST"
