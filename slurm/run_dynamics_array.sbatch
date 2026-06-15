#!/bin/bash
#SBATCH -p CPU-cluster
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --job-name=honey_dyn
#SBATCH --output=runs/logs/%A_%a.out
#SBATCH --error=runs/logs/%A_%a.err

set -euo pipefail

CONDA_SH=${CONDA_SH:-/home/dongw/opt/Miniconda/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-TuringModel}
PROJECT_PATH=${PROJECT_PATH:-$PWD}
ANALYSIS_STRIDE=${ANALYSIS_STRIDE:-10}

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd "$PROJECT_PATH"

export PYTHONPATH="$PROJECT_PATH/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

MANIFEST=${1:?manifest csv required}
ROW_OFFSET=${ROW_OFFSET:-0}
ROW_ID=$((SLURM_ARRAY_TASK_ID + ROW_OFFSET))
LOCAL_OUT=""
if [[ -n "${SLURM_TMPDIR:-}" ]]; then
  LOCAL_OUT="${SLURM_TMPDIR}/honeycomb_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.h5"
fi

if [[ -n "$LOCAL_OUT" ]]; then
  python -m honeycomb_dynamics.cli run-manifest-row "$MANIFEST" "$ROW_ID" --local-output "$LOCAL_OUT" --analysis-stride "$ANALYSIS_STRIDE"
else
  python -m honeycomb_dynamics.cli run-manifest-row "$MANIFEST" "$ROW_ID" --analysis-stride "$ANALYSIS_STRIDE"
fi
