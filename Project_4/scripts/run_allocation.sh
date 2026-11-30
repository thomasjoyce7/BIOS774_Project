#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?This wrapper requires a real Slurm allocation}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
phase3_python="$1"
shift
exec "$phase3_python" -B "$@"
