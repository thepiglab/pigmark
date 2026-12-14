#!/bin/bash
# Generic cluster-agnostic Slurm template for PigMark v1.0.
#
# Usage (1..N GPUs on any Slurm cluster, single-node or multi-node):
#   sbatch --ntasks=8 --gpus-per-task=1 --cpus-per-task=8 --mem-per-gpu=48G \
#          --time=24:00:00 slurm/pigmark.sbatch /path/to/plan /path/to/claims
#
# Usage (CPU-only smoke test or Rust Track 1/4 probing):
#   sbatch --ntasks=2 --cpus-per-task=4 --mem=16G --time=01:00:00 \
#          slurm/pigmark.sbatch /path/to/plan /path/to/claims cpu

#SBATCH --job-name=pigmark
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=pigmark-%j.out

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <PLAN_DIR> [CLAIMS_DIR] [auto|cuda|cpu]" >&2
    exit 2
fi

PLAN_DIR="$(realpath "$1")"
CLAIMS_DIR="${2:-${PLAN_DIR}/claims}"
DEVICE="${3:-auto}"
PIGMARK_BIN="${PIGMARK_BIN:-pigmark}"
NTASKS="${SLURM_NTASKS:-1}"

if (( NTASKS < 1 )); then
    echo "SLURM_NTASKS must be >= 1 (got ${NTASKS})" >&2
    exit 2
fi

mkdir -p "$CLAIMS_DIR"

SRUN_ARGS=(
    --ntasks="$NTASKS"
    --cpus-per-task="${SLURM_CPUS_PER_TASK:-4}"
    --label
)

# Bind 1 isolated GPU per task whenever Slurm granted GPUs (never hardcodes GPU SKU).
if [[ "$DEVICE" != "cpu" && -n "${SLURM_GPUS_PER_TASK:-}" ]]; then
    SRUN_ARGS+=(--gpus-per-task=1 --gpu-bind=single:1)
fi

echo "[pigmark.sbatch] job=${SLURM_JOB_ID:-local} ntasks=${NTASKS} device=${DEVICE} plan=${PLAN_DIR}"
srun "${SRUN_ARGS[@]}" \
    "$PIGMARK_BIN" dispatch \
    --plan "$PLAN_DIR" \
    --claims "$CLAIMS_DIR" \
    --device "$DEVICE"
