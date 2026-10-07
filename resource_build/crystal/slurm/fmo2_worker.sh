#!/bin/bash
# Generic FMO2 array worker.  The scheduler supplies resource directives.
#SBATCH --job-name=fmo2_worker
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --partition=hpc-resource

set -euo pipefail

: "${FMO2_PYTHON:?FMO2_PYTHON is required}"
: "${FMO2_PROJECT_DIR:?FMO2_PROJECT_DIR is required}"
: "${FMO2_MANIFEST:?FMO2_MANIFEST is required}"
: "${FMO2_CHUNK_SIZE:?FMO2_CHUNK_SIZE is required}"
: "${FMO2_ORCA:?FMO2_ORCA is required}"
: "${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

PROJECT_DIR=$(cd "$FMO2_PROJECT_DIR" && pwd -P)
if [[ -f "$PROJECT_DIR/crystal/fmo2/fmo2.py" ]]; then
    RELEASE_ROOT="$PROJECT_DIR"
elif [[ -f "$PROJECT_DIR/resource_build/crystal/fmo2/fmo2.py" ]]; then
    # Compatibility with the historical parent-repository layout.
    RELEASE_ROOT="$PROJECT_DIR/resource_build"
else
    echo "Cannot locate crystal/fmo2/fmo2.py below FMO2_PROJECT_DIR=$PROJECT_DIR" >&2
    exit 2
fi
ORCA_DIR=$(cd "$(dirname "$FMO2_ORCA")" && pwd -P)
export PYTHONPATH="$RELEASE_ROOT/crystal${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$ORCA_DIR${FMO2_MPI_ROOT:+:$FMO2_MPI_ROOT/bin}${PATH:+:$PATH}"
export LD_LIBRARY_PATH="$ORCA_DIR${FMO2_MPI_ROOT:+:$FMO2_MPI_ROOT/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

SCRATCH_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"

exec "$FMO2_PYTHON" "$RELEASE_ROOT/crystal/fmo2/fmo2.py" run-worker \
    --manifest "$FMO2_MANIFEST" \
    --task-index "$SLURM_ARRAY_TASK_ID" \
    --chunk-size "$FMO2_CHUNK_SIZE" \
    --orca "$FMO2_ORCA" \
    --scratch-root "$SCRATCH_ROOT"
