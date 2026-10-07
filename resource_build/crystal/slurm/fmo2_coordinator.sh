#!/bin/bash
# Single Slurm-resident coordinator for per-system SCC-FMO2 progression.
#SBATCH --job-name=fmo2_coordinator
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=hpc-resource

set -euo pipefail

: "${FMO2_PYTHON:?FMO2_PYTHON is required}"
: "${FMO2_PROJECT_DIR:?FMO2_PROJECT_DIR is required}"
: "${FMO2_CAMPAIGN_ROOT:?FMO2_CAMPAIGN_ROOT is required}"
: "${FMO2_WORKER_SCRIPT:?FMO2_WORKER_SCRIPT is required}"
: "${FMO2_ORCA:?FMO2_ORCA is required}"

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
export PYTHONPATH="$RELEASE_ROOT/crystal${PYTHONPATH:+:$PYTHONPATH}"

exec "$FMO2_PYTHON" "$RELEASE_ROOT/crystal/fmo2/fmo2.py" run-coordinator \
    --campaign-root "$FMO2_CAMPAIGN_ROOT" \
    --worker-script "$FMO2_WORKER_SCRIPT" \
    --orca "$FMO2_ORCA" \
    --python "$FMO2_PYTHON" \
    --sbatch "${FMO2_SBATCH:-sbatch}" \
    --poll-interval "${FMO2_POLL_INTERVAL:-15}" \
    --reconcile-interval "${FMO2_RECONCILE_INTERVAL:-300}" \
    --min-wave-jobs "${FMO2_MIN_WAVE_JOBS:-256}" \
    --max-wave-jobs "${FMO2_MAX_WAVE_JOBS:-100000}" \
    --max-wait-seconds "${FMO2_MAX_WAIT_SECONDS:-60}" \
    --job-record-reserve "${FMO2_JOB_RECORD_RESERVE:-128}"
