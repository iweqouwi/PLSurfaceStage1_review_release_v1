# Slurm wrappers (cluster-only)

`fmo2_coordinator.sh` and `fmo2_worker.sh` are thin Slurm entry points for the
FMO2 scheduler in `../fmo2`.  They are intentionally kept in the release, but
they are not needed for local crystal/MD preprocessing and were not run on the
non-Slurm release host.

## Requirements

- Slurm commands and an allocation with the partition named by the campaign
  resource configuration;
- ORCA with `orca` available on the worker nodes;
- a shared release/campaign filesystem and a Python environment containing the
  FMO2 dependencies.

The coordinator uses `sbatch`, `squeue`, `sacct`, and `scontrol`.  The worker
expects `SLURM_ARRAY_TASK_ID` and receives its manifest and chunk size from the
coordinator.  Do not invoke either script without the environment variables
listed below; unset variables fail fast by design.

## Environment contract

Coordinator variables:

```text
FMO2_PYTHON          Python executable
FMO2_PROJECT_DIR     standalone release root (the directory containing crystal/)
FMO2_CAMPAIGN_ROOT   prepared FMO2 campaign root
FMO2_WORKER_SCRIPT   absolute path to fmo2_worker.sh
FMO2_ORCA            absolute path to ORCA executable
```

Worker variables:

```text
FMO2_PYTHON, FMO2_PROJECT_DIR, FMO2_ORCA
FMO2_MANIFEST        bucket jobs.jsonl manifest
FMO2_CHUNK_SIZE      number of sequential jobs in this array task
SLURM_ARRAY_TASK_ID  supplied by Slurm
```

Optional `FMO2_*` scheduler variables are documented by the flags in
`crystal/fmo2/fmo2.py` (poll/reconcile intervals and wave limits).  The
coordinator exports them to worker submissions; do not hard-code a local
campaign path in these wrappers.

The normal launch path is (run from the standalone release root):

```bash
python crystal/fmo2/fmo2.py submit \
  --campaign-root /cluster/work/fmo2/campaign \
  --worker-script "$PWD/crystal/slurm/fmo2_worker.sh" \
  --coordinator-script "$PWD/crystal/slurm/fmo2_coordinator.sh" \
  --orca /opt/orca/orca
```

Run the command from a login node only when the cluster policy allows
submission there.  This package does not provide a local Slurm emulator.
