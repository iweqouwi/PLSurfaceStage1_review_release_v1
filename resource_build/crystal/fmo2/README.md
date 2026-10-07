# FMO2 cluster post-processing

This directory contains the SCC-FMO2 campaign builder, scheduler, benchmark
driver, and density-validation utilities that follow a completed crystal
ORCA/QM-MM campaign.  It is retained in the release for the cluster workflow;
it is not part of the locally tested preprocessing path.

## Runtime boundary

These commands expect a Slurm installation (`sbatch`, `squeue`, `sacct`, and
`scontrol`), an ORCA installation (and, for density validation, `orca_2mkl` and
Multiwfn), and a prepared input/result tree produced by the crystal workflow.
No FMO2 electronic-structure job, scheduler loop, or density validation was
run on the non-Slurm release host.

The CLI defaults are harmless release-local `run/` placeholders.  For a real
campaign, always pass the shared campaign, source, and output paths explicitly.

## Typical cluster sequence

From the standalone release root, after setting `PYTHONPATH` to `crystal`:

```bash
export PYTHONPATH="$PWD/crystal${PYTHONPATH:+:$PYTHONPATH}"

# Prepare a campaign from successful crystal inputs/archives.
python crystal/fmo2/fmo2.py prepare \
  --campaign-root /cluster/work/fmo2/campaign \
  --success-dir /cluster/work/qmmm_result/success \
  --input-root /cluster/work/qmmm_input \
  --source-cache /cluster/work/fmo2/source_cache \
  --config crystal/pdbbind_prepare/configs/fmo2_r2scan3c.default.json

# Submit one coordinator; it submits resource-bucketed worker arrays.
python crystal/fmo2/fmo2.py submit \
  --campaign-root /cluster/work/fmo2/campaign \
  --worker-script "$PWD/crystal/slurm/fmo2_worker.sh" \
  --coordinator-script "$PWD/crystal/slurm/fmo2_coordinator.sh" \
  --orca /opt/orca/orca

# Inspect state without submitting a new job.
python crystal/fmo2/fmo2.py status \
  --campaign-root /cluster/work/fmo2/campaign \
  --summary-only
```

`run-worker` is an array-task entry point and is normally invoked by
`crystal/slurm/fmo2_worker.sh`, not by an interactive shell.  Keep campaign
and source directories on storage visible to all worker nodes; use the
worker's scratch directory only for transient ORCA files.

## Benchmark and density validation

Both utilities consume an existing campaign and write to an explicit output
root.  Their `run` modes execute ORCA and external post-processing programs and
therefore require a cluster allocation:

```bash
python crystal/fmo2/fmo2_benchmark.py build-plan \
  --campaign-root /cluster/work/fmo2/campaign \
  --output-root /cluster/work/fmo2/benchmarks \
  --cases-per-bin 5

python crystal/fmo2/fmo2_density_validation.py \
  --campaign-root /cluster/work/fmo2/campaign \
  --success-dir /cluster/work/qmmm_result/success \
  --out-root /cluster/work/fmo2/density_validation \
  --systems 4agl 1bcu 1ai7
```

Use `--status-only` on the density validator when only a campaign inventory is
needed.  Before a production run, review the generated `campaign.json`, wave
`summary.json` files, and scheduler resource buckets.
