# PLSurface Stage 1 resource build

This release prepares two kinds of protein–ligand structures for ORCA QM/MM
input generation.  It does **not** submit Slurm jobs or run ORCA electronic
structure calculations.

| Directory | Purpose | Local test status |
| --- | --- | --- |
| `crystal/` | PDBbind crystal structures → AMBER preparation → ORCA QM/MM inputs | Supported and smoke-tested |
| `md/orca_md/` | MD HDF5 snapshots + Amber topology → ORCA QM/MM inputs | Supported and smoke-tested |
| `crystal/fmo2/` | FMO2 post-processing and campaign tools | Kept for cluster use; not locally tested |
| `crystal/slurm/` | FMO2 Slurm worker/coordinator scripts | Kept for cluster use; not locally tested |

## Scope and requirements

The local workflows call AmberTools (`pdb4amber`, `antechamber`, `parmchk2`,
`tleap`, `cpptraj`) and ORCA's `orca_mm` converter.  ORCA itself is not run.
For crystal minimization, OpenMM is required.  The MD workflow reads HDF5 with
`h5py` and uses ParmEd for Amber topology handling. The retained legacy
`h5_to_traj.py` utility additionally requires `pytraj`, but it is not needed
for the supported preprocessing paths.

Create an environment with the included definition:

```bash
conda env create -f environment.yml
conda activate pls-stage1
```

Or use the existing verified local environment:

```bash
conda activate qm2mol
export PATH="$CONDA_PREFIX/bin:$PATH"
export PATH="/path/to/orca/bin:$PATH"  # must contain orca_mm
```

`ParmEd 3.4.x` must use `numpy<2`; NumPy 2 removes an API used while loading
Amber topology files. `environment.yml` and `requirements-python.txt` pin the
compatible minimum setup. If installing Python packages separately, install
the listed requirements in an environment that already provides AmberTools,
OpenMM/PDBFixer, and `orca_mm`.

## Built-in reproducible smoke test

The release includes a small MD example that runs without PDBbind or NAS data.
It writes only under `/tmp/resource_build_smoke/`, generates ORCA QM/MM input files
and a pending-job manifest, and does not execute ORCA or Slurm.

```bash
conda activate qm2mol
export PATH="$CONDA_PREFIX/bin:/path/to/orca/bin:$PATH"
python tests/smoke/run_smoke_tests.py --output-root /tmp/resource_build_smoke
```

The example data are in `md/orca_md/examples/`; see its README for the direct
single-command invocation.

## Real-data smoke test

To repeat the local verification on one real PDBbind crystal complex (`1o0h`)
and one real MD snapshot (`11gs`, frame 0), add `--real-data` and provide the
three input roots explicitly. The script copies the needed MD inputs into its
own output directory and never modifies PDBbind or NAS source data.

```bash
conda activate qm2mol
export PATH="$CONDA_PREFIX/bin:/path/to/orca/bin:$PATH"
python tests/smoke/run_smoke_tests.py \
  --output-root release_real_smoke_output \
  --real-data \
  --pdbbind-root /home/hk/project/PDBbind/test2016 \
  --md-hdf5 /mnt/nas/hk/data/MD.hdf5 \
  --md-parameter-root /mnt/nas/hk/data/parameter_restart_files_MD
```

The crystal test produces a prepared AMBER system, QM-region manifest, `.xyz`,
`.inp`, `.prmtop`, and `.ORCAFF.prms`.  The MD test creates the same final
ORCA-input artifacts and a pre-submit job/resource manifest.  Neither test
executes an ORCA calculation or Slurm command.

## Crystal workflow

Use module execution from the release root:

```bash
export PYTHONPATH="$PWD/crystal"

python -m pdbbind_prepare.batch_pipeline discover \
  --input-root /home/hk/project/PDBbind/test2016 \
  --config crystal/pdbbind_prepare/configs/batch_qmmm_orca.cpu.example.json \
  --manifest run/crystal_manifest.jsonl

python -m pdbbind_prepare.batch_pipeline prepare \
  --manifest run/crystal_manifest.jsonl \
  --output-root run/crystal_prepared \
  --config crystal/pdbbind_prepare/configs/batch_qmmm_orca.cpu.example.json

python -m pdbbind_prepare.batch_pipeline write-orca \
  --manifest run/crystal_manifest.jsonl \
  --prepared-root run/crystal_prepared \
  --orca-output-root run/crystal_orca_inputs \
  --config crystal/pdbbind_prepare/configs/batch_qmmm_orca.cpu.example.json
```

Useful commands:

```bash
# Inspect generated inputs grouped by QM atom count.
python -m pdbbind_prepare.batch_pipeline bucket-orca \
  --orca-output-root run/crystal_orca_inputs \
  --bucket-output-root run/crystal_orca_buckets

# Remove incomplete outputs; add --dry-run to inspect first.
python -m pdbbind_prepare.batch_pipeline cleanup \
  --prepared-root run/crystal_prepared \
  --orca-output-root run/crystal_orca_inputs
```

## MD workflow

The supplied HDF5 dataset contains **dry** coordinates.  The corresponding
`production.top.gz` may include water and ions.  `get_single_file.py`
automatically creates a matching dry topology in its local scratch directory;
do not manually strip/reorder atoms before input generation.

```bash
export PYTHONPATH="$PWD/md/orca_md"

python md/orca_md/get_single_file.py \
  --dir /mnt/nas/hk/data/parameter_restart_files_MD/11gs \
  --frames 0 \
  --output run/md_orca_inputs \
  --datasetMD /mnt/nas/hk/data/MD.hdf5 \
  --mapdir "$PWD/md/orca_md/Maps" \
  --qm_mode 0 \
  --endpoint complex \
  --output_layout job
```

Build a pending ORCA job list after input generation:

```bash
: > run/already_calc.txt
python md/orca_md/pre_orca_check.py \
  --config md/orca_md/config/orca_gas_md_complex.json \
  --input_root run/md_orca_inputs \
  --already_calc run/already_calc.txt \
  --result_root run/md_orca_results \
  --output run/md_orca_jobs.txt \
  --manifest run/md_orca_jobs.tsv \
  --endpoint complex
```

Copy `md/orca_md/config/orca_gas_md_local.example.json` before customizing
paths or resource policy. Its data-path fields are `null` placeholders; pass
`--datasetMD` explicitly or fill in a path in your copied config. The bundled
default deliberately has no personal cluster paths.

`md/orca_md/config/orca_gas_md_protein_unbound_in_place.json` is the strict
receptor-only variant. It has portable placeholders and is exercised by the
real-data smoke test: the test verifies that the ligand is removed, retained
coordinates are unchanged, and a calibrated pre-submit manifest is produced.
Its default `experimental` resource policy is intended for a cluster manifest;
use the local example's `static` policy for a reproducible one-core dry run.

For a local/reproducible run, keep `orca.resource_policy` set to `static`:
the pre-submit check records the `%pal` and `%maxcore` values already present
in each input.  The production `complex` and strict protein templates use the
`experimental` policy, which refreshes the cluster-calibrated resource plan
before a Slurm manifest is written.

## Cluster-only material

`crystal/fmo2/` and `crystal/slurm/` are retained as cluster
post-processing support.  They depend on Slurm commands such as `sbatch` and
`squeue`; this release does not test them on a non-Slurm machine.  Their input
is the successfully generated crystal ORCA-input tree.

## Reproducibility notes

- All commands accept explicit input/output paths; do not rely on defaults for
  production campaigns.
- Generated ORCA inputs include an explicit QM atom list and a JSON region
  audit record.
- `md/orca_md/examples/` is a small, end-to-end MD preprocessing example.
  It is deliberately distinct from the production NAS dataset; use the latter
  for realistic system size and the real-data smoke test.

## Test entry points

The release's executable regression test is the smoke runner (it is not a
pytest suite):

```bash
python tests/smoke/run_smoke_tests.py --output-root /tmp/resource_build_smoke
```

Add `--real-data` and the three source paths shown above for the full local
preprocessing check. `pytest` may report "no tests ran" because no pytest test
files are shipped; this is expected. Static checks can be run separately with
`python -m compileall`, `python -m json.tool` (for each JSON file), and
`bash -n crystal/slurm/*.sh`. The Slurm wrappers are syntax-checked only.
