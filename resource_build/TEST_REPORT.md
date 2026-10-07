# Local preprocessing test report

Date: 2026-08-14

Environment used: `qm2mol` with AmberTools 22, OpenMM 8.2, ParmEd 3.4.4,
ORCA `orca_mm`, and NumPy 1.26.4.  NumPy was pinned below 2 because ParmEd
3.4.4 cannot load Amber topology files with NumPy 2.x.

The release smoke runner is the executable regression test. A direct `pytest`
invocation reports no tests collected because this package does not ship
pytest test files.

## Bundled MD example

- Input: `md/orca_md/examples/11gs` plus
  `md/orca_md/examples/tiny_11gs.hdf5`
- Commands exercised: `get_single_file.py` and `pre_orca_check.py`
- Result: pass
- Verified artifacts: QM-region audit, ORCA `.inp`, `.xyz`, `.prmtop`, ORCAFF
  parameter file, pending job list, and resource TSV.
- Observed result: 1,670 calculation-system atoms and 262 QM atoms.
- The static-policy regression also verified that pre-submit validation keeps
  `%pal nprocs 1` and `%maxcore 512` unchanged and labels the manifest row as
  `input_static`.
- The HDF5 fixture deliberately stores two protein copies followed by ligand;
  the compact topology represents the first copy plus ligand. The reader
  selects this documented subset from the HDF5 molecule boundaries.

## Crystal workflow

- Input: `/home/hk/project/PDBbind/test2016/1o0h`
- Commands exercised: `discover`, `prepare`, and `write-orca`
- Result: pass
- Verified artifacts: minimized `production.top.gz`/`production.rst`, QC
  report, explicit ligand-index sidecar, QM-region JSON, ORCA `.inp`, `.xyz`,
  plain `.prmtop`, and ORCAFF parameter file.
- Observed result: 1,895 total AMBER atoms and 286 QM atoms.
- The final local CPU configuration kept the generated crystal input at
  `%pal nprocs 1` and `%maxcore 512` in the `local_cpu` resource bucket.

## MD workflow

- Inputs: `/mnt/nas/hk/data/MD.hdf5` and
  `/mnt/nas/hk/data/parameter_restart_files_MD/11gs`
- Frame: `11gs`, frame `0`
- Commands exercised: `get_single_file.py` and `pre_orca_check.py`
- Result: pass
- Verified artifacts: dry topology derived locally from the solvated topology,
  extracted snapshot, QM-region JSON, ORCA `.inp`, `.xyz`, `.prmtop`, ORCAFF
  parameter file, pending job list, and resource TSV.
- Observed result: 6,600 dry-system atoms and 428 QM atoms.

The supplied HDF5 coordinates are dry (6,600 atoms for `11GS`) while the
source Amber topology includes water/ions (41,693 atoms).  The released code
now uses AmberTools `cpptraj` in local scratch to strip these while preserving
AMBER molecule-boundary metadata before matching the HDF5 frame; no source data
were modified.

The real-data pre-submit manifest used the experimental resource policy and
reported the calibrated `401-440` QM-atom bin (`8` processes, `2112` MB
`%maxcore`, recommended total memory `22` GB).

## Strict receptor-only variant

- Config: `md/orca_md/config/orca_gas_md_protein_unbound_in_place.json`
- Input: the same real `11gs`, frame `0` MD snapshot
- Result: pass
- Verified `qm_mode=1`, `strict_unbound_in_place_passed=true`, complete ligand
  removal (`66` of `66` ligand atoms), zero remaining ligand atoms, and equal
  retained-coordinate hashes before/after stripping.
- The config leaves `mapdir` null; the test therefore verifies fallback to the
  release-local `md/orca_md/Maps/` directory. Its pre-submit manifest used the
  calibrated `361-400` bin (`8` processes, `1920` MB `%maxcore`).

## Excluded from local testing

No Slurm command, FMO2 coordinator/worker, or ORCA electronic-structure
calculation was run.  Those files remain in the release for cluster use.

## Static verification

- `python -m compileall`: pass
- JSON parsing for all release `.json` files: pass
- `bash -n crystal/slurm/*.sh`: pass
- CLI help for crystal, MD, pre-submit, and FMO2 entry points: pass
- `pytest`: no tests collected (expected; use `tests/smoke/run_smoke_tests.py`)
