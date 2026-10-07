# Reproducible MD example

This directory is a checked-in, fully runnable preprocessing example.  It
contains an Amber topology/restart pair for `11gs` and a compact HDF5 file.
The fixture stores two equivalent protein copies followed by ligand; the
example topology contains the first copy plus ligand.  The released reader
uses the HDF5 molecule-boundary table to select that documented subset without
reordering atoms.

From the release root, with AmberTools and `orca_mm` on `PATH`:

```bash
export PYTHONPATH="$PWD/md/orca_md"
python md/orca_md/get_single_file.py \
  --config md/orca_md/config/orca_gas_md_local.example.json \
  --dir md/orca_md/examples/11gs \
  --frames 0 \
  --output run/example_md_orca_inputs \
  --datasetMD md/orca_md/examples/tiny_11gs.hdf5 \
  --endpoint example \
  --output_layout job \
  --no-skip-already-by-frame \
  --resource_policy static \
  --mem 512MB \
  --orca_nthreads 1
```

This produces an ORCA QM/MM input tree but does not run an ORCA electronic-
structure calculation.  The top-level smoke script exercises this example by
default.  For a production-sized test, use the supplied NAS HDF5 and matching
Amber inputs with `tests/smoke/run_smoke_tests.py --real-data`.
