# PLSurfaceStage1 review release v1

The reviewer-facing release surface contains exactly three density suites and
three optional gradient/NCI suites.  The r2SCAN-3c optional path uses the
complete ChargeE3Net checkpoint; start from the catalog rather than from a
checkpoint filename:

```bash
export PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1
python benchmark/release_cli.py list
python benchmark/release_cli.py density r2scan3c -- --device cuda:0 --limit-systems 1
# optional NCI roles: r2scan3c (ChargeE3Net), wb97xd4/TIP3P (PaiNN)
python benchmark/release_cli.py nci r2scan3c -- --gpu-id 0 --max-systems 1 --probes-per-system 32
```

The single source of truth is
[`configs/release/catalog.yaml`](configs/release/catalog.yaml).  It binds the
test HDF5, model deployment, checkpoint hash, element-routing/safety policy,
scoring protocol and released cache.  The three experiment `benchmark.yaml`
files are generated from it:

```bash
python tools/generate_release_specs.py --check
python benchmark/verify_suite.py check
```

See [experiments/INFERENCE_UNIT.md](experiments/INFERENCE_UNIT.md) for the
complete weight map, NCI commands and cache-reproduction procedure.  Training
YAML descriptions are in
[experiments/TRAINING_CONFIGURATION_REFERENCE.md](experiments/TRAINING_CONFIGURATION_REFERENCE.md).

The existing Surface ESP and Extended Data Table 4 workflows remain in their
original directories and are intentionally outside this compact release
catalog.

## License

Original code, configuration and model checkpoints in this repository are
released under the MIT License (see [LICENSE](LICENSE)). Vendored third-party
components under `third_party/` retain their own license terms.
