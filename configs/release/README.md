# Active release configuration

`catalog.yaml` is the sole public release manifest.  It binds exactly three
density suites (`r2scan3c`, `wb97xd4`, and `tip3p_r2scan3c`) and three optional
gradient/NCI suites.  The r2SCAN-3c optional path uses the complete ChargeE3Net
checkpoint; the other two use full PaiNN color-head checkpoints.

Each density group holds only the two architecture files needed for the
reported PaiNN and ChargeE3Net rows.  Optional NCI reuses the matching
deployment YAML but selects a complete checkpoint in the catalog; this avoids
duplicating an otherwise identical YAML or exposing a head-only loading
alternative.

`policies/` is the only editable home for element routing, method-matched
proatom references and pointwise safety thresholds.  There are two files
because the r2SCAN-3c/TIP3P and wB97X-D4 reference methods require different
proatom tables.  Both neural backbones for a method reference the same policy.

Regenerate the three experiment `benchmark.yaml` files after intentionally
changing this catalog:

```bash
python tools/generate_release_specs.py
python tools/generate_release_specs.py --check
```

Run a suite through the catalog-aware entry point rather than invoking a model
YAML or checkpoint by hand:

```bash
python benchmark/release_cli.py list
python benchmark/release_cli.py density r2scan3c -- --device cuda:0
```
