# TUTORIAL — r2SCAN-3c Base-Model Training and 816-System Audit (Stage 1)

This experiment is the first stage of the density-transfer suite: it trains the
two base backbones (PaiNN and ChargeE3Net) on r2SCAN-3c electron-density data
and evaluates them on the fixed, leakage-audited 816-PDB test set together with
traditional baselines (FMO2/r2SCAN-3c, GFN2-xTB, SAD).  Its frozen checkpoints
are the warm-start for stages 2 and 3.

## Directory layout

- `benchmark.yaml` — declaration for `benchmark/evaluate_density.py` (truth
  paths, baselines, masks, cache locations).  The only evaluation entry point.
- `../shared_test_set/audit_816.csv` — the frozen 816-PDB identity audit (SHA-256
  `1f253d171e73a181324ed0915f1e4b5e45f693151a8e6c95a8cb062a80776fcb`).
- `../shared_test_set/geometry_exclusions.json` — global geometry QC exclusions.
- `manifests/training/` — training/validation split (`r2scan3c_training_validation_seed42.json`),
  audit selection list, common-intersection list, and registry files.
- `results/` — machine-readable results (metrics CSV, manifests, inference speed).
- `r2scan3c_base_train_eval.md` — the Chinese delivery document with the frozen
  result tables and artifact hashes.

## Prerequisites

- Conda environment `qm2mol` (PyTorch + CUDA).  A single GPU with ~16 GB is
  enough for training; evaluation runs on any CUDA device.
- Set the data root:

```bash
export PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1
```

## Data

- Training shards: `${PLSURFACE_DATA_ROOT}/hdf5/r2scan3c_base/` (one HDF5 shard
  per 1000 systems, reader order fixed by `manifests/training/r2scan3c_master_registry.json`).
- Test: `${PLSURFACE_DATA_ROOT}/hdf5/qmfield_r2scan3c_wb97xd4_audit_816.h5`
  (4,391,185,284 bytes, SHA-256
  `f92b71ebd083a8bcbd668f0f532e2f3394eddac61878ee6dcc033892fbb3a014`).
- Prediction caches: `${PLSURFACE_DATA_ROOT}/test_caches/r2scan3c_audit_816_density/density`.

## Step 1 — Train the base models

Training uses the experiment-local configurations below.  The YAMLs under
`configs/release/` describe the archived evaluation models and are not fresh
training entry points:

- `experiments/r2scan3c_base_train_eval/configs/painn_r2scan3c_base_train.yaml` (PaiNN)
- `experiments/r2scan3c_base_train_eval/configs/charge3net_r2scan3c_base_train.yaml` (ChargeE3Net)

Both reference `manifests/training/r2scan3c_training_validation_seed42.json` and start
from scratch (`run.checkpoint_path: null`).  Element routing and near-core loss
exclusion are intentionally disabled during training.

All YAML fields, defaults, and the boundary between training, deployment
routing, and benchmark scoring are documented in
[`../TRAINING_CONFIGURATION_REFERENCE.md`](../TRAINING_CONFIGURATION_REFERENCE.md).
The complete inference unit — deployment YAML, shared router JSON, checkpoint,
proatom/core resources, benchmark and caches — is taught in
[`../INFERENCE_UNIT.md`](../INFERENCE_UNIT.md).

Smoke check that a configuration parses and the model builds without touching
data:

```bash
cd /path/to/PLSurfaceStage1_review_release_v1
conda run -n qm2mol python src/train_qmmm.py \
  --config experiments/r2scan3c_base_train_eval/configs/painn_r2scan3c_base_train.yaml --dry-run
```

Short reproducible smoke (two optimizer steps, saves `checkpoint_final.pt`):

```bash
conda run -n qm2mol python src/train_qmmm.py \
  --config experiments/r2scan3c_base_train_eval/configs/painn_r2scan3c_base_train.yaml --max-steps 2
```

Full training of PaiNN from scratch:

```bash
conda run -n qm2mol python src/train_qmmm.py \
  --config experiments/r2scan3c_base_train_eval/configs/painn_r2scan3c_base_train.yaml
```

Repeat with `charge3net_r2scan3c_base_train.yaml`.  The released evaluation checkpoints live in
`models/r2scan3c_painn_paper_archive/checkpoint.pt`
(SHA-256 `7cb14837ced2b18f4f658ab7938af3b11244730aeb58cedf047c12a4515d0e1b`) and
`models/r2scan3c_charge3net_paper_archive/checkpoint.pt`
(SHA-256 `98ae244bf24fab324d133153ed99bb9484edb2fc2dbf9b59e9f58b084b40da65`).

## Step 2 — Evaluate on the frozen 816-system audit

The single evaluation entry point reads `benchmark.yaml`:

```bash
conda run -n qm2mol python benchmark/evaluate_density.py \
  --spec experiments/r2scan3c_base_train_eval/benchmark.yaml --device cuda:0
```

Useful flags:

- `--aggregate-only` — recompute metrics from existing caches, no inference.
- `--force-recompute` — regenerate prediction caches.
- `--prediction-only` — write caches without scoring.
- `--limit-systems N` — smoke subset.
- `--batch-size N` — override the specification's batch size (useful on GPUs
  shared with other jobs).
- `--spearman-workers N` — parallel per-method Spearman processes (`1` is the
  legacy serial order; results are identical).

Outputs (written to `results/`): `density_metrics.csv`, `benchmark_manifest.json`,
`cache_coverage.json`, `inference_manifest.json`.

## Step 3 — Optional gradient/NCI

The compact release exposes all three optional NCI suites through the common
catalog entry point documented in [`../INFERENCE_UNIT.md`](../INFERENCE_UNIT.md).
For r2SCAN-3c the selected checkpoint is the complete
`models/r2scan3c_charge3net_paper_archive/checkpoint.pt`; it is an optional
ChargeE3Net gradient/NCI diagnostic and does not add a row to the density table.
The wB97X-D4 and TIP3P entries remain the full PaiNN color-head checkpoints.

## Step 4 — Verify with fresh GPU inference

```bash
conda run -n qm2mol python benchmark/verify_suite.py check
conda run -n qm2mol python benchmark/verify_suite.py verify --systems-per-model 3
```

`verify` runs fresh inference with the current code, configurations and weights
for every model role and compares each produced per-PDB prediction pointwise
against the released caches under `${PLSURFACE_DATA_ROOT}/test_caches` by
default (or `PLSURFACE_TEST_CACHE_ROOT` when explicitly overridden; relative
deviation threshold 2e-4).  It never recomputes metrics from the released
caches.

## Reading the results

`density_metrics.csv` reports, per method, global NMAE, NMAE stratified at
ρ=0.1 e/Bohr³, MAE, RMSE, Pearson and exact global Spearman over the strict
740-system all-method intersection (41,690,506 valid points).  The released
PaiNN row is NMAE 0.385595 %, ChargeE3Net 0.463575 %, FMO2/r2SCAN-3c
0.111591 %, GFN2-xTB 8.930267 %, SAD(def2-mTZVPP) 23.060477 %.
