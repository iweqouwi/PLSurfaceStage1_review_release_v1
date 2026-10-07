# TUTORIAL — TIP3P/r2SCAN-3c Explicit-Water Fine-Tuning (Stage 3)

This experiment is the third stage of the density-transfer suite: it takes the
frozen r2SCAN-3c base checkpoints produced by stage 1
(`experiments/r2scan3c_base_train_eval`) and fine-tunes them onto explicit
TIP3P-water QM/MM fields with r2SCAN-3c reference densities.  Evaluation runs
on the frozen 715-system applicability-domain test set; it reports density
metrics for both backbones, zero-shot baselines, and — for PaiNN — a full
autograd gradient/NCI pass with a separately checkpointed color head.

## Directory layout

- `configs/` — the two fine-tuning configurations
  (`painn_tip3p_r2scan3c_finetune.yaml`,
  `charge3net_tip3p_r2scan3c_finetune.yaml`).
- `manifests/training/` — the active 715-system split
  (`split_applicability_domain_715.json`),
- `manifests/test/` — the frozen
  `tip3p_applicability_domain_test_715_*.{json,tsv}` test-manifest files.
- `benchmark.yaml` — the density-test declaration (same interface as the
  r2scan3c_base_train_eval and wb97xd4_tzvp_finetune_final stages).
- `test_set/audit_715.csv` — the frozen 715-PDB applicability-domain audit.
- `README.md` — the frozen result document.

## Prerequisites

- Conda environment `qm2mol`; four GPUs (the shipped configurations use GPU
  IDs 0–3; a single GPU works with `nprocs: 1` and `gpu_ids: [0]`).
- `export PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1`

## Data

- Fine-tuning shards: `${PLSURFACE_DATA_ROOT}/hdf5/tip3p_r2scan3c/`.
- Frozen test HDF5: `${PLSURFACE_DATA_ROOT}/hdf5/qmfield_tip3p_r2scan3c_test_715.h5`
  (715 systems, 66,000 probes each, 3,282,205,081 bytes, SHA-256
  `bc3b7f535b1f4e0592569b75569ecc3de8c5852d10accf8b3c791f19a2dacf98`).
- Release caches: `${PLSURFACE_DATA_ROOT}/test_caches/tip3p_r2scan3c_test_715/`.

## Step 1 — Fine-tune from the frozen base checkpoints

Both configurations are portable (`data.data_root` uses
`${PLSURFACE_DATA_ROOT}/hdf5/tip3p_r2scan3c`, split points at
`manifests/training/split_applicability_domain_715.json`).  `run.checkpoint_path` is the
matching stage-1 r2SCAN-3c archive.  A plain launch performs a clean transfer:
it loads model weights, resets epoch/step counters, and starts with fresh
optimizer, scheduler and loss state.  The training loss uses every valid probe;
element routing and near-core exclusion are not enabled.

All YAML fields, defaults, and the boundary between training, deployment
routing, and benchmark scoring are documented in
[`../TRAINING_CONFIGURATION_REFERENCE.md`](../TRAINING_CONFIGURATION_REFERENCE.md).
The complete inference unit — deployment YAML, shared router JSON, checkpoint,
proatom/core resources, benchmark and caches — is taught in
[`../INFERENCE_UNIT.md`](../INFERENCE_UNIT.md).

Smoke that a configuration parses and builds:

```bash
cd /path/to/PLSurfaceStage1_review_release_v1
conda run -n qm2mol python src/train_qmmm.py \
  --config experiments/tip3p_r2scan3c_explicit_water_finetune/configs/painn_tip3p_r2scan3c_finetune.yaml \
  --dry-run
```

Short smoke (two optimizer steps):

```bash
conda run -n qm2mol python src/train_qmmm.py \
  --config experiments/tip3p_r2scan3c_explicit_water_finetune/configs/painn_tip3p_r2scan3c_finetune.yaml \
  --max-steps 2
```

Full 64-epoch fine-tune on four GPUs:

```bash
conda run -n qm2mol python src/train_qmmm.py \
  --config experiments/tip3p_r2scan3c_explicit_water_finetune/configs/painn_tip3p_r2scan3c_finetune.yaml
conda run -n qm2mol python src/train_qmmm.py \
  --config experiments/tip3p_r2scan3c_explicit_water_finetune/configs/charge3net_tip3p_r2scan3c_finetune.yaml
```

The released epoch-64 checkpoints are
`models/tip3p_painn_density_archive/checkpoint_latest.pt` (SHA-256
`eedbdb042a85802ec1b5aa4e605b5afcdf032326f51fd86fa0725e63d281c910`) and
`models/tip3p_charge3net_density_archive/checkpoint_latest.pt` (SHA-256
`33034d085253c372de13b4c560003183e09ba6a72cfe0aec5320896c72e46bbc`).

## Step 2 — Density test (zero-shot and fine-tuned roles, one interface)

This experiment ships the same ``benchmark.yaml`` interface as the r2scan3c
and wB97X-D4 stages.  The spec declares all four density roles (two frozen
stage-1 bases and two fine-tuned), the truth paths and the density-valid mask:

```bash
cd /path/to/PLSurfaceStage1_review_release_v1
# every density role, GPU inference + scoring
conda run -n qm2mol python benchmark/evaluate_density.py \
  --spec experiments/tip3p_r2scan3c_explicit_water_finetune/benchmark.yaml --device cuda:0
# one role only, e.g. the frozen zero-shot PaiNN base
conda run -n qm2mol python benchmark/evaluate_density.py \
  --spec experiments/tip3p_r2scan3c_explicit_water_finetune/benchmark.yaml \
  --device cuda:0 --only-models "PaiNN (base)"
```

Flags are the same as in the other two stages: ``--aggregate-only``,
``--force-recompute``, ``--prediction-only``, ``--limit-systems``,
``--spearman-workers``.  Predictions are one ``float32`` ``<pdb_id>.npy`` per
system under the declared cache root.  ``benchmark/recompute_qmfield.py
from-npy`` remains available for validating released NPY caches and adding the
exact global Spearman correlation.

## Step 3 — PaiNN gradient/NCI test (color head)

Gradient/NCI needs probe-coordinate autograd and uses the dedicated interface
``benchmark/evaluate_grad_nci.py`` (identical for this experiment and the
wB97X-D4 stage).  The TIP3P color checkpoint is a complete color-head model,
so no ``--color-head-checkpoint`` is needed:

```bash
python benchmark/release_cli.py nci tip3p_r2scan3c -- \
  --gpu-id 0 --num-shards 4 --shard-rank 0 \
  --output /path/to/nci_shard_0.json --cache /path/to/nci_cache \
  --probes-per-system 0 --micro-batch 2000 --sampling-seed 42 --resume
# repeat for shard-rank 1..3 on the other GPUs, then merge:
python benchmark/merge_grad_nci.py \
  --inputs /path/to/nci_shard_{0,1,2,3}.json --output /path/to/nci_metrics.json
```

The 17 pointwise NCI fields are cached as one typed NPY per field and PDB
under `<cache>/<field>/<pdb>.npy`.

## Step 4 — Verify with fresh GPU inference

```bash
conda run -n qm2mol python benchmark/verify_suite.py check
conda run -n qm2mol python benchmark/verify_suite.py verify --systems-per-model 3
```

`verify` runs fresh 4-GPU inference for all four TIP3P density roles
(fine-tuned and zero-shot) with the current code, configurations and weights,
and compares every produced per-PDB prediction pointwise against the released
caches under `${PLSURFACE_DATA_ROOT}/test_caches` by default (or
`PLSURFACE_TEST_CACHE_ROOT` when explicitly overridden; relative deviation
threshold 2e-4).  It never recomputes metrics from the released caches.

## Reading the results

On the 715-system applicability-domain set, density fine-tuning lowers global
NMAPE by 14.26 % (ChargeE3Net: 0.447339851 % → 0.383557419 %) and 58.84 %
(PaiNN: 0.787565626 % → 0.325645615 %).  The PaiNN color-head pass reaches
0.919503 % gradient-magnitude NMAE and 95.208945 % NCI sign accuracy.  The
excluded `6u5m` S--F5 motif is recorded in the active applicability-domain
manifest and is outside the declared 715-system benchmark.
