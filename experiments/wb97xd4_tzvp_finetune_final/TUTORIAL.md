# TUTORIAL — wB97X-D4/def2-TZVP Fine-Tuning Transfer (Stage 2)

This experiment is the second stage of the density-transfer suite: it takes the
frozen r2SCAN-3c base checkpoints produced by stage 1
(`experiments/r2scan3c_base_train_eval`) and fine-tunes them onto the
wB97X-D4/def2-TZVP density benchmark.  On the same 816-PDB audit set it then
compares zero-shot transfer, fine-tuned models, the r2SCAN-3c full reference,
and the traditional baselines (FMO2/r2SCAN-3c, GFN2-xTB, SAD).

## Directory layout

- `benchmark.yaml` — declaration for `benchmark/evaluate_density.py`; lists the
  zero-shot and fine-tuned roles.  Each role obtains its method-matched router
  and proatom resource from the referenced release deployment YAML.
- `configs/painn_wb97xd4_def2_tzvp_finetune.yaml` and
  `configs/charge3net_wb97xd4_def2_tzvp_finetune.yaml` — portable clean-transfer training
  configurations.
- `manifests/training/wb97xd4_tzvp_pdb_group_element_stratified_seed42_90_10.json` — the
  PDB-group, element-stratified 90/10 train/validation split.
- `../shared_test_set/audit_816.csv` — the same frozen identity audit as stage 1.
- `results/` — machine-readable results for the four model roles and baselines.
- `wb97xd4_tzvp_finetune_final.md` — the Chinese delivery document with frozen
  tables, checkpoint SHA-256 values, and the NCI composition contract.

## Prerequisites

- Conda environment `qm2mol`; a CUDA GPU (24 GB recommended for ChargeE3Net).
- `export PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1`

## Data

- Fine-tuning shards: `${PLSURFACE_DATA_ROOT}/hdf5/wb97xd4_def2_tzvp/`.
- Test: `${PLSURFACE_DATA_ROOT}/hdf5/qmfield_r2scan3c_wb97xd4_audit_816.h5`
  (the wB97X-D4/def2-TZVP truth covers 805/816 systems).
- Caches: `${PLSURFACE_DATA_ROOT}/test_caches/wb97xd4_audit_816_density/density`.

## Step 1 — Fine-tune from the frozen base checkpoints

The portable fine-tuning configuration files are:

- `experiments/wb97xd4_tzvp_finetune_final/configs/painn_wb97xd4_def2_tzvp_finetune.yaml`
- `experiments/wb97xd4_tzvp_finetune_final/configs/charge3net_wb97xd4_def2_tzvp_finetune.yaml`

They load the matching stage-1 r2SCAN-3c model weights and reset epoch/step,
optimizer, scheduler, criterion and best-metric state.  Element routing and
near-core loss exclusion are disabled during fine-tuning.

All YAML fields, defaults, and the boundary between training, deployment
routing, and benchmark scoring are documented in
[`../TRAINING_CONFIGURATION_REFERENCE.md`](../TRAINING_CONFIGURATION_REFERENCE.md).
The complete inference unit — deployment YAML, shared router JSON, checkpoint,
proatom/core resources, benchmark and caches — is taught in
[`../INFERENCE_UNIT.md`](../INFERENCE_UNIT.md).

```bash
cd /path/to/PLSurfaceStage1_review_release_v1
# smoke: parse + build without touching data
conda run -n qm2mol python src/train_qmmm.py \
  --config experiments/wb97xd4_tzvp_finetune_final/configs/painn_wb97xd4_def2_tzvp_finetune.yaml --dry-run
# short reproducible smoke
conda run -n qm2mol python src/train_qmmm.py \
  --config experiments/wb97xd4_tzvp_finetune_final/configs/painn_wb97xd4_def2_tzvp_finetune.yaml --max-steps 2
# full fine-tune
conda run -n qm2mol python src/train_qmmm.py \
  --config experiments/wb97xd4_tzvp_finetune_final/configs/painn_wb97xd4_def2_tzvp_finetune.yaml
```

Repeat for ChargeE3Net.  The released checkpoints are:

| Role | Path | SHA-256 |
|---|---|---|
| PaiNN density | `models/wb97xd4_painn_density_archive/checkpoint.pt` | `96e12f8cf9d8a4004af6ab61bbf73955944a1d56b10978d28bc20fd1dad18053` |
| ChargeE3Net density | `models/wb97xd4_charge3net_density_archive/checkpoint.pt` | `9b2c826c299b5a87d05894bc381c1fbeb562889bdf5228856a539dc57f47c0d9` |

The method-matched proatom table `models/shared/wb97xd4_element_physics_proatoms.json`
(SHA-256 `04021ea6c855feb6babfd3db9320e2d6cabd4a53754411860bc65dea02122e98`) is
owned by `configs/release/policies/wb97xd4.json` and is loaded automatically by
both backbones.  Do not substitute the r2SCAN-3c proatom table.

## Step 2 — Evaluate zero-shot and fine-tuned density on the audit set

```bash
conda run -n qm2mol python benchmark/evaluate_density.py \
  --spec experiments/wb97xd4_tzvp_finetune_final/benchmark.yaml --device cuda:0
```

Flags are shared with stage 1 (`--aggregate-only`, `--force-recompute`,
`--prediction-only`, `--limit-systems`, `--spearman-workers`).  The benchmark
declares four model roles — PaiNN/ChargeE3Net zero-shot (frozen stage-1
checkpoints) and PaiNN/ChargeE3Net fine-tuned — plus the r2SCAN-3c full
reference and the three traditional baselines, scored on the strict
729-system all-method intersection (41,075,559 valid points).

## Step 3 — PaiNN gradient/NCI test (color head)

Gradient/NCI uses the same dedicated interface as the TIP3P stage.  The public
release selects a complete wB97X-D4 PaiNN NCI checkpoint directly, rather than
exposing a head-only composition alternative:

```bash
python benchmark/release_cli.py nci wb97xd4 -- \
  --gpu-id 0 --num-shards 4 --shard-rank 0 \
  --output /path/to/nci_shard_0.json --cache /path/to/nci_cache \
  --probes-per-system 0 --micro-batch 2000 --sampling-seed 42 --resume
# Repeat for shard-rank 1..3 on the other GPUs, then merge:
python benchmark/merge_grad_nci.py \
  --inputs /path/to/nci_shard_{0,1,2,3}.json --output /path/to/nci_metrics.json
```

## Step 4 — Verify with fresh GPU inference

```bash
conda run -n qm2mol python benchmark/verify_suite.py check
conda run -n qm2mol python benchmark/verify_suite.py verify --systems-per-model 3
```

`verify` runs fresh inference with the current code, configurations and weights
for every model role of this benchmark (zero-shot and fine-tuned) and compares
each produced per-PDB prediction pointwise against the released caches under
`${PLSURFACE_DATA_ROOT}/test_caches` by default (or
`PLSURFACE_TEST_CACHE_ROOT` when explicitly overridden; relative deviation
threshold 2e-4).  It never
recomputes metrics from the released caches.

## Reading the results

Fine-tuning lowers global NMAE from 1.173017 % to 0.409181 % (PaiNN) and from
1.189949 % to 0.563100 % (ChargeE3Net).  Traditional references against the
wB97X-D4 truth: r2SCAN-3c full reference 1.100503 %, FMO2/r2SCAN-3c
1.151154 %, GFN2-xTB 9.242841 %, SAD(def2-TZVP) 23.878337 %.  All numbers are
in `results/density_metrics.csv`.
