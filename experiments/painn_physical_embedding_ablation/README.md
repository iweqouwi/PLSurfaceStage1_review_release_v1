# PaiNN Physics-Embedding Ablation Experiment

This directory contains a self-contained ablation study that isolates the
contribution of the MM electrostatic information consumed by the PaiNN
physics-embedding module. It is the experiment behind **Extended Data Table 4**
of the PLSurface Stage 1 paper. Everything needed to train, evaluate, and
verify the experiment runs on a **single host**, end to end.

---

## 1. Research question

The physics-embedding module feeds precomputed MM electrostatics — the
electrostatic potential $V$ and the electric field $\mathbf{E}$ at each QM
atom — into the PaiNN backbone. This experiment asks two questions:

1. How much density-prediction accuracy is lost when the physics-embedding
   receives **no** MM electrostatic field?
2. Does adding the **field** $\mathbf{E}$ on top of the **potential** $V$
   specifically improve low-electron-density regions?

Apart from the physics-embedding input mask, every variant shares the same
PaiNN backbone, training objective, data split, initialization, and model
selection protocol, so the observed differences can only come from the
available physical-field information.

## 2. Ablation variants

| Variant | Physics-embedding input | Question |
| --- | --- | --- |
| `full` | Local-centered MM potential $V$ **and** vector field $\mathbf{E}$ | Is the full physical input effective? |
| `potential_only` | Local-centered MM potential $V$ only; $\mathbf{E}$ zeroed | What is the gain of the field over the potential? |
| `qm_only` | Both MM potential and field zeroed | Baseline without MM electrostatics |

`qm_only` only removes the MM electrostatic input of the physics-embedding;
it does not remove the PaiNN backbone or the density prediction task. The
three variants therefore differ exactly in the available physical-field
information.

## 3. Directory layout

```
experiments/painn_physical_embedding_ablation/
├── README.md                        # This document.
├── configs/
│   ├── shared.yaml                  # Semantic protocol shared by all nine runs.
│   └── runs/                        # One yaml per variant × seed (9 files).
│       ├── full_seed{42,2026,3407}.yaml
│       ├── potential_only_seed{42,2026,3407}.yaml
│       └── qm_only_seed{42,2026,3407}.yaml
├── initializations/                 # Shared initial model states (one per seed).
│   ├── seed42.pt / seed2026.pt / seed3407.pt
│   └── manifest.json                # State-dict SHA-256 for the three files.
├── runs/                            # Training outputs (created at runtime).
│   └── <variant>_seed<seed>/        # log.txt, checkpoint.pt, checkpoint_latest.pt, ...
├── evaluation/
│   ├── best_checkpoint_test/        # Frozen test results (9 JSONs) = result cache.
│   ├── extended_data_table_4_audit.json  # Audit produced by verify_paper_table.py.
│   └── summary.json                 # Optional aggregate produced by summarize_results.py.
├── scripts/
│   ├── common.py                    # Tiny shared helpers (paths, atomic JSON writes).
│   ├── generate_initial_checkpoints.py  # Rebuild initializations/*.pt from scratch.
│   ├── train_all.py                 # Train all nine configs sequentially on one host.
│   ├── evaluate_density_only.py     # Evaluate one checkpoint on a held-out split.
│   ├── evaluate_all.py              # Evaluate all nine checkpoints; write the cache.
│   ├── summarize_results.py         # Aggregate the cache into mean ± sd + paired bootstrap.
│   └── verify_paper_table.py        # Verify the cache and the release checkpoints.
└── tests/
    ├── conftest.py
    └── test_physical_embedding_ablation.py
```

## 4. Fair training and model-selection protocol

- **Seeds:** `42`, `2026`, `3407`.
- The three variants of one seed share the same initial model state
  (`initializations/seed*.pt`); the training configs differ only in
  `field_input_mode`.
- All trainings use the density-only, no-curriculum protocol with fixed
  train/validation/test splits.
- Each run selects `training/checkpoint.pt` (written as `<run_dir>/checkpoint.pt`)
  **only** by the validation `val/ModelSelectScore` with `mode=min`. The test
  split never participates in checkpoint selection, early stopping, or
  hyperparameter choice.
- The test split contains **6,108 systems** and **67,187,568 valid probes**:
  `50,537,480` probes with `rho < 0.1` and `16,650,088` probes with `rho >= 0.1`.
- Evaluation reports the `current_public` prediction:

  ```text
  NMAPE (%) = 100 × sum(|rho_pred - rho_ref|) / sum(rho_ref)
  ```

  summed over valid probes only. Error bars in the tables are the sample
  standard deviation over the three seeds (`ddof=1`), not the standard error.

### Validation-selected checkpoints

The table below lists the training epochs of the validation-selected
checkpoints (one-based, human-readable). The evaluated files are always each
run's `<run_dir>/checkpoint.pt`.

| Variant | seed 42 | seed 2026 | seed 3407 |
| --- | ---: | ---: | ---: |
| `full` | 105 | 170 | 203 |
| `potential_only` | 170 | 182 | 155 |
| `qm_only` | 125 | 196 | 194 |

## 5. Requirements

- A Linux host with at least one NVIDIA GPU (the runs were produced on
  RTX 3090-class GPUs).
- Conda environment `qm2mol` (the project training environment; see the
  repository root for its definition).
- The dataset package on the NAS, mounted read-only:

  ```text
  /mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1
  ```

  The configs resolve the data root through the environment variable
  `PLSURFACE_DATA_ROOT`:

  ```yaml
  data:
    data_root: ${PLSURFACE_DATA_ROOT}/hdf5/r2scan3c_base
  ```

  so set it once per shell:

  ```bash
  export PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1
  ```

> **NAS note.** The dataset is large. All the commands below must be executed
> from the repository root, and every command inherits `PLSURFACE_DATA_ROOT`
> from the environment (or receives it via `--env`, see §8).

## 6. Step-by-step reproduction

All commands run from the repository root
(`PLSurfaceStage1_review_release_v1/`).

### 6.1 Environment

```bash
conda activate qm2mol
export PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1
```

### 6.2 Initializations (optional — the files are already shipped)

The three shared initial states are checked in under `initializations/`.
To regenerate them from scratch:

```bash
python experiments/painn_physical_embedding_ablation/scripts/generate_initial_checkpoints.py
```

This rebuilds `seed{42,2026,3407}.pt` and their `manifest.json` with the same
state-dict SHA-256s recorded in the manifest.

### 6.3 Train

To train the full formal matrix (nine runs) sequentially:

```bash
python experiments/painn_physical_embedding_ablation/scripts/train_all.py --gpu 0
```

- `--gpu N` overrides every config's `gpu_ids` with GPU `N`, so the whole
  matrix can run on a single card. Omit it to use each config's own `gpu_ids`.
- `--env KEY=VALUE` passes extra environment variables to the child training
  processes (repeatable), e.g.
  `--env PLSURFACE_DATA_ROOT=/path/to/release_root`.
- `--dry-run` only parses the configs, validates them, and builds each model
  (no dataset access, no GPU), which is useful to sanity-check a machine.
- `--configs A.yaml B.yaml ...` trains an explicit subset.
- `--continue-on-error` keeps going after a failed run; by default the script
  stops at the first failure and exits non-zero.

Each run writes to
`experiments/painn_physical_embedding_ablation/runs/<variant>_seed<seed>/`:

| File | Meaning |
| --- | --- |
| `log.txt` | Full training log. |
| `checkpoint.pt` | **Validation-selected** checkpoint (`val/ModelSelectScore`, `mode=min`). This is the model used for the paper table. |
| `checkpoint_latest.pt` | Most recent snapshot (restartable). |
| `checkpoint_final.pt` | Snapshot after the last epoch. |
| `events.out.tfevents.*` | TensorBoard events. |

To train a single config directly:

```bash
python src/train_qmmm.py --config experiments/painn_physical_embedding_ablation/configs/runs/full_seed42.yaml
```

To resume an interrupted run, create a small override file (the config loader
supports `extends`):

```yaml
# experiments/painn_physical_embedding_ablation/runs/full_seed42/resume.yaml
extends: experiments/painn_physical_embedding_ablation/configs/runs/full_seed42.yaml
run:
  checkpoint_path: experiments/painn_physical_embedding_ablation/runs/full_seed42/checkpoint_latest.pt
```

and train with `--config .../resume.yaml`.

### 6.4 Evaluate on the test set

Once training produced `checkpoint.pt` for every run:

```bash
python experiments/painn_physical_embedding_ablation/scripts/evaluate_all.py
```

This locates each run's `checkpoint.pt` via its config's `run.log_dir`,
launches `evaluate_density_only.py` with the same config, and writes the
result cache:

```text
evaluation/best_checkpoint_test/<variant>_seed<seed>_best_test.json
evaluation/best_checkpoint_test/<variant>_seed<seed>_best_test.systems.csv
```

Options mirror those of `train_all.py`:

- `--env KEY=VALUE` supplies `PLSURFACE_DATA_ROOT` (or `--env` it is read from
  the environment).
- `--checkpoint-name NAME` selects another snapshot
  (default `checkpoint.pt`).
- `--device cuda:0` / `--device cpu`.
- `--max-batches N` limits the loader for smokes.
- `--configs ...` evaluates a subset.
- `--continue-on-error` keeps going after a failure.

To evaluate a single run directly:

```bash
python experiments/painn_physical_embedding_ablation/scripts/evaluate_density_only.py \
    --config experiments/painn_physical_embedding_ablation/configs/runs/full_seed42.yaml \
    --checkpoint experiments/painn_physical_embedding_ablation/runs/full_seed42/checkpoint.pt \
    --output-prefix experiments/painn_physical_embedding_ablation/evaluation/best_checkpoint_test/full_seed42_best_test
```

The evaluator writes one frozen JSON with the schema:

```json
{
  "evaluated_at": "2026-08-08T17:28:53.413029+00:00",
  "config": "experiments/painn_physical_embedding_ablation/configs/runs/full_seed42.yaml",
  "checkpoint": "models/extended_data_table_4/full/seed42/checkpoint.pt",
  "split": "test",
  "systems": 6108,
  "metrics": {
    "current_public": {
      "all":    { "abs_error": ..., "nmape_percent": 0.3310..., "points": 67187568, "reference": ... },
      "lt_0p1": { "abs_error": ..., "nmape_percent": 0.7101..., "points": 50537480, "reference": ... },
      "ge_0p1": { "abs_error": ..., "nmape_percent": 0.3068..., "points": 16650088, "reference": ... }
    }
  }
}
```

plus a per-system CSV (`pdb_id, filename, nmape_percent, mae, rmse, points`).
`config` and `checkpoint` are stored relative to the repository root when
possible, so the cache stays portable.

### 6.5 Summarize

```bash
python experiments/painn_physical_embedding_ablation/scripts/summarize_results.py
```

writes `evaluation/summary.json` with:

- `seed_summary`: mean ± sample standard deviation (ddof=1) of the global
  NMAPE (%) per variant over the three seeds;
- `pdb_paired_bootstrap`: 95% bootstrap CIs of the per-system NMAPE
  difference between `full` and each other variant, when the `*.systems.csv`
  sidecars are present.

### 6.6 Verify the cached results

`verify_paper_table.py` is the release audit. It checks, for each of the nine
variants × seed entries in `evaluation/best_checkpoint_test/`:

1. the recorded `config`, `checkpoint`, `split`, and system count (6,108);
2. the SHA-256 of the release checkpoint against
   `metadata/checkpoint_manifest.json`;
3. the recorded probe counts per density partition (67,187,568 / 50,537,480 /
   16,650,088);
4. that the recomputed means and sample standard deviations match the paper
   table (rounded to four decimals).

```bash
python experiments/painn_physical_embedding_ablation/scripts/verify_paper_table.py
```

A successful run prints `{"status": "passed", ...}` and rewrites
`evaluation/extended_data_table_4_audit.json` with the full per-file evidence
(hashes, per-seed values, recomputed summary). This audit file is the machine
readable proof that the frozen cache matches the published table.

> The audit verifies the **released** checkpoints under
> `models/extended_data_table_4/`. Freshly trained checkpoints live under
> `runs/`; copy a freshly trained `checkpoint.pt` into the release tree only
> after re-selecting it on validation, and then re-run the audit to refresh
> the hashes.

## 7. Running the tests

```bash
conda activate qm2mol
python -m pytest experiments/painn_physical_embedding_ablation/tests/ -q
```

The suite covers:

- the `full`/`asinh_rescaled` physics-feature formula regression;
- invariance of the state-dict structure and the initial hash across the three
  input modes;
- `qm_only` invariance to the MM environment and `full` responsiveness;
- `potential_only` strictly zeroing $\mathbf{E}$ while keeping $V$ and the gauge;
- the locked router/proatoms input hashes;
- strict initialization-checkpoint reload;
- the density-only loss forbidding auxiliary keys and spatial autograd;
- a CUDA smoke of one density-only trainer step.

## 8. Small-sample smoke test on the NAS dataset

Because the dataset lives on a NAS and is large, use these commands to verify
the pipeline logic with a tiny subset before launching full runs. The trick is
a data root containing a **symlink to a single HDF5 shard**, so dataset
construction scans one file instead of all 43 shards.

1. Create a smoke workspace with a one-shard data root and a three-system
   split file (the split file maps integer indices into the dataset; `0, 1, 2`
   are the first three systems of the shard):

   ```bash
   mkdir -p /tmp/painn_ablation_smoke/mini_base
   ln -s /mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1/hdf5/r2scan3c_base/qmfield_001.h5 \
       /tmp/painn_ablation_smoke/mini_base/qmfield_001.h5
   printf '{"train": [0], "validation": [1], "test": [2]}\n' \
       > /tmp/painn_ablation_smoke/split.json
   ```

2. Create a small override config:

   ```yaml
   # /tmp/painn_ablation_smoke/smoke_full.yaml
   extends: /home/hk/project/PLSurfaceStage1_review_release_v1/experiments/painn_physical_embedding_ablation/configs/runs/full_seed42.yaml
   run:
     log_dir: /tmp/painn_ablation_smoke/runs/full_seed42
     epochs: 1
     checkpoint_steps: 0
   data:
     data_root: /tmp/painn_ablation_smoke/mini_base
     split_file: /tmp/painn_ablation_smoke/split.json
     train_probes: 64
     val_probes: 64
     test_probes: 64
     batch_size: 2
     val_batch_size: 1
     train_workers: 0
     val_workers: 0
   ```

3. Train a couple of optimizer steps (`--max-steps` makes `train_qmmm.py`
   exit safely; one epoch over the tiny split also triggers a validation and
   writes the validation-selected `checkpoint.pt`):

   ```bash
   python experiments/painn_physical_embedding_ablation/scripts/train_all.py \
       --configs /tmp/painn_ablation_smoke/smoke_full.yaml \
       --max-steps 2 --gpu 0 \
       --env PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1
   ```

4. Evaluate the smoke checkpoint on a single test batch:

   ```bash
   python experiments/painn_physical_embedding_ablation/scripts/evaluate_all.py \
       --configs /tmp/painn_ablation_smoke/smoke_full.yaml \
       --max-batches 1 --device cpu \
       --output-dir /tmp/painn_ablation_smoke/eval \
       --env PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1
   ```

5. Inspect `/tmp/painn_ablation_smoke/eval/full_seed42_best_test.json`: it must
   report `"split": "test"` and `"systems": 1` with finite
   `current_public` NMAPE values, plus the sibling `.systems.csv`.

This smoke exercises every stage (config loading, dataset + graph
construction, initial-state loading, training step, checkpoint saving,
checkpoint loading, and result caching) without touching the full dataset.

## 9. Results

### Three-seed summary

| Variant | all NMAPE (%) | `rho < 0.1` NMAPE (%) | `rho >= 0.1` NMAPE (%) |
| --- | ---: | ---: | ---: |
| `full` | **0.3188 ± 0.0157** | **0.6791 ± 0.0269** | 0.2958 ± 0.0157 |
| `potential_only` | 0.3194 ± 0.0020 | 0.7616 ± 0.0036 | **0.2912 ± 0.0023** |
| `qm_only` | 0.3917 ± 0.0187 | 1.0822 ± 0.0213 | 0.3475 ± 0.0185 |

### Per-seed results

| Variant | seed | all NMAPE (%) | `rho < 0.1` NMAPE (%) | `rho >= 0.1` NMAPE (%) |
| --- | ---: | ---: | ---: | ---: |
| `full` | 42 | 0.331039 | 0.710138 | 0.306805 |
| `full` | 2026 | 0.324309 | 0.661253 | 0.302769 |
| `full` | 3407 | 0.301122 | 0.666048 | 0.277793 |
| `potential_only` | 42 | 0.317432 | 0.761337 | 0.289055 |
| `potential_only` | 2026 | 0.321451 | 0.758074 | 0.293539 |
| `potential_only` | 3407 | 0.319379 | 0.765260 | 0.290876 |
| `qm_only` | 42 | 0.413239 | 1.106476 | 0.368923 |
| `qm_only` | 2026 | 0.381274 | 1.066971 | 0.337439 |
| `qm_only` | 3407 | 0.380527 | 1.073035 | 0.336258 |

## 10. Interpretation

1. **MM electrostatics gives a stable and substantial improvement.** Relative
   to `qm_only`, `full` lowers the global mean NMAPE from `0.3917%` to
   `0.3188%` (~18.6% relative); in the low-density region from `1.0822%` to
   `0.6791%` (~37.2%); and in the higher-density region from `0.3475%` to
   `0.2958%` (~14.9%). The direction is consistent across all three seeds.

2. **The field provides extra low-density information.** Compared with
   `potential_only`, `full` is lower on `rho < 0.1` in all three seeds, with
   the mean NMAPE dropping from `0.7616%` to `0.6791%` (~10.8% relative). The
   vector field complements the directional local information that the scalar
   potential alone cannot provide.

3. **State the scope honestly.** `full` and `potential_only` have essentially
   the same global mean NMAPE (`0.3188%` vs `0.3194%`), and `potential_only`
   is slightly better on average in the `rho >= 0.1` region. This ablation
   therefore supports "physical-field input is effective, and the field
   particularly helps low-density prediction" — it does **not** support
   claiming that `full` strictly dominates potential-only input in every
   density range.
