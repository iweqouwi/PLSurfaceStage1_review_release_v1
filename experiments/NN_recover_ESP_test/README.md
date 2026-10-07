# NN_recover_ESP_test — Neural Electron-Density Recovery of Protein Surface Electrostatic Potentials

**This document is the single authoritative tutorial for the `NN_recover_ESP_test` experiment.** It replaces all previous per-experiment reports. Everything needed to understand, reproduce, and verify the published benchmark lives here.

---

## 1. What this experiment measures

We replace the conventional atom-centred partial-charge front end of a protein surface
electrostatic-potential (ESP) representation with a **continuous neural electron density**, and
measure how faithfully that density reconstructs the **r2SCAN-3c / QM/MM AO reference potential**
on a fixed ligand-facing solvent-excluded surface (SES), in vacuum and under zero-salt
implicit-solvent Poisson–Boltzmann (PB) screening.

Headline result (300 systems, system-level macro mean, all 408,165 saved SES sample points):

| Metric (all ligand-facing SES) | Vacuum | Implicit-solvent PB |
|---|---:|---:|
| MAE vs AO reference, au | 0.00760 | **0.00689** |
| RMSE vs AO reference, au | 0.009794 | **0.008921** (≈ 5.598 kcal·mol⁻¹·e⁻¹) |
| Pearson *r* | 0.9921 | **0.9953** |

PB decreases the matched-field MAE on 260 of 300 systems (paired ΔMAE = −0.000704 au,
95% CI −0.000840 to −0.000586). The claim is scoped exactly to the matched r2SCAN-3c/QM/MM
AO reference; it is **not** a claim about experimental solvation potentials or downstream
docking/affinity accuracy.

The complete paper tables (Table 1, Table S1), statistical definitions, and per-system data
paths are in [Section 8](#8-paper-tables).

---

## 2. Physical definition

### 2.1 Systems, surface, and reference state

- Every sample is a **protein-only, unbound-in-place QM/MM state**, frozen at the holo receptor
  geometry. The holo ligand is a geometry-only anchor read from the CIF (residue `MOL/LIG/UNL/UNK/DRG`);
  it never contributes to the QM density, the real-MM point charges, or the charge-shift sources.
- The surface is the protein-only **MSMS/Connolly SES** (probe radius 1.5 Å, density
  3.0 vertices Å⁻²), restricted to the ligand-facing patch and regularly sampled at ≈ 1 Å spacing.
  This "fixed SES point cloud + per-point ESP" interface is compatible with MaSIF, PL-PatchSurfer,
  and BindSiteS-CNN style surface fingerprints.
- The AO reference is the frozen r2SCAN-3c/QM/MM density matrix evaluated on the same sample
  points through GPU4PySCF AO integrals — not an atom-centred charge model.
- The NN branch uses one fixed deployed density model, evaluated on a level-1 Becke grid with
  compact-support tapering and electron-count-conservation rescaling:

  $$\int \rho_X(\mathbf r)\,d\mathbf r = \sum_A Z_A^{\mathrm{eff}} - Q_{\mathrm{QM}},\qquad X \in \{\mathrm{AO},\mathrm{NN}\},$$

  where $Z_A^{\mathrm{eff}}$ follows the Def2-ECP-consistent effective nuclear charge convention.
  AO and NN branches therefore share identical electron counts and nuclear potentials.

### 2.2 Vacuum surface potential

$$\phi_X^{\mathrm{vac}}(\mathbf s) = \sum_A \frac{Z_A^{\mathrm{eff}}}{|\mathbf s-\mathbf R_A|} - \int \frac{\rho_X(\mathbf r)}{|\mathbf s-\mathbf r|}\,d\mathbf r + \sum_{j\in\mathrm{MM+shift}} \frac{q_j}{|\mathbf s-\mathbf R_j|}.$$

"Vacuum" means no continuum dielectric reaction field; the frozen real-MM and charge-shift
embedding sources are retained. AO and NN differ only through $\rho_{\mathrm{AO}}$ vs $\rho_{\mathrm{NN}}$.

### 2.3 Implicit-solvent PB surface potential

$$\phi_X^{\mathrm{PB}}(\mathbf s) = \phi_X^{\mathrm{vac,strict}}(\mathbf s) + \phi_X^{\mathrm{rxn}}(\mathbf s),$$

with $\phi_X^{\mathrm{rxn}}$ from a zero-salt PB solve driven by Becke/FMM free potentials in the
dielectric transition region. Both branches share the frozen geometry, SES sample points, PB
lattice, dielectric cavity, effective nuclei, embedding sources, and all numerical parameters —
**the only substituted physical input is the AO vs NN electron density**.

Fixed PB numerics: grid spacing 1.0 Å, padding 12 Å, $\epsilon_{\mathrm{in}}=2.0$,
$\epsilon_{\mathrm{out}}=78.5$, smooth dielectric width 0.75 Å, ionic strength 0 M, FMM tolerance
1e-6, CIC electron-source compression spacing 0.25 Å. The PB cavity is a smoothed union of
expanded atom spheres and is not pointwise identical to the MSMS SES; that surface–cavity
difference is a stated limitation of the continuum definition.

### 2.4 Statistical definitions

- All metrics (MAE, RMSE, P95 absolute error, Pearson *r*, Spearman *ρ*, sign agreement) are
  computed **inside each system first**, then macro-averaged over the 300 systems with equal weight.
- Confidence intervals use 10,000 system-level paired non-parametric bootstrap draws (seed `20260803`).
- Sign agreement is evaluated only where the AO reference magnitude is ≥ 0.01 au.
- "PB−vacuum" is the per-system MAE difference averaged afterwards; a negative value means the
  matched-field fidelity of NN-PB relative to AO-PB improved. It is not an experimental accuracy claim.

---

## 3. Repository layout

```text
PLSurfaceStage1_review_release_v1/
├── experiments/NN_recover_ESP_test/          # THIS experiment (self-contained entries + tests)
│   ├── README.md                             # this document (single authoritative tutorial)
│   ├── manifests/
│   │   ├── strict_unbound_300.json           # frozen 300-system cohort (release-relative paths)
│   │   ├── strict_unbound_300.audit.json     # build-time audit provenance of the frozen cohort
│   │   └── paired_pb_primary_300_h100_grid1_cic025.json   # frozen paired AO-PB/NN-PB manifest
│   ├── scripts/                              # all runnable entry points
│   │   ├── run_surface_esp.py                # one-system vacuum surface ESP (also: audit-deployment)
│   │   ├── run_surface_esp_batch.py          # multi-GPU batch vacuum runner (strict cohort)
│   │   ├── summarize_surface_esp.py          # vacuum aggregation (macro means + bootstrap)
│   │   ├── run_paired_solvated_pb_batch.py   # matched AO-PB / NN-PB batch runner
│   │   ├── summarize_paired_solvated_pb.py   # final paper-table analysis
│   │   ├── migrate_surface_esp_run.py        # migrate a completed legacy run to the flat v2 layout
│   │   ├── verify_release_results.py         # recompute aggregates from the frozen paper CSVs
│   │   └── verify_release_cache.py           # pointwise rerun-vs-release-cache verification
│   ├── tests/                                # all surface-ESP unit/integration tests
│   └── results/
│       ├── paired_pb_reaction_primary300_h100_grid1_cic025_20260801/   # final paper results
│       │   ├── FINAL_FULL300_ANALYSIS.json
│       │   ├── TABLE1_FULL300_VACUUM_IMPLICIT_PB.csv
│       │   ├── summary.json
│       │   └── system_metrics.csv            # 300 systems × 3 regions
│       └── aggregate/
│           ├── strict_unbound_summary.json
│           └── strict_unbound_system_metrics.csv
├── src/surface_esp/                          # shared library (single-system API + PB backends)
│   ├── contracts.py      # profiles, deployments, request/result dataclasses, path resolution
│   ├── system_loader.py  # ORCA QM/MM system loading (chk, inp, prms, pdb, cif, xyz)
│   ├── ses.py            # MSMS SES, ligand-facing patch, regular sampling
│   ├── density_source.py # strict NN density deployment + checkpoint audit
│   ├── electrostatics.py # Coulomb potentials, ECP nuclear charges, density electron counts
│   ├── pipeline.py       # run_surface_esp(): one-system vacuum surface ESP
│   ├── output.py         # NPZ/CSV/PLY artifacts, finite_metrics
│   ├── volume.py         # FMM potential helpers (laplace_fmm_potential)
│   ├── pb.py             # implicit-solvent PB backend
│   ├── pairing.py        # AO/NN paired-source construction
│   ├── solvated_pb.py    # single-system PB surface ESP
│   └── paired_solvated_pb.py   # matched AO-PB/NN-PB per-system computation
├── configs/surface_esp/
│   ├── protein_only_holo_anchored_r2scan3c.yaml            # production profile (vacuum + PB)
│   └── deployments/r2scan3c_qmmm_ecp.yaml                 # NN deployment contract
└── models/r2scan3c_painn_paper_archive/checkpoint.pt      # deployed NN density checkpoint
```

The NN model architecture config referenced by the deployment is
`experiments/element_routed_safety_valve/configs/router_safety.yaml`.

---

## 4. Published data (release root)

Set the release data root for every command in this experiment:

```bash
export PLSURFACE_ESP_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1
```

```text
${PLSURFACE_ESP_DATA_ROOT}/
├── esp/strict_unbound/                       # frozen result cache (the "ground truth" for verification)
│   ├── systems/<system_id>/                  # 300 per-system artifacts
│   │   ├── metadata.json                     # plsurface-surface-esp-v2 provenance
│   │   ├── surface_esp_samples.npz           # lossless per-point AO/NN vacuum ESP arrays
│   │   ├── surface_esp_samples.csv           # human-readable copy
│   │   ├── surface_esp_samples.ply           # point cloud for PyMOL/MeshLab/ParaView
│   │   └── receptor_ses_patch.npz            # SES mesh, masks, sample provenance
│   ├── surface_esp_summary.json
│   ├── surface_esp_system_metrics.csv        # 300-system vacuum metrics
│   ├── batch_summary.json / run.json / manifest.json / migration.json
└── orca_raw/MD_gas_r2scan3c_protein_ESP_test_dir/<system_id>/   # rerun source data (300 dirs)
```

Each source system directory contains the complete frozen QM/MM state needed for a rerun:
`<id>.inp`, `<id>.out`, `<id>_protein.chk`, `<id>.property.txt`, `<id>.log`, `<id>.pdb`,
`<id>_QM.pdb`, `<id>_QMMM.xyz`, `<id>_QMMM.cif`, `<id>.ORCAFF.prms`. The `.chk` file carries the
AO density matrix used by the exact GPU4PySCF reference.

**Path convention.** The frozen manifests store `system_dir`, `source_files.*`,
`source_dir`, and `existing_surface_dir` **relative to `${PLSURFACE_ESP_DATA_ROOT}`**. Runners
resolve them at load time and fail with a clear message if the environment variable is unset.
Absolute paths are still accepted (useful for ad-hoc local runs).

---

## 5. Environment and prerequisites

- Conda environment: `qm2mol`
- Python 3.10 with `torch`, `cupy`, `gpu4pyscf`, `pyscf`, `numpy`, `scipy`
- One or more NVIDIA GPUs (the production vacuum run used 4× RTX 3090; a single GPU works for smokes)
- MSMS binary: `/home/data/hk/installed/APBS-3.4.1.Linux/bin/msms`
  (pass `--msms-bin`; the binary is not bundled with the code)
- Source data: either the original location `/mnt/nas/hk/orca_gas_r2scan3c_protein_dir/` or the
  published copy under `${PLSURFACE_ESP_DATA_ROOT}/orca_raw/MD_gas_r2scan3c_protein_ESP_test_dir/`

Quick sanity check:

```bash
cd /home/hk/project/PLSurfaceStage1_review_release_v1
conda run -n qm2mol python -m pytest experiments/NN_recover_ESP_test/tests/ -q
```

Expected: `42 passed, 3 skipped` (the three skips are opt-in GPU tests; they run when a CUDA
device is visible — see `test_surface_esp_gpu_coulomb.py` and `test_surface_esp_gpu_grid.py`).

---

## 6. Reproducing the benchmark

All commands run from the project root with `${PLSURFACE_ESP_DATA_ROOT}` exported.

### 6.1 Vacuum surface ESP (AO reference + NN density → SES points)

Single system:

```bash
python experiments/NN_recover_ESP_test/scripts/run_surface_esp.py run \
  --profile configs/surface_esp/protein_only_holo_anchored_r2scan3c.yaml \
  --system-dir ${PLSURFACE_ESP_DATA_ROOT}/orca_raw/MD_gas_r2scan3c_protein_ESP_test_dir/5mgm_67_215_protein \
  --output-dir tmp/one_system \
  --msms-bin /home/data/hk/installed/APBS-3.4.1.Linux/bin/msms \
  --device cuda:0
```

Batch over the frozen 300-system cohort (4 GPUs, production settings):

```bash
python experiments/NN_recover_ESP_test/scripts/run_surface_esp_batch.py \
  --profile configs/surface_esp/protein_only_holo_anchored_r2scan3c.yaml \
  --manifest experiments/NN_recover_ESP_test/manifests/strict_unbound_300.json \
  --run-dir tmp/vacuum_300 \
  --msms-bin /home/data/hk/installed/APBS-3.4.1.Linux/bin/msms \
  --devices 0,1,2,3 --cpu-workers 24 --target-successes 300 --resume
```

Smoke on a subset (1 GPU, non-production resources):

```bash
python experiments/NN_recover_ESP_test/scripts/run_surface_esp_batch.py \
  --profile configs/surface_esp/protein_only_holo_anchored_r2scan3c.yaml \
  --manifest <subset-manifest> \
  --run-dir tmp/vacuum_smoke \
  --msms-bin /home/data/hk/installed/APBS-3.4.1.Linux/bin/msms \
  --devices 0 --cpu-workers 6 --target-successes 3 \
  --allow-noncohort-manifest --allow-nonproduction-resources
```

Vacuum aggregation (macro means + bootstrap):

```bash
python experiments/NN_recover_ESP_test/scripts/summarize_surface_esp.py \
  --manifest experiments/NN_recover_ESP_test/manifests/strict_unbound_300.json \
  --batch-summary tmp/vacuum_300/batch_summary.json \
  --output-dir tmp/vacuum_300/aggregate \
  --bootstrap-replicates 10000 --seed 20260803
```

### 6.2 Pointwise verification against the published cache

```bash
python experiments/NN_recover_ESP_test/scripts/verify_release_cache.py \
  --run-dir tmp/vacuum_smoke \
  --cache-root ${PLSURFACE_ESP_DATA_ROOT}/esp/strict_unbound
```

The verifier compares, for every system and every point, the rerun's
`surface_esp_samples.npz` with the frozen cache. Geometry, normals, masks, and the
AO reference fields must reproduce **exactly**; NN-density fields are compared with
`--atol` (au, default 1e-6, rtol 0). A JSON report is written to
`<run-dir>/verify_release_cache.json` and the exit code is non-zero on failure.

### 6.3 Matched AO-PB / NN-PB implicit-solvent benchmark

The paired PB run re-reads the immutable vacuum SES samples from
`${PLSURFACE_ESP_DATA_ROOT}/esp/strict_unbound/systems/<system_id>/` (via the frozen manifest's
`existing_surface_dir`) and rebuilds matched AO/NN volume sources from each source system's `.chk`
and the NN model.

```bash
python experiments/NN_recover_ESP_test/scripts/run_paired_solvated_pb_batch.py \
  --manifest experiments/NN_recover_ESP_test/manifests/paired_pb_primary_300_h100_grid1_cic025.json \
  --run-dir tmp/pb_300 \
  --profile configs/surface_esp/protein_only_holo_anchored_r2scan3c.yaml \
  --devices 0,1,2,3 --cpu-workers 24 --max-systems 300 \
  --density-chunk-size 16384 --fmm-target-chunk-size 4096 --reaction-becke-grid-level 1
```

All PB numerical defaults (`--pb-grid-spacing-angs 1.0`, `--pb-grid-padding-angs 12`,
`--eps-in 2.0`, `--eps-out 78.5`, `--smooth-width-angs 0.75`, `--ionic-strength-m 0`,
`--cg-rtol 1e-6`, `--cg-maxiter 600`, `--fmm-eps 1e-6`, `--fmm-source-compression-angs 0.25`)
match the frozen production settings recorded in `results/.../run.json`.

Final paper analysis:

```bash
python experiments/NN_recover_ESP_test/scripts/summarize_paired_solvated_pb.py \
  --run-dir tmp/pb_300 --bootstrap-draws 10000 --seed 20260803
```

### 6.4 Frozen-paper self-check

```bash
python experiments/NN_recover_ESP_test/scripts/verify_release_results.py
```

This recomputes the macro means from the frozen `system_metrics.csv` files, cross-checks the
vacuum MAE recorded by two independent runs, and validates them against
`FINAL_FULL300_ANALYSIS.json` with 5e-15 tolerance.

### 6.5 Legacy-run migration

If you own an older vacuum run written in the legacy `artifacts/<model>/<system>/<nuclear_treatment>/<surface>`
layout, migrate it to the flat v2 layout with:

```bash
python experiments/NN_recover_ESP_test/scripts/migrate_surface_esp_run.py \
  --run-dir <legacy-run-dir> --legacy-batch-summary <legacy-batch-summary.json> \
  --manifest experiments/NN_recover_ESP_test/manifests/strict_unbound_300.json \
  --profile configs/surface_esp/protein_only_holo_anchored_r2scan3c.yaml
```

Fresh runs of `run_surface_esp_batch.py` already write the flat v2 layout directly.

---

## 7. Frozen cohort

- `manifests/strict_unbound_300.json` is the **definitive** system list: exactly 300 primary
  systems (`selection_tier = primary`), protein-only, 200–500 real QM atoms, elements {H,C,N,O,S},
  one holo CIF anchor residue, disjoint from every archive PDB. No cohort builder script is part
  of the release; the list is frozen.
- `manifests/strict_unbound_300.audit.json` records the build-time audit that produced the list.
- Per-system rows carry `system_dir` and `source_files` (chk/inp/ORCAFF.prms/QM.pdb/QMMM.cif/QMMM.xyz)
  relative to `${PLSURFACE_ESP_DATA_ROOT}`.

---

## 8. Paper tables

All potentials in atomic units (1 au = 27.2114 V; 1 au = 627.509474 kcal·mol⁻¹·e⁻¹).

### Table 1 — NN density vs AO reference surface ESP recovery

| SES region | Systems / sample points | Vacuum MAE, au [95% CI] | PB MAE, au [95% CI] | Paired ΔMAE (PB−vacuum), au [95% CI] | Systems with lower PB MAE | Vacuum / PB RMSE, au (PB [95% CI]) | PB reaction-only MAE, au |
|---|---:|---:|---:|---:|---:|---:|---:|
| All ligand-facing SES | 300 / 408,165 | 0.00760 [0.00682, 0.00860] | 0.00689 [0.00620, 0.00778] | −0.000704 [−0.000840, −0.000586] | 260 / 300 | 0.009794 / 0.008921 [0.008010, 0.010070] | 0.00130 |
| Pocket core (ligand distance ≤ 5 Å) | 300 / 203,747 | 0.00942 [0.00854, 0.01050] | 0.00860 [0.00778, 0.00960] | −0.000820 [−0.000969, −0.000677] | 252 / 300 | 0.011247 / 0.010298 [0.009341, 0.011421] | 0.00152 |
| Pocket context (5–8 Å) | 300 / 204,418 | 0.00583 [0.00508, 0.00684] | 0.00523 [0.00458, 0.00609] | −0.000604 [−0.000765, −0.000483] | 265 / 300 | 0.007696 / 0.006927 [0.005994, 0.008161] | 0.00108 |

Notes. System-level macro mean; 95% CI from 10,000 system-level paired bootstrap (seed 20260803).
`reaction-only MAE` is the MAE of NN-minus-AO PB reaction fields. RMSE conversions: PB full /
core / context macro RMSE = 5.598 / 6.462 / 4.347 kcal·mol⁻¹·e⁻¹; vacuum = 6.146 / 7.058 / 4.829.
Pooled-point PB full-surface RMSE = 0.013134 au (sensitivity check only, not a table metric).

### Table S1 — Error tails, field ordering, and sign fidelity

| SES region | Vacuum / PB P95 |error|, au | Vacuum / PB Pearson *r* | Vacuum / PB Spearman *ρ* | PB sign agreement† |
|---|---:|---:|---:|---:|
| All ligand-facing SES | 0.01908 / 0.01742 | 0.9921 / 0.9953 | 0.9911 / 0.9958 | 0.9970 |
| Pocket core (≤ 5 Å) | 0.02028 / 0.01854 | 0.9925 / 0.9951 | 0.9910 / 0.9948 | 0.9961 |
| Pocket context (5–8 Å) | 0.01556 / 0.01396 | 0.9928 / 0.9959 | 0.9913 / 0.9964 | 0.9976 |

†Sign agreement only where |AO reference| ≥ 0.01 au; system-level macro mean.

Hardest systems by full-surface PB MAE: `2feq_9_399_protein` (0.09851 au, vacuum 0.11119,
*r* 0.7892), `1vyw_20_325_protein` (0.04453, *r* 0.8148), `1w1g_69_229_protein` (0.03043),
`4lgu_12_307_protein` (0.02456), `2o1c_65_260_protein` (0.02235). All 300 systems are retained.

---

## 9. Smoke verification (2026-08-14, GPU 0, qm2mol)

A three-system smoke (`5mgm_67_215_protein`, mid-error `4qd6_69_291_protein`, worst-error
`2feq_9_399_protein`) was rerun through the reorganized entry points and verified against the
published cache.

### 9.1 Vacuum SES ESP rerun vs published cache (pointwise)

`verify_release_cache.py` compared every field of `surface_esp_samples.npz` between the fresh
run and `${PLSURFACE_ESP_DATA_ROOT}/esp/strict_unbound/systems/<id>/`:

| Field group | Result |
|---|---|
| points, normals, ligand distances, core/context masks | **bitwise identical** (max abs diff 0.0) |
| `esp_embedding_au` (real-MM + charge-shift sources) | **bitwise identical** (0.0) |
| `reference_esp_qm_polarized_au`, `reference_esp_qmmm_total_au` (GPU4PySCF AO reference) | **bitwise identical** (0.0) |
| NN-density fields (`esp_qm_polarized_au`, `esp_qmmm_total_au`, `error_esp_qm_polarized_au`) | max abs diff **≤ 9.72e-6 au** across the three systems |

The NN-field residual has two components: (i) a global ~1e-7-relative conservation-rescale
difference (`raw_electron_count` 862.40903 vs 862.40894 e, i.e. the level-1 Becke quadrature sum
of the float32 NN density over 855,588 points differs in the 8th digit), and (ii) ~1e-6-relative
per-point float32 forward-pass noise. System-level macro metrics reproduce to
**≤ 1.6e-6 au** (e.g. `2feq_9_399_protein` vacuum MAE 0.11119492 vs 0.11119446). Both are far
below the paper's statistical precision (bootstrap CI width ~1e-3 au), so the published numbers
are reproduced for all practical purposes. `--atol` on the verifier controls the NN-field gate.

### 9.2 Paired AO-PB / NN-PB rerun

The paired PB entry point was rerun for the same three systems (`--density-chunk-size 16384
--fmm-target-chunk-size 4096 --reaction-becke-grid-level 1`, GPU 0). Per-system PB metrics
reproduce the published `system_metrics.csv` rows:

| System | Region | Smoke MAE, au | Published MAE, au | MAE diff, au |
|---|---|---:|---:|---:|
| 5mgm_67_215_protein | all / core / context | 0.00812639 / 0.00939890 / 0.00700962 | 0.00812642 / 0.00939893 / 0.00700963 | ≤ 3.4e-8 |
| 4qd6_69_291_protein | all / core / context | 0.00435713 / 0.00422952 / 0.00447222 | 0.00435687 / 0.00422920 / 0.00447200 | ≤ 3.2e-7 |
| 2feq_9_399_protein | all / core / context | 0.09850979 / 0.10231492 / 0.09400371 | 0.09850990 / 0.10231505 / 0.09400380 | ≤ 1.3e-7 |

The paired PB pipeline is therefore verified end-to-end through the reorganized entry points;
all per-system artifacts (`metadata.json`, `metrics.json`, `surface_esp_samples.npz`,
`pb_reaction_ao.npz`, `pb_reaction_nn.npz`, `receptor_ses_patch.npz`) are produced correctly.

---

## 10. Tests

```bash
conda run -n qm2mol python -m pytest experiments/NN_recover_ESP_test/tests/ -q
```

| Test file | Scope |
|---|---|
| `test_surface_esp.py` | numerical invariants of the single-system pipeline |
| `test_surface_esp_contracts.py` | profile/deployment/request contracts |
| `test_surface_esp_metrics.py` | `finite_metrics` statistics |
| `test_surface_esp_pb.py` | implicit-solvent PB backend gates |
| `test_surface_esp_unbound_anchor.py` | ligand anchors in protein-only systems |
| `test_surface_esp_volume.py` | FMM/cube helper contracts |
| `test_surface_esp_strict_unbound_runner.py` | batch runner provenance gates (loads `scripts/run_surface_esp_batch.py`) |
| `test_surface_esp_strict_unbound_summary.py` | vacuum aggregation contracts (loads `scripts/summarize_surface_esp.py`) |
| `test_surface_esp_gpu_coulomb.py` | opt-in GPU Coulomb regression |
| `test_surface_esp_gpu_grid.py` | opt-in GPU4PySCF Becke-grid equivalence gate |

---

## 11. References

1. Gainza, P. *et al.* Deciphering interaction fingerprints from protein molecular surfaces using geometric deep learning. *Nat. Methods* **17**, 184–192 (2020).
2. Hu, B. *et al.* PL-PatchSurfer: A novel molecular local surface-based method for exploring protein–ligand interactions. *Int. J. Mol. Sci.* **15**, 15122–15145 (2014).
3. Chan, E. *et al.* Classification of protein-binding sites using a spherical convolutional neural network. *J. Chem. Inf. Model.* **62**, 5383–5396 (2022).
4. Scheck, A. *et al.* RosettaSurf—A surface-centric computational design approach. *PLoS Comput. Biol.* **18**, e1009178 (2022).
5. Jurrus, E. *et al.* Improvements to the APBS biomolecular solvation software suite. *Protein Sci.* **27**, 112–128 (2018).
