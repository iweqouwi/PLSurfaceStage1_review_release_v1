# TIP3P/r2SCAN-3c explicit-water density fine-tuning

## Scope and status

This experiment adapts the vacuum-MD density models to explicit TIP3P-water
QM/MM fields with r2SCAN-3c reference densities.  The results below are the
completed test evaluations of the **current** checkpoints, not estimates from
the validation log:

| Evaluation role | Backbone | Evaluated checkpoint | Training state stored in checkpoint | SHA-256 |
|---|---|---|---|---|
| Density-only test | Charge3Net | `models/tip3p_charge3net_density_archive/checkpoint_latest.pt` | epoch 64 completed, step 36,642 | `33034d085253c372de13b4c560003183e09ba6a72cfe0aec5320896c72e46bbc` |
| Density-only test | PaiNN | `models/tip3p_painn_density_archive/checkpoint_latest.pt` | epoch 64 completed, step 45,824 | `eedbdb042a85802ec1b5aa4e605b5afcdf032326f51fd86fa0725e63d281c910` |
| Gradient/NCI test | PaiNN color head | `models/tip3p_painn_color_archive/checkpoint.pt` | stored `epoch=26`; 27 epochs completed, step 19,332 | `687e824ddb2fed424ad779885832c01277d7f96ede4b8028def1c50e81337900` |

The two density-only checkpoints are the final epoch-64 training snapshots and
therefore retain the semantic release name `checkpoint_latest.pt`.
The gradient/NCI
result deliberately uses the later user-supplied PaiNN color-head
`checkpoint.pt`; despite its directory name, its checkpoint metadata records
27 completed epochs, not 30 or 64.  Results from the three checkpoint roles
are therefore labeled separately and are not treated as epoch-matched model
comparisons.

## Leakage-safe test definition

The active partition is
`manifests/training/split_applicability_domain_715.json`: 5,727 / 716 / 715
PDB-group-disjoint train/validation/test systems.  Each test system contributes
60,000 base probes and 6,000 NCI-dense probes, for 47,190,000 selected points;
47,189,399 points remain after the common density-validity mask.  Both
backbones use exactly these systems and probe coordinates.

`6u5m_442_TIP3P_complex` (dataset index 7127) is held in the explicit
`excluded` partition.  Its compact S--F5 motif is absent from PaiNN
pretraining, training, and validation domains.  This was a post-hoc
applicability-domain decision made after the original PaiNN failure was
diagnosed.  Consequently, the 715-system results are an
**applicability-domain benchmark, not an untouched prospective confirmatory
test**.

## Evaluation protocol and retained caches

The current fine-tuned re-evaluations used all selected probes
(`--probes-per-system 0`), fixed seed 42, four disjoint shards, and the public
density returned by the all-element physical trust router.  The regenerated
PaiNN gradient/NCI pass placed one shard on each local RTX 3090 (GPU IDs 0--3).
The raw neural log-density is recorded only as a stability sentinel; it is
never substituted for the router's public field.  The iodine ECP/core exclusion in the configured density mask is applied
identically to all density comparisons.

The publication cache is distributed in the same per-PDB NPY layout used by
the base r2SCAN-3c and wB97X-D4 evaluations.  The original shard-local HDF5
files were conversion inputs only; they are not the release cache format.

| Evaluation | Aggregate result | Retained pointwise release cache |
|---|---|---|
| Current Charge3Net density | cache metadata copy of `metrics_summary.json` | `density/ChargeE3Net (fine-tuned)/<pdb>.npy` |
| Current PaiNN density | cache metadata copy of `metrics_summary.json` | `density/PaiNN (fine-tuned)/<pdb>.npy` |
| Charge3Net zero-shot, frozen r2SCAN-3c base | `metadata/charge3net_zero_shot_base/metrics.json` | `density/ChargeE3Net (base)/<pdb>.npy` |
| Current PaiNN gradient/NCI (new color-head checkpoint) | cache metadata copy of `metrics.json` | `nci/PaiNN (fine-tuned)/<field>/<pdb>.npy` |

Each density directory contains one routed `float32` prediction array per PDB.
Targets and probe order come from the frozen test HDF5 named by
`configs/release/catalog.yaml` (`density_suites.tip3p_r2scan3c`).  The PaiNN NCI tree
contains all 17 pointwise fields: predicted and reference density gradients,
gradient mask, predicted NCI sign, reference \(\lambda_2\), Hessian/RDG masks,
RDG target, probe region, nearest-element metadata, base/NCI-dense source, and
the density/selection fields.  The conversion audit reloads every NPY file and
requires dtype, shape, and C-order payload bytes to match its source HDF5
dataset exactly.  The copied cache audit verifies 715 unique systems and
47,190,000 selected probes, and reconciles the valid-density, gradient, NCI,
and both margin-subset counts with the merged metrics.

## Metric definitions

Density NMAPE is

\[
100\,\frac{\sum_i |\rho_i^{\rm pred}-\rho_i^{\rm ref}|}
              {\sum_i |\rho_i^{\rm ref}|}.
\]

MAE, RMSE, Pearson \(r\), and exact global Spearman \(r\) are evaluated on
the same valid points.  NMAPE is additionally stratified at
\(\rho^{\rm ref}=0.1\).  Per-system quantiles are unweighted quantiles of the
715 system-level NMAPEs.

For PaiNN, the public routed density is differentiated with respect to probe
coordinates.  Gradient magnitude and vector NMAE are respectively

\[
100\,\frac{\sum_i\left|\lVert\nabla\rho_i^{\rm pred}\rVert-
\lVert\nabla\rho_i^{\rm ref}\rVert\right|}
{\sum_i\lVert\nabla\rho_i^{\rm ref}\rVert},\qquad
100\,\frac{\sum_i\left\lVert\nabla\rho_i^{\rm pred}-
\nabla\rho_i^{\rm ref}\right\rVert}
{\sum_i\lVert\nabla\rho_i^{\rm ref}\rVert}.
\]

The NCI score is a sign-classification test on valid reference Hessian/RDG
points satisfying \(\rho\leq0.12\) and RDG \(\leq0.70\).  The model NCI sign
head is compared with the reference \(\lambda_2\) sign.  The two margin
subsets are fixed at \(\tau=\texttt{lambda2_tanh_tau}=0.001\) a.u. and
\(2\tau=0.002\) a.u.  In particular, this is a test of the retained NCI sign
head, not a claim that a fresh Hessian eigenvalue was reconstructed from the
predicted density.

## Current fine-tuned density results

| Current checkpoint | Density NMAPE (%) | NMAPE, \(\rho<0.1\) (%) | NMAPE, \(\rho>0.1\) (%) | Density MAE | Density RMSE | Pearson \(r\) | Spearman \(r\) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Charge3Net, epoch-64 release | 0.383557419 | 0.824581718 | 0.368266446 | 0.001223052 | 0.008538174 | 0.999992611 | 0.999954799 |
| PaiNN, epoch-64 release | **0.325645615** | **0.770450133** | **0.310223576** | **0.001038388** | 0.031576387 | 0.999870863 | 0.999945600 |

Relative to its own immutable zero-shot baseline on the identical 715 systems,
fine-tuning lowers global density NMAPE by 14.26% for Charge3Net
(0.447339851% to 0.383557419%) and by 58.84% for PaiNN (0.791176475%
to 0.325645615%).  This comparison shows in-domain adaptation to the explicit
water distribution; it is not evidence of performance on the excluded S--F5
motif or of prospective generalization outside the declared domain.

### Tail behavior and public-output stability

| Current checkpoint | Per-system median (%) | p95 (%) | p99 (%) | Maximum (%) | Scored raw maximum | raw \(>7\), points / systems | raw \(>100\), points / systems | Public density maximum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Charge3Net, epoch-64 latest | 0.379867 | 0.443288 | 0.488749 | 0.560858 | 5.981079 | 0 / 0 | 0 / 0 | 210.009888 |
| PaiNN, epoch-64 latest | **0.321764** | **0.362396** | **0.390902** | 1.462347 | 3.70920e10 | 209 / 166 | 166 / 138 | 210.681915 |

All routed public densities are finite, and no public point reaches 1,000 for
either current checkpoint.  PaiNN nevertheless has 209 finite raw neural
outputs above 7 (166 above 100) across the stated numbers of systems.  The
router prevents these internal excursions from entering the public density
metric; their explicit reporting is necessary, because finite public density
alone does not establish raw-network numerical stability.

## PaiNN gradient/NCI test

This full autograd evaluation uses the requested PaiNN color-head checkpoint
`models/tip3p_painn_color_archive/checkpoint.pt` (SHA-256
`687e824ddb2fed424ad779885832c01277d7f96ede4b8028def1c50e81337900`), rather
than the epoch-64 density-only checkpoint.  Its state records 27 completed
epochs and step 19,332.  The pass covers all 715 systems, 47,190,000 selected
probes, 47,189,399 valid density points, 23,470,443 gradient-labeled points,
and 4,990,049 NCI-sign points.  It includes every requested gradient/NCI
metric and the fixed thresholds τ = 0.001 a.u. and 2τ = 0.002 a.u.

For completeness, the density component of this *same* full gradient/NCI pass
is shown below.  It is a companion result for the color-head checkpoint and is
not a replacement for the density-only PaiNN epoch-64 result in the preceding
table.

| PaiNN color-head checkpoint (full gradient/NCI pass) | Density NMAPE (%) | Density MAE | Density RMSE | Pearson r |
|---|---:|---:|---:|---:|
| 47,189,399 valid density points | 0.326361936 | 0.001040672 | 0.036690397 | 0.999824912 |

| PaiNN color-head checkpoint (global) | Gradient magnitude NMAE (%) | Gradient vector NMAE (%) | NCI sign accuracy (%) | NCI positive-sign accuracy (%) | NCI negative-sign accuracy (%) | ‖λ₂‖ > τ accuracy (%) | ‖λ₂‖ > 2τ accuracy (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,990,049 NCI points | 0.919503 | 1.163002 | 95.208945 | 94.665903 | 95.662811 | 99.786932 | 99.943931 |

The base and NCI-dense strata are not independent systems; they are two probe
sources within the same 715-system test set.  They are reported separately to
make the contact-focused difficulty explicit.

| Probe source | Density points | Gradient points | NCI points | Gradient magnitude NMAE (%) | Gradient vector NMAE (%) | NCI sign accuracy (%) | Positive (%) | Negative (%) | >τ (%) | >2τ (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 42,900,000 | 19,180,443 | 700,049 | 0.883786 | 1.097348 | 95.282187 | 94.493186 | 95.901127 | 99.827958 | 99.961411 |
| NCI-dense | 4,290,000 | 4,290,000 | 4,290,000 | 3.678093 | 6.233723 | 95.196993 | 94.692965 | 95.622615 | 99.780495 | 99.941244 |

The higher derivative NMAEs at NCI-dense probes reflect their contact-focused,
low-density geometry and must not be averaged as though they were a second
independent benchmark; the global score already uses the exact point counts
above.  The complete per-region and near-core breakdowns remain in
`painn_nci_latest/metrics.json`.  In particular, the contact-NCI region
contains 4,743,831 NCI points with 95.161948% sign accuracy, whereas the
QM-surface region contains 246,218 NCI points with 96.114419% sign accuracy.

## Zero-shot reference results

Both zero-shot roles are bound to the exact frozen r2SCAN-3c base checkpoints,
never to a TIP3P-specific archive.  PaiNN was previously rerun on all 715
systems and independently recomputed from the frozen HDF5 plus 715 NPY files.
That audit gives 0.787565626% NMAPE (MAE 0.002511627, RMSE 0.141196001,
Pearson 0.997373668 and Spearman 0.999295152).

ChargeE3Net has now also been rerun on all 715 systems and independently
recomputed from the frozen HDF5 plus its released per-PDB NPY cache.  The run uses
`models/r2scan3c_charge3net_paper_archive/checkpoint.pt` (SHA-256
`98ae244bf24fab324d133153ed99bb9484edb2fc2dbf9b59e9f58b084b40da65`) on four
disjoint local RTX 3090 shards.  Its 715 `float32` arrays each have shape
`[66000]`, are all finite, cover exactly the frozen HDF5 PDB set, and have
ordered filename/payload SHA-256
`d1712b952b6f36584d3233b2cb556435fcfebec35542348d9741ed95ee56458a`.
The cache audit is in the frozen TIP3P release-cache metadata under
`${PLSURFACE_DATA_ROOT}/test_caches/tip3p_r2scan3c_test_715/metadata/`.

| Zero-shot base model | Density NMAPE (%) | NMAPE, \(\rho<0.1\) (%) | NMAPE, \(\rho>0.1\) (%) | Density MAE | Density RMSE | Pearson \(r\) | Spearman \(r\) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Charge3Net base | **0.447339851** | **1.057510968** | **0.426184304** | **0.001426435** | **0.009240451** | **0.999991050** | **0.999937267** |
| PaiNN base | 0.787565626 | 2.277320703 | 0.739649627 | 0.002511627 | 0.141196001 | 0.997373668 | 0.999295152 |

| Zero-shot base model | Per-system median NMAPE (%) | p95 (%) | p99 (%) | Maximum (%) | Scored raw maximum | raw \(>7\), points / systems | raw \(>100\), points / systems |
|---|---:|---:|---:|---:|---:|---:|---:|
| Charge3Net base | **0.437054** | **0.589294** | **0.668830** | **0.892599** | 5.834286 | 0 / 0 | 0 / 0 |
| PaiNN base | 0.747242 | 1.332549 | 1.593816 | 5.677202 | 1.67000e9 | 46 / 34 | 37 / 30 |

## Paper-ready interpretation and limitations

On the fixed explicit-water applicability-domain set, density-only fine-tuning
improves both backbones relative to their frozen vacuum-MD bases, with the
larger relative NMAPE reduction observed for PaiNN.  In the separately
checkpointed PaiNN color-head evaluation, the public-density gradient has
0.919503% magnitude NMAE and 1.163002% vector NMAE, while the learned NCI sign
head reaches 95.208945% global sign accuracy.  Conditioning on reference
‖λ₂‖ > τ and >2τ yields 99.786932% and 99.943931%, respectively.  These margin-restricted values quantify performance
away from the sign boundary; they should not be interpreted as unconditional
NCI-topology accuracy.

Together, these results support use of the model as a high-throughput
approximation to the r2SCAN-3c density field and to its learned local
interaction-sign labels in the stated domain.  They do **not** demonstrate
prediction of binding free energy, nor do they validate NCI topology outside
the reference Hessian/RDG mask, the excluded S--F5 chemistry, or a prospective
untouched test cohort.  Because the color-head checkpoint has 27 completed
epochs whereas the density-only PaiNN checkpoint has 64, their scalar results
must not be presented as an epoch-matched ablation or as a monotonic training
comparison.

The density and NCI conclusions must also be qualified by raw-output behavior.
Although the physical router yields finite public fields and strong pointwise
density metrics, PaiNN still exhibits rare extremely large raw log-density
values.  These are reported rather than clipped away, and should motivate
continued numerical-stability audits before using un-routed internal outputs or
claiming unrestricted robustness.

## Reproducibility map

- Active split and audit: `manifests/training/split_applicability_domain_715.json` and
  `manifests/audit/split_applicability_domain_715_audit.json`.
- Fine-tuning configurations:
  `configs/charge3net_tip3p_r2scan3c_finetune.yaml` and
  `configs/painn_tip3p_r2scan3c_finetune.yaml`; the latter fixes
  `lambda2_tanh_tau: 0.001` for the NCI margins.
- Gradient/NCI checkpoint: `models/tip3p_painn_color_archive/checkpoint.pt`.
- Density test: the canonical entry point is `benchmark/evaluate_density.py`
  with this experiment's `benchmark.yaml` (the same interface as the
  r2scan3c_base_train_eval and wb97xd4_tzvp_finetune_final benchmarks; NN
  test caches are per-PDB `.npy` files).  Gradient/NCI evaluation uses
  `benchmark/evaluate_grad_nci.py` + `benchmark/merge_grad_nci.py`, and
  `benchmark/recompute_qmfield.py from-npy` recomputes metrics from the
  released NPY caches.
- Zero-shot checkpoint and 715-system full-run provenance are in the frozen
  cache metadata under `${PLSURFACE_DATA_ROOT}/test_caches/tip3p_r2scan3c_test_715/metadata/`.
- Release cache layout and checkpoint roles:
  `configs/release/catalog.yaml`.
- Exact current scalar, tail, per-system, region, near-core, and raw-anomaly
  records are copied into the release cache metadata beside the corresponding
  per-PDB NPY trees.
