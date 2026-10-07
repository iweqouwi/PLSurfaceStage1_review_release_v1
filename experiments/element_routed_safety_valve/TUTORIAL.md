# Element-Routed Safety Valve — Tutorial & Reproduction Guide

> **Scope**: `PLSurfaceStage1_review_release_v1/experiments/element_routed_safety_valve`
> **Purpose**: This document teaches you, step by step, how to reproduce **every**
> capability of the element-routed safety-valve package: verifying  the frozen
> release, running inference, attaching the router to an arbitrary PaiNN or
> Charge3Net checkpoint, regenerating element routing tables for a new weight
> file, and building/using the iodine all-electron core add-back.
>
> Companion documents: `REPORT.md` (the full technical write-up) and
> `tools/RECALIBRATION_WORKFLOW.md` (the recalibration protocol in Chinese).

---

## 1. What this package does

Deep-learning electron-density models predict log-density
$y(\mathbf{x})=\log\rho(\mathbf{x})$. Near atomic nuclei a few probes can
receive wildly wrong log-densities (e.g. 128.89), which explode through
$\exp(\cdot)$ and dominate global error. This package provides three
complementary numerical remedies that run **after** the network readout and
before the public density is exposed:

| Layer | Name | Question it answers | Space it acts on |
|:------|:-----|:--------------------|:-----------------|
| 1 | Element × radius C² routing | "For element $Z$ at radius $r$, trust the network or a physics prior?" | log-density |
| 2 | Per-probe safety valve | "Inside a mostly-trusted transition zone, is this *one* probe's neural value anomalous?" | log-density |
| 3 | Iodine ECP Δ-SAD core patch (optional) | "How do we add back the 28 core electrons that Def2-ECP removed from iodine labels?" | linear density |

Execution order for every probe (`ElementPhysicsTrustRouter._route_one_system`):

1. find nearest atom → normalized radius $r_{\mathrm{norm}}=d/R_{\mathrm{vdW}}$;
2. look up the method-matched pro-atom table → build the physical prior;
3. apply the per-probe safety valve to the neural candidate (normal points
   remain **bitwise identical** to the raw network output);
4. apply the C² radial route: pure prior for $r\le a_Z$, quintic smootherstep
   blend $S(t)=6t^5-15t^4+10t^3$ for $a_Z<r<b_Z$, exact raw network for
   $r\ge b_Z$;
5. optionally add the C²-gated iodine AE−ECP correction in linear density
   (0.35–0.50 Å gate, normalized to exactly 28 electrons).

All switching functions are C²-continuous, the whole module is differentiable
(autograd), and at/beyond every outer boundary the output is returned through
an explicit `torch.where` that is **bitwise identical** to the raw network.

### Supported elements and boundaries (frozen production table)

| Z | Element | Prior | $a_Z$ | $b_Z$ |
|:-:|:--------|:------|:-----:|:-----:|
| 1 | H | outlier radial reference | — | — |
| 6 | C | calibrated promolecular | 0.070 | 0.090 |
| 7 | N | promolecular | 0.085 | 0.110 |
| 8 | O | calibrated promolecular | 0.055 | 0.090 |
| 9 | F | central pro-atom | 0.070 | 0.120 |
| 15 | P | calibrated promolecular | 0.200 | 0.220 |
| 16 | S | central pro-atom | 0.205 | 0.230 |
| 17 | Cl | central pro-atom | 0.205 | 0.250 |
| 35 | Br | central pro-atom | 0.270 | 0.320 |
| 53 | I | central ECP pro-atom (25e) | 0.320 | 0.450 |

Radii are in units of $r_{\mathrm{norm}}$ (Å divided by the element vdW radius).
The safety valve thresholds are `log_residual_inner/outer = 0.5/3.0` and
`raw_log_density_inner/outer = 6.0/7.0`, faded to zero 0.005 $r_{\mathrm{norm}}$
before each $b_Z$. Only the ten elements above are routed; any other element in
a system causes a hard `ValueError` at load/forward time by design.

---

## 2. Release layout

```text
experiments/element_routed_safety_valve/
├── REPORT.md                    # full technical write-up (frozen evidence)
├── TUTORIAL.md                  # this document
├── configs/
│   ├── router_safety.yaml       # production r2SCAN-3c PaiNN config (router ON)
│   ├── deploy_A_r2scan3c_iodine_core.yaml   # inference-only overlays that
│   ├── deploy_B_wb97xd4_iodine_core.yaml    # enable the iodine core patch
│   └── deploy_C_tip3p_r2scan3c_iodine_core.yaml
├── manifests/
│   ├── model_lock.json          # SHA-256 lock over all canonical files
│   ├── router_config.json       # portable router configuration
│   ├── route_selection.json     # per-element boundary-selection evidence
│   ├── validation_data.json     # provenance of validation_features.npz
│   ├── source_inventory.json    # audit trail of consolidated sources
│   └── arbitrary_checkpoint_bootstrap_smoke.json  # dual-backbone smoke record
├── artifacts/
│   ├── router_checkpoint.pt     # production checkpoint (strict-loadable)
│   ├── method_matched_proatoms.json            # 10-element pro-atom splines
│   ├── calibrated_promolecular_references.json
│   ├── calibrated_method_matched_promolecular_references.json
│   ├── hydrogen_radial_reference.json
│   └── iodine_delta_sad_core_proxy_v1.json     # iodine Δ-SAD artifact
├── data/
│   ├── validation_features.npz  # frozen validation features (408,280 points)
│   ├── qmfield_pdb_group_split_seed42.json
│   ├── tip3p_r2scan3c_pdb_group_seed42_80_10_10.json
│   └── oxygen_centers_seed20260721.json
├── results/                     # frozen validation & iodine evidence
├── figures/element_routed_trust.{pdf,png,svg}
├── tests/                       # 43 contract tests
└── tools/                       # rebuild / evaluate / verify tooling
```

The runtime implementation lives **outside** this folder in
`src/models/physics_trust_router.py` (`ElementPhysicsTrustRouter`) and is
wired into both backbones:

- PaiNN: `src/models/deepdft_painn.py` (module path
  `probe_readout.element_physics_trust_router`)
- Charge3Net: `src/models/e3_probe_decoder.py` + `src/models/charge3net_adapter.py`
  (module path `probe_decoder.element_physics_trust_router`)

---

## 3. Environment setup

The package was developed and verified in the `qm2mol` conda environment.

```bash
# 1) Enter the repository root
cd /home/hk/project/PLSurfaceStage1_review_release_v1

# 2) Release configs reference ${PLSURFACE_DATA_ROOT}. Building models only
#    needs the variable to be set; loading datasets needs the real root.
export PLSURFACE_DATA_ROOT=/home/hk/project/PLSurfaceStage1_review_release_v1/data

# 3) All commands below are run with the qm2mol environment:
conda run -n qm2mol python <script> ...
```

Requirements (already installed in `qm2mol`): Python 3.10, PyTorch 2.6,
NumPy, SciPy, PyYAML, pytest, e3nn (for Charge3Net).

---

## 4. Part I — Verify the frozen release

### 4.1 Basic verification (CPU only)

```bash
cd /home/hk/project/PLSurfaceStage1_review_release_v1
conda run -n qm2mol python \
  experiments/element_routed_safety_valve/tools/pipeline.py verify
```

This checks, in order:

1. **layout** — exactly the canonical files exist, no `__pycache__`/logs/shards;
2. **hashes** — every file recorded in `manifests/model_lock.json` still
   matches its SHA-256;
3. **science** — every element route in `route_selection.json` was accepted
   with Pareto-dominant outer boundaries and bitwise outside identity; the
   oxygen safety evidence, the all-element zero-false-trigger audit, and the
   iodine core artifact (53−25=28 electrons, profiles integrating to 28 e,
   CH₃I transfer sanity) all hold.

Expected output ends with lines such as:

```text
PASS route I: a=0.320, b=0.450
PASS oxygen empirical evidence plus conservative all-element coverage audit
SKIP iodine calibration-bundle hashes (bundle not shipped in release)
PASS iodine core r2scan3c_def2_mtzvpp: raw_delta=27.999706 e, ...
PASS iodine CH3I transfer sanity and compact-gate acceptance
```

> The `SKIP` line is expected: the ORCA/Molden calibration bundle
> (`artifacts/iodine_delta_sad_calibration_inputs_v1/`) is deliberately not
> shipped in the release. The artifact itself records the bundle hashes, and
> the artifact is hash-locked.

### 4.2 Strict verification (PyTorch, checkpoint reloads)

```bash
conda run -n qm2mol python \
  experiments/element_routed_safety_valve/tools/pipeline.py verify --strict-checkpoint
```

Adds:

- strict reload of `artifacts/router_checkpoint.pt` and a check that every
  persisted route buffer equals `manifests/router_config.json`;
- strict reload of deployment overlays A/B/C against their archived frozen
  checkpoints (`models/{r2scan3c_painn_paper_archive,wb97xd4_painn_density_archive,tip3p_painn_nci_density_base_archive}/checkpoint.pt`)
  plus finite core/gradient smoke probes;
- 20 implementation and cross-backbone contract tests;
- formal A/B iodine runtime verification (28-e integrals, C² gate endpoints,
  outside identity, finite gradients, multi-iodine summation).

### 4.3 Full contract test suite

```bash
conda run -n qm2mol python -m pytest -q \
  experiments/element_routed_safety_valve/tests/
# expect: 42 passed, 1 skipped
```

The single skip (`test_iodine_delta_sad_artifact.py::...`) only occurs when the
ORCA calibration bundle is absent and is by design.

---

## 5. Part II — Run inference with the router

The router is an `nn.Module` that consumes raw network log-density and
geometry, and returns routed log-density (and optionally the public density).

### 5.1 Input/output contract

```python
router.forward_with_public_density(
    raw_log_density,   # [total_probes]        raw network log(rho)
    atom_xyz,          # [total_atoms, 3]      QM atom positions (Å)
    atom_numbers,      # [total_atoms]         atomic numbers
    probe_xyz,         # [total_probes, 3]     probe positions (Å)
    atom_counts,       # [batch] atoms per system
    probe_counts,      # [batch] probes per system
) -> (routed_log_rho, public_rho)
```

### 5.2 Minimal example (standalone router, no backbone needed)

```python
import json, torch, sys
sys.path.insert(0, "/home/hk/project/PLSurfaceStage1_review_release_v1")
from src.models.physics_trust_router import ElementPhysicsTrustRouter

payload = json.load(open(
    "experiments/element_routed_safety_valve/manifests/router_config.json"))
for key in ("schema", "enabled", "selection"):
    payload.pop(key, None)
router = ElementPhysicsTrustRouter(payload).double()

atoms = torch.zeros((1, 3), dtype=torch.float64)          # one atom at origin
numbers = torch.tensor([53])                              # iodine
probes = torch.tensor([[0.2, 0.0, 0.0],
                       [0.9, 0.0, 0.0],
                       [1.5, 0.0, 0.0]], dtype=torch.float64,
                      requires_grad=True)                 # Å
raw = 0.2 + 0.1 * probes[:, 0]
log_rho, public_rho = router.forward_with_public_density(
    raw, atoms, numbers, probes, [1], [3])
grad = torch.autograd.grad(public_rho.sum(), probes)[0]   # fully differentiable
print(log_rho, public_rho, grad)
```

- The probe at 0.2 Å is inside iodine's physical core ($a_Z=0.320\times1.98=0.634$ Å).
- The probe at 1.5 Å is outside $b_Z=0.891$ Å and is returned bitwise equal to
  `raw` (exact identity), with its public density subject to the historical
  soft $\exp(7)$ bound.

### 5.3 Whole-model inference (PaiNN)

```python
import torch, sys
sys.path.insert(0, "/home/hk/project/PLSurfaceStage1_review_release_v1")
from src.train_qmmm import build_model, load_config_file, prepare_training_config

cfg = prepare_training_config(load_config_file(
    "experiments/element_routed_safety_valve/configs/router_safety.yaml"))
model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
saved = torch.load(
    "experiments/element_routed_safety_valve/artifacts/router_checkpoint.pt",
    map_location="cpu", weights_only=False)
model.load_state_dict(saved["model"], strict=True)
router = model.probe_readout.element_physics_trust_router   # PaiNN path
```

### 5.4 Whole-model inference (Charge3Net)

```python
cfg = prepare_training_config(load_config_file(
    "configs/release/r2scan3c/charge3net_density.yaml"))
model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])
state = torch.load("models/r2scan3c_charge3net_paper_archive/checkpoint.pt",
                   map_location="cpu", weights_only=False)
state = {k.removeprefix("module."): v for k, v in state.get("model", state).items()}
router = model.probe_decoder.element_physics_trust_router    # Charge3Net path
# historical checkpoints predate the non-persistent router buffers;
# populate them from the configuration before strict loading:
configured = router.state_dict()
state = {**{f"probe_decoder.element_physics_trust_router.{k}": v
            for k, v in configured.items()}, **state}
model.load_state_dict(state, strict=True)
```

### 5.5 Enabling the iodine core patch (deployment overlays)

Load one of `configs/deploy_{A,B,C}_*_iodine_core.yaml` instead of the base
config. The overlay enables `core_reconstruction`:

```yaml
element_physics_trust_router:
  core_reconstruction:
    enabled: true
    reference: experiments/element_routed_safety_valve/artifacts/iodine_delta_sad_core_proxy_v1.json
    method: r2scan3c_def2_mtzvpp     # or wb97xd4_def2_tzvp for model B
    profile: compact_0p35_0p50
    normalization: artifact
```

Rules you must respect:

- method must match the electronic-structure tier of the checkpoint
  (A/C → `r2scan3c_def2_mtzvpp`, B → `wb97xd4_def2_tzvp`); the loader verifies
  the configured pro-atom reference SHA-256 against the artifact and fails
  fast on mismatch;
- the overlays are **inference-only** — never train with them, otherwise the
  loss would treat the restored 28 electrons as an error;
- all buffers are non-persistent, so the original checkpoint still loads with
  `strict=True`.

### 5.6 End-to-end: load a checkpoint that bundles weights + routing table

The snippet below loads the production checkpoint
(`artifacts/router_checkpoint.pt`) strictly, inspects the routing table that is
stored inside it, and runs routed inference around a chlorine atom. It uses
existing project APIs only and was executed verbatim in the `qm2mol`
environment.

```python
import torch, sys
sys.path.insert(0, "/home/hk/project/PLSurfaceStage1_review_release_v1")
from src.train_qmmm import build_model, load_config_file, prepare_training_config

# 1) Build the production model; its probe decoder carries the router module.
cfg = prepare_training_config(load_config_file(
    "experiments/element_routed_safety_valve/configs/router_safety.yaml"))
model = build_model(cfg, cutoff=cfg["graph"]["cutoff"])

# 2) Strict-load the checkpoint that bundles frozen weights + routing table.
saved = torch.load(
    "experiments/element_routed_safety_valve/artifacts/router_checkpoint.pt",
    map_location="cpu", weights_only=False)
model.load_state_dict(saved["model"], strict=True)
router = model.probe_readout.element_physics_trust_router   # PaiNN path

# 3) The routing table is stored as persistent buffers inside the checkpoint.
print(router.route_atomic_numbers.tolist())      # [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]
print([round(float(v), 4) for v in router.inner_radii_norm])   # a_Z
print([round(float(v), 4) for v in router.outer_radii_norm])   # b_Z

# 4) Routed inference around a chlorine atom (R_vdW = 1.75 A).
atoms = torch.zeros((1, 3))
numbers = torch.tensor([17])
probes = torch.tensor([[0.2, 0.0, 0.0],    # core       (r < a_Z*R_vdW = 0.359 A)
                       [0.4, 0.0, 0.0],    # transition (0.359 - 0.438 A)
                       [0.6, 0.0, 0.0]],   # outside    (r > b_Z*R_vdW = 0.438 A)
                      dtype=torch.float64, requires_grad=True)
raw = 0.3 + 0.1 * probes[:, 0]    # stand-in for the neural log-rho readout
log_rho, public_rho = router.forward_with_public_density(
    raw, atoms, numbers, probes, [1], [3])
gradient = torch.autograd.grad(public_rho.sum(), probes)[0]
assert torch.equal(log_rho[2], raw[2])   # outside is bitwise the raw network
```

Verified output:

```text
persisted routed elements: [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]
inner a_Z: [0.1, 0.07, 0.085, 0.055, 0.07, 0.2, 0.205, 0.205, 0.27, 0.32]
outer b_Z: [0.12, 0.09, 0.11, 0.09, 0.12, 0.22, 0.23, 0.25, 0.32, 0.45]
routed log_rho: [ 2.31524751 -0.06635111  0.36      ]
public_rho: [10.12742926  1.02306718  1.43332941]
gradient: [[-139.42625431    0.            0.        ]
 [  15.3173208     0.            0.        ]
 [   0.14333294    0.            0.        ]]
outside bitwise equal to raw: True
```

How to read it:

- the 0.2 Å probe is inside Cl's physical core: its routed log-density
  (2.315) is the frozen Cl pro-atom prior, not the raw 0.32;
- the 0.4 Å probe sits in the C² transition and is a blend of prior and raw;
- the 0.6 Å probe is outside $b_Z$ and is returned **bitwise equal** to the
  raw network value (`0.36 = 0.3 + 0.1 * 0.6`); its gradient is the raw
  derivative $\partial\rho/\partial x = 0.1\,e^{0.36} = 0.1433$.

If you prefer **not** to produce a bundled checkpoint at all, load the
original archive weights and inject the config-derived router buffers before
`load_state_dict(strict=True)` (Section 5.4), or use the standalone router
(Section 5.2).

---

## 6. Part III — Attach the router to any PaiNN/Charge3Net checkpoint

If you already have a trained weight file and you simply want the frozen
10-element routing table attached to it (post-training, no weight changes):

```bash
cd /home/hk/project/PLSurfaceStage1_review_release_v1
export PLSURFACE_DATA_ROOT=$PWD/data
RUN=/tmp/router_bootstrap

# PaiNN
conda run -n qm2mol python \
  experiments/element_routed_safety_valve/tools/bootstrap_router_checkpoint.py \
  --config experiments/element_routed_safety_valve/configs/router_safety.yaml \
  --source-checkpoint models/r2scan3c_painn_paper_archive/checkpoint.pt \
  --output $RUN/painn_bootstrapped.pt --run-dir $RUN

# Charge3Net
conda run -n qm2mol python \
  experiments/element_routed_safety_valve/tools/bootstrap_router_checkpoint.py \
  --config configs/release/r2scan3c/charge3net_density.yaml \
  --source-checkpoint models/r2scan3c_charge3net_paper_archive/checkpoint.pt \
  --output $RUN/charge3net_bootstrapped.pt --run-dir $RUN
```

What the tool guarantees (all verified by contract tests):

1. every source router buffer is stripped before loading;
2. the source and target non-router key schemas match exactly;
3. **every** saved non-router tensor is bitwise equal to its source tensor;
4. the written checkpoint loads strictly into a fresh model instance;
5. provenance (`source_checkpoint_sha256`, `runtime_config`,
   `router_module`, ...) is embedded in the saved payload.

The same command is the final step of the full recalibration workflow below.

> Requirements: the weight file must be loadable by
> `src.train_qmmm.build_model` from a YAML config whose `model.backbone` is
> `painn` or `charge3net`, and the config must carry an
> `element_physics_trust_router` node.

---

## 7. Part IV — Rebuild the element routing table for a new weight file

The frozen table in `manifests/route_selection.json` was selected on the
frozen validation features. To derive a **new** table for a **new** weight
file you must run the isolated recalibration protocol. It never mutates the
source weights; data partitioning is enforced, not just encouraged.

### 7.1 Prerequisites

- a trained checkpoint + its YAML config (backbone `painn` or `charge3net`);
- the QM dataset root (`data_root`) containing the r2SCAN-3c/def2-mTZVPP
  PySCF wavefunction checkpoints and the HDF5 training data; `split_file`
  with PDB-group train/validation/test partitions;
- one GPU for `generate_controlled_shells.py` and
  `evaluate_controlled_shells.py`;
- optionally one normalized anomaly record JSON for the oxygen valve
  (must contain `dataset_index` and `atom_index`/`nearest_atom_index`).

### 7.2 Protocol (partitioning)

| Partition | Source data | Used for |
|:----------|:------------|:---------|
| `prior_fit` | 80% of train PDB groups | fit physical-prior Chebyshev calibrations |
| `prior_degree_select` | remaining 20% of train | choose Chebyshev degree (1-SE rule) |
| `route_selection` | original validation | select $a_Z/b_Z$, prior, safety valve |
| `test_audit` | original test | read **only after** selection is frozen |

Physical-prior regression uses only points whose generation center is the
nearest normalized-vdW atom and `0.01 <= r/r_vdw <= 0.20`.

### 7.3 Step-by-step commands

```bash
cd /home/hk/project/PLSurfaceStage1_review_release_v1
TOOLS=experiments/element_routed_safety_valve/tools
RUN_ID=painn_new_weight_recal_v1
RUN=experiments/element_routed_safety_valve/runs/$RUN_ID

# 1) initialize the isolated run (records source hashes)
conda run -n qm2mol python $TOOLS/recalibrate_router.py init \
  --run-id $RUN_ID \
  --source-checkpoint /path/to/SOURCE_CHECKPOINT \
  --source-config /path/to/SOURCE_CONFIG \
  --data-root /path/to/DATA_ROOT \
  --split-file /path/to/SPLIT_FILE

# 2) build PDB-group-disjoint element-center cohorts
conda run -n qm2mol python $TOOLS/build_element_recalibration_manifest.py \
  --data-root /path/to/DATA_ROOT --split-file /path/to/SPLIT_FILE \
  --force-anomaly-json /path/to/ANOMALY_RECORD.json \
  --output $RUN/manifests/centers.json

# 3) generate r2SCAN-3c wavefunction labels on controlled shells
#    (repeat for prior_fit, prior_degree_select, route_selection;
#     parallelize with --rank/--world-size)
conda run -n qm2mol python $TOOLS/generate_controlled_shells.py \
  --center-manifest $RUN/manifests/centers.json --partition prior_fit \
  --output-dir $RUN/controlled_shells/prior_fit \
  --gpu-id 0 --rank 0 --world-size 1 --directions 32

# 4) merge rank outputs for every partition
conda run -n qm2mol python $TOOLS/merge_controlled_shells.py \
  --input-json $RUN/controlled_shells/prior_fit/rank0.json \
  --output $RUN/controlled_shells/prior_fit/manifest.json

# 5) physical-prior features for the two train partitions
conda run -n qm2mol python $TOOLS/build_physics_features.py \
  --manifest $RUN/controlled_shells/prior_fit/manifest.json \
  --sto-h5 /path/to/STO_H5 --radial-reference /path/to/RADIAL_REFERENCE \
  --i-ecp-reference /path/to/I_ECP_REFERENCE \
  --method-matched-proatoms /path/to/PROATOM_REFERENCE \
  --require-center-nearest --output $RUN/features/prior_fit.npz
# (same for prior_degree_select)

# 6) evaluate the source model (raw neural field) on route_selection shells
conda run -n qm2mol python $TOOLS/evaluate_controlled_shells.py \
  --config /path/to/SOURCE_CONFIG --checkpoint /path/to/SOURCE_CHECKPOINT \
  --manifest $RUN/controlled_shells/route_selection/manifest.json \
  --label route_selection --device cuda:0 \
  --output $RUN/eval/route_selection.json \
  --pointwise-output $RUN/eval/route_selection_pointwise.npz

# 7) merge raw neural fields into the route_selection features
conda run -n qm2mol python $TOOLS/build_physics_features.py \
  --manifest $RUN/controlled_shells/route_selection/manifest.json \
  --sto-h5 /path/to/STO_H5 --radial-reference /path/to/RADIAL_REFERENCE \
  --i-ecp-reference /path/to/I_ECP_REFERENCE \
  --method-matched-proatoms /path/to/PROATOM_REFERENCE \
  --require-center-nearest --raw-pointwise $RUN/eval/route_selection_pointwise.npz \
  --output $RUN/features/route_selection.npz

# 8) fit the Chebyshev calibrations on train only
conda run -n qm2mol python $TOOLS/fit_calibrated_promol.py \
  --fit-features $RUN/features/prior_fit.npz \
  --degree-selection-features $RUN/features/prior_degree_select.npz \
  --recalibration-manifest $RUN/manifests/centers.json \
  --field-prefix matched_promol --vdw-reference /path/to/PROATOM_REFERENCE \
  --output $RUN/artifacts/calibrated_matched.json

# 9) select the element routing table on validation only
conda run -n qm2mol python $TOOLS/select_element_trust_routes.py \
  --route-selection-features $RUN/features/route_selection.npz \
  --recalibration-manifest $RUN/manifests/centers.json \
  --calibrated-sto $RUN/artifacts/calibrated_matched.json \
  --calibrated-matched $RUN/artifacts/calibrated_matched.json \
  --max-inner-radius-norm 0.35 \
  --output $RUN/artifacts/route_selection.json \
  --comparison-csv $RUN/results/prior_comparison.csv
```

Acceptance rules enforced by the selector:

- an element gets a `C2_physics_data_trust_route` only if an inner candidate
  (core density NMAPE < 5 %, core gradient NMAE < 15 %, worst shell
  < 10 %/< 15 %, boundary dominance) **and** an outer candidate pass
  (whole-domain density NMAPE < 5 %, at least two genuinely interior
  transition shells, raw PaiNN Pareto-dominates the prior at $b_Z$ and the
  next shell); otherwise the element is explicitly written as `identity`;
- any forced anomaly center that is not finite/safe under the candidate route
  blocks that route from being deployed;
- the frozen production table is reproduced exactly by this tool when run on
  `data/validation_features.npz` with the default 0.35 window (the frozen
  features predate the `center_is_nearest` field, which the tool treats as
  all-true).

### 7.4 Freeze the selection, then audit on test

```bash
# freeze BEFORE any test data is read
conda run -n qm2mol python $TOOLS/recalibrate_router.py freeze-selection \
  --run-id $RUN_ID \
  --selection $RUN/artifacts/route_selection.json \
  --center-manifest $RUN/manifests/centers.json

# (generate/merge test_audit shells, then:)
conda run -n qm2mol python $TOOLS/audit_router_boundaries.py \
  --run-dir $RUN --center-manifest $RUN/manifests/centers.json \
  --selection $RUN/artifacts/route_selection.json \
  --test-shell-manifest $RUN/controlled_shells/test_audit/manifest.json \
  --config /path/to/SOURCE_CONFIG --checkpoint /path/to/SOURCE_CHECKPOINT \
  --output $RUN/results/test_audit.json
```

The audit tool refuses to run without a frozen validation lock, so test data
can never leak into selection.

### 7.5 Materialize config and bootstrap the checkpoint

```bash
conda run -n qm2mol python $TOOLS/build_router_config.py \
  --selection $RUN/artifacts/route_selection.json \
  --calibrated-matched $RUN/artifacts/calibrated_matched.json \
  --radial-reference /path/to/RADIAL_REFERENCE \
  --proatom-reference /path/to/PROATOM_REFERENCE \
  --template-runtime-config /path/to/SOURCE_CONFIG \
  --output-router-json $RUN/artifacts/router.json \
  --output-runtime-config $RUN/configs/runtime_router.yaml \
  --run-dir $RUN

conda run -n qm2mol python $TOOLS/bootstrap_router_checkpoint.py \
  --config $RUN/configs/runtime_router.yaml \
  --source-checkpoint /path/to/SOURCE_CHECKPOINT \
  --output $RUN/checkpoints/router_bootstrapped.pt \
  --run-dir $RUN --provenance $RUN/checkpoints/provenance.json
```

The bootstrapped checkpoint is your new production artifact: frozen neural
weights + persistent router buffers.

### 7.6 What the workflow outputs (and why no weights change)

The routing table itself has **no learnable parameters**: $a_Z$/$b_Z$ are
selected on validation, the Chebyshev coefficients are least-squares fitted on
train, and the pro-atom splines come from offline QM calculations. Once
frozen they are constants. The workflow nevertheless produces **two**
artifacts:

| # | Artifact | File | Kind | Purpose |
|:-:|:---------|:-----|:-----|:--------|
| ① | Routing table as configuration | `$RUN/artifacts/router.json` + `$RUN/configs/runtime_router.yaml` | config files | portable table (elements / prior / $a_Z$ / $b_Z$ / coefficients / pointwise_safety) and the full runtime model config carrying the `element_physics_trust_router` node |
| ② | Frozen weights + table in one file | `$RUN/checkpoints/router_bootstrapped.pt` | checkpoint | the same neural tensors plus the table stored as persistent buffers |

Why artifact ② exists: `ElementPhysicsTrustRouter` registers the route
boundaries and pro-atom tables as **persistent** `nn.Module` buffers, so they
travel inside `state_dict()`:

- persistent (written into the `.pt`): `inner_radii_norm`, `outer_radii_norm`,
  `route_coefficients`, `route_mode_codes`, pro-atom knots/coefficients/vdW
  radii — validated, frozen "model parameters";
- non-persistent (config only, never in the `.pt`): safety-valve thresholds
  `pointwise_safety_*` and the iodine core `core_reconstruction_*` —
  deployment policy.

`bootstrap_router_checkpoint.py` therefore writes a new `.pt` whose neural
tensors are **bitwise identical** to the source checkpoint (the tool fails
otherwise; in this release it verified 110 PaiNN and 284 Charge3Net tensors).
"New weights" is a misnomer — nothing is trained and no neural tensor
changes. The file is simply a self-contained, strict-loadable, hash-lockable
bundle of frozen weights + frozen table.

You may skip artifact ② entirely: load the original archive checkpoint and
inject the config-derived router buffers before
`load_state_dict(strict=True)` (Section 5.4), or use the standalone router
(Section 5.2). Producing the bundled checkpoint is a packaging/audit choice,
not a training step.

In the frozen release the two forms appear as:

| Form | Files |
|:-----|:------|
| config form | `manifests/router_config.json` + the router node of `configs/router_safety.yaml` |
| bundled form | `artifacts/router_checkpoint.pt` (model A; non-router tensors bitwise equal to `models/r2scan3c_painn_paper_archive/checkpoint.pt`) |
| selection evidence (audit only, not consumed at runtime) | `manifests/route_selection.json` |

---

## 8. Part V — Iodine Δ-SAD core reconstruction

### 8.1 What it is

Karlsruhe def2 bases use a Stuttgart–Dresden ECP for iodine: the training
labels contain only 25 explicit electrons, while a real iodine atom has 53.
The Δ-SAD patch adds back the missing 28 electrons at inference time using a
frozen, method-specific neutral-atom correction:

$$
\rho_{\mathrm{rec}}(\mathbf{x}) =
\rho_{\mathrm{base,ECP}}(\mathbf{x}) +
\sum_{A:\,Z_A=53} \lambda_m\, w(r_A; 0.35, 0.50)\,\Delta\rho_m^{I}(r_A),
\qquad
\Delta\rho_m^{I} = \langle\rho_{m,\mathrm{AE}}\rangle_\Omega
- \langle\rho_{m,\mathrm{ECP}}\rangle_\Omega .
$$

$w$ is a quintic smootherstep gate (1 inside 0.35 Å, 0 from 0.50 Å, C² at both
ends) and $\lambda_m$ normalizes the gated correction to exactly 28 e. The AE
side is an ORCA `FiniteNuc` scalar-X2C/x2c-TZVPall orbital-density proxy — it
is **not** a picture-change-corrected four-component density, and this is
called an *approximate core-restored* density.

Two method tiers are shipped in
`artifacts/iodine_delta_sad_core_proxy_v1.json`:

| tier | AE/ECP electrons | raw Δ (e) | λ (compact gate) |
|:-----|:----------------:|:---------:|:----------------:|
| `r2scan3c_def2_mtzvpp` | 53 / 25 | 27.999706 | 1.004586 |
| `wb97xd4_def2_tzvp` | 53 / 25 | 28.000243 | 1.008323 |

### 8.2 Apply it (runtime)

Use the deployment overlays (Section 5.5). Verification:

```bash
# standalone formal verification of both tiers through the production router
conda run -n qm2mol python \
  experiments/element_routed_safety_valve/tools/verify_iodine_core_runtime.py
# expect: PASS iodine runtime r2scan3c... integral=27.999999695 e ...
#         PASS iodine runtime wb97xd4... integral=28.000000335 e ...
```

### 8.3 Rebuild the proxy from ORCA inputs (only if you have the bundle)

The release excludes `artifacts/iodine_delta_sad_calibration_inputs_v1/`
(six ORCA 6.1.1 job inputs + standardized Molden files + `manifest.json`).
If you have the bundle:

```bash
conda run -n qm2mol python \
  experiments/element_routed_safety_valve/tools/build_iodine_delta_sad_core_proxy.py \
  --input-dir experiments/element_routed_safety_valve/artifacts/iodine_delta_sad_calibration_inputs_v1 \
  --overwrite
```

The builder re-reads the PySCF-compatible Molden orbitals, spherically
averages over 256 Fibonacci directions on a 10⁻⁷–15 Å radial grid, compresses
the AE−ECP difference into a monotone PCHIP spline, and re-derives every gate
profile, electron-count integral, CH₃I transfer sanity number, and provenance
hash. Without the bundle it fails with a clear `FileNotFoundError` on
`manifest.json` — that is expected in this release.

### 8.4 Add a new QM method tier

1. compute paired neutral-iodine AE and ECP jobs (AE side: X2C +
   `x2c-TZVPall` + `FiniteNuc`) and package clean Molden files;
2. add an entry to the `METHODS` dictionary in
   `tools/build_iodine_delta_sad_core_proxy.py` with the new
   `compatible_proatom_reference_sha256` (the SHA-256 of the matching
   pro-atom reference you want to allow);
3. rebuild the artifact and re-run `pipeline.py verify`;
4. register the method alias in `ElementPhysicsTrustRouter.CORE_RECONSTRUCTION_METHOD_ALIASES`
   if you want a short name;
5. regenerate the model lock (Section 9).

---

## 9. Part VI — Regenerate evidence and the model lock

The canonical evidence (`results/validation_metrics.json`,
`results/safety_evidence.json`, `results/all_element_safety_assessment.json`,
`results/prior_comparison.csv`, `results/radial_error_curves.csv`,
`figures/element_routed_trust.*`) is frozen in the release. The rebuildable
parts that only need the frozen features and artifacts are:

```bash
# re-derive the 10-element routing table from the frozen validation features
conda run -n qm2mol python \
  experiments/element_routed_safety_valve/tools/select_element_trust_routes.py \
  --validation experiments/element_routed_safety_valve/data/validation_features.npz \
  --calibrated-sto experiments/element_routed_safety_valve/artifacts/calibrated_promolecular_references.json \
  --calibrated-matched experiments/element_routed_safety_valve/artifacts/calibrated_method_matched_promolecular_references.json \
  --output /tmp/route_selection_rebuilt.json \
  --comparison-csv /tmp/prior_comparison_rebuilt.csv
# output must match manifests/route_selection.json element-for-element

# re-run the zero-false-trigger safety audit
conda run -n qm2mol python \
  experiments/element_routed_safety_valve/tools/assess_all_element_pointwise_safety.py \
  --validation experiments/element_routed_safety_valve/data/validation_features.npz \
  --router experiments/element_routed_safety_valve/manifests/router_config.json \
  --calibrated-sto experiments/element_routed_safety_valve/artifacts/calibrated_promolecular_references.json \
  --calibrated-matched experiments/element_routed_safety_valve/artifacts/calibrated_method_matched_promolecular_references.json \
  --output /tmp/all_element_assessment_rebuilt.json
```

The full canonical chain is available as `pipeline.py` subcommands:

| subcommand | action |
|:-----------|:-------|
| `verify [--strict-checkpoint]` | full release verification |
| `rebuild-router` | `select` → `build-router` → `assess-all-elements` (regenerates the frozen router artifacts in place; re-lock afterwards) |
| `select` | regenerate `manifests/route_selection.json` + `results/prior_comparison.csv` |
| `build-router` | regenerate `manifests/router_config.json` + the router node of `configs/router_safety.yaml` |
| `assess-all-elements` | regenerate `results/all_element_safety_assessment.json` |
| `build-iodine-core` | rebuild the Δ-SAD artifact from the calibration bundle |
| `bootstrap` | attach the router to `models/r2scan3c_painn_paper_archive/checkpoint.pt` |
| `lock` | regenerate `manifests/model_lock.json` |

After **any** canonical file changes, re-run:

```bash
conda run -n qm2mol python \
  experiments/element_routed_safety_valve/tools/pipeline.py lock
conda run -n qm2mol python \
  experiments/element_routed_safety_valve/tools/pipeline.py verify
```

---

## 10. Part VII — Maintenance recipes

### 10.1 Tune the safety-valve thresholds

1. choose candidates on train/validation only — never touch test;
2. check: train-center trigger rate, validation gradient-vector NMAE, every
   `raw_logρ > 7` point protected, C² outer-boundary contract;
3. update `pointwise_safety` in `configs/router_safety.yaml` and
   `manifests/router_config.json` (the two must stay identical);
4. the buffers are non-persistent, so **no checkpoint rewrite is needed**;
5. re-run `pipeline.py lock` + `pipeline.py verify --strict-checkpoint`.

### 10.2 Change route boundaries $a_Z/b_Z$

This is a full model-selection change, not a config tweak: repeat the entire
Part IV protocol (validation-only selection → freeze → new disjoint test
audit) and re-bootstrap the checkpoint, because boundaries are persistent
buffers.

### 10.3 Add a routed element

1. produce method-matched pro-atom data for the element (extend
   `tools/build_method_matched_proatoms.py`'s `ELEMENTS` map and regenerate,
   or hand-author an equivalent JSON entry with the shared knot vector);
2. generate enriched controlled shells and follow Part IV;
3. the builder automatically applies the same conservative safety-valve
   defaults to every ordinary routed element;
4. never stack ordinary pointwise safety on an `outlier_radial_reference`
   element (the implementation refuses);
5. add contract tests: normal-point bitwise identity, anomaly fallback,
   non-finite input, outer-boundary second derivative.

### 10.4 Update the iodine overlay

- updating the Δ-SAD proxy does **not** require rewriting any neural
  checkpoint (all buffers non-persistent);
- freeze the artifact JSON, the input manifest, the generator SHA, and the
  method-specific pro-atom SHA together;
- before changing the 0.35–0.50 Å gate, rebuild the paired AE/ECP curves and
  re-check recovered electron count and the CH₃I transfer sanity;
- never train with the deploy overlays.

---

## 11. Troubleshooting

| Symptom | Cause / fix |
|:--------|:------------|
| `Configuration references unset environment variable(s): PLSURFACE_DATA_ROOT` | export it (Section 3). |
| `no method-matched pro-atom table for Z=[...]` | the system contains an element outside H/C/N/O/F/P/S/Cl/Br/I. Routing is intentionally unsupported there. |
| `core reconstruction method ... is unavailable` / pro-atom SHA mismatch | the checkpoint's electronic-structure tier does not match the iodine artifact; pick the matching tier or build a new one (Section 8.4). |
| `refusing to overwrite existing outputs (pass --overwrite)` | the iodine builder protects frozen outputs; use `--overwrite` only for a deliberate rebuild. |
| `route selection requires ...` style errors on old feature files | old NPZ files predate `center_is_nearest`; the current tool accepts them (treated as all-true). |
| `checkpoint_latest.pt may still be changing` | pass an immutable final/best checkpoint, or `--allow-latest` only after training has stopped. |
| `unexpected Markdown files` in `verify` | the layout allows exactly `REPORT.md`, `TUTORIAL.md`, and `tools/RECALIBRATION_WORKFLOW.md`. |
| `SKIP iodine calibration-bundle hashes` | expected in this release; the bundle is not shipped. |

---

## 12. Tool index

| Tool | Purpose |
|:-----|:--------|
| `pipeline.py` | single entry point: verify / rebuild-router / build-iodine-core / bootstrap / lock |
| `common.py` | dependency-free JSON/SHA helpers |
| `recalibration_common.py` | shared invariants for recalibration runs |
| `recalibrate_router.py` | create / freeze / status of a recalibration run |
| `build_element_recalibration_manifest.py` | disjoint element-center cohorts |
| `generate_controlled_shells.py` | r2SCAN-3c wavefunction labels (GPU) |
| `merge_controlled_shells.py` | merge sharded shell manifests |
| `build_physics_features.py` | physical-prior feature tables |
| `evaluate_controlled_shells.py` | raw model evaluation on shell points |
| `fit_calibrated_promol.py` | train-only Chebyshev calibrations |
| `select_element_trust_routes.py` | validation-only $a_Z/b_Z$/prior selection |
| `assess_all_element_pointwise_safety.py` | zero-false-trigger audit of the valve |
| `build_router_config.py` | materialize portable router JSON + runtime YAML |
| `bootstrap_router_checkpoint.py` | attach a router to frozen weights |
| `audit_router_boundaries.py` | held-out test audit (requires frozen lock) |
| `write_model_lock.py` | SHA-256 model lock generation |
| `build_method_matched_proatoms.py` | ORCA spherical pro-atom generation |
| `build_iodine_delta_sad_core_proxy.py` | iodine Δ-SAD artifact builder |
| `verify_iodine_core_runtime.py` | formal runtime verification of the iodine patch |
| `RECALIBRATION_WORKFLOW.md` | recalibration protocol (Chinese) |

---

## 13. Quick reference of verified results (qm2mol env)

- `pytest experiments/element_routed_safety_valve/tests/` → **42 passed, 1 skipped**
- `pipeline.py verify` → layout + hashes + science + iodine core all **PASS**
- `pipeline.py verify --strict-checkpoint` → strict reloads, A/B/C deployments,
  20 contract tests, iodine runtime integrals
  (27.999999695 e / 28.000000335 e) all **PASS**
- route selector on the frozen features reproduces the frozen table
  element-for-element (**ALL MATCH**)
- dual-backbone bootstrap: PaiNN 110 and Charge3Net 284 non-router tensors
  verified bitwise equal with strict reload (**PASS**)
