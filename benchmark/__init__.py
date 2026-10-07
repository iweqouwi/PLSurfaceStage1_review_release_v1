"""Shared evaluation library for the PLSurfaceStage1 density benchmarks.

The three-stage density-transfer experiments
(``experiments/r2scan3c_base_train_eval``, ``experiments/tip3p_r2scan3c_explicit_water_finetune``
and ``experiments/wb97xd4_tzvp_finetune_final``) share the modules below:

- ``common``: hashing, JSON artifacts, portable paths, device helpers.
- ``spec``: leakage-audited ``benchmark.yaml`` parsing, HDF5 indexing, baselines.
- ``metrics``: density/gradient/NCI accumulators and exact global Spearman.
- ``cache``: the per-PDB NPY prediction-cache contract.
- ``model_loading``: strict checkpoint loading and loss-bound helpers.
- ``qmfield``: QMField-system loading, stable sampling, per-system evaluation.

Command-line entry points live beside this package: ``evaluate_density.py``
(the unified density benchmark for all three experiments),
``evaluate_grad_nci.py`` (optional gradient/NCI with probe-coordinate autograd),
``merge_grad_nci.py`` (NCI shard merge), ``recompute_qmfield.py``
(``from-npy`` metric recomputation) and ``verify_suite.py``.
"""
