# 后验按元素路由再校正

这组工具为已经完成训练的、可由 YAML 重建的模型添加一个新的
`ElementPhysicsTrustRouter`。神经网络权重不再训练；新 checkpoint 只写入按照
新路由配置生成的持久 buffer。每次运行必须使用一个新的
`runs/<run-id>/`，不要覆盖训练配置、源 checkpoint 或旧实验产物。

数据隔离是流程的一部分，而不是报告阶段的约定：

- `prior_fit` 是原始 `train` 的 PDB-group 80%，只拟合物理先验；
- `prior_degree_select` 是原始 `train` 的剩余 20%，只选 Chebyshev 阶数；
- `route_selection` 是原始 `validation`，只选元素区间和安全阀；
- `test_audit` 是原始 `test`，只能在 validation selection 冻结后读取。

物理先验回归只保留生成中心仍为最近归一化 vdW 原子的点，且只使用
`0.01 <= r/r_vdw <= 0.20`。`r/r_vdw < 0.01` 会被保留在壳层数据中作为数值稳定性
诊断，但不能进入回归。轻元素默认密采样至 0.15；P/S/Cl/Br/I 在 0.20--0.25
加密，随后延伸至 0.60，以便 b_Z 有真实外侧证据。

## 运行顺序

以下命令中的路径仅为结构示例。将 `SOURCE_CONFIG`、`SOURCE_CHECKPOINT`、
`DATA_ROOT` 和 `SPLIT` 替换为目标完成训练模型对应的不可变输入。不要使用仍会被
训练进程改写的 `checkpoint_latest.pt`。

```bash
cd /home/hk/project/PLSurfaceStage1
RUN_ID=painn_full_seed42_recal_v1
RUN=experiments/element_routed_safety_valve/runs/${RUN_ID}
ANOMALY_JSON=PATH_TO_ONE_NORMALIZED_ANOMALY_RECORD.json

python experiments/element_routed_safety_valve/tools/recalibrate_router.py init \
  --run-id "${RUN_ID}" \
  --source-checkpoint SOURCE_CHECKPOINT \
  --source-config SOURCE_CONFIG \
  --data-root DATA_ROOT \
  --split-file SPLIT

python experiments/element_routed_safety_valve/tools/build_element_recalibration_manifest.py \
  --data-root DATA_ROOT --split-file SPLIT \
  --force-anomaly-json "${ANOMALY_JSON}" \
  --output "${RUN}/manifests/centers.json"
```

异常报告中的记录必须至少含 `dataset_index` 和 `atom_index`（或
`nearest_atom_index`）。工具拒绝把异常强行加入 train/test；它们只会补充
`route_selection` 的 validation 中心。

对 `prior_fit`、`prior_degree_select` 和 `route_selection` 分别生成壳层。在每个
分区上启动所需的 rank 后，合并 rank JSON：

```bash
python experiments/element_routed_safety_valve/tools/generate_controlled_shells.py \
  --center-manifest "${RUN}/manifests/centers.json" --partition prior_fit \
  --output-dir "${RUN}/controlled_shells/prior_fit" --gpu-id 0 --rank 0 --world-size 1 \
  --directions 32

python experiments/element_routed_safety_valve/tools/merge_controlled_shells.py \
  --input-json "${RUN}/controlled_shells/prior_fit/rank0.json" \
  --output "${RUN}/controlled_shells/prior_fit/manifest.json"
```

用相同方式处理 `prior_degree_select` 和 `route_selection`。随后为前两个分区构建
物理特征；两者都要启用最近中心过滤：

```bash
python experiments/element_routed_safety_valve/tools/build_physics_features.py \
  --manifest "${RUN}/controlled_shells/prior_fit/manifest.json" \
  --sto-h5 STO_H5 --radial-reference RADIAL_REFERENCE --i-ecp-reference I_ECP_REFERENCE \
  --method-matched-proatoms PROATOM_REFERENCE --require-center-nearest \
  --output "${RUN}/features/prior_fit.npz"
```

`route_selection` 还需要源模型的 `raw_log_rho_nn`。用源配置和源 checkpoint
运行 `evaluate_controlled_shells.py`（可使用 `--device cuda:0` 或 `--device cpu`）
并将 `--pointwise-output` 放在该 run 内；再把该 NPZ 传给
`build_physics_features.py --raw-pointwise`。选择只使用其中的 raw neural 字段；
如果源配置已有旧 router，它也不会污染这个 raw 字段。

```bash
python experiments/element_routed_safety_valve/tools/fit_calibrated_promol.py \
  --fit-features "${RUN}/features/prior_fit.npz" \
  --degree-selection-features "${RUN}/features/prior_degree_select.npz" \
  --recalibration-manifest "${RUN}/manifests/centers.json" \
  --field-prefix matched_promol --vdw-reference PROATOM_REFERENCE \
  --output "${RUN}/artifacts/calibrated_matched.json"

python experiments/element_routed_safety_valve/tools/select_element_trust_routes.py \
  --route-selection-features "${RUN}/features/route_selection.npz" \
  --recalibration-manifest "${RUN}/manifests/centers.json" \
  --calibrated-sto "${RUN}/artifacts/calibrated_matched.json" \
  --calibrated-matched "${RUN}/artifacts/calibrated_matched.json" \
  --output "${RUN}/artifacts/route_selection.json"
```

`select_element_trust_routes.py` 只有在内区和外区候选都通过 validation 时才写入
`C2_physics_data_trust_route`；没有通过外区候选时，该元素明确写为 `identity`。
任何强制异常中心若在候选路由下不有限/不安全，也会阻止该路由部署。

冻结后才可以产生和读取 `test_audit` 壳层：

```bash
python experiments/element_routed_safety_valve/tools/recalibrate_router.py freeze-selection \
  --run-id "${RUN_ID}" \
  --selection "${RUN}/artifacts/route_selection.json" \
  --center-manifest "${RUN}/manifests/centers.json"

python experiments/element_routed_safety_valve/tools/build_router_config.py \
  --selection "${RUN}/artifacts/route_selection.json" \
  --calibrated-matched "${RUN}/artifacts/calibrated_matched.json" \
  --radial-reference RADIAL_REFERENCE --proatom-reference PROATOM_REFERENCE \
  --template-runtime-config SOURCE_CONFIG \
  --output-router-json "${RUN}/artifacts/router.json" \
  --output-runtime-config "${RUN}/configs/runtime_router.yaml" \
  --run-dir "${RUN}"

python experiments/element_routed_safety_valve/tools/bootstrap_router_checkpoint.py \
  --config "${RUN}/configs/runtime_router.yaml" \
  --source-checkpoint SOURCE_CHECKPOINT \
  --output "${RUN}/checkpoints/router_bootstrapped.pt" \
  --provenance "${RUN}/checkpoints/router_bootstrapped.json" --run-dir "${RUN}"
```

最后生成 `test_audit` 壳层并运行：

```bash
python experiments/element_routed_safety_valve/tools/audit_router_boundaries.py \
  --run-dir "${RUN}" --center-manifest "${RUN}/manifests/centers.json" \
  --selection "${RUN}/artifacts/route_selection.json" \
  --test-shell-manifest "${RUN}/controlled_shells/test_audit/manifest.json" \
  --config "${RUN}/configs/runtime_router.yaml" \
  --checkpoint "${RUN}/checkpoints/router_bootstrapped.pt" \
  --output "${RUN}/results/test_boundary_audit.json" --device cuda:0
```

该审计同时检查 router 数学端点和真实模型的 `public_rho` 与其 autograd 梯度，
包括 b_Z 外侧 raw-public identity 与爆炸输入下安全阀的 fade。只有报告中的
`deployable: true` 才表示该 run 可部署；它不改变 test 的任何选择结果。
