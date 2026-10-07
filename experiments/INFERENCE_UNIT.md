# 发布推理单元：三组 density 与可选 NCI

## 唯一入口

当前发布的唯一机器可读入口是
[`../configs/release/catalog.yaml`](../configs/release/catalog.yaml)。它把每个模型
角色的 deployment YAML、checkpoint、SHA-256、元素路由/安全阀策略、测试 HDF5 和
发布缓存绑定在一起。三个实验目录中的 `benchmark.yaml` 不是手写配置，而是该目录的
派生文件：

```bash
python tools/generate_release_specs.py
python tools/generate_release_specs.py --check
```

审稿人应通过 catalog-aware CLI 运行；不要自行拼接 YAML 与权重：

```bash
export PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1

python benchmark/release_cli.py list
python benchmark/release_cli.py density r2scan3c -- --device cuda:0
python benchmark/release_cli.py density wb97xd4 -- --device cuda:0
python benchmark/release_cli.py density tip3p_r2scan3c -- --device cuda:0
```

`density` 后的参数会原样交给 `benchmark/evaluate_density.py`，因此可以安全地加入
`--limit-systems 1`、`--cache-dir /tmp/cache`、`--results-dir /tmp/results` 或
`--force-recompute`。CLI 不允许覆盖 `--spec`；这样测试集、权重和路由策略始终来自
同一发布清单。

## 三组 density：配置、权重与缓存

| 发布组 | 模型角色 | deployment YAML | checkpoint | policy | 冻结缓存 |
|---|---|---|---|---|---|
| `r2scan3c` | PaiNN (base) | `configs/release/r2scan3c/painn_density.yaml` | `models/r2scan3c_painn_paper_archive/checkpoint.pt` | `policies/r2scan3c.json` | `test_caches/r2scan3c_audit_816_density/density/` |
| `r2scan3c` | ChargeE3Net (base) | `configs/release/r2scan3c/charge3net_density.yaml` | `models/r2scan3c_charge3net_paper_archive/checkpoint.pt` | `policies/r2scan3c.json` | 同上 |
| `wb97xd4` | PaiNN / ChargeE3Net (zero-shot) | 两个 `configs/release/r2scan3c/*_density.yaml` | 两个 r2SCAN-3c base checkpoint | `policies/r2scan3c.json` | `test_caches/wb97xd4_audit_816_density/density/` |
| `wb97xd4` | PaiNN / ChargeE3Net (fine-tuned) | `configs/release/wb97xd4/*_density.yaml` | `models/wb97xd4_*_density_archive/checkpoint.pt` | `policies/wb97xd4.json` | 同上 |
| `tip3p_r2scan3c` | PaiNN / ChargeE3Net (fine-tuned) | `configs/release/tip3p_r2scan3c/*_density.yaml` | `models/tip3p_*_density_archive/checkpoint_latest.pt` | `policies/r2scan3c.json` | `test_caches/tip3p_r2scan3c_test_715/density/` |
| `tip3p_r2scan3c` | PaiNN / ChargeE3Net (base) | 两个 `configs/release/r2scan3c/*_density.yaml` | 两个 r2SCAN-3c base checkpoint | `policies/r2scan3c.json` | 同上 |

权重目录中保留了历史命名（例如 `*_archive`），因为 Surface ESP 与冻结的科学证据仍
引用这些物理文件；它们不是额外的可选发布配置。对于 density 复现，表中和
`catalog.yaml` 中的条目就是完整、唯一的角色映射。

三个生成的测试入口仍在原实验目录，便于定位测试集和论文结果：

```text
experiments/r2scan3c_base_train_eval/benchmark.yaml
experiments/wb97xd4_tzvp_finetune_final/benchmark.yaml
experiments/tip3p_r2scan3c_explicit_water_finetune/benchmark.yaml
```

前两个使用冻结的 816-system HDF5：
`${PLSURFACE_DATA_ROOT}/hdf5/qmfield_r2scan3c_wb97xd4_audit_816.h5`；第三个使用
715-system TIP3P HDF5：
`${PLSURFACE_DATA_ROOT}/hdf5/qmfield_tip3p_r2scan3c_test_715.h5`。数据/缓存细节见
[`../docs/DATA_LAYOUT.md`](../docs/DATA_LAYOUT.md)。

## 可选 gradient/NCI

NCI 不是 density 主表的一部分，也不使用 head-only 组合权重作为发布入口。它复用
对应 deployment YAML，但选择一个完整、可直接严格加载的 NCI checkpoint：

| NCI 组 | deployment YAML | 完整 checkpoint | policy |
|---|---|---|---|
| `r2scan3c` | `configs/release/r2scan3c/charge3net_density.yaml` | `models/r2scan3c_charge3net_paper_archive/checkpoint.pt` | `policies/r2scan3c.json` |
| `wb97xd4` | `configs/release/wb97xd4/painn_density.yaml` | `models/wb97xd4_painn_color_archive/checkpoint.pt` | `policies/wb97xd4.json` |
| `tip3p_r2scan3c` | `configs/release/tip3p_r2scan3c/painn_density.yaml` | `models/tip3p_painn_color_archive/checkpoint.pt` | `policies/r2scan3c.json` |

例如，运行一个可恢复的四分片 TIP3P NCI 任务：

```bash
RUN_DIR="$(mktemp -d)"
python benchmark/release_cli.py nci tip3p_r2scan3c -- \
  --gpu-id 0 --num-shards 4 --shard-rank 0 \
  --output "$RUN_DIR/nci_shard_0.json" --cache "$RUN_DIR/cache" \
  --micro-batch 2000 --resume
```

NCI CLI 固定 catalog 中的 `--config`、`--checkpoint`、`--data-root` 和
`--partition`，但允许传入 GPU、分片、输出、缓存和 probe 采样参数。四个分片完成后：

注意：r2SCAN-3c 的可选入口是 ChargeE3Net 完整 checkpoint；它用于可选的
gradient/NCI 诊断，不会新增或替换 density 主表中的 ChargeE3Net 行。

```bash
python benchmark/merge_grad_nci.py \
  --inputs "$RUN_DIR"/nci_shard_{0,1,2,3}.json \
  --output "$RUN_DIR/nci_metrics.json"
```

## 统一的元素路由和安全阀入口

`configs/release/policies/` 是唯一允许维护元素路由、method-matched proatom 和
pointwise safety 的位置：

- `r2scan3c.json` 供 r2SCAN-3c 和 TIP3P/r2SCAN-3c 使用；
- `wb97xd4.json` 供 wB97X-D4/def2-TZVP 的 fine-tuned 模型使用。

每个 deployment YAML 只保留 `enabled: true`、`config_path`，以及 ChargeE3Net
必要的 iodine core-reconstruction overlay；不能在 YAML 或 `benchmark.yaml` 再复制
`elements`、`proatom_reference` 或 `pointwise_safety`。特别地，wB97X-D4 测试中的
zero-shot 角色仍绑定 r2SCAN-3c policy，只有 fine-tuned 角色切换到 wB97X-D4
policy。`benchmark/release_catalog.py` 会静态反查 YAML 的 policy path，任何不一致
都会被拒绝。

## 验证层级

### 当前 wB97X-D4 PaiNN 的 provenance gate

当前权威 checkpoint
`models/wb97xd4_painn_density_archive/checkpoint.pt`（SHA-256
`96e12f8c…18053`）已在 GPU 上重新生成 816 个体系，并替换正式 PaiNN
fine-tuned cache。新的四体系独立 replay 审计位于
`metadata/release_benchmark_four_system_rebaseline.json`，记录
`wb97xd4_painn_fine_tuned: passed_numerical_reproduction`（最坏相对偏差
`3.03e-7`），因此 `benchmark/verify_suite.py check` 的 provenance gate 已解除。
旧的 `metadata/release_benchmark_four_system_smoke.json` 保留为历史证据；其中的
`provenance_blocked` 状态没有被改写。

重新聚合后的 wB97X-D4 density 表中，PaiNN fine-tuned 行为 NMAE
`0.4091812302%`（共同评分体系 729、有效点 41,075,559）；完整数值见
`experiments/wb97xd4_tzvp_finetune_final/results/density_metrics.csv`。

```bash
# 无需 GPU 的目录、配置、policy、权重 SHA 和缓存契约检查
python benchmark/release_cli.py check
python benchmark/verify_suite.py check

# 每个模型角色在 GPU 上新推理 3 个体系，并逐点比对冻结 NPY 缓存
python benchmark/verify_suite.py verify --systems-per-model 3
```

`PLSURFACE_TEST_CACHE_ROOT` 可选地替换默认
`${PLSURFACE_DATA_ROOT}/test_caches`，适用于镜像缓存；不要在 smoke 时覆盖发布缓存。

训练配置与发布 deployment 有意分离：六个可训练 YAML 位于三个实验目录的
`configs/` 下，详细解释见
[`TRAINING_CONFIGURATION_REFERENCE.md`](TRAINING_CONFIGURATION_REFERENCE.md)。训练
checkpoint 不能只通过加入 router JSON 变成发布 checkpoint；发布 YAML 与权重必须
通过上述严格检查成对使用。

Surface ESP 与 Extended Data Table 4 仍保留原始目录和入口，不在本 catalog 的三组
density/可选 NCI 发布面内。
