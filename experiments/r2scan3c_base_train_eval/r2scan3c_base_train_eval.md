# r2SCAN-3c 基座模型测试：最终交付

本目录是 PLSurfaceStage1 的 r2SCAN-3c 基座模型唯一对外交付物。它包含固定的泄露审计测试集、两种模型的完整预测缓存、权重/配置/训练日志、机器可读结果和唯一测试程序。测试数据为固定的 `audit_816.csv` 中 816 个训练时未见 PDB ID；审计文件 SHA-256 为 `1f253d171e73a181324ed0915f1e4b5e45f693151a8e6c95a8cb062a80776fcb`。

评测数据由 `${PLSURFACE_DATA_ROOT}/hdf5/qmfield_r2scan3c_wb97xd4_audit_816.h5` 唯一指定，文件大小为 4,391,185,284 bytes，SHA-256 为 `f92b71ebd083a8bcbd668f0f532e2f3394eddac61878ee6dcc033892fbb3a014`。同目录的 `.h5.manifest.json` 固定相同的大小与哈希，并记录传统方法字段的合并来源、覆盖数和逐字段验证结果。完整数据布局见 [`../../docs/DATA_LAYOUT.md`](../../docs/DATA_LAYOUT.md)。

## 结果

所有密度指标使用 r2SCAN-3c 真值、同一体系公共覆盖、相同的探针与掩码。HDF5 中 r2SCAN-3c 真值覆盖 816/816、FMO2 覆盖 746/816、GFN2-xTB 覆盖 809/816、r2SCAN-3c AO 基组上的 SAD 覆盖 816/816；四者的精确公共交集为 740 个体系，合计 41,690,506 个有效点。发布数据已经包含这些方法在原始计算中实际可用的全部数组；其余 76 个体系不属于严格公共交集，这是方法覆盖边界，不是发布文件缺件。两种神经网络的 816 个预测缓存均继续保留。

| 方法 | 总 NMAE (%) | ρ<0.1 NMAE (%) | ρ>0.1 NMAE (%) | MAE (e/Bohr³) | RMSE (e/Bohr³) | Pearson | Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| PaiNN（基座） | 0.385595 | 0.655196 | 0.276234 | 0.000164589 | 0.000423036 | 0.999985 | 0.999918 |
| ChargeE3Net（基座） | 0.463575 | 0.730960 | 0.355115 | 0.000197874 | 0.000471910 | 0.999982 | 0.999919 |
| FMO2/r2SCAN-3c | 0.111591 | 0.285063 | 0.041224 | 0.000047632 | 0.000383110 | 0.999988 | 0.999524 |
| GFN2-xTB | 8.930267 | 17.076869 | 5.625707 | 0.003811826 | 0.007355742 | 0.995902 | 0.981623 |
| SAD(def2-mTZVPP) | 23.060477 | 30.850536 | 19.900543 | 0.009843214 | 0.021197708 | 0.983405 | 0.985460 |

统一 GPU 重跑的 density-only 推理速度如下。协议为单张 NVIDIA GeForce RTX 5090、每体系至多 66,000 个 canonical base+dense 探针、`compute_color=false`、无自动微分；总时间只累计逐体系推理墙钟时间。

| 模型 | 体系数 | 总时间 (s) | 平均 (s/体系) |
|---|---:|---:|---:|
| PaiNN（基座） | 816 | 330.114 | 0.4046 |
| ChargeE3Net（基座） | 816 | 2838.507 | 3.4786 |

ChargeE3Net 的 density-only 前向约为 PaiNN 的 8.6 倍。该比较并不包含梯度/Hessian 计算。

## PaiNN 梯度与 NCI 正式结果

保留的正式梯度/NCI 结果位于 `results/painn_gradient_nci_official.json`。它来自 wB97X-D4 color-head PaiNN 权重（SHA-256 `5fbdddb757f22df89df599d4ab323d3b03924d6d6448e647e9983b6fd0f4651b`）在 r2SCAN-3c 参考上的既有、已验证体系级充分统计量重聚合；覆盖 816/816 个审计 PDB。该权重不是上表 density-only PaiNN 权重，二者的用途在 checkpoint 元数据中严格区分。

| 指标 | 数值 |
|---|---:|
| Gradient magnitude NMAE | 1.330829% |
| Gradient vector NMAE | 1.798100% |
| NCI sign accuracy | 93.709030% |
| NCI positive-sign accuracy | 94.821210% |
| NCI negative-sign accuracy | 92.325531% |
| NCI sign accuracy, \|λ₂\|>τ | 99.639292% |
| NCI sign accuracy, \|λ₂\|>2τ | 99.846483% |

`τ=0.001 a.u.`。`1bxq`、`1jgl` 与 `2bza` 被记录在 `../shared_test_set/geometry_exclusions.json`，用于未来扩大测试范围时的全局几何 QC；三者不属于本固定 816 PDB 审计清单，故不会改变本表覆盖数。

ChargeE3Net 的 density 结果仍是本实验主表的唯一报告用途。发布包另外提供一个
可选的 ChargeE3Net gradient/NCI 诊断入口（使用同一完整 checkpoint 和统一策略）；
该诊断不新增 density 主表行，也不替换已有 PaiNN NCI 正式结果。

## 权重、配置与日志

归档权重位于 `models/`；训练入口位于本实验的 `configs/`，评测入口继续使用 `configs/release/`。

| 目录 | 作用 | 权重 SHA-256 |
|---|---|---|
| `models/r2scan3c_painn_paper_archive/checkpoint.pt` | 基座 PaiNN；密度与 PaiNN NCI 工作流 | `7cb14837ced2b18f4f658ab7938af3b11244730aeb58cedf047c12a4515d0e1b` |
| `models/r2scan3c_charge3net_paper_archive/checkpoint.pt` | 基座 ChargeE3Net；density 主表与可选 NCI 诊断 | `98ae244bf24fab324d133153ed99bb9484edb2fc2dbf9b59e9f58b084b40da65` |

## 运行和维护

唯一密度评测入口是发布包内 `benchmark/evaluate_density.py`；模型切换只能通过本目录 `benchmark.yaml` 的权重/配置项完成（与 TIP3P、wB97X-D4 实验完全相同的接口）。不要复制或改写模型专属评测脚本。PaiNN 梯度/NCI 使用统一入口 `benchmark/evaluate_grad_nci.py`（`--color-head-checkpoint` 组合 wB97X-D4 color head，`--data-root` 指向 816 审计 HDF5，r2SCAN-3c 参考），分片由 `benchmark/merge_grad_nci.py` 合并。示例：

```bash
PYTHON=python
cd PLSurfaceStage1_review_release_v1
$PYTHON benchmark/evaluate_density.py \
  --spec experiments/r2scan3c_base_train_eval/benchmark.yaml --device cuda:0
```

`--force-recompute` 会只重跑缓存；`--aggregate-only` 只用已有缓存重算指标。程序严格检查 state-dict 形状、checkpoint/config 哈希、816 个 PDB 唯一性和缓存数组的 dtype、长度及有限性。它将全探针密度写入 `${PLSURFACE_DATA_ROOT}/test_caches/r2scan3c_audit_816_density/density/`，评分时才施加 I 近核（<0.50 Å）和 GFN2 ECP（r/vdW<0.35）共同掩码。Spearman 临时数组只在运行中创建并立即删除；测试缓存、报告和日志绝不输出到 `reports/`。

机器可读结果为 `results/benchmark_manifest.json`、`density_metrics.csv`、`inference_manifest.json`、`inference_speed.json` 和 `painn_gradient_nci_official.json`。其中 `cache_coverage.json` 列出全部 816 个缓存 PDB 及未进入严格公共评分的原因。
