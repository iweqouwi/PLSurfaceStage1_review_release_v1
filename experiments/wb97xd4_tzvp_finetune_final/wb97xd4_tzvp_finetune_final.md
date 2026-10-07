# wB97X-D4/def2-TZVP 微调与 zero-shot 测试：最终交付

本目录是 PLSurfaceStage1 的 wB97X-D4/def2-TZVP 唯一对外交付物。它在固定的、训练时未见的 816 PDB 审计集上比较 r2SCAN-3c 基座模型的 zero-shot 迁移和 wB97X-D4 微调后的密度。基座预测和目标测试具有完全相同的几何与探针；zero-shot 缓存是本次 r2SCAN-3c 基座统一重跑的逐文件硬链接，而非旧 `reports/` 缓存。

严格复现使用 `${PLSURFACE_DATA_ROOT}/hdf5/qmfield_r2scan3c_wb97xd4_audit_816.h5`。该文件大小为 4,391,185,284 bytes，SHA-256 为 `f92b71ebd083a8bcbd668f0f532e2f3394eddac61878ee6dcc033892fbb3a014`；同目录的 `.h5.manifest.json` 固定相同的大小与哈希，并记录传统方法字段的合并与验证信息。完整字段合同见 [`../../docs/DATA_LAYOUT.md`](../../docs/DATA_LAYOUT.md)。

## 密度结果

816 个审计 PDB 均保存了 four-model 密度缓存。HDF5 中 wB97X-D4/def2-TZVP 真值覆盖 805/816、FMO2 覆盖 746/816、GFN2-xTB 覆盖 809/816、def2-TZVP AO 基组上的 SAD 覆盖 729/816；这些真值与传统基线的精确公共交集为 729 个体系、41,075,559 个有效点。因此发布文件现已具备严格复现主表所需的全部源可用字段。其余 87 个体系属于原始方法覆盖边界，不创建伪标签，但四种神经网络预测仍完整保留在缓存中。

| 方法 | 总 NMAE (%) | ρ<0.1 NMAE (%) | ρ>0.1 NMAE (%) | MAE (e/Bohr³) | RMSE (e/Bohr³) | Pearson | Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| PaiNN（zero-shot） | 1.173017 | 1.685362 | 0.966176 | 0.000502366 | 0.001206753 | 0.999908 | 0.999611 |
| ChargeE3Net（zero-shot） | 1.189949 | 1.707483 | 0.981013 | 0.000509617 | 0.001227831 | 0.999903 | 0.999619 |
| PaiNN（微调） | 0.409181 | 0.708799 | 0.288221 | 0.000175239 | 0.000583121 | 0.999973 | 0.999794 |
| ChargeE3Net（微调） | 0.563100 | 0.877541 | 0.436156 | 0.000241158 | 0.000706322 | 0.999960 | 0.999778 |
| r2SCAN-3c Full（Direct） | 1.100503 | 1.541709 | 0.922382 | 0.000471310 | 0.001141937 | 0.999922 | 0.999690 |
| FMO2/r2SCAN-3c | 1.151154 | 1.684952 | 0.935652 | 0.000493003 | 0.001212088 | 0.999909 | 0.999192 |
| GFN2-xTB | 9.242841 | 17.240149 | 6.014205 | 0.003958414 | 0.007721562 | 0.995492 | 0.981832 |
| SAD(def2-TZVP) | 23.878337 | 31.245563 | 20.904075 | 0.010226329 | 0.022302935 | 0.982160 | 0.984656 |

微调将 PaiNN 的总 NMAE 从 1.173017% 降至 0.409181%，将 ChargeE3Net 从 1.189949% 降至 0.563100%。所有数值由当前权威 checkpoint 重新生成的发布测试缓存 `${PLSURFACE_DATA_ROOT}/test_caches/wb97xd4_audit_816_density/density/` 统一计算。

## 推理速度对比

以下为同一 NVIDIA GeForce RTX 5090、单 GPU、density-only、每体系至多 66,000 探针、`compute_color=false`、无自动微分下的 816 体系实测墙钟时间。zero-shot 因权重和几何完全相同，使用本次基座重跑的实测时间。

| 模型 | 总时间 (s) | 平均 (s/体系) |
|---|---:|---:|
| PaiNN（zero-shot） | 330.114 | 0.4046 |
| ChargeE3Net（zero-shot） | 2838.507 | 3.4786 |
| PaiNN（微调） | 332.396 | 0.4073 |
| ChargeE3Net（微调） | 2837.936 | 3.4779 |

在此严格一致的协议下，ChargeE3Net 的 density-only 推理约为 PaiNN 的 8.5–8.6 倍。微调没有改变同一骨干的推理量级。

## PaiNN 梯度与 NCI 正式结果

`results/painn_gradient_nci_official.json` 保留已验证的 PaiNN color-head 正式结果。它使用 `models/wb97xd4_painn_color_archive/checkpoint.pt`（SHA-256 `5fbdddb757f22df89df599d4ab323d3b03924d6d6448e647e9983b6fd0f4651b`），不是密度主表使用的 density-only PaiNN 权重。wB97X-D4 梯度/NCI 的有效缓存覆盖为 805/816 个审计 PDB。

| 指标 | 数值 |
|---|---:|
| Gradient magnitude NMAE | 0.802033% |
| Gradient vector NMAE | 1.017413% |
| NCI sign accuracy | 94.453819% |
| NCI positive-sign accuracy | 95.136738% |
| NCI negative-sign accuracy | 93.720624% |
| NCI sign accuracy, \|λ₂\|>τ | 99.746581% |
| NCI sign accuracy, \|λ₂\|>2τ | 99.914647% |

`τ=0.001 a.u.`。ChargeE3Net 不纳入本段 PaiNN 正式梯度/NCI 表；发布 catalog
另提供其完整 r2SCAN-3c checkpoint 的可选 gradient/NCI 诊断入口。需要已验证
NCI/IGMH 解释时仍应使用本段列出的 PaiNN color-head 结果。

发布包同时提供完整 PaiNN color checkpoint 和仅含 8 个
`probe_readout.head_color.*` 张量的
`models/wb97xd4_painn_color_head_only_archive/checkpoint.pt`。后者必须与
SHA-256 为 `96e12f8cf9d8a4004af6ab61bbf73955944a1d56b10978d28bc20fd1dad18053`
的 density checkpoint 组合加载；严格组合后的 state-dict SHA-256 为
`f40263bec2e82205be68aea825ee0e48c4318481e1bf4cb514ceff39ce1ea036`，
与完整 color checkpoint 逐张量相同。NCI CLI 使用
`--checkpoint <density.pt> --color-head-checkpoint <color-head-checkpoint.pt>`。

完整的 wB97X-D4 方法匹配 proatom JSON 已发布为
`models/shared/wb97xd4_element_physics_proatoms.json`，验证 SHA-256 为
`04021ea6c855feb6babfd3db9320e2d6cabd4a53754411860bc65dea02122e98`。
正式配置可直接实例化元素路由器；不得用 r2SCAN-3c proatom 表替代该文件。

## 权重、配置与训练日志

每个 checkpoint 子目录都包含 `checkpoint.pt`、`config.yaml`、`log.txt` 和 `metadata.json`；后者明确权重用途、SHA-256、日志血缘和可计算性质。可执行配置已改为只引用当前最终目录中的权重、参考文件和项目内训练划分；PaiNN 密度目录还保存方法匹配的 proatom 参考，ChargeE3Net 微调目录还保存 iodine core proxy。

| 目录 | 作用 | 权重 SHA-256 |
|---|---|---|
| `painn_r2scan3c_base` | zero-shot PaiNN | `7cb14837ced2b18f4f658ab7938af3b11244730aeb58cedf047c12a4515d0e1b` |
| `charge3net_r2scan3c_base` | zero-shot ChargeE3Net | `98ae244bf24fab324d133153ed99bb9484edb2fc2dbf9b59e9f58b084b40da65` |
| `painn_wb97xd4_density` | 微调 PaiNN，密度主表 | `96e12f8cf9d8a4004af6ab61bbf73955944a1d56b10978d28bc20fd1dad18053` |
| `painn_wb97xd4_color_head` | PaiNN 梯度/NCI 正式结果 | `5fbdddb757f22df89df599d4ab323d3b03924d6d6448e647e9983b6fd0f4651b` |
| `charge3net_wb97xd4_density` | 微调 ChargeE3Net，密度主表 | `9b2c826c299b5a87d05894bc381c1fbeb562889bdf5228856a539dc57f47c0d9` |

## 运行和维护

唯一评测入口是发布包内 `benchmark/evaluate_density.py`；模型切换只能通过本目录 `benchmark.yaml` 的权重/配置项完成。不要再复制模型专属评测程序。

```bash
PYTHON=python
cd PLSurfaceStage1_review_release_v1
$PYTHON benchmark/evaluate_density.py \
  --spec experiments/wb97xd4_tzvp_finetune_final/benchmark.yaml --device cuda:0
```

程序严格加载 checkpoint、全量生成/验证 816 个预测缓存，并在评分时统一施加 I 近核和 GFN2 ECP 掩码；`--force-recompute` 重跑缓存，`--aggregate-only` 只重算指标。输出仅写入本目录的 `cache/` 和 `results/`。`results/benchmark_manifest.json` 固定数据、审计文件、覆盖数、指标与哈希；`inference_manifest.json` 保存逐体系计时；`inference_speed.json` 为面向报告的速度摘要；`cache_coverage.json` 记录全部缓存与评分不可用原因。运行期间的 Spearman 临时数组自动删除。

`../shared_test_set/geometry_exclusions.json` 冻结 `1bxq`、`1jgl`、`2bza` 的全局异常构象排除规则。它与 816 PDB 训练泄露审计是两个独立层次；这些异常体系均不在固定 816 审计清单中。
