# 发布测试数据布局

发布代码不依赖构建机路径。将 `PLSURFACE_DATA_ROOT` 设为发布数据包根目录；评测配置只通过该变量访问 `hdf5/` 和 `test_caches/`。

本文件只说明数据和缓存布局。checkpoint、deployment YAML、router JSON、
proatom/core 资源与 `benchmark.yaml` 的完整组合方式见
[`../experiments/INFERENCE_UNIT.md`](../experiments/INFERENCE_UNIT.md)。

## r2SCAN-3c 与 wB97X-D4 816-PDB 审计集

唯一正式测试文件为：

```text
${PLSURFACE_DATA_ROOT}/hdf5/qmfield_r2scan3c_wb97xd4_audit_816.h5
```

- 体系数：816
- 文件大小：4,391,185,284 bytes
- SHA-256：`f92b71ebd083a8bcbd668f0f532e2f3394eddac61878ee6dcc033892fbb3a014`
- Companion manifest：同路径追加 `.manifest.json`
- 选择清单：`experiments/shared_test_set/audit_816.csv`

Companion manifest 固定文件大小与 SHA，并记录传统方法增补的源文件哈希、路径净化、坐标逐点比对和逐 dataset 验证结果。HDF5 不含构建机绝对路径；方法未覆盖的体系不创建零值、NaN 或其他占位数组。

字段覆盖如下。每个方法同时保存 canonical base 点和 NCI-dense 点；GFN2-xTB 还保存 `core_distance_ratio` 与 `core_valid_mask`。

| 数据 | HDF5 路径 | 体系覆盖 |
|---|---|---:|
| r2SCAN-3c 真值 | `labels/rho_au`; `nci_dense/labels/rho_au` | 816/816 |
| wB97X-D4/def2-TZVP 真值 | `wb97xd4_def2_tzvp/{base,nci_dense}/rho_au` | 805/816 |
| FMO2/r2SCAN-3c | `fmo2_r2scan3c/{base,nci_dense}/rho_au` | 746/816 |
| GFN2-xTB | `gfn2_xtb/{base,nci_dense}/{rho_au,core_distance_ratio,core_valid_mask}` | 809/816 |
| SAD，r2SCAN-3c AO 基组 | `dm_sad_r2scan3c/{base,nci_dense}/rho_au` | 816/816 |
| SAD，def2-TZVP AO 基组 | `dm_sad_wb97xd4_def2_tzvp/{base,nci_dense}/rho_au` | 729/816 |

r2SCAN-3c 主表在真值、FMO2、GFN2-xTB 和对应 SAD 的 740 体系公共交集上评分。wB97X-D4/def2-TZVP 主表使用自己的 729 体系公共交集。两个数字反映原始计算方法的实际覆盖，不表示发布包缺少文件。精确纳入/排除体系由各实验的 `results/cache_coverage.json` 固定。

## 预测缓存

模型预测缓存为逐体系 `.npy` 文件，不写回 HDF5。`benchmark/evaluate_density.py` 使用与 HDF5 相同的 base 后接 NCI-dense 顺序读取缓存，并在评分时统一施加碘近核与 GFN2 ECP 掩码。`--aggregate-only` 仅验证并聚合现有缓存，不重新推理。

## TIP3P 715-PDB 测试集

TIP3P applicability-domain 测试使用独立文件：

```text
${PLSURFACE_DATA_ROOT}/hdf5/qmfield_tip3p_r2scan3c_test_715.h5
```

该文件只包含冻结的 715 个测试体系；其原始 reader index 合同见 `experiments/tip3p_r2scan3c_explicit_water_finetune/manifests/test/tip3p_applicability_domain_test_715_manifest.json`。TIP3P 的模型预测同样保存在 `test_caches/tip3p_r2scan3c_test_715/density/<model>/<pdb_id>.npy`，不嵌入 HDF5。
