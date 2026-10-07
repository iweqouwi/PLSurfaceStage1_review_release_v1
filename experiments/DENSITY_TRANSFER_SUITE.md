# 密度迁移三实验套件

三组正式 density 测试按以下顺序组成研究链：

| 发布组 | 实验目录 | 测试体系 | 模型角色 |
|---|---|---:|---|
| `r2scan3c` | `r2scan3c_base_train_eval/` | 816 | PaiNN base、ChargeE3Net base |
| `wb97xd4` | `wb97xd4_tzvp_finetune_final/` | 816 | 两个 r2SCAN-3c zero-shot + 两个 wB97X-D4 fine-tuned |
| `tip3p_r2scan3c` | `tip3p_r2scan3c_explicit_water_finetune/` | 715 | 两个 r2SCAN-3c base + 两个 TIP3P fine-tuned |

`configs/release/catalog.yaml` 是三组的唯一发布清单；它生成各实验目录中的
`benchmark.yaml`，并固定模型、权重、策略、HDF5、评分掩码和发布缓存的关系。

```bash
export PLSURFACE_DATA_ROOT=/mnt/nas/hk/Protein-Ligand_quantum_complex/PLSurfaceStage1_release_v1
python tools/generate_release_specs.py --check

python benchmark/release_cli.py density r2scan3c -- --device cuda:0
python benchmark/release_cli.py density wb97xd4 -- --device cuda:0
python benchmark/release_cli.py density tip3p_r2scan3c -- --device cuda:0
```

所有三组 density 均委托 `benchmark/evaluate_density.py`，缓存格式统一为逐 PDB
float32 `.npy`。可选 gradient/NCI 三组均通过统一 catalog 入口发布；r2SCAN-3c
使用完整 ChargeE3Net checkpoint，另外两组使用完整 PaiNN color checkpoint：

```bash
python benchmark/release_cli.py nci wb97xd4 -- --gpu-id 0 --output /tmp/wb97x_nci.json
python benchmark/release_cli.py nci tip3p_r2scan3c -- --gpu-id 0 --output /tmp/tip3p_nci.json
python benchmark/release_cli.py nci r2scan3c -- --gpu-id 0 --output /tmp/r2scan3c_nci.json
```

元素路由和 pointwise safety 只有两个方法级 policy：
`configs/release/policies/r2scan3c.json` 与
`configs/release/policies/wb97xd4.json`。PaiNN 与 ChargeE3Net 对同一方法共享同一
policy；ChargeE3Net 的 iodine core reconstruction 是唯一的骨干局部 overlay。

完整的权重映射、NCI 分片命令、严格加载规则和缓存回归步骤见
[`INFERENCE_UNIT.md`](INFERENCE_UNIT.md)。
