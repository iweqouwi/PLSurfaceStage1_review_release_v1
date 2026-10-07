# 三阶段训练配置逐项说明

本文档解释密度迁移三个实验中的六份训练配置。六份 YAML 都是自包含文件，
不使用 `extends`，也不导入项目级 `configs/` 下的配置。训练配置不启用
`element_physics_trust_router`，也不设置 `density_exclusion_radii_angs`。

## 配置文件清单

| 实验 | PaiNN | ChargeE3Net |
|---|---|---|
| r2SCAN-3c 基座训练 | `r2scan3c_base_train_eval/configs/painn_r2scan3c_base_train.yaml` | `r2scan3c_base_train_eval/configs/charge3net_r2scan3c_base_train.yaml` |
| wB97X-D4/def2-TZVP 微调 | `wb97xd4_tzvp_finetune_final/configs/painn_wb97xd4_def2_tzvp_finetune.yaml` | `wb97xd4_tzvp_finetune_final/configs/charge3net_wb97xd4_def2_tzvp_finetune.yaml` |
| TIP3P/r2SCAN-3c 微调 | `tip3p_r2scan3c_explicit_water_finetune/configs/painn_tip3p_r2scan3c_finetune.yaml` | `tip3p_r2scan3c_explicit_water_finetune/configs/charge3net_tip3p_r2scan3c_finetune.yaml` |

## `run`：运行和 checkpoint

| 配置项 | 含义 |
|---|---|
| `seed` | Python、NumPy、PyTorch 和数据采样使用的全局随机种子。相同软件与硬件条件下用于复现实验。 |
| `epochs` | 本次运行的目标总 epoch 数。微调配置配合 `reset_step: true`，从微调 epoch 0 开始计数，而不是沿用源 checkpoint 的 epoch。 |
| `nprocs` | 单机启动的训练进程数，通常等于使用的 GPU 数。每个进程绑定一张 GPU。 |
| `gpu_ids` | 使用的物理 GPU 编号。TIP3P 配置使用四张卡，因此列出 `[0, 1, 2, 3]`；文件名不编码 GPU 数量。 |
| `gpu_memory_threshold_mb` | 自动等待 GPU 时允许的已占用显存阈值。显式指定 `gpu_ids` 时，它仍记录预期的共用/空闲条件。 |
| `master_port` | 单机 DDP 进程通信端口。仅多进程 TIP3P 配置需要显式设置，并为两个骨干使用不同端口。 |
| `log_dir` | 当前训练产生 `log.txt`、TensorBoard 和 checkpoint 的目录。目录名与配置文件名一致，避免不同实验互相覆盖。 |
| `checkpoint_path` | 模型初始化来源。r2SCAN-3c 基座训练为 `null`，表示随机初始化；两类微调分别指向匹配骨干的 r2SCAN-3c 基座 checkpoint。 |
| `checkpoint_steps` | 每隔多少个成功 optimizer step 写一次可续训的 `checkpoint_latest.pt`。当前仅 TIP3P 长运行显式设置为 300。 |
| `log_steps` | 每隔多少个训练 step 输出一次训练日志。 |

## `data`：数据和探针采样

| 配置项 | 含义 |
|---|---|
| `data_root` | 训练 HDF5 根目录。路径从 `${PLSURFACE_DATA_ROOT}/hdf5` 派生，不包含构建机绝对路径。 |
| `split_file` | 固定 train/validation 划分。按 PDB 分组的清单用于防止同一 PDB 泄漏到训练和验证两侧。 |
| `val_frac` | 仅在没有有效 `split_file` 时使用的验证比例，也是配置中记录的数据划分期望。正式实验以清单为准。 |
| `batch_size` | 每个训练进程、每个 step 读取的体系数。它不是全局 batch size；DDP 全局体系数约为该值乘以 `nprocs`。 |
| `val_batch_size` | 每个验证进程一次读取的体系数。 |
| `train_probes` | 每个训练体系随机选取的探针数。较小的值降低显存和计算开销。 |
| `val_probes` | 每个验证体系最多使用的探针数。验证通常比训练使用更多探针以降低采样噪声。 |
| `test_probes` | 配置被测试工具读取时，每个体系的测试探针上限。训练循环本身不使用该值。 |
| `val_sampling_seed` | 验证探针的固定采样种子，使每个 epoch 比较相同探针。TIP3P 配置显式设置。 |
| `test_sampling_seed` | 测试探针的固定采样种子。TIP3P 配置显式设置。 |
| `train_workers` / `val_workers` | 每个训练进程的 DataLoader worker 数。`0` 表示在训练进程内读取。 |
| `pin_memory` | 是否把 CPU batch 放入 pinned memory，以加速 CPU 到 GPU 的异步拷贝。 |
| `train_persistent_workers` / `val_persistent_workers` | epoch 结束后是否保留 DataLoader worker。TIP3P 多 worker 配置启用，避免反复创建进程。 |
| `train_prefetch_factor` / `val_prefetch_factor` | 每个 worker 预取的 batch 数。仅在 worker 数大于零时生效。 |

## `graph` 和共享 `model.qmmm_field`

| 配置项 | 含义 |
|---|---|
| `graph.cutoff` | 构建原子邻接边和局部探针环境的距离截断，单位 Å。 |
| `model.backbone` | 选择 `painn` 或 `charge3net` 后端，并决定读取哪个骨干子配置。 |
| `qmmm_field.mm_eps` | MM 电势/电场距离计算中的数值稳定项，避免除零。 |
| `qmmm_field.mm_field_chunk_size` | 分块计算 MM 场时每块处理的 MM 点数，用于限制峰值显存。 |
| `qmmm_field.field_transform_mode` | QM/MM 场输入变换；`asinh_rescaled` 压缩大幅值，同时在零附近保持近似线性。 |
| `qmmm_field.field_center_mode` | 电势规范处理方式；`qm_mean` 减去 QM 原子位置上的平均电势。 |
| `qmmm_field.field_v_scale` | 电势进入 `asinh` 变换前的尺度。 |
| `qmmm_field.field_e_scale` | 电场进入 `asinh` 变换前的尺度。 |
| `qmmm_field.field_feature_clip` | 变换后场特征的绝对裁剪上限，防止极端输入破坏训练。 |
| `qmmm_field.use_mm_field_embedding` | 是否把 MM 电势/电场编码为模型输入。三个实验均启用。 |
| `qmmm_field.use_potential_gauge_residual` | 是否使用相对规范不变的电势残差通道。三个实验均启用。 |

## `model.painn`

| 配置项 | 含义 |
|---|---|
| `num_interactions` | PaiNN 原子消息传递层数。 |
| `hidden_size` | PaiNN 标量/向量隐藏通道宽度。 |
| `distance_embedding_size` | 距离嵌入宽度；`null` 表示使用实现默认值。 |
| `output_bias_init` | 原始 log-density 输出偏置的初始化值。负值可降低训练初期的密度爆炸风险。 |
| `probe_decoder.color_hidden` | 可选 color/NCI 分类头的隐藏宽度。即使密度训练冻结该头，结构仍需与 checkpoint 兼容。 |
| `probe_decoder.color_dropout` | color/NCI 头的 dropout 比例；`0.0` 表示关闭。 |

## `model.charge3net`

| 配置项 | 含义 |
|---|---|
| `field_channels` | QM/MM 场嵌入映射到 ChargeE3Net 的通道数。 |
| `num_interactions` | 原子编码器的等变消息传递层数。 |
| `num_neighbors` | 每个中心节点保留的最大近邻数。 |
| `mul` | 各不可约表示的通道乘数，控制模型宽度和显存。 |
| `lmax` | 原子编码器保留的最高角动量阶数。 |
| `basis` | 径向基类型；当前使用 Gaussian basis。 |
| `num_basis` | 径向距离展开的基函数数。 |
| `spin` | 是否启用自旋相关输入；当前密度数据不启用。 |
| `output_bias_init` | 原始 log-density 输出偏置初始化值。 |
| `probe_decoder.type` | 探针解码器类型；`e3` 表示 E(3) 等变解码器。 |
| `probe_decoder.num_interactions` | 探针解码阶段的等变交互层数。 |
| `probe_decoder.num_neighbors` | 每个探针连接的最大原子近邻数。 |
| `probe_decoder.mul` | 探针解码器的表示通道乘数。 |
| `probe_decoder.lmax` | 探针解码器保留的最高角动量阶数。 |
| `probe_decoder.basis` / `num_basis` | 探针到原子距离的径向基类型和基函数数。 |
| `probe_decoder.radial_hidden` | 径向权重网络的隐藏宽度。 |
| `probe_decoder.color_hidden` / `color_dropout` | 可选 color/NCI 头的隐藏宽度和 dropout。 |

## `loss`：训练目标与数值约束

| 配置项 | 含义 |
|---|---|
| `compute_probe_grad` | 是否对探针坐标建立自动微分图并监督密度梯度。仅 r2SCAN-3c PaiNN 基座训练启用。 |
| `eps` | NMAE、对数和归一化运算的稳定项。 |
| `huber_delta` | 密度残差 Huber loss 的转折尺度。 |
| `alpha_dir` | 梯度方向损失在梯度监督中的混合权重；只在启用梯度监督时使用。 |
| `rho_log_min` / `rho_log_max` | 训练和推理从 log-density 转回密度时使用的可信数值边界。 |
| `log_rho_bound_mode` | 越界惩罚形式；`soft` 使用平滑约束，而不是硬截断训练梯度。 |
| `log_rho_bound_tau` | soft bound 的过渡宽度。 |
| `log_rho_diff_clip` / `log_rho_diff_clip_mode` | log-density 残差的裁剪阈值和方式，用于抑制异常点产生的极端梯度。 |
| `grad_huber_delta` | 密度梯度残差 Huber loss 的转折尺度。 |
| `grad_diff_clip` / `grad_diff_clip_mode` | 梯度残差的裁剪阈值和方式。 |
| `lambda2_tanh_tau` | 将参考 Hessian 特征值转换为平滑 NCI 符号标签的尺度，单位 a.u.。 |
| `sign_nci_focus_weight` | NCI 关注区域内符号分类 loss 的权重。 |
| `sign_background_weight` | 非 NCI 背景点符号分类 loss 的权重。 |
| `sign_rdg_focus_max` | 进入 NCI 关注区域的最大参考 RDG。 |
| `sign_rho_focus_max` | 进入 NCI 关注区域的最大参考密度。 |
| `phase1_end` / `phase2_end` | 多任务课程学习两个阶段的结束 epoch；密度-only 配置设为 0，直接进入最终权重阶段。 |
| `w_rho` | 密度 loss 权重。 |
| `w_grad` | 密度梯度 loss 权重；密度-only 配置为 0。 |
| `w_sign` | NCI 符号分类 loss 权重；这里的六份密度训练配置均为 0。发布 catalog 仍可用完整 r2SCAN-3c ChargeE3Net checkpoint 运行可选 NCI 诊断，但该路径不构成已训练/已报告的 density 主表指标。 |

六份训练配置故意不包含 `density_exclusion_radii_angs`。因此训练 loss 不会按
元素删除近核心探针。测试集的近核心评分 mask 位于各实验的 `benchmark.yaml`，
它是评测口径，不是模型路由，也不是训练 loss mask。

## `optimizer`、`scheduler` 和可训练参数

| 配置项 | 含义 |
|---|---|
| `optimizer.lr` | AdamW 初始学习率。微调不会继承源 checkpoint 的学习率。 |
| `optimizer.weight_decay` | AdamW 权重衰减系数。 |
| `optimizer.betas` | AdamW 一阶和二阶矩的指数衰减系数。 |
| `optimizer.eps` | AdamW 分母稳定项。 |
| `optimizer.impl` | PyTorch AdamW 实现；`foreach` 使用批量张量更新。未显式设置时使用代码默认实现。 |
| `scheduler.beta` | power-decay 学习率调度的时间尺度。 |
| `scheduler.alpha` | power-decay 的衰减指数。 |
| `trainable.policy` | `probe_density` 只训练密度探针读出相关参数，冻结不属于该策略的分支。 |
| `trainable.color_head_name_tokens` | 识别 color/NCI 参数名的 token，用于冻结边界和 checkpoint 兼容处理。 |

## `memory` 和 `precision`

| 配置项 | 含义 |
|---|---|
| `activation_checkpoint` | 是否允许对大 batch 重算中间激活，以显存换计算。 |
| `checkpoint_atom_threshold` | QM 原子数达到该阈值时启用原子编码器 activation checkpoint。 |
| `checkpoint_mm_threshold` | MM 原子数达到该阈值时启用场编码相关 checkpoint。 |
| `checkpoint_probe_edge_threshold` | 探针边数达到阈值时启用探针解码 checkpoint；`0` 表示始终允许，未设置则使用代码默认策略。 |
| `val_probe_micro_batch` | 验证时把单体系探针切成的微批大小，降低验证峰值显存。 |
| `grad_clip_norm` | optimizer step 前的全局梯度范数裁剪上限。 |
| `gnorm_spike_skip_threshold` | 梯度范数超过该值时跳过更新，避免异常 batch 污染权重。 |
| `gnorm_debug_threshold` | 梯度范数超过该值时记录额外诊断信息，但不一定跳过。 |
| `amp_precision` | 自动混合精度模式。当前配置使用 `fp32`，不进行半精度前向。 |
| `amp_loss_policy` | loss 的计算精度策略；`fp32_loss` 强制关键 loss 在 FP32 中计算。 |
| `float32_matmul_precision` | PyTorch FP32 矩阵乘精度偏好；`highest` 优先数值精度。 |

## `resume`：从头训练和 clean transfer

| 配置项 | 含义 |
|---|---|
| `load_model` | 是否从 `checkpoint_path` 加载模型权重。基座训练为 `false`，微调为 `true`。 |
| `load_optimizer` | 是否继承 optimizer moments。微调为 `false`，避免沿用源数据集的优化轨迹。 |
| `load_scheduler` | 是否继承 scheduler 状态。微调为 `false`。 |
| `load_criterion` | 是否继承 loss 模块状态。微调为 `false`。 |
| `reset_step` | 是否把 `start_epoch` 和全局 step 重置为 0。所有训练入口均为 `true`，避免归档 checkpoint 的 epoch 使训练 no-op。 |
| `inherit_best_metrics` | 是否继承源数据集的最佳验证指标。微调为 `false`，因为不同数据集的指标不可直接比较。 |
| `inherit_optimizer_lr` | 不加载 optimizer 时是否仍复制 checkpoint 学习率。这里为 `false`，使用当前 YAML 的 `optimizer.lr`。 |
| `skip_model_key_tokens` | 主动跳过名称包含指定 token 的 checkpoint 张量。当前主配置为空；不兼容或不存在的部署 router buffer 由 checkpoint 加载审计处理。 |

## `validation`

| 配置项 | 含义 |
|---|---|
| `grad_metrics` | 验证时是否计算密度梯度指标。密度-only 微调关闭，以避免探针坐标自动微分开销。 |
| `color_metrics` | 验证时是否计算 color/NCI 分类指标。只有保留相应训练目标时才应启用。 |
| `model_select_metric` | 选择最佳 checkpoint 使用的验证指标。`val/ModelSelectScore` 综合全局、低密度和高密度 NMAPE。 |
| `model_select_mode` | 指标优化方向；`min` 表示越小越好。 |
| `model_select_min_delta` | 新指标至少改善多少才替换 best checkpoint，避免数值噪声造成频繁覆盖。 |
| `model_select_max_raw_nonfinite` | 允许的非有限原始 log-density 数量上限；`0` 表示出现任何 NaN/Inf 都不能成为 best。 |

未在某份 YAML 中出现的可选字段由 `src/train_qmmm.py` 和 `src/trainer.py`
提供默认值。配置是否可用应先用 `--dry-run --print-config` 检查最终解析结果。

## 训练配置能否只加 router JSON 后直接用于推理？

结论：**不能把它作为普遍规则。**

训练与推理由三个不同层次组成：

1. 训练 YAML 定义骨干结构、QM/MM 场变换、loss、数据和优化状态。
2. 部署模型配置在相同模型结构上增加按元素路由，并绑定与量化方法匹配的
   proatom 表、可选 iodine core reconstruction 资源和正确 checkpoint 角色。
3. 实验 `benchmark.yaml` 再声明测试 HDF5、审计集合、模型角色、输出缓存、
   真值字段、传统基线和评分 mask。

因此，把 `element_physics_trust_router.config_path` 加入训练模型配置，只能说明
“可以尝试构建带路由的同结构模型”，不能单独构成可运行、可复现的推理配置。
还必须同时满足以下条件：

- checkpoint 与模型结构严格匹配。新的无路由训练 checkpoint 不含 router
  buffer；当前 density benchmark 使用严格 state-dict 加载，直接增加 router
  可能因缺少这些 buffer 而失败，必须经过明确的部署转换或受审计的初始化流程。
- router JSON 及其引用的 proatom/core 文件必须存在，并与 r2SCAN-3c、
  wB97X-D4/def2-TZVP 等目标方法一致。不能跨方法复用 proatom 表。
- density-only、color-head 和 gradient/NCI checkpoint 是不同角色，不能只靠
  router 配置互换。
- 测试数据、缓存路径和评分 mask 属于 `benchmark.yaml`。按元素路由改变模型
  输出的公开密度；近核心评分 mask 则决定哪些点进入指标，两者不是同一机制。

推荐流程是保留本文六份无路由训练配置；训练完成后再建立显式的 deployment
overlay，验证资源哈希和 checkpoint 兼容性，最后由实验 `benchmark.yaml` 绑定
数据与评分协议。

当前发布 deployment 已统一为“方法级 policy JSON + 模型级 YAML overlay”：
`elements`、proatom 和 pointwise safety 只在
`configs/release/policies/` 中维护；YAML 只负责 `enabled`、`config_path` 和可选的
ChargeE3Net core reconstruction。`configs/release/catalog.yaml` 再把 deployment、
权重、测试集、缓存与评分协议绑定为三组 density 和可选 NCI。完整映射、严格加载边界
与命令见 [`INFERENCE_UNIT.md`](INFERENCE_UNIT.md)。
