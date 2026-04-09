# 配置文件说明

本文档专门解释本项目当前使用的配置结构。建议把它和 [README.md](../README.md) 一起看：README 负责说明项目做什么、怎么跑；本文档负责说明每个主要参数为什么存在、什么时候该改、调大调小会带来什么影响。

当前配置已经从旧版的“参数散落在 `data / train / model / infer`”的方式，整理成以下主分组：

- `dataset`
- `training`
- `model`
- `encoder`
- `agents`
- `loss`
- `reward`
- `replay`
- `logging`
- `evaluation`

## 1. `dataset`

### `dataset.type`
作用：指定数据集类型，当前默认是 `voc`。

什么时候改：只有扩展到别的数据集适配器时才需要改。

### `dataset.root`
作用：数据集根目录。

调大/调小不会改变训练行为，但路径不对时训练会在预检查阶段直接失败。

### `dataset.split_dir`
作用：自定义 split 文本所在目录。设为空时，训练会直接使用 `ImageSets/Main/*.txt`。

什么时候改：当你想用自己生成的 `train_available.txt / val_available.txt` 或者做自定义数据切分时。

### `dataset.train_split`
作用：训练集 split 名称。

什么时候改：要在 `trainval`、`train_available`、自定义 split 之间切换时修改。

### `dataset.val_split` / `dataset.eval_split`
作用：验证与评估使用的 split。

什么时候改：需要把验证集换成 `val`、`test` 或自己的实验 split 时修改。

### `dataset.class_names`
作用：类别名称列表。默认已经是 VOC2007/VOC2012 的 20 类。

为什么重要：这份列表决定：

- 类别到 index 的映射
- 分类头输出维度
- 多热标签长度
- 多类别奖励里的类别索引
- VOC 风格评估时每个类别的 AP 计算

什么时候改：迁移到其他数据集时必须改。改完以后 `num_classes` 会跟着重新整理。

### `dataset.num_classes`
作用：类别数。

当前实现会自动和 `class_names` 对齐，不建议单独手工写成和列表长度不一致的值。

### `dataset.multi_class`
作用：显式声明当前训练是多类别联合训练。

为什么保留这个开关：一方面让配置语义更清楚，另一方面后续扩展单类 ablation 实验时可以直接复用。

## 2. `training`

### `training.batch_size`
作用：从经验回放中一次采样多少条 transition 做优化。

调大：梯度更稳定，但显存和内存占用更高。

调小：更省资源，但训练波动可能更大。

### `training.epochs`
作用：训练轮数。

什么时候改：正式实验通常需要比 smoke 配置更大；快速联调时可以先设成 1 或几轮。

### `training.optimizer`
作用：优化器类型，当前支持 `sgd` 和 `adamw`。

经验建议：

- `sgd` 更适合延续当前 DQN 风格的稳定更新。
- `adamw` 在前期收敛更快，但要更关注学习率和权重衰减。

### `training.lr`
作用：学习率。

调大：收敛更快，但更容易震荡。

调小：更稳定，但训练更慢。

### `training.weight_decay`
作用：权重衰减，控制过拟合和参数爆涨。

### `training.scheduler`
作用：学习率调度器。默认 `cosine`。

什么时候改：做长训练时建议保留余弦退火；快速 smoke 测试可以改成 `none`。

### `training.scheduler_min_lr`
作用：余弦退火的最小学习率。

### `training.accum_steps`
作用：梯度累积步数。

为什么有用：当显存不够大时，可以用更小的单次前向批量，累积出更大的等效 batch。

### `training.memory_capacity`
作用：经验回放池容量。

调大：经验更多样，但 CPU 内存占用更高。

调小：内存更省，但 DQN 更容易过拟合近期轨迹。

### `training.update_every`
作用：rollout 过程中隔多少个环境步触发一次优化。

### `training.min_replay`
作用：至少积累多少条 transition 才开始训练。

### `training.images_per_iter`
作用：每次 rollout 同时处理多少张图像。

调大：联合训练的类别覆盖更强，但 GPU 显存和 CPU 预处理负担更大。

### `training.target_momentum`
作用：目标网络的 EMA 更新强度。

调大：目标网络跟随更快。

调小：目标网络更稳，但响应变慢。

### `training.target_warmup_steps`
作用：开始更新目标网络前等待的步数。

### `training.max_grad_norm`
作用：梯度裁剪阈值。

### `training.use_amp`
作用：是否启用混合精度。

什么时候关：CPU 调试、数值稳定性排查、非常小的 smoke 实验。

### `training.allow_tf32`
作用：在支持的 CUDA 硬件上启用 TF32 加速。

### `training.chunk_train_forward`
作用：把一次优化 batch 切成几段前向，降低峰值显存。

### `training.table_fp16`
作用：token table 是否用半精度缓存。

为什么有用：这是当前“共享编码复用”减少显存和内存的重要一环。

### `training.table_workers`
作用：构建 token table 时的数据加载 worker 数。

### `training.table_batch`
作用：token table 构建阶段的图像批量大小。

### `training.augmentation`
作用：训练图像增强配置。

当前默认只保留轻量级水平翻转开关，避免在 RL 回路还没稳定之前引入过强扰动。

## 3. `loss`

### `loss.lambda_bbox`
作用：回归损失权重。

调大：更强调框位置修正。

### `loss.lambda_cls`
作用：分类损失权重。

调大：更强调多类别区分。

### `loss.lambda_obj`
作用：objectness 损失权重。

为什么新增：旧版只有类别和 Q 值，缺少一个显式“这个区域是否真的有目标”的置信度监督。

### `loss.lambda_comm`
作用：通信一致性损失权重。

为什么新增：多智能体共享 message 以后，需要一个轻量约束，避免每个角色都学出彼此完全无关的消息空间。

### `loss.aux_box`
作用：替换动作回归时，对 GT 目标框施加的辅助监督权重。

## 4. `encoder`

### `encoder.type`
作用：编码器类型，当前是 `multiscale_pyramid_rvq`。

### `encoder.image_size`
作用：编码器输入边长。

调大：保留更多细节，但编码和 token table 更重。

调小：更省显存和时间，但小目标细节会损失更多。

### `encoder.target_stride`
作用：共享 token grid 的目标步长。

调大：token 更少，更省显存。

调小：token 更多，空间信息更细，但显存和算力开销更大。

### `encoder.latent_dim` / `encoder.token_dim`
作用：共享 latent 和 token 通道维。

调大：信息容量更强，但显存和回放池存储压力更大。

调小：更轻量，但可能影响分类和定位表达。

### `encoder.max_token_count`
作用：限制 token 总数，是当前控制显存峰值的关键参数之一。

为什么重要：即使输入分辨率不变，只要 token 数膨胀过快，多智能体并行时显存就会明显上涨。

### `encoder.shared_latent`
作用：是否启用全局共享 latent。

当前默认必须开：训练、通信、策略和检测头都围绕同一份紧凑表示展开。

### `encoder.token_reuse`
作用：是否让多个 agent 在同一张图上复用同一份 token grid。

这是这次重构的核心之一。旧思路很容易让不同 agent 各算一遍高维特征，浪费显存和算力。

### `encoder.feature_reuse`
作用：是否把共享表示复用到 ROI、全局上下文和协作消息中。

### `encoder.global_encoding_mode`
作用：控制全局状态如何参与策略，默认 `pooled+roi`。

含义：局部 ROI 特征和整图 pooled 特征一起进入 agent 决策。

### `encoder.memory_efficient_mode`
作用：启用受控 token 数和受控空间尺寸。

什么时候关：只有在你想做更大表示容量实验，并且显存足够时。

### `encoder.encoder_low_stage / mid_stage / high_stage`
作用：从 backbone 取哪几层做多尺度融合。

### `encoder.encoder_low_channels / mid_channels / high_channels`
作用：对应层的输入通道数。

### `encoder.multi_scale_fusion`
作用：是否融合多尺度特征。

### `encoder.skip_connections`
作用：是否让浅层和中层特征直接进入最终共享表示。

### `encoder.detail_enhance`
作用：是否注入高频细节增强，帮助保留边界和纹理。

### `encoder.low_weight / mid_weight / high_weight`
作用：多尺度融合时各层权重。

### `encoder.skip_weight`
作用：skip 融合强度。

### `encoder.detail_weight / low_detail_weight / mid_detail_weight`
作用：细节增强总权重和低层/中层高频分量权重。

### `encoder.log_shapes`
作用：是否打印编码器各阶段 shape。

调试建议：只在 `logging.level=debug` 或显存排查时开启。

### `encoder.rvq_levels`
作用：残差量化层数。

### `encoder.codebook_size`
作用：每级 codebook 的大小。

调大：表示能力更强，但替换动作搜索空间更大。

### `encoder.rvq_topk`
作用：每次替换动作从相似 code 中考虑多少候选。

### `encoder.codebook_bootstrap_images`
作用：用多少张图像做 codebook 冷启动。

### `encoder.codebook_bootstrap_tokens`
作用：冷启动时最多采样多少 token。

### `encoder.quantization`
作用：是否启用量化。

### `encoder.min_box_hw`
作用：框的最小宽高，避免动作后框退化成极小区域。

## 5. `agents`

### `agents.num_agents`
作用：每张图像并行运行多少个 agent。

当前默认与 `agent_roles` 一一对应。

### `agents.agent_roles`
作用：角色列表。默认包括：

- `global_context`
- `local_region`
- `class_focus`
- `box_refine`
- `policy_fusion`

它们的职责分别是：

- `global_context`：关注整图语义和当前类别是否合理存在
- `local_region`：快速缩小候选区域
- `class_focus`：强化类别区分和多类干扰抑制
- `box_refine`：重点修正边界与定位
- `policy_fusion`：整合共享消息并做最终停机判断

### `agents.collaboration_mode`
作用：agent 之间如何融合信息。当前默认 `gated_mean`。

含义：不是直接拼接所有特征，而是用门控方式吸收其他 agent 的平均消息。

### `agents.communication_steps`
作用：一次 rollout 中消息交互的步数。当前实现保留 1 步轻量消息传递。

### `agents.policy_temperature`
作用：动作选择时对 Q 值进行温度缩放。

调高：策略更平滑。

调低：策略更贪心。

### `agents.history_actions`
作用：保留多少个历史动作做策略输入。

### `agents.exploration_start / end / decay_steps / burnin`
作用：epsilon-greedy 探索调度。

### `agents.collaboration_weight`
作用：协作在整体框架中的重要性系数。

### `agents.shared_state_dim / local_state_dim`
作用：共享状态和局部状态维度说明参数。

### `agents.update_schedule`
作用：不同角色的更新频率。

为什么重要：这是为了避免多角色完全同步更新造成过强干扰。比如 `global_context` 和 `class_focus` 更新频率稍低，更有利于稳定。

### `agents.idle_update_scale`
作用：某个角色轮到“非主更新步”时，仍保留多少损失权重。

### `agents.redundancy_iou_threshold`
作用：判断多个 agent 是否在重复盯同一目标的阈值。

## 6. `reward`

### `reward.class_aware`
作用：是否启用类别感知奖励。

现在默认开启，旧版那种只看“有没有目标”的奖励已经不再适合作为默认训练方式。

### `reward.normalize_terms` / `reward.normalization_scale`
作用：对奖励项做归一化，避免单个项数值过大主导训练。

### `reward.reward_clip`
作用：总奖励裁剪上限。

### `reward.localization_iou_weight / localization_diou_weight / localization_quality_weight`
作用：定位相关奖励的内部加权。

### `reward.classification_gain_weight`
作用：目标类别概率提高时给的奖励。

### `reward.classification_correct_weight`
作用：预测类别变得正确时的奖励。

### `reward.classification_margin_weight`
作用：目标类别相对于其他类别的 margin 提升奖励。

为什么新增：多类别训练里，仅仅让目标类概率上升还不够，还要压制错误类别竞争。

### `reward.objectness_gain_weight`
作用：objectness 提升奖励。

### `reward.detection_success_reward`
作用：stop 且检测成功时的主奖励。

### `reward.detection_quality_bonus_weight`
作用：成功检测时，再按质量追加的 bonus。

### `reward.false_positive_penalty`
作用：误检惩罚。

### `reward.miss_penalty`
作用：漏检惩罚。

### `reward.action_step_penalty / action_step_growth`
作用：动作步数惩罚及其随时间增长的强度。

### `reward.action_repeat_penalty / action_idle_penalty / action_oscillation_penalty / boundary_penalty`
作用：约束策略不要重复、空转、来回震荡或撞边界。

### `reward.collaboration_consistency_weight`
作用：协作一致性奖励权重。

### `reward.redundancy_penalty`
作用：多个 agent 冗余关注同一区域时的惩罚。

### `reward.success_cls_threshold / success_obj_threshold / tau_init`
作用：判断 stop 是否算成功检测时的类别阈值、objectness 阈值和 IoU 阈值。

### `reward.tau_min / tau_max`
作用：IoU 成功阈值自适应调整的范围。

## 7. `replay`

### `replay.per_alpha`
作用：优先经验回放的优先度指数。

### `replay.per_beta0`
作用：初始重要性采样修正系数。

### `replay.per_beta_inc`
作用：beta 的增长速度。

### `replay.per_eps`
作用：防止优先度为零的平滑项。

## 8. `logging`

### `logging.level`
作用：日志级别，支持：

- `brief`
- `normal`
- `debug`

区别：

- `brief`：适合长训练，重点看 `lr / loss / reward / classes / mem`
- `normal`：默认级别，额外看分类和回归损失、IoU 奖励、误检惩罚
- `debug`：再加 objectness、协作奖励、shape trace 等细节

### `logging.log_memory`
作用：是否显示 CUDA 显存摘要。

### `logging.log_shapes`
作用：是否输出编码器 shape trace。

### `logging.console_interval`
作用：隔多少个 batch 向日志文件写一次进度。

### `logging.shape_trace_interval`
作用：shape 调试信息的记录频率。

## 9. `evaluation`

### `evaluation.confidence_threshold`
作用：stop 动作对应的基础置信度阈值。

### `evaluation.class_threshold`
作用：类别概率阈值。

### `evaluation.objectness_threshold`
作用：objectness 阈值。

### `evaluation.nms_threshold`
作用：NMS 阈值。

当前已经改成 class-aware NMS，同类别之间做抑制，不再跨类别错误压制。

### `evaluation.max_boxes`
作用：最终保留多少个预测框。

### `evaluation.max_agents`
作用：推理时每个类别最多启用多少个角色 agent。

### `evaluation.metric`
作用：评估指标名称，当前默认 `voc2007_map50`。

### `evaluation.iou_threshold`
作用：AP 计算使用的 IoU 阈值，默认 0.5。

### `evaluation.use_11_point`
作用：是否使用 VOC2007 11 点插值 AP。

### `evaluation.save_visualizations`
作用：是否保存可视化结果。

## 10. 调参建议

如果你最关心显存：

- 先看 `encoder.max_token_count`
- 再看 `encoder.token_dim`
- 再看 `training.chunk_train_forward`
- 再看 `training.table_fp16`

如果你最关心多类别区分：

- 提高 `loss.lambda_cls`
- 适度提高 `reward.classification_margin_weight`
- 保持 `agents.class_focus` 角色存在

如果你最关心协作稳定性：

- 调整 `agents.update_schedule`
- 适度提高 `loss.lambda_comm`
- 适度提高 `reward.collaboration_consistency_weight`
- 关注 `reward.redundancy_penalty`

如果你最关心定位质量：

- 提高 `loss.lambda_bbox`
- 适度提高 `reward.localization_diou_weight`
- 关注 `agents.box_refine` 的更新频率
