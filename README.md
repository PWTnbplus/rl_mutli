# RL Object Detection

## 1. 项目简介

本项目实现了一个面向 Pascal VOC 风格目标检测任务的多智能体强化学习检测框架。模型以单张图像为输入，经共享编码器构建统一表示，在多角色智能体协作、策略决策与候选区域持续优化的过程中完成分类、定位与停机判断，最终输出多类别检测结果。

当前版本的核心特征如下：

- 默认支持 VOC2007/VOC2012 的 20 类联合训练
- 编码结构服务于整条训练链路，而非局部传输压缩环节
- 多智能体模块具备角色分工、共享状态与轻量消息传递机制
- 检测输出同时建模分类、边框回归与目标性分数
- 评估阶段提供 VOC 风格多类别 `mAP50`

整体系统由六个主层次构成：

1. 输入与标签组织
2. 主编码器与多尺度共享表示构建
3. 共享状态整理与局部 ROI 提取
4. 多智能体协同与消息传递
5. 策略决策、候选更新与停机判断
6. 检测输出与评估

---

## 2. 整体架构概览

模型的总体数据流如下：

```mermaid
flowchart LR
    A[Input Image + GT Labels] --> B[Shared Encoder]
    B --> C[Multi-Scale Feature Fusion]
    C --> D[Shared Token Grid / Latent]
    D --> E[Global Pooled State]
    D --> F[ROI Feature Extraction]
    E --> G[Multi-Agent Shared Context]
    F --> G
    G --> H[Role-Aware Policy Network]
    H --> I[Move / Replace / Stop Actions]
    I --> J[Box Update + Token Update + Message Update]
    J --> G
    H --> K[Classification Head]
    H --> L[Box Regression Head]
    H --> M[Objectness Head]
    K --> N[Detection Output]
    L --> N
    M --> N
```

整体结构具备两个基础约束：

- 同一张图像在一个 rollout 中只进行一次主编码，后续模块复用同一份共享表示
- 多类别信息贯穿数据组织、状态构建、奖励计算、策略更新和最终评估，不采用“单类别逐个训练”的处理方式

---

## 3. 模型架构说明

### 3.1 Input

输入由图像、类别标签、边框标签和训练过程中的状态信息共同构成。

#### 图像输入

- 输入对象为 VOC 风格数据集中的单张 RGB 图像
- 图像读取后进入固定输入尺寸，尺寸由 `encoder.image_size` 定义
- 编码前执行基础尺寸变换，训练主链路围绕统一尺度的张量表示展开

图像张量形式如下：

- 形状：`[B, 3, H, W]`
- 通道顺序：RGB
- 数值范围：`[0, 1]`

#### 标签输入

每张图像在数据集阶段保留完整目标集合，不截断为单一类别或单一目标：

- `gts`：全部目标框集合
- `class_ids`：图像中所有目标的类别索引
- `classes_present`：图像中出现的类别集合
- `multi_hot_labels`：长度为 `num_classes` 的多热标签
- `num_objects`：图像内目标数量

多类别训练中的标签进入方式如下：

1. 数据集解析阶段读取整张图像全部 GT
2. 训练 batch 组织阶段保留多类别、多目标信息
3. 角色分配阶段从同一张图像内的不同 GT 目标中为不同 agent 选取训练目标
4. 分类监督、objectness 监督、奖励计算和评估统计均使用同一套类别映射

#### 状态输入

训练期间除图像与标签外，还存在与策略有关的动态状态输入：

- 当前候选框 `box_norm`
- 当前候选框对应的像素坐标 `box_pix`
- 历史动作序列 `hist_ids`
- 当前角色索引 `role_id`
- 当前目标类别索引 `cls_id`
- 当前图像的多热类别存在向量 `class_presence`
- 其他 agent 的共享消息 `peer_message`

这些变量共同定义了强化学习策略网络在每个时间步的输入状态。

### 3.2 Encoder

编码器不是单纯的图像压缩模块，而是整个检测框架的统一表示构建模块。其输出同时服务于全局状态建模、局部 ROI 建模、智能体协作、策略决策和最终检测输出。

#### 主干结构

当前编码器基于轻量卷积主干提取三层特征：

- 低层特征：保留较多空间细节
- 中层特征：平衡局部结构与语义信息
- 高层特征：提供更强语义表达

这三层特征分别对应：

- 边界与纹理信息
- 区域结构信息
- 类别语义信息

#### 多阶段处理逻辑

编码阶段可分为以下子步骤：

**Stage 1: Backbone Feature Extraction**

- 输入图像经过主干网络
- 在预定义层位点截取 `low / mid / high` 三个尺度特征

**Stage 2: Channel Projection**

- 三个尺度特征通过固定投影映射到统一通道维
- 输出通道维由 `encoder.token_dim` 控制

**Stage 3: Spatial Alignment**

- 多尺度特征被整理到统一空间分辨率
- 目标步长由 `encoder.target_stride` 控制
- 在显存约束开启时，空间尺寸进一步受 `encoder.max_token_count` 约束

**Stage 4: Multi-Scale Fusion**

- 低层、中层、高层特征按权重融合
- 权重由 `low_weight / mid_weight / high_weight` 控制

**Stage 5: Skip and Detail Enhancement**

- `skip_connections` 控制浅层与中层特征的残差式注入
- `detail_enhance` 通过高频分量增强边界和纹理信息

**Stage 6: Continuous Latent Formation**

- 得到统一连续表示 `fused feature map`
- 该表示已经不是单一中间特征图，而是整条链路共享的核心状态载体

**Stage 7: Quantized Token Construction**

- 若量化开关开启，则连续表示进入 RVQ 模块
- 得到量化后的 `token grid` 与离散索引 `idx_levels`
- 全局 pooled 向量由量化 token 进一步汇聚得到

#### 编码器的功能定位

编码器在本框架中的职责包括：

- 构造整图共享 latent
- 为 ROI 提供局部可裁剪表示
- 为多智能体提供统一状态空间
- 为消息传递提供共同语义基底
- 为分类、回归和 objectness 头提供稳定输入

因此，编码器并不是仅用于“前处理压缩”的模块，而是覆盖了：

- 输入表征
- 状态构建
- 协作共享
- 策略决策
- 检测输出

### 3.3 Shared Representation / Token / Latent

编码后的表示以三种互相关联的形式存在：

#### 1. Shared Token Grid

- 形状为二维空间 token 网格
- 保留区域级空间结构
- 用于局部候选框上的 ROI 聚合
- 被多个 agent 共享复用

#### 2. Global Pooled State

- 从整张图的 token grid 中汇聚得到
- 表示全局语义上下文
- 供 `global_context` 与 `policy_fusion` 等角色使用

#### 3. Quantized Code Indices

- 来自 RVQ 的离散索引层级
- 在替换动作中参与 token 更新
- 将动作空间与共享编码空间直接耦合

共享表示的设计目标如下：

- 避免同一张图像被多个 agent 重复编码
- 避免局部特征、全局特征和通信特征分别维护独立的大型高维表示
- 避免高分辨率阶段通道和 token 数无约束膨胀
- 保留足够的类别语义、边界信息和区域结构信息

### 3.4 Multi-Agent Collaboration

多智能体模块是本框架的核心决策层。智能体数量由 `agents.num_agents` 控制，角色列表由 `agents.agent_roles` 定义。默认配置包含五个角色：

- `global_context`
- `local_region`
- `class_focus`
- `box_refine`
- `policy_fusion`

#### 角色职责

**global_context**

- 接收全局 pooled state
- 强调整图语义、类别存在性和全局一致性
- 对停机判断与类别选择稳定性影响较大

**local_region**

- 侧重局部 ROI 表示
- 优先缩小候选区域
- 对位移动作与快速聚焦更敏感

**class_focus**

- 强化类别区分
- 对多类别竞争关系更敏感
- 在同类相似目标较多的图像中承担类别判别职责

**box_refine**

- 侧重边框微调
- 更关注边界贴合与定位质量

**policy_fusion**

- 汇总全局状态、局部状态与其他角色消息
- 对最终停机和输出整合起主导作用

#### 共享信息类型

多智能体之间共享的信息包括：

- 整图 pooled 特征
- 当前图像多热类别存在向量
- 局部 ROI 特征
- 中间消息向量 `message`
- 候选框状态

共享机制不是简单拼接所有特征，而是采用门控融合：

1. 每个 agent 先计算自身隐状态
2. 消息头输出一个低维 `message`
3. 同图像内其他 agent 的消息按轻量聚合方式形成 `peer_message`
4. 门控模块决定当前角色从共享消息中吸收多少信息

#### 协作机制与检测任务的关系

该协作方式直接服务于检测任务中的三类困难：

- 多目标竞争：多个候选区域需要并行更新
- 多类别干扰：局部区域可能存在相似但不同类别的目标
- 全局与局部脱节：局部特征可能不足以支持可靠停机判断

多角色协作使整图语义、局部边界与类别判别在同一时间步内共同作用于动作选择。

### 3.5 Policy and Decision

策略决策阶段连接共享表示与检测动作空间。

#### 状态建模

每个 agent 在每个时间步的策略输入由以下部分拼接或融合得到：

- ROI 聚合特征 `feat_roi`
- 全局 pooled 特征 `global_feat`
- 历史动作 one-hot 编码 `act_hist`
- 当前目标类别嵌入 `cls_emb`
- 当前角色嵌入 `role_emb`
- 当前候选框位置编码 `box_pe`
- 图像级多热类别存在向量 `class_presence`
- 来自其他 agent 的 `peer_message`

该状态表示兼具：

- 空间信息
- 类别信息
- 动作历史
- 角色身份
- 多智能体上下文

#### 策略输出

策略网络输出以下结果：

- `q_all`：全部动作的 Q 值
- `reg_k`：替换动作对应的候选框回归参数
- `cls_logits`：分类输出
- `obj_logit`：目标性输出
- `message`：发送给其他 agent 的中间消息

动作空间由三部分组成：

1. `move`：框平移动作
2. `replace`：基于 RVQ token 的替换动作
3. `stop`：停止当前 agent 的搜索并触发输出判断

#### 状态更新

每个时间步结束后，系统更新：

- 当前候选框位置
- 历史动作缓存
- token grid 中的局部编码
- agent 消息缓存
- agent 是否继续存活

该循环构成单图像内部的 rollout 过程。

#### 奖励信号

奖励信号在训练中承担策略学习监督。当前奖励由多个子项组成：

- 定位改进奖励
- 分类提升奖励
- objectness 提升奖励
- 协作一致性奖励
- 检测成功奖励
- 误检惩罚
- 漏检惩罚
- 动作冗余与无效动作惩罚

多类别训练下，策略网络显式感知类别信息：

- `cls_id` 进入类别嵌入
- `class_presence` 进入图像级类别上下文
- 分类头直接输出 `num_classes` 维结果
- reward 中包含类别概率增益与类别 margin 项

### 3.6 Detection Head

检测头位于策略网络顶部，对当前 agent 状态执行多任务输出。

#### 输入

检测头接收的输入是策略主干隐状态，即融合了：

- ROI 局部表示
- 全局共享表示
- 类别上下文
- 角色上下文
- 消息上下文

#### 输出分支

**Classification Head**

- 输出维度为 `num_classes`
- VOC 默认对应 20 类
- 用于类别预测与类别奖励计算

**Box Regression Head**

- 对应 `reg_k`
- 为替换动作提供候选框修正参数
- 与当前动作选择共同决定框的更新方式

**Objectness Head**

- 输出目标性分数
- 用于补充“该区域是否真实包含目标”的判断
- 在训练奖励和推理阈值判断中共同使用

**Stop Decision**

- 来自 `q_all` 中的停机动作分支
- 决定当前 agent 是否结束搜索并提交检测候选

#### 多类别输出维度

多类别训练中，分类头输出维度严格由 `dataset.class_names` 决定：

- VOC2007/VOC2012 默认：20 维
- 其他数据集：与自定义类别列表长度一致

### 3.7 Output

训练阶段和推理阶段的输出不完全相同。

#### 训练阶段输出

训练阶段主要输出：

- Q 值与动作选择结果
- 分类 logits
- 边框回归结果
- objectness 分数
- 消息向量
- 多项 reward
- 各类损失项

训练日志中会持续记录：

- `loss`
- `q`
- `cls`
- `box`
- `obj`
- `comm`
- `reward`
- `classes_in_batch`
- `mem`

#### 推理阶段输出

推理阶段每个有效候选输出以下信息：

- `class_id`
- `class_name`
- `box`
- `confidence`
- `class_probability`
- `objectness`
- `score`

所有候选在类别内执行 `class-aware NMS` 后形成最终多类别检测结果。

---

## 4. 多类别联合训练机制

本框架的多类别联合训练不是将类别数简单扩展到 20，而是对整条训练链路做统一改造。

### 4.1 数据组织

- 每张图像保留全部 GT
- 标签以多目标、多类别形式进入 batch
- 每个 batch 中同时包含多张图像与多个类别

### 4.2 角色目标分配

同一张图像内，不同角色从不同目标或不同类别分布中选取训练目标：

- 大目标
- 小目标
- 类别覆盖目标
- 中心区域目标
- 用于融合决策的补充目标

这种分配方式避免所有 agent 围绕同一个目标做重复训练。

### 4.3 多类别感知决策

多类别信息通过三条路径进入决策层：

1. 类别嵌入 `cls_id`
2. 图像级类别存在向量 `class_presence`
3. 分类头与 objectness 头联合输出

### 4.4 多类别奖励

奖励不再以“是否找到单一目标”为唯一标准，而是同时考虑：

- 正确类别概率是否提升
- 目标类别相对其他类别的 margin 是否提升
- objectness 是否提升
- 停机时是否达到 IoU、类别与 objectness 的联合阈值

### 4.5 多类别评估

评估阶段按类别分别收集预测和 GT，并计算：

- 每类 AP50
- 全部类别的 `mAP50`

---

## 5. 编码结构的全局优化思想

本框架中的编码结构不再被定义为局部前处理模块，而是整个检测系统的共享信息基础设施。

### 5.1 统一表示复用

同一份共享表示被以下模块复用：

- backbone 后的全局状态构建
- ROI 局部状态提取
- 多智能体消息传递
- 策略输入
- 检测头输入

### 5.2 显存控制策略

显存控制通过结构级约束实现，而不是事后裁剪：

- 控制 token 数量上限 `max_token_count`
- 控制共享通道维 `token_dim`
- 控制统一步长 `target_stride`
- 使用 token 复用而非多分支重复编码
- 使用共享 latent 而非每个 agent 独立高维特征构建

### 5.3 信息完整性与效率平衡

该设计在以下目标之间寻求平衡：

- 多尺度语义表达
- 边界和细节保留
- 多智能体共享一致性
- GPU 显存占用
- 训练阶段吞吐效率

---

## 6. 训练与推理流程概述

### 6.1 训练流程

**Stage 1: 数据集预检查**

- 检查 VOC 目录结构
- 检查 split 文件
- 检查图像与标注可读性

**Stage 2: 样本解析**

- 读取图像尺寸
- 解析全部 GT
- 生成多热类别标签

**Stage 3: Token Table 构建**

- 对训练图像进行一次主编码
- 生成共享 token grid
- 构建量化索引缓存

**Stage 4: Batch Rollout**

- 按图像组织 batch
- 为每张图像分配多个角色 agent
- 根据动作空间执行平移、替换和停机决策

**Stage 5: Replay 与优化**

- 将 transition 写入回放池
- 采样回放池进行 Q 学习、多任务检测学习与通信一致性学习

### 6.2 推理流程

1. 输入单张图像
2. 进行一次主编码
3. 为每个类别和多个角色 agent 生成候选
4. 根据停机动作筛选有效候选
5. 计算分类分数、objectness 与总分
6. 执行 class-aware NMS
7. 输出最终检测结果

---

## 7. 配置与运行入口

### 7.1 配置结构

主配置分组如下：

- `dataset`
- `training`
- `model`
- `encoder`
- `agents`
- `loss`
- `reward`
- `logging`
- `evaluation`

参数说明文档位于：

- [docs/config_readme.md](docs/config_readme.md)

### 7.2 运行入口

训练入口：

```bash
python run_train.py --config configs/train.yaml --run-name voc20_joint --device cuda
```

推理入口：

```bash
python run_infer.py --checkpoint checkpoints/voc20_joint/best.pth --image path/to/test.jpg
```

评估入口：

```bash
python run_eval.py --checkpoint checkpoints/voc20_joint/best.pth --split val
```

### 7.3 训练期监控

训练日志包含以下核心信息：

- epoch / batch
- learning rate
- 总损失与各分项损失
- reward 总值与关键子项
- `classes_in_batch`
- GPU 显存摘要
- 模型参数量
- 估计 FLOPs
- 编码器关键 shape trace

---

## 8. 修改备忘录 / 更新日志

## [2026-04-09] README 架构文档重写

- 重写 README 的模型架构说明部分
- 按 Input → Encoder → Shared Representation → Multi-Agent Collaboration → Policy / Detection Head → Output 的链路系统整理模型结构
- 补充多类别联合训练机制说明
- 补充编码结构全局优化思想说明
- 补充多智能体协作与共享表示机制说明
- 统一 README 表达风格，移除口语化、对话式、AI 助手式表述

## [2026-04-08] 多类别联合训练与全局编码优化

- 将训练流程从单类别模式重构为多类别联合训练，支持 VOC2007 20 类同时训练
- 重构数据集解析、类别映射、分类输出与奖励逻辑，使其适配多类别检测任务
- 优化训练日志与进度条展示，增加多类别训练状态、奖励分项与显存信息输出
- 新增配置文件说明文档，详细解释主要参数的作用与调节方式
- 重构多智能体协作机制，增强角色分工、共享表示与协同决策能力
- 将编码优化从传输层局部方案扩展为面向整个训练链路的全局共享表示结构
- 在降低中间冗余维度与显存占用的同时，尽量保持关键信息完整性
