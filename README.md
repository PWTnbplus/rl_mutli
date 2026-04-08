# RL Object Detection

## 1. 项目简介

这是一个基于 PyTorch 的强化学习目标检测项目。工程当前以 Pascal VOC 风格数据集为输入，通过图像编码器先把图像变成 token grid，再由多智能体 DQN 在图像上不断移动、修正和停止，最终输出目标框。

当前仓库已经从早期实验代码整理为可维护的工程结构，日常使用主要围绕下面三条主线：

1. `run_train.py`：训练入口，负责数据检查、编码器初始化、token table 构建、强化学习训练和 checkpoint 保存。
2. `run_infer.py`：单图推理入口，输入 checkpoint 和图片后输出预测结果图与 JSON。
3. `run_eval.py`：评估入口，按 split 批量推理并汇总评估结果。

最近这版工程重点修复了三类可运行性问题：

- Windows 中文路径下 `cv2.imread()` 读图失败。
- 训练前缺少数据预检查，导致坏样本要到深层阶段才报错。
- CPU / CUDA 路径没有统一收口，导致无 GPU 时仍走 `pin_memory`、AMP 或 accelerator-only 代码。

---

## 2. 项目目录结构

当前重构后的项目目录如下：

```text
融合/
├─ configs/            # YAML 配置文件，包含默认配置、训练/推理配置和 smoke 配置
├─ src/                # 主代码目录，核心包是 src/rl_detection/
├─ scripts/            # Windows / Shell 便捷脚本与数据集检查脚本
├─ logs/               # 训练、推理、评估日志输出目录
├─ checkpoints/        # 训练得到的 best/last checkpoint
├─ outputs/            # 训练、推理、评估产生的结果文件
├─ data/               # 数据集目录，包含 raw、processed、splits
├─ docs/               # 说明文档，补充框架、训练、推理流程
├─ legacy/             # 历史代码快照和旧实验入口
├─ experiments/        # 尚未纳入主流程的实验脚本或草稿
├─ tools/              # 数据准备与辅助工具
├─ tests/              # 基础可导入性 / 连通性测试
├─ run_train.py        # 训练入口
├─ run_infer.py        # 推理入口
├─ run_eval.py         # 评估入口
├─ README.md           # 当前说明文档
└─ requirements.txt    # Python 依赖列表
```

`src/rl_detection/` 下面的主要模块说明：

- `agents/`：环境操作和框移动相关逻辑。
- `datasets/`：VOC 数据集读取、split 解析、预检查、图像解码探测。
- `encoders/`：图像编码器和 token table 构建。
- `inference/`：单图推理和数据集评估。
- `models/`：多智能体 DQN 网络定义。
- `trainers/`：训练循环、经验回放、目标网络更新、日志和 checkpoint。
- `utils/`：运行时设备管理、I/O、NMS、回放缓冲等公共工具。

---

## 3. 环境配置（Windows）

下面的命令按 Windows + Conda 环境准备方式编写，可以直接复制执行。

### 3.1 创建 conda 环境

```bat
conda create -n rl_det python=3.10 -y
conda activate rl_det
python -m pip install --upgrade pip
```

### 3.2 安装依赖

默认安装方式：

```bat
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

如果你明确要使用 CUDA 训练，建议先按照 PyTorch 官方页面为你的 CUDA 版本安装匹配的 `torch` / `torchvision`，再补装仓库依赖：

```bat
python -m pip install -r requirements.txt
```

说明：

- 本仓库已经支持 CPU 和 CUDA 两种运行方式。
- 即使你把配置写成 `--device cuda`，只要当前机器没有可用 GPU，训练也会自动回退到 `cpu`，不会再因为 `pin_memory`、AMP 或 accelerator-only 路径直接崩溃。

### 3.3 检查 PyTorch 和设备状态

```bat
python -c "import torch; print('torch:', torch.__version__); print('cuda_available:', torch.cuda.is_available()); print('device_count:', torch.cuda.device_count())"
```

如果输出 `cuda_available: False`，说明当前会走 CPU 路径。现在这是受支持的，不需要额外改代码。

### 3.4 基础自检

安装完成后，建议先做一轮轻量自检：

```bat
python -m pytest tests/test_imports.py
python -m compileall src run_train.py run_infer.py run_eval.py scripts/check_dataset.py
python run_train.py --help
python run_infer.py --help
python run_eval.py --help
```

如果你只想快速验证训练主链是否可跑，可以使用仓库自带的 smoke 配置：

```bat
python run_train.py --config configs\smoke.yaml --run-name smoke_cpu --device cpu
```

---

## 4. 数据集准备

项目当前按 VOC 风格目录读取数据，默认根目录是：

```text
data/raw/VOCdevkit/VOC2012
```

标准目录结构应当是：

```text
data/
└─ raw/
   └─ VOCdevkit/
      └─ VOC2012/
         ├─ JPEGImages/
         ├─ Annotations/
         └─ ImageSets/
            └─ Main/
               ├─ trainval.txt
               ├─ train.txt
               └─ val.txt
```

本工程默认还会读取自定义 split：

- `data/splits/train_available.txt`
- `data/splits/val_available.txt`

如果你想使用仓库外的数据目录，也可以显式指定：

```bat
python run_train.py --data-root D:\datasets\VOCdevkit\VOC2012
```

---

## 5. 数据集检查

训练前强烈建议先跑数据集检查脚本：

```bat
python scripts\check_dataset.py --data-root data\raw\VOCdevkit\VOC2012
```

这个脚本会检查：

- `JPEGImages/` 是否存在。
- `Annotations/` 是否存在。
- `ImageSets/Main/` 是否存在。
- split 文件是否存在。
- split 中的样本 id 数量和预览。
- split 中的图片和 XML 是否能在当前数据目录下找到。
- 随机抽样图片是否能成功解码。

如果你看到 `2007_*.jpg` 出现在 `VOC2012` 目录里，不要立刻判断为版本混用。Pascal VOC 2012 trainval 本身就可能包含这些 id。只有当 split 里的 id 在 `JPEGImages/` 或 `Annotations/` 下实际缺失时，才应该怀疑版本错配。

---

## 6. 配置说明

常用配置文件位于 `configs/`：

- `default.yaml`：全局默认配置。
- `train.yaml`：训练配置覆盖。
- `infer.yaml`：推理配置覆盖。
- `rl.yaml`：强化学习相关配置。
- `smoke.yaml`：轻量 smoke 配置，适合验证训练链路。

最常用的运行时参数有：

- `--config`：追加一个或多个 YAML 配置文件。
- `--data-root`：指定 VOC 根目录。
- `--split-dir`：指定 split 文本目录。
- `--run-name`：指定本次运行名称。
- `--device`：指定 `cpu`、`cuda` 或 `cuda:0`。

示例：

```bat
python run_train.py --config configs\smoke.yaml --run-name exp_cpu --device cpu
```

### 6.1 奖励函数说明

当前版本的奖励函数已经从“单一增量 reward”重构为面向目标检测的分项加权形式。训练时每一步的总奖励由下面几部分构成：

```text
reward_total =
  reward_localization
+ reward_classification
+ reward_detection
- penalty_false_positive
- penalty_miss
- penalty_action
```

其中每一项的含义如下：

- `reward_localization`
  - 由 `IoU` 增量、`DIoU` 增量和检测质量改善项组成。
  - 目标是让框不仅“碰到目标”，还要持续向更高质量框收敛。
- `reward_classification`
  - 包含目标类别概率提升项和分类是否更正确的项。
  - 避免策略只会找框，不关注类别一致性。
- `reward_detection`
  - 当 agent 在 stop 动作上同时满足 `IoU` 阈值、类别概率阈值和分类正确时，给出明确正奖励。
  - 这是最终“正确检测”的直接激励。
- `penalty_false_positive`
  - agent 提前 stop，但框质量或分类不够好时，给负奖励。
  - 用来压制误检和低质量终止。
- `penalty_miss`
  - 到达 episode 末尾仍未有效停止时，对漏检进行惩罚。
- `penalty_action`
  - 由步长惩罚、重复动作惩罚、无效动作惩罚、来回震荡惩罚和边界惩罚组成。
  - 目的是让策略更高效、更平滑，而不是无意义乱试。

当前 reward 相关可调配置主要包括：

- `reward.localization_iou_weight`
- `reward.localization_diou_weight`
- `reward.localization_quality_weight`
- `reward.classification_gain_weight`
- `reward.classification_correct_weight`
- `reward.detection_success_reward`
- `reward.detection_quality_bonus_weight`
- `reward.false_positive_penalty`
- `reward.miss_penalty`
- `reward.action_step_penalty`
- `reward.action_repeat_penalty`
- `reward.action_idle_penalty`
- `reward.action_oscillation_penalty`
- `reward.boundary_penalty`
- `reward.normalize_terms`
- `reward.normalization_scale`

训练日志和 `train_log.json` 中现在会记录这些 reward 分项的 epoch 级曲线：

- `avg_reward`
- `reward_localization`
- `reward_classification`
- `reward_detection`
- `reward_fp_penalty`
- `reward_miss_penalty`
- `reward_action_penalty`
- `reward_iou_term`
- `reward_diou_term`
- `reward_quality_term`
- `reward_cls_gain_term`
- `reward_cls_correct_term`
- `reward_step_penalty`
- `reward_repeat_penalty`
- `reward_idle_penalty`
- `reward_oscillation_penalty`
- `reward_boundary_penalty`
- `repeat_rate`
- `idle_rate`
- `oscillation_rate`
- `boundary_rate`
- `stop_success_rate`
- `mean_quality`

### 6.2 编码器结构说明

当前编码器已经从“单尺度末端 feature + 直接 RVQ”改成了更强调信息保留的多尺度结构，核心思路如下：

1. 从 `MobileNetV3-Small` 中同时保留三层特征：
   - 低层：约 `20x20`
   - 中层：约 `10x10`
   - 高层：约 `5x5`
2. 用固定投影把三层特征映射到统一 `code_dim`。
3. 使用多尺度融合，而不是只看最高层语义特征。
4. 加入 skip 融合，让浅层局部细节能直接传到最终 token grid。
5. 加入 detail enhancement，通过高通残差信号强化边界和纹理信息。
6. 在 RVQ 量化前，先得到一个更完整的连续特征图，再做离散化。
7. RVQ codebook 不再依赖纯随机初始化，而是先用真实图像特征做 bootstrap 初始化，减少量化塌缩。

相对旧版，这样做的收益主要是：

- 早期不再只依赖高层 `5x5` 特征，空间压缩更温和。
- 小目标和边界信息不再在编码器前半段就被完全抹掉。
- 中层和低层纹理信息可以通过 skip 和 detail 分支保留下来。
- 量化前的连续表示更完整，codebook 初始化也更贴近真实数据分布。

当前编码器相关可调配置包括：

- `model.code_dim`
- `model.token_stride`
- `model.encoder_low_stage`
- `model.encoder_mid_stage`
- `model.encoder_high_stage`
- `model.encoder_low_channels`
- `model.encoder_mid_channels`
- `model.encoder_high_channels`
- `model.encoder_multiscale_fusion`
- `model.encoder_skip_connections`
- `model.encoder_detail_enhance`
- `model.encoder_downsample_strategy`
- `model.encoder_low_weight`
- `model.encoder_mid_weight`
- `model.encoder_high_weight`
- `model.encoder_skip_weight`
- `model.encoder_detail_weight`
- `model.encoder_low_detail_weight`
- `model.encoder_mid_detail_weight`
- `model.rvq_levels`
- `model.rvq_m`
- `model.rvq_topk`
- `model.codebook_bootstrap_images`
- `model.codebook_bootstrap_tokens`

编码阶段日志现在会输出：

- 低层 / 中层 / 高层特征 shape
- 投影后 shape
- 融合后 token grid shape
- 量化后 shape
- pooled feature shape

### 6.3 最小验证流程

如果你刚修改了 reward 或 encoder，建议至少先跑一轮 smoke 训练确认主链路正常：

```bat
python run_train.py --config configs\smoke.yaml --run-name smoke_reward_encoder --device cpu
```

建议重点检查：

- `logs/smoke_reward_encoder/train.log`
  - 是否出现 `encoder shape trace`
  - 是否出现 `reward_loc`、`reward_cls`、`reward_det`、`reward_pen`
  - epoch 结束时是否出现 `step_pen`、`repeat_pen`、`idle_pen`、`osc_pen`、`boundary_pen`
- `logs/smoke_reward_encoder/train_log.json`
  - 是否包含 `reward_localization`
  - 是否包含 `reward_classification`
  - 是否包含 `reward_detection`
  - 是否包含 `reward_step_penalty`
  - 是否包含 `reward_repeat_penalty`
  - 是否包含 `reward_idle_penalty`
  - 是否包含 `reward_oscillation_penalty`
  - 是否包含 `reward_boundary_penalty`

如果你要做最小 reward 对比实验，可以先固定同一个 `smoke.yaml`，只改 reward 权重，然后比较：

- `avg_reward`
- `reward_localization`
- `reward_detection`
- `reward_action_penalty`
- `repeat_rate`
- `idle_rate`
- `stop_success_rate`

如果你要做编码器侧验证，可以重点看：

- `encoder shape trace` 里的 low / mid / high feature shape
- `fused_shape` 是否比旧版单尺度末端特征保留了更高空间分辨率
- `quantized_shape` 和 `pooled_shape` 是否与 `model.code_dim`、`model.token_stride` 一致

---

## 7. 训练

默认训练方式：

```bat
python run_train.py --data-root data\raw\VOCdevkit\VOC2012 --run-name train_baseline
```

显式使用 CPU：

```bat
python run_train.py --data-root data\raw\VOCdevkit\VOC2012 --run-name train_cpu --device cpu
```

显式请求 CUDA：

```bat
python run_train.py --data-root data\raw\VOCdevkit\VOC2012 --run-name train_gpu --device cuda
```

当前训练入口的设备策略是：

1. 优先读取配置里的 `run.device` 或命令行 `--device`。
2. 如果请求的是 `cuda`，但 `torch.cuda.is_available()` 为 `False`，会自动回退到 `cpu`。
3. 只有 `device.type == "cuda"` 时，才会启用：
   - `pin_memory`
   - AMP
   - CUDA 相关加速路径

训练输出位置：

- 日志：`logs/<run-name>/`
- checkpoint：`checkpoints/<run-name>/`
- 训练摘要：`outputs/train_runs/<run-name>/`

---

## 8. 推理

单图推理示例：

```bat
python run_infer.py --checkpoint checkpoints\train_baseline\best.pth --image path\to\test.jpg
```

如果要显式指定设备：

```bat
python run_infer.py --checkpoint checkpoints\train_baseline\best.pth --image path\to\test.jpg --device cpu
```

推理输出通常位于：

- `outputs/infer_results/<run-name>/xxx.pred.jpg`
- `outputs/infer_results/<run-name>/xxx.pred.json`

---

## 9. 评估

评估示例：

```bat
python run_eval.py --checkpoint checkpoints\train_baseline\best.pth --data-root data\raw\VOCdevkit\VOC2012 --split val
```

评估输出通常位于：

- `outputs/eval_results/<run-name>/<split>/summary.json`
- `outputs/eval_results/<run-name>/<split>/per_image.json`

---

## 10. 日志与输出

训练阶段最常看的两个日志文件：

- `logs/<run-name>/train.log`
- `logs/<run-name>/train.error.log`

当前日志系统已经增强到会记录：

- 当前 `data_root`
- 当前 split 文件路径
- `requested_device`
- `device`
- `use_cuda`
- `use_amp`
- `pin_memory`
- token table build 阶段的样本数
- 图像读取失败时的 `path`、`repr(path)`、文件是否存在、文件大小和抛出位置

---

## 11. 常见问题排查

### 11.1 Windows 中文路径读图失败

项目已经把 token table 阶段的图像读取从 `cv2.imread(path)` 改成了更稳妥的方式：

```python
data = np.fromfile(path, dtype=np.uint8)
image = cv2.imdecode(data, cv2.IMREAD_COLOR)
```

这可以绕开 OpenCV 在 Windows 中文路径下直接返回空图的问题。

### 11.2 训练前就做数据预检查

`run_train.py` 在训练前会先做预检查：

- 数据目录是否存在
- split 文件是否存在
- 是否至少有可用样本和 GT
- 若干张样本是否能成功解码

如果这些检查失败，训练会在入口处明确报错，而不是拖到深层 `token table build` 才报 OpenCV assertion。

### 11.3 CPU / CUDA 兼容

当前工程已经统一了设备管理：

- 如果请求 `cuda` 但机器无 GPU，会自动回退到 `cpu`
- CPU 模式下自动关闭 `pin_memory`
- CPU 模式下自动关闭 AMP
- 代码中不再默认假定 accelerator 一定存在

因此下面这些旧问题应该已经被修复：

- `pin_memory argument is set as true but no accelerator is found`
- `torch.cuda.amp.autocast(args...) is deprecated`
- `Cannot access accelerator device when none is available`

### 11.4 先跑哪个脚本定位问题

推荐排查顺序：

1. 先看 `logs/<run-name>/train.error.log`
2. 再看 `logs/<run-name>/train.log`
3. 跑 `python scripts\check_dataset.py --data-root ...`
4. 再决定是修数据、修 split，还是修训练配置

---

## 12. 修改备忘录 / 更新日志

### 2026-04-07

本次更新把 README 作为正式交付物一起补全，并同步记录最近的工程修复内容。

#### 代码层修复

- 修复了 Windows 中文路径下 OpenCV 直接读图失败的问题，改为 `numpy.fromfile + cv2.imdecode`。
- 在数据集读取、训练预检查和 token table build 阶段补充了更完整的图像路径诊断日志。
- 为 token table build 增加了坏样本跳过和更清晰的失败提示。
- 新增 `scripts/check_dataset.py`，用于在训练前检查 VOC 目录结构、split 和图像解码状态。
- 统一了 CPU / CUDA 运行时设备管理：
  - 若请求 `cuda` 但无可用 GPU，则自动回退到 `cpu`
  - 仅在 CUDA 模式下启用 `pin_memory`
  - 仅在 CUDA 模式下启用 AMP
  - 将 AMP 接口升级为 `torch.amp.autocast(...)`
- 修复了 CPU smoke 训练路径上的半精度兼容问题。

#### 文档层修复

- 重写并补全了根目录 `README.md`。
- 增加了项目简介、目录结构、Windows 环境配置、数据集准备、训练 / 推理 / 评估说明。
- 增加了日志与排错说明。
- 增加了本“修改备忘录 / 更新日志”章节，方便后续继续维护。

### [2026-04-07] 奖励函数与编码结构重构

- 重构奖励函数，引入检测正确性、IoU / DIoU 定位质量、分类一致性、误检惩罚、漏检惩罚与动作效率惩罚。
- 增加 reward 各子项日志，便于分析训练信号来源，而不是只看总 reward。
- 将编码器从单尺度末端压缩改为多尺度融合结构，保留低层、中层和高层特征。
- 在编码主干中加入更强的 skip / residual 融合和 detail enhancement，减轻压缩造成的信息断裂。
- 将 RVQ codebook 初始化改为真实特征 bootstrap，减少随机量化带来的表征塌缩。
- 同步扩展 YAML 配置，使 reward 权重、量化规模和编码器融合参数都可调。

---

## 13. 快速开始

如果你只想最快把工程跑起来，按下面顺序执行即可：

```bat
conda create -n rl_det python=3.10 -y
conda activate rl_det
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\check_dataset.py --data-root data\raw\VOCdevkit\VOC2012
python run_train.py --config configs\smoke.yaml --run-name smoke_cpu --device cpu
```

如果 smoke 训练能跑通，再换成正式训练配置即可。
