# Framework

当前仓库围绕多智能体强化学习检测主线组织：

1. `datasets/voc.py` 负责 VOC 标注读取与样本组织。
2. `encoders/pervq.py` 负责图像编码、RVQ token 表构建。
3. `models/dqn.py` 实现多智能体 DQN 头。
4. `agents/env.py` 提供框移动、ROI 聚合、token 替换等环境操作。
5. `trainers/multi_agent.py` 负责训练与 checkpoint 管理。
6. `inference/` 提供推理和评估入口。

