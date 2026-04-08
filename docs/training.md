# Training

训练入口为 `run_train.py`。

训练流程：

1. 读取配置并解析数据集。
2. 使用 PeRVQ 编码器为训练样本构建 token grid。
3. 运行多智能体 DQN 训练循环。
4. 将日志、配置快照和 checkpoint 分别写入固定目录。

