# Inference

推理入口为 `run_infer.py`，评估入口为 `run_eval.py`。

- 单图推理会输出可视化结果和 JSON。
- 数据集评估会输出逐样本结果与总体指标。
- 推理会从 checkpoint 中恢复训练时使用的编码器参数，避免编码器与训练阶段不一致。

