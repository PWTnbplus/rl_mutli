# Data Layout

本项目默认读取 VOC 风格数据目录。

- `raw/`：原始数据集，不建议纳入 Git
- `processed/`：预处理缓存
- `splits/`：额外划分文件

建议将实际数据放在 `data/raw/` 外部目录，并通过 `--data-root` 传入绝对路径。

