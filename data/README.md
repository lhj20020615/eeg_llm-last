# 数据目录

本目录包含主实验的两个输入文件：

```text
train_region200_subject.xlsx
VAL_region200_subject.xlsx
```

两表合计 4065 行（3243 + 822），每行是一名被试对一个句子的一个有效 EEG 观测；`Score=1/2/3` 对应 LNM/MNM/HNM，A 类异常/字面填充句不进入三分类训练。每表包含 200 个 ERP 特征列，主实验从中选取 20 维 N400 peak（4 个 50 ms 时间 bin × 5 个脑区）。

上传版代码不写死本目录路径。训练端与总结端通过 `config.py` 的 `{{DATA_ROOT}}` 占位符或环境变量 `EEG_LLM_DATA_ROOT` 定位数据根目录，再读取 `train_region200_subject.xlsx` 和 `VAL_region200_subject.xlsx`。部署时可将 `{{DATA_ROOT}}` 替换为本目录的真实路径，或设置：

```bash
export EEG_LLM_DATA_ROOT=/path/to/your/data
```
