# 聚合加贡献结果总结程序

独立 CPU 总结程序，只读取已有 `best_result.json`，不训练模型。

## 运行

```bash
python 聚合加贡献_总结/main.py
```

默认读取与训练包共同定义的输出目录：

```text
outputs/aggregate_contrib_runs
```

也可以指定其他结果目录：

```bash
python 聚合加贡献_总结/main.py --run-root outputs/aggregate_contrib_runs
```

## 路径一致性

本包的 `config.py` 与训练包的 `config.py` 使用同一套仓库相对路径规则：

```text
data/
outputs/aggregate_contrib_runs/
.cache/
```

因此，训练端默认写出的 `best_result.json` 与总结端默认读取的位置一致。若设置环境变量 `EEG_LLM_OUTPUT_ROOT`，训练端和总结端必须使用同一个值。

## 输入格式

只读取六段式 stage：

```text
model__mode__condition__feature__seed__fold
```

并按 `model + mode + condition + feature + seed + fold` 去重，防止旧版目录重复计入。

## 输出

输出写入结果目录的 `summary/` 与 `anova/`，包括 `FINAL_REPORT.txt`、配对显著性表、消融表、`novelty_wide_summary.xlsx`、`summary_results.xlsx` 与 `最终总结.txt`。
