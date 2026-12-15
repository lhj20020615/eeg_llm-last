# 聚合加贡献结果总结程序

独立 CPU 总结程序，只读取已有 `best_result.json`，不训练模型。

## 运行

```bash
python 聚合加贡献_总结/main.py
```

默认读取与训练包共同定义的占位符输出目录：

```text
{{OUTPUT_ROOT}}
```

也可以通过 `--run-root` 指定其他结果目录，但若要与训练端对应，应使用同一个 `{{OUTPUT_ROOT}}`（或同一个环境变量 `EEG_LLM_OUTPUT_ROOT`）。

## 路径占位符一致性

本包的 `config.py` 与训练包的 `config.py` 完全相同，统一使用以下占位符：

```text
{{DATA_ROOT}}
{{MODEL_ROOT}}
{{OUTPUT_ROOT}}
{{CACHE_ROOT}}
{{LR_PROBE_OUTPUT_ROOT}}
{{DERIVED_DATA_ROOT}}
```

训练端写出的 `{{OUTPUT_ROOT}}/training/<stage>/best_result.json` 与总结端读取的 `{{OUTPUT_ROOT}}` 完全一致。部署时请同时替换训练包和总结包中的占位符，或给两端设置相同的环境变量（尤其是 `EEG_LLM_OUTPUT_ROOT`、`EEG_LLM_DATA_ROOT`）。

## 输入格式

只读取六段式 stage：

```text
model__mode__condition__feature__seed__fold
```

并按 `model + mode + condition + feature + seed + fold` 去重，防止旧版目录重复计入。

## 输出

输出写入结果目录的 `summary/` 与 `anova/`，包括 `FINAL_REPORT.txt`、配对显著性表、消融表、`novelty_wide_summary.xlsx`、`summary_results.xlsx` 与 `最终总结.txt`。
