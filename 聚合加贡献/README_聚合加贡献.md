# 聚合加贡献训练包

## 数据单位

```text
4065 个 subject-sentence EEG 观测
240 个唯一句子
37 名被试
每个句子包含 14–19 个 subject-person 观测
```

训练分组单位是句子，不是 subject-person 行。batch size 是句子组数（`batch_groups = 4`），每组约 17 个被试，因此一次约处理 68 个 subject-sentence 观测。

## 模型内聚合

每个句子组输入句子文本与该句全部 subject-person 的 20D N400 peak EEG。EEG 聚合发生在模型内部：

```text
每个 subject EEG → 64D 表征 h_i
score_i = MLP(h_i)
weight_i = softmax(score_i)
aggregate = Σ weight_i h_i
```

贡献值由同一组注意力权重产生。`aggregate` 只使用聚合向量；`aggregate_contrib` 额外注入贡献偏差和贡献分布统计。

## 模型与参数

```text
执行顺序：先跑 5 个 LoRA 模型，最后跑 BERT/MacBERT。
BERT / MacBERT：冻结 embedding 和前 10 层，微调最后 2 层。
RoBERTa / DistilBERT / GPT2 / Llama / Qwen：LoRA。
融合方式：baseline / linear_embedding / gated_fusion
最大 epochs = 25
早停 = 关闭
```

逐模型学习率：

| 模型 | backbone LR | head LR | weight decay |
|---|---:|---:|---:|
| BERT | 2e-6 | 6e-5 | 0.05 |
| MacBERT | 3e-6 | 6e-5 | 0.05 |
| RoBERTa | 3e-5 | 3e-5 | 0.05 |
| DistilBERTMultilingual | 2e-5 | 2e-5 | 0.05 |
| GPT2 | 5e-6 | 5e-6 | 0.02 |
| Meta-Llama-3.2-1B | 5e-6 | 5e-6 | 0.02 |
| Qwen3-0.6B | 5e-5 | 5e-5 | 0.02 |

LoRA 固定为 r=8、lora_alpha=32、lora_dropout=0、bias=none。

## 交叉验证与阶段

5 折按 `Sentence` 分层分组，seeds = 42、43、44；同一句话的全部 subject-person EEG 只出现在一个 fold。主实验共 420 个阶段，最佳 `model × fusion` 的特征/脑区消融共 450 个阶段，全流程合计 870 个阶段。

## 路径占位符约定

上传版训练包与独立总结包使用完全相同的 `config.py` 占位符定义：

```text
{{DATA_ROOT}}                 输入 Excel 根目录
{{MODEL_ROOT}}                本地模型根目录
{{OUTPUT_ROOT}}               训练结果与自动汇总目录
{{CACHE_ROOT}}                ModelScope / Hugging Face / 临时缓存
{{LR_PROBE_OUTPUT_ROOT}}      学习率探针结果目录
{{DERIVED_DATA_ROOT}}         派生数据脚本输出目录
```

训练端 `train_contrib_stage.py` 写入 `{{OUTPUT_ROOT}}/training/<stage>/best_result.json`；`run_aggregate_suite.py` 和独立总结包都读取同一个 `{{OUTPUT_ROOT}}`。部署时可把占位符替换成真实路径，或设置对应环境变量 `EEG_LLM_DATA_ROOT`、`EEG_LLM_MODEL_ROOT`、`EEG_LLM_OUTPUT_ROOT`、`EEG_LLM_CACHE_ROOT`、`EEG_LLM_LR_PROBE_OUTPUT_ROOT`、`EEG_LLM_DERIVED_DATA_ROOT`。训练端与总结端必须使用同一组配置。

## 运行

```bash
python 聚合加贡献/main.py
```

冒烟模式（仅 BERT、seed42、fold1、1 epoch，跑三种融合和 text_only）：

```bash
python 聚合加贡献/main.py --smoke-one
```

仅生成汇总（不训练）：

```bash
python 聚合加贡献_总结/main.py
```

学习率探针：

```bash
python 聚合加贡献/learning_rate_probe.py
```

学习率探针的 stage 名与正式训练保持同一六段格式，并使用同一个 `{{DATA_ROOT}}`、`{{MODEL_ROOT}}` 和 `{{LR_PROBE_OUTPUT_ROOT}}` 配置调用 `train_contrib_stage.py`。

## 输出

运行完成后，`{{OUTPUT_ROOT}}/` 下生成：

```text
summary/FINAL_REPORT.txt
summary/paired_significance.csv
summary/best5_vs_full_ablation_stats.csv
summary/novelty_wide_summary.xlsx
summary/novelty_metrics_long.csv
summary/summary_results.xlsx
summary/reviewer_7_13_update.md
anova/anova_results.csv
anova/posthoc_results.csv
model_reselection.json
selected_cell.json
```
