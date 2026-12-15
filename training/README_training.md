# Aggregation + Contribution Training Package

## Data Unit

```text
4065 subject-sentence EEG observations
240 unique sentences
37 subjects
14-19 subject-person observations per sentence
```

The training group unit is the sentence, not the subject-person row. `batch_groups = 4` means four sentence groups per batch; each group has about 17 subjects, so a batch contains about 68 subject-sentence observations.

## In-Model Aggregation

Each sentence group receives the sentence text and the 20D N400-peak EEG representation for all subject-person trials in that sentence. EEG aggregation happens inside the model:

```text
subject EEG -> 64D representation h_i
score_i = MLP(h_i)
weight_i = softmax(score_i)
aggregate = sum(weight_i * h_i)
```

Contribution values are derived from the same attention weights. `aggregate` uses only the aggregate vector; `aggregate_contrib` additionally injects contribution deviation and distribution statistics.

## Models and Parameters

```text
Execution order: five LoRA models first, then BERT and MacBERT.
BERT / MacBERT: freeze embeddings and the first 10 layers; fine-tune the last 2 layers.
RoBERTa / DistilBERT / GPT2 / Llama / Qwen: LoRA.
Fusion modes: baseline / linear_embedding / gated_fusion.
Maximum epochs = 25
Early stopping = disabled
```

Per-model learning rates:

| Model | backbone LR | head LR | weight decay |
|---|---:|---:|---:|
| BERT | 2e-6 | 6e-5 | 0.05 |
| MacBERT | 3e-6 | 6e-5 | 0.05 |
| RoBERTa | 3e-5 | 3e-5 | 0.05 |
| DistilBERTMultilingual | 2e-5 | 2e-5 | 0.05 |
| GPT2 | 5e-6 | 5e-6 | 0.02 |
| Meta-Llama-3.2-1B | 5e-6 | 5e-6 | 0.02 |
| Qwen3-0.6B | 5e-5 | 5e-5 | 0.02 |

LoRA settings: `r=8`, `lora_alpha=32`, `lora_dropout=0`, `bias=none`.

## Cross-Validation and Stages

Five stratified folds are grouped by `Sentence`, with seeds 42, 43, and 44. All subject-person EEG rows for a sentence remain in one fold. The main experiment has 420 stages; the best-cell feature/scalp-region ablations add 450 stages, for 870 stages in total.

## Path Placeholder Convention

The training and standalone summary packages share the same `config.py` placeholders:

```text
{{DATA_ROOT}}                  input Excel root
{{MODEL_ROOT}}                 local model root
{{OUTPUT_ROOT}}                training results and automatic summaries
{{CACHE_ROOT}}                 ModelScope / Hugging Face / temporary cache
{{LR_PROBE_OUTPUT_ROOT}}       learning-rate probe results
{{DERIVED_DATA_ROOT}}          derived-data script output
```

`train_contrib_stage.py` writes `{{OUTPUT_ROOT}}/training/<stage>/best_result.json`; `run_aggregate_suite.py` and the summary package read the same `{{OUTPUT_ROOT}}`. For deployment, replace placeholders with real paths or set `EEG_LLM_DATA_ROOT`, `EEG_LLM_MODEL_ROOT`, `EEG_LLM_OUTPUT_ROOT`, `EEG_LLM_CACHE_ROOT`, `EEG_LLM_LR_PROBE_OUTPUT_ROOT`, and `EEG_LLM_DERIVED_DATA_ROOT`. Training and summary must use the same configuration.

## Run

```bash
python training/main.py
```

Smoke test (BERT only, seed=42, fold=1, 1 epoch, three fusion modes plus text_only):

```bash
python training/main.py --smoke-one
```

Summary only (no training):

```bash
python summary/main.py
```

Learning-rate probe:

```bash
python training/learning_rate_probe.py
```

The probe uses the same six-part stage naming format as formal training and calls `train_contrib_stage.py` with the same `{{DATA_ROOT}}`, `{{MODEL_ROOT}}`, and `{{LR_PROBE_OUTPUT_ROOT}}` configuration.

## Outputs

After completion, the following files are generated under `{{OUTPUT_ROOT}}/`:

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
