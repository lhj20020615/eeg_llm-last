# eeg_llm-last

Code for the EEG-only in-model aggregation and contribution-injection experiment.

- `training/`: formal training, learning-rate probe, and summary entry points.
- `summary/`: standalone CPU result summarization and Q7-Q13 supplementary analyses.
- `data/`: the two input Excel files used by the main experiment.
- `docs/`: full five-fold x three-seed experiment results report.
- `models/`: local model placement instructions (model weights are not uploaded).

The experiment contains **37 subjects, 240 unique sentences (80 LNM / 80 MNM / 80 HNM), and 4065 subject-sentence observations**. The training and validation unit is the sentence, not an individual trial row. All subject EEG trials for a sentence are aggregated inside the model.

## Directory Layout

```text
eeg_llm-last/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── train_region200_subject.xlsx
│   └── VAL_region200_subject.xlsx
├── docs/
│   └── aggregate_contrib_5fold_3seed_results_report.txt
├── models/
│   └── README.md
├── outputs/
│   └── .gitkeep
├── training/
│   ├── main.py
│   ├── config.py
│   ├── run_aggregate_suite.py
│   ├── train_contrib_stage.py
│   ├── models.py
│   ├── gpu_utils.py
│   ├── learning_rate_probe.py
│   ├── novelty_wide_summary.py
│   ├── run_region_anova.py
│   ├── summary_results.py
│   ├── build_sentence_person_contrib_dataset.py
│   ├── model_manifest.json
│   ├── requirements.txt
│   └── README_training.md
└── summary/
    ├── main.py
    ├── config.py
    ├── run_aggregate_suite.py
    ├── novelty_wide_summary.py
    ├── run_region_anova.py
    ├── summary_results.py
    ├── requirements.txt
    └── README.md
```

## Experiment Workflow

1. Read and vertically concatenate the training and validation tables; retain only the 240 metaphor-sentence observations with `Score` in 1/2/3.
2. Group by `Sentence`; each sentence contains 14-19 subjects (mean 16.94) with 20D N400-peak EEG features.
3. For each fold, feed the sentence text and all subject-sentence EEG trials into the model, then perform masked attention aggregation inside the model.
4. `aggregate` uses the attention-aggregated vector. `aggregate_contrib` additionally injects contribution deviation and distribution statistics derived from the same attention weights.
5. Compare `aggregate_contrib` against `text_only` under `baseline`, `linear_embedding`, and `gated_fusion`.
6. Run five-fold `StratifiedKFold` grouped by `Sentence` with seeds 42/43/44 (15 fold-seed runs), then select the best `model x fusion` by mean validation ACC.
7. Run `aggregate` and 29 feature/scalp-region ablation strategies only for the best cell.
8. Compute paired significance tests, per-novelty metrics, ANOVA, and post-hoc summaries.

### Models and Fine-Tuning Strategy

| Model | Tuning strategy | backbone LR | head LR | weight decay | Text pooling |
|---|---|---:|---:|---:|---|
| BERT | Last two layers partially fine-tuned | 2e-6 | 6e-5 | 0.05 | first_token |
| MacBERT | Last two layers partially fine-tuned | 3e-6 | 6e-5 | 0.05 | first_token |
| RoBERTa | LoRA | 3e-5 | 3e-5 | 0.05 | first_token |
| DistilBERTMultilingual | LoRA | 2e-5 | 2e-5 | 0.05 | first_token |
| GPT2 | LoRA | 5e-6 | 5e-6 | 0.02 | last_token |
| Meta-Llama-3.2-1B | LoRA | 5e-6 | 5e-6 | 0.02 | last_token |
| Qwen3-0.6B | LoRA | 5e-5 | 5e-5 | 0.02 | last_token |

Fixed settings: LoRA `r=8, lora_alpha=32, lora_dropout=0, bias=none`; AdamW; CrossEntropyLoss; `batch_groups=4` (about 68 subject-sentence observations per batch); gradient accumulation = 1; maximum 25 epochs; early stopping disabled; gradient clipping 1.0.

## Path Placeholders and Call Consistency

The uploaded code does not hard-code any local or server absolute path. `training/config.py` and `summary/config.py` are identical and define the following placeholders:

| Placeholder | Override environment variable | Purpose |
|---|---|---|
| `{{DATA_ROOT}}` | `EEG_LLM_DATA_ROOT` | Input Excel directory |
| `{{MODEL_ROOT}}` | `EEG_LLM_MODEL_ROOT` | Local model root |
| `{{OUTPUT_ROOT}}` | `EEG_LLM_OUTPUT_ROOT` | Shared training-output and summary-input directory |
| `{{CACHE_ROOT}}` | `EEG_LLM_CACHE_ROOT` | ModelScope / Hugging Face / temporary cache |
| `{{LR_PROBE_OUTPUT_ROOT}}` | `EEG_LLM_LR_PROBE_OUTPUT_ROOT` | Learning-rate probe output directory |
| `{{DERIVED_DATA_ROOT}}` | `EEG_LLM_DERIVED_DATA_ROOT` | Derived-data script output directory |

Choose either deployment option:

1. Replace the same placeholder with the same real path in both `config.py` files.
2. Or leave the files unchanged and set the environment variables listed above.

### Upstream/Downstream Path Mapping

- Input data: `TRAIN_REGION200 = {{DATA_ROOT}}/train_region200_subject.xlsx` and `VAL_REGION200 = {{DATA_ROOT}}/VAL_region200_subject.xlsx`.
- Training writes: `{{OUTPUT_ROOT}}/training/<stage>/best_result.json`.
- `run_aggregate_suite.py` reads the same `{{OUTPUT_ROOT}}/training/`.
- The standalone summary entry points (`summary/main.py`, `novelty_wide_summary.py`, `summary_results.py`) read the same `{{OUTPUT_ROOT}}`.
- The learning-rate probe uses the same `{{DATA_ROOT}}` and `{{MODEL_ROOT}}`, writes to `{{LR_PROBE_OUTPUT_ROOT}}`, and reads the same six-part stage directory generated by training.
- The derived-data script uses the same `{{DATA_ROOT}}` and writes to `{{DERIVED_DATA_ROOT}}`.

As long as training and summary use the same placeholders or environment variables, the producer output path and consumer input path always match.

## Installation

Python 3.10 or newer is recommended:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The main training script refuses to silently fall back to CPU; it exits with an error if CUDA initialization fails. Confirm that `torch.cuda.is_available()` is `True` before training.

## Data and Model Placement

The two input files bundled with this repository are:

```text
data/train_region200_subject.xlsx
data/VAL_region200_subject.xlsx
```

The training file has 3243 rows and the validation file has 822 rows (4065 total). Both contain 200 ERP feature columns. `Condition` is one of LNM/MNM/HNM, `Score` is 1/2/3, and class-A anomalous/literal fillers are excluded from three-way classification.

At runtime, set `{{DATA_ROOT}}` to the actual data directory or set:

```bash
export EEG_LLM_DATA_ROOT=/path/to/your/data
```

Model weights are not stored in Git because of their size. The model root is controlled by `{{MODEL_ROOT}}`. Choose one of the following:

1. Place models under `{{MODEL_ROOT}}` using these directory names:
   - `bert-base-chinese`
   - `chinese-macbert-base`
   - `chinese-roberta-wwm-ext` (or `chinese-roberta-wwm-ext-large`)
   - `distilbert-base-multilingual-cased`
   - `gpt2`
   - `Llama-3.2-1B-Instruct` (or `Llama-3___2-1B-Instruct`)
   - `Qwen3-0.6B`
2. Let `models.py` download them automatically from ModelScope into `{{CACHE_ROOT}}/modelscope/`.
3. Set `EEG_LLM_MODEL_ROOT` to an existing model root.

## Running the Code

Before running, configure `{{DATA_ROOT}}`, `{{MODEL_ROOT}}`, `{{OUTPUT_ROOT}}`, `{{CACHE_ROOT}}`, and the other required placeholders, or set their environment variables.

### Formal Training

```bash
python training/main.py
```

Results are written under `{{OUTPUT_ROOT}}/`. After training, `run_region_anova.py`, `novelty_wide_summary.py`, `summary_results.py`, and final report generation run automatically.

### Smoke Test

```bash
python training/main.py --smoke-one
```

Runs only BERT with seed=42, fold=1, 1 epoch, covering `baseline`, `linear_embedding`, `gated_fusion`, and `text_only`.

### Summary Only (Read-Only CPU)

```bash
python summary/main.py
```

The summary program reads the same `{{OUTPUT_ROOT}}` by default. Use `--run-root` to point to another result directory.

### Learning-Rate Probe

```bash
python training/learning_rate_probe.py
```

By default, each model runs seed=42, fold=1, 25 epochs, and `aggregate_contrib + gated_fusion`, writing to `{{LR_PROBE_OUTPUT_ROOT}}/<timestamp>/`.

### Optional: Rebuild the Sentence-Person Aggregation/Contribution Table

```bash
python training/build_sentence_person_contrib_dataset.py
```

The output is written to `{{DERIVED_DATA_ROOT}}/` and does not overwrite the main training inputs. The main training pipeline aggregates inside the model and does not depend on this derived table.

## Evaluation Protocol

- Each sentence produces one sentence-level prediction; all subject-person logits for the sentence are averaged first.
- Primary metrics: sentence-level `ACC`, `Macro F1`, and `Weighted F1`.
- Per-novelty metrics: Precision, Recall, F1, Support, and one-vs-rest Accuracy for LNM/MNM/HNM.
- Main paired comparison: `aggregate_contrib - text_only` across n=15 fold-seed pairs per cell.
- Ablation comparisons: best `model x fusion` only, relative to the main 20D feature set.
- `docs/aggregate_contrib_5fold_3seed_results_report.txt` contains all 200-dimensional ANOVA results, all 600 post-hoc tests, and full per-novelty tables.

---

# Experimental Result Tables

## Data and Label Confidence

| Item | Value |
|---|---:|
| Unique metaphor sentences | 240 (80 LNM / 80 MNM / 80 HNM) |
| Valid subjects | 37 |
| Subject-sentence observations | 4065 |
| Valid subjects per sentence | 14-19 (mean 16.94) |
| Class-A anomalous/literal fillers | 120 (excluded from three-way classification) |
| Manual norming score mean (LNM/MNM/HNM) | 5.6757 +/- 0.2411 / 5.0854 +/- 0.2641 / 4.1497 +/- 0.4564 |
| Three-level ANOVA | F(2, 209) = 381.4618, p = 1.77 x 10^-70, eta^2 = 0.7850 |
| Kruskal-Wallis | H = 184.3304, p = 9.40 x 10^-41 |
| Five-fold CV three-way classification (Decision Tree) | 97.63% +/- 2.61% |
| Five-fold CV three-way classification (Logistic Regression) | 94.31% +/- 3.24% |

> Manual norming scores cover 212 matched sentences; the current main data tables store only final three-level labels and do not store continuous scores or cutoff thresholds.

## 4.1 Model x Condition x Fusion: Validation Overall Metrics

| Model | Condition/Fusion | n | Val ACC | SD | Train ACC | Gap | MacroF1 | WeightF1 | Median Epoch |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BERT | text_only | 15 | 47.36% | 5.37% | 62.08% | -14.72% | 0.4643 | 0.4643 | 14.0 |
| BERT | aggregate_contrib:baseline | 15 | 50.28% | 4.72% | 79.38% | -29.10% | 0.4920 | 0.4920 | 12.0 |
| BERT | aggregate_contrib:gated_fusion | 15 | 50.28% | 4.30% | 78.65% | -28.37% | 0.4911 | 0.4911 | 13.0 |
| BERT | aggregate_contrib:linear_embedding | 15 | 49.72% | 4.58% | 84.55% | -34.83% | 0.4865 | 0.4865 | 12.0 |
| DistilBERTMultilingual | text_only | 15 | 42.64% | 4.85% | 52.22% | -9.58% | 0.3958 | 0.3958 | 14.0 |
| DistilBERTMultilingual | aggregate_contrib:baseline | 15 | 45.97% | 4.13% | 65.69% | -19.72% | 0.4518 | 0.4518 | 11.0 |
| DistilBERTMultilingual | aggregate_contrib:gated_fusion | 15 | 45.56% | 5.33% | 62.81% | -17.26% | 0.4406 | 0.4406 | 9.0 |
| DistilBERTMultilingual | aggregate_contrib:linear_embedding | 15 | 44.58% | 4.30% | 68.40% | -23.82% | 0.4289 | 0.4289 | 11.0 |
| GPT2 | text_only | 15 | 37.64% | 3.20% | 35.03% | 2.60% | 0.3023 | 0.3023 | 15.0 |
| GPT2 | aggregate_contrib:baseline | 15 | 40.56% | 4.58% | 39.76% | 0.80% | 0.3464 | 0.3464 | 13.0 |
| GPT2 | aggregate_contrib:gated_fusion | 15 | 38.47% | 5.39% | 38.61% | -0.14% | 0.3258 | 0.3258 | 15.0 |
| GPT2 | aggregate_contrib:linear_embedding | 15 | 40.56% | 4.08% | 40.73% | -0.17% | 0.3703 | 0.3703 | 15.0 |
| MacBERT | text_only | 15 | 51.25% | 4.71% | 72.53% | -21.28% | 0.5021 | 0.5021 | 17.0 |
| MacBERT | aggregate_contrib:baseline | 15 | **52.50%** | 5.58% | 81.04% | -28.54% | **0.5107** | **0.5107** | 12.0 |
| MacBERT | aggregate_contrib:gated_fusion | 15 | 52.08% | 6.15% | 74.83% | -22.74% | 0.4979 | 0.4979 | 11.0 |
| MacBERT | aggregate_contrib:linear_embedding | 15 | 50.42% | 5.80% | 74.55% | -24.13% | 0.4733 | 0.4733 | 9.0 |
| Meta-Llama-3.2-1B | text_only | 15 | 45.42% | 4.80% | 94.24% | -48.82% | 0.4442 | 0.4442 | 11.0 |
| Meta-Llama-3.2-1B | aggregate_contrib:baseline | 15 | 46.81% | 5.94% | 90.63% | -43.82% | 0.4653 | 0.4653 | 11.0 |
| Meta-Llama-3.2-1B | aggregate_contrib:gated_fusion | 15 | 45.83% | 6.63% | 91.88% | -46.04% | 0.4482 | 0.4482 | 10.0 |
| Meta-Llama-3.2-1B | aggregate_contrib:linear_embedding | 15 | 46.39% | 4.95% | 87.88% | -41.49% | 0.4556 | 0.4556 | 9.0 |
| Qwen3-0.6B | text_only | 15 | 44.72% | 4.85% | 92.78% | -48.06% | 0.4384 | 0.4384 | 5.0 |
| Qwen3-0.6B | aggregate_contrib:baseline | 15 | 45.83% | 2.84% | 94.17% | -48.33% | 0.4335 | 0.4335 | 5.0 |
| Qwen3-0.6B | aggregate_contrib:gated_fusion | 15 | 45.69% | 3.20% | 93.61% | -47.92% | 0.4368 | 0.4368 | 3.0 |
| Qwen3-0.6B | aggregate_contrib:linear_embedding | 15 | 46.81% | 4.91% | 93.51% | -46.70% | 0.4456 | 0.4456 | 4.0 |
| RoBERTa | text_only | 15 | 48.47% | 6.22% | 84.72% | -36.25% | 0.4822 | 0.4822 | 20.0 |
| RoBERTa | aggregate_contrib:baseline | 15 | 51.25% | 5.33% | 85.14% | -33.89% | 0.4986 | 0.4986 | 15.0 |
| RoBERTa | aggregate_contrib:gated_fusion | 15 | 52.22% | 4.62% | 89.93% | -37.71% | 0.5171 | 0.5171 | 17.0 |
| RoBERTa | aggregate_contrib:linear_embedding | 15 | 49.86% | 4.49% | 87.47% | -37.60% | 0.4919 | 0.4919 | 17.0 |

## 4.2 Per-Novelty Metrics: Means

| Model | Condition/Fusion | n | LNM F1 | MNM F1 | HNM F1 | LNM P/R | MNM P/R | HNM P/R |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BERT | text_only | 15 | 0.5148 | 0.4213 | 0.4568 | 0.483/0.567 | 0.443/0.417 | 0.498/0.438 |
| BERT | aggregate_contrib:baseline | 15 | 0.5238 | 0.4529 | 0.4993 | 0.499/0.588 | 0.497/0.446 | 0.553/0.475 |
| BERT | aggregate_contrib:gated_fusion | 15 | 0.5339 | 0.4371 | 0.5024 | 0.560/0.546 | 0.475/0.454 | 0.526/0.508 |
| BERT | aggregate_contrib:linear_embedding | 15 | 0.5049 | 0.4884 | 0.4663 | 0.532/0.542 | 0.498/0.517 | 0.544/0.433 |
| DistilBERTMultilingual | text_only | 15 | 0.4059 | 0.3035 | 0.4780 | 0.449/0.396 | 0.341/0.304 | 0.467/0.579 |
| DistilBERTMultilingual | aggregate_contrib:baseline | 15 | 0.4732 | 0.3955 | 0.4866 | 0.513/0.471 | 0.424/0.392 | 0.473/0.517 |
| DistilBERTMultilingual | aggregate_contrib:gated_fusion | 15 | 0.4729 | 0.3836 | 0.4652 | 0.469/0.504 | 0.418/0.375 | 0.466/0.487 |
| DistilBERTMultilingual | aggregate_contrib:linear_embedding | 15 | 0.4381 | 0.3553 | 0.4933 | 0.503/0.433 | 0.439/0.333 | 0.450/0.571 |
| GPT2 | text_only | 15 | 0.3105 | 0.3325 | 0.2640 | 0.385/0.383 | 0.383/0.421 | 0.285/0.325 |
| GPT2 | aggregate_contrib:baseline | 15 | 0.2794 | 0.3836 | 0.3763 | 0.371/0.296 | 0.412/0.471 | 0.432/0.450 |
| GPT2 | aggregate_contrib:gated_fusion | 15 | 0.4442 | 0.2455 | 0.2878 | 0.459/0.596 | 0.309/0.258 | 0.336/0.300 |
| GPT2 | aggregate_contrib:linear_embedding | 15 | 0.4276 | 0.2791 | 0.4041 | 0.473/0.500 | 0.393/0.250 | 0.377/0.467 |
| MacBERT | text_only | 15 | 0.5576 | 0.4293 | 0.5194 | 0.519/0.625 | 0.482/0.408 | 0.574/0.504 |
| MacBERT | aggregate_contrib:baseline | 15 | 0.5314 | 0.4560 | 0.5446 | 0.577/0.546 | 0.516/0.467 | 0.554/0.562 |
| MacBERT | aggregate_contrib:gated_fusion | 15 | 0.5333 | 0.3997 | 0.5609 | 0.536/0.579 | 0.437/0.400 | 0.590/0.583 |
| MacBERT | aggregate_contrib:linear_embedding | 15 | 0.5084 | 0.3684 | 0.5430 | 0.501/0.571 | 0.484/0.379 | 0.573/0.562 |
| Meta-Llama-3.2-1B | text_only | 15 | 0.4416 | 0.3617 | 0.5294 | 0.465/0.433 | 0.384/0.354 | 0.510/0.575 |
| Meta-Llama-3.2-1B | aggregate_contrib:baseline | 15 | 0.4819 | 0.3861 | 0.5279 | 0.513/0.463 | 0.386/0.396 | 0.526/0.546 |
| Meta-Llama-3.2-1B | aggregate_contrib:gated_fusion | 15 | 0.4602 | 0.3654 | 0.5190 | 0.476/0.458 | 0.401/0.350 | 0.495/0.567 |
| Meta-Llama-3.2-1B | aggregate_contrib:linear_embedding | 15 | 0.4474 | 0.4102 | 0.5093 | 0.481/0.442 | 0.424/0.417 | 0.514/0.533 |
| Qwen3-0.6B | text_only | 15 | 0.4418 | 0.3829 | 0.4904 | 0.461/0.438 | 0.383/0.412 | 0.511/0.492 |
| Qwen3-0.6B | aggregate_contrib:baseline | 15 | 0.4385 | 0.3451 | 0.5169 | 0.587/0.429 | 0.428/0.354 | 0.481/0.592 |
| Qwen3-0.6B | aggregate_contrib:gated_fusion | 15 | 0.4583 | 0.3357 | 0.5163 | 0.466/0.500 | 0.384/0.333 | 0.524/0.537 |
| Qwen3-0.6B | aggregate_contrib:linear_embedding | 15 | 0.4494 | 0.3182 | 0.5692 | 0.483/0.446 | 0.393/0.308 | 0.525/0.650 |
| RoBERTa | text_only | 15 | 0.4815 | 0.4444 | 0.5208 | 0.513/0.463 | 0.427/0.475 | 0.548/0.517 |
| RoBERTa | aggregate_contrib:baseline | 15 | 0.5013 | 0.4920 | 0.5025 | 0.539/0.512 | 0.489/0.517 | 0.549/0.508 |
| RoBERTa | aggregate_contrib:gated_fusion | 15 | 0.5270 | 0.4982 | 0.5262 | 0.520/0.558 | 0.528/0.492 | 0.554/0.517 |
| RoBERTa | aggregate_contrib:linear_embedding | 15 | 0.5008 | 0.4777 | 0.4973 | 0.525/0.508 | 0.476/0.500 | 0.526/0.487 |

## 4.3 Paired Comparisons: aggregate_contrib vs text_only

ACC difference = `aggregate_contrib - text_only`; n = 15; p-values are raw p-values.

| Model | Fusion Mode | n | dACC | 95% CI | dz | Pos/Neg/Zero | p_t | p_Wilcoxon |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RoBERTa | baseline | 15 | +2.78pp | [-0.00, +5.56] pp | 0.553 | 9/3/3 | 0.0502163 | 0.0591503 |
| RoBERTa | linear_embedding | 15 | +1.39pp | [-1.62, +4.40] pp | 0.255 | 9/4/2 | 0.339234 | 0.439945 |
| RoBERTa | gated_fusion | 15 | +3.75pp | [+0.95, +6.55] pp | 0.742 | 11/2/2 | 0.0122665 | 0.0186383 |
| DistilBERTMultilingual | baseline | 15 | +3.33pp | [+0.23, +6.44] pp | 0.594 | 7/3/5 | 0.0373297 | 0.0360493 |
| DistilBERTMultilingual | linear_embedding | 15 | +1.94pp | [-0.96, +4.85] pp | 0.370 | 10/4/1 | 0.173469 | 0.196461 |
| DistilBERTMultilingual | gated_fusion | 15 | +2.92pp | [-0.98, +6.81] pp | 0.415 | 10/5/0 | 0.130607 | 0.19055 |
| GPT2 | baseline | 15 | +2.92pp | [+0.88, +4.95] pp | 0.793 | 11/1/3 | 0.00827171 | 0.0175289 |
| GPT2 | linear_embedding | 15 | +2.92pp | [+0.06, +5.77] pp | 0.566 | 10/3/2 | 0.045712 | 0.0584753 |
| GPT2 | gated_fusion | 15 | +0.83pp | [-2.31, +3.97] pp | 0.147 | 9/6/0 | 0.578044 | 0.49307 |
| Meta-Llama-3.2-1B | baseline | 15 | +1.39pp | [-2.20, +4.98] pp | 0.214 | 9/5/1 | 0.420219 | 0.328021 |
| Meta-Llama-3.2-1B | linear_embedding | 15 | +0.97pp | [-2.75, +4.69] pp | 0.145 | 7/6/2 | 0.584202 | 0.440367 |
| Meta-Llama-3.2-1B | gated_fusion | 15 | +0.42pp | [-4.93, +5.76] pp | 0.043 | 6/7/2 | 0.869588 | 0.888706 |
| Qwen3-0.6B | baseline | 15 | +1.11pp | [-2.06, +4.28] pp | 0.194 | 5/6/4 | 0.464724 | 0.476033 |
| Qwen3-0.6B | linear_embedding | 15 | +2.08pp | [-2.08, +6.24] pp | 0.277 | 7/6/2 | 0.300911 | 0.344118 |
| Qwen3-0.6B | gated_fusion | 15 | +0.97pp | [-1.64, +3.58] pp | 0.206 | 5/5/5 | 0.437937 | 0.382537 |
| BERT | baseline | 15 | +2.92pp | [-0.10, +5.93] pp | 0.536 | 11/3/1 | 0.0569052 | 0.0549317 |
| BERT | linear_embedding | 15 | +2.36pp | [-0.84, +5.56] pp | 0.409 | 8/6/1 | 0.135901 | 0.147074 |
| BERT | gated_fusion | 15 | +2.92pp | [+0.06, +5.77] pp | 0.566 | 9/5/1 | 0.045712 | 0.040977 |
| MacBERT | baseline | 15 | +1.25pp | [-0.79, +3.29] pp | 0.340 | 7/5/3 | 0.209057 | 0.325494 |
| MacBERT | linear_embedding | 15 | -0.83pp | [-3.78, +2.12] pp | -0.156 | 5/9/1 | 0.554439 | 0.571037 |
| MacBERT | gated_fusion | 15 | +0.83pp | [-1.38, +3.05] pp | 0.208 | 8/5/2 | 0.433193 | 0.419871 |

## 4.4 Best Cell and Contribution Ablation

Best aggregate_contrib cell: **MacBERT / baseline**, Val ACC = **52.50%**, Macro F1 = **0.5107**, Weighted F1 = **0.5107**.

Mean contribution statistics: `entropy/n = 0.1670`, `max_excess = 0.0112`, `weight_sd = 0.0239`.

| Comparison (best cell) | dACC | 95% CI | dz | Pos/Neg/Zero | p_t | p_Wilcoxon |
|---|---:|---:|---:|---:|---:|---:|
| aggregate_contrib vs aggregate | -0.97 pp | [-2.71, +0.76] pp | -0.310 | 4/6/5 | 0.249868 | 0.412691 |

## 4.5 Best-Cell Feature and Scalp-Region Ablations (Relative to Main 20D)

Best cell: MacBERT / baseline, n = 15; dACC = strategy - main 20D (52.50%).

| Feature Strategy | n | Val ACC | MacroF1 | WeightF1 | dACC | Pos/Neg/Zero | p_t | p_Wilcoxon |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| region_only_Temporal | 15 | 51.94% | 0.5019 | 0.5019 | -0.56pp | 4/7/4 | 0.581627 | 0.59169 |
| lpc_peak | 15 | 51.81% | 0.4938 | 0.4938 | -0.69pp | 5/6/4 | 0.641979 | 0.474716 |
| region_only_Fronto-central | 15 | 51.67% | 0.4988 | 0.4988 | -0.83pp | 5/6/4 | 0.531442 | 0.593163 |
| region_only_Frontal | 15 | 51.39% | 0.4886 | 0.4886 | -1.11pp | 5/7/3 | 0.309578 | 0.502925 |
| n400_all | 15 | 51.25% | 0.4924 | 0.4924 | -1.25pp | 7/6/2 | 0.393658 | 0.421011 |
| region_only_Parietal | 15 | 50.97% | 0.4874 | 0.4874 | -1.53pp | 3/8/4 | 0.173581 | 0.211636 |
| region_only_Fronto-temporal | 15 | 50.97% | 0.4915 | 0.4915 | -1.53pp | 3/8/4 | 0.166189 | 0.285527 |
| region_only_Central | 15 | 50.83% | 0.4903 | 0.4903 | -1.67pp | 6/9/0 | 0.157965 | 0.254451 |
| region_drop_Parieto-occipital | 15 | 50.69% | 0.4793 | 0.4793 | -1.81pp | 5/7/3 | 0.372374 | 0.478309 |
| region_only_Parieto-occipital | 15 | 50.56% | 0.4847 | 0.4847 | -1.94pp | 4/9/2 | 0.0381825 | 0.0789483 |
| region_drop_Fronto-temporal | 15 | 50.56% | 0.4818 | 0.4818 | -1.94pp | 4/8/3 | 0.182401 | 0.181833 |
| full_erp | 15 | 50.56% | 0.4774 | 0.4774 | -1.94pp | 4/9/2 | 0.199613 | 0.247561 |
| lpc_trough | 15 | 50.42% | 0.4876 | 0.4876 | -2.08pp | 5/8/2 | 0.100696 | 0.11485 |
| region_only_Centro-parietal | 15 | 50.28% | 0.4858 | 0.4858 | -2.22pp | 2/7/6 | 0.0597339 | 0.0830812 |
| remove_all_peaks | 15 | 50.28% | 0.4773 | 0.4773 | -2.22pp | 3/10/2 | 0.198168 | 0.132247 |
| region_drop_Temporo-parietal | 15 | 50.28% | 0.4740 | 0.4740 | -2.22pp | 5/9/1 | 0.254113 | 0.361619 |
| n400_trough | 15 | 50.28% | 0.4635 | 0.4635 | -2.22pp | 3/10/2 | 0.131153 | 0.14075 |
| lpc_all | 15 | 50.14% | 0.4839 | 0.4839 | -2.36pp | 3/9/3 | 0.0322484 | 0.0534991 |
| region_only_Occipital | 15 | 50.14% | 0.4839 | 0.4839 | -2.36pp | 3/9/3 | 0.029223 | 0.0406871 |
| region_drop_Central | 15 | 50.14% | 0.4809 | 0.4809 | -2.36pp | 6/6/3 | 0.228052 | 0.255158 |
| remove_all_troughs | 15 | 50.14% | 0.4800 | 0.4800 | -2.36pp | 3/9/3 | 0.139241 | 0.157619 |
| n400_peak_40 | 15 | 50.14% | 0.4780 | 0.4780 | -2.36pp | 3/10/2 | 0.0800388 | 0.114961 |
| region_drop_Centro-parietal | 15 | 49.86% | 0.4719 | 0.4719 | -2.64pp | 4/11/0 | 0.179715 | 0.267487 |
| region_drop_Parietal | 15 | 49.72% | 0.4604 | 0.4604 | -2.78pp | 4/9/2 | 0.196875 | 0.293474 |
| region_only_Temporo-parietal | 15 | 49.72% | 0.4804 | 0.4804 | -2.78pp | 3/9/3 | 0.0526879 | 0.0772139 |
| region_drop_Fronto-central | 15 | 49.58% | 0.4808 | 0.4808 | -2.92pp | 2/10/3 | 0.0777414 | 0.0984392 |
| region_drop_Occipital | 15 | 49.44% | 0.4696 | 0.4696 | -3.06pp | 4/9/2 | 0.123045 | 0.150453 |
| region_drop_Frontal | 15 | 49.44% | 0.4761 | 0.4761 | -3.06pp | 3/9/3 | 0.0475042 | 0.0541487 |
| region_drop_Temporal | 15 | 48.33% | 0.4517 | 0.4517 | -4.17pp | 2/12/1 | 0.0641554 | 0.0549918 |

## 4.7a Q7 ANOVA Features with Raw p<0.05 (3 Features)

37 subjects; 200-dimensional repeated-measures ANOVA, df=(2,72). All 200 Holm-corrected values are 1.0.

| Feature | F | p_raw | partial eta^2 | Holm_200 |
|---|---:|---:|---:|---:|
| n400_trough_300-350ms_Fronto-temporal | 3.663759 | 0.030529 | 0.092370 | 1.0 |
| lpc_peak_550-600ms_Parieto-occipital | 3.623572 | 0.031664 | 0.091450 | 1.0 |
| n400_peak_300-350ms_Fronto-temporal | 3.416501 | 0.038237 | 0.086677 | 1.0 |

## 4.7b Q7 Pairwise Differences Passing Within-Feature Holm (4 Entries)

| Feature | Comparison | Mean Difference (z) | 95% CI | dz | p_raw | Holm_Within-Feature | Holm_600 |
|---|---|---:|---:|---:|---:|---:|---:|
| LPC peak 550–600 ms Parieto-occipital | LNM−HNM | +0.09145 | [+0.03087, +0.15202] | +0.503 | 0.004147 | 0.012442 | 1.0 |
| N400 trough 300–350 ms Fronto-temporal | LNM−MNM | −0.08147 | [−0.13692, −0.02603] | −0.490 | 0.005134 | 0.015401 | 1.0 |
| N400 peak 300–350 ms Fronto-temporal | LNM−HNM | −0.08322 | [−0.14426, −0.02218] | −0.455 | 0.008923 | 0.026769 | 1.0 |
| LPC peak 550–600 ms Occipital | LNM−HNM | +0.07875 | [+0.01752, +0.13999] | +0.429 | 0.013159 | 0.039478 | 1.0 |

## 4.10 Automatic Model Selection Result

The best cell is selected by mean sentence-level validation ACC across 15 fold-seed runs; ties are resolved by Macro F1.

| Model | Fusion | Val ACC | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| MacBERT | baseline | 52.50% | 0.5107 | 0.5107 |

The complete 200-dimensional ANOVA, all 600 post-hoc tests, full per-novelty tables, and all raw result tables are available in [`docs/aggregate_contrib_5fold_3seed_results_report.txt`](docs/aggregate_contrib_5fold_3seed_results_report.txt).
