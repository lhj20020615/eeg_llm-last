# Local Model Directory

Model weights are not included in this repository because of their size. Training locates the model root through the `{{MODEL_ROOT}}` placeholder in `config.py` or the `EEG_LLM_MODEL_ROOT` environment variable. If a local model is not found, it is downloaded from ModelScope into `{{CACHE_ROOT}}/modelscope/`.

You may place the following directories in this repository's `models/` directory and set `{{MODEL_ROOT}}` to its actual path (directory names match the aliases in `training/models.py`):

```text
{{MODEL_ROOT}}/
├── bert-base-chinese/
├── chinese-macbert-base/
├── chinese-roberta-wwm-ext/          # or chinese-roberta-wwm-ext-large
├── distilbert-base-multilingual-cased/
├── gpt2/
├── Llama-3.2-1B-Instruct/            # or Llama-3___2-1B-Instruct
└── Qwen3-0.6B/
```

You can also point `EEG_LLM_MODEL_ROOT` to any existing model root, or replace the `{{MODEL_ROOT}}` placeholder in `config.py`.
