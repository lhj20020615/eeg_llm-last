# 本地模型目录

模型权重体积较大，未放入本仓库。训练时通过 `config.py` 的 `{{MODEL_ROOT}}` 占位符或环境变量 `EEG_LLM_MODEL_ROOT` 定位模型根目录；未找到本地模型时，再从 ModelScope 下载到 `{{CACHE_ROOT}}/modelscope/`。

可将以下目录放在本仓库的 `models/` 目录中，并把 `{{MODEL_ROOT}}` 设置为它的实际路径（目录名与 `聚合加贡献/models.py` 中的别名一致）：

```text
{{MODEL_ROOT}}/
├── bert-base-chinese/
├── chinese-macbert-base/
├── chinese-roberta-wwm-ext/          # 或 chinese-roberta-wwm-ext-large
├── distilbert-base-multilingual-cased/
├── gpt2/
├── Llama-3.2-1B-Instruct/            # 或 Llama-3___2-1B-Instruct
└── Qwen3-0.6B/
```

也可以通过环境变量 `EEG_LLM_MODEL_ROOT` 指向任何已有的模型根目录，或替换 `config.py` 中的 `{{MODEL_ROOT}}` 占位符。
