# 本地模型目录

模型权重体积较大，未放入本仓库。训练时会优先从本目录读取，未找到时再从 ModelScope 下载到仓库根目录的 `.cache/modelscope/`。

建议将以下目录放在此处（目录名与 `聚合加贡献/models.py` 中的别名一致）：

```text
models/
├── bert-base-chinese/
├── chinese-macbert-base/
├── chinese-roberta-wwm-ext/          # 或 chinese-roberta-wwm-ext-large
├── distilbert-base-multilingual-cased/
├── gpt2/
├── Llama-3.2-1B-Instruct/            # 或 Llama-3___2-1B-Instruct
└── Qwen3-0.6B/
```

也可以通过环境变量 `EEG_LLM_MODEL_ROOT` 指向任何已有的模型根目录。
