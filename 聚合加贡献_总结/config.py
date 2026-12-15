#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""聚合加贡献实验的固定配置（上传版占位符路径）。

训练包与独立总结包使用完全相同的占位符与解析规则：
- 所有真实路径默认写成 {{...}} 占位符；
- 部署时可直接替换占位符，或通过同名环境变量注入真实路径；
- 相对路径会相对于仓库根目录解析，绝对路径保持原样；
- 训练端写出目录与总结端读取目录都引用同一个 OUTPUT_ROOT 占位符。
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# 统一的占位符名称：上传代码中只出现这里定义的这一套。
PLACEHOLDER_DATA_ROOT = "{{DATA_ROOT}}"
PLACEHOLDER_MODEL_ROOT = "{{MODEL_ROOT}}"
PLACEHOLDER_OUTPUT_ROOT = "{{OUTPUT_ROOT}}"
PLACEHOLDER_CACHE_ROOT = "{{CACHE_ROOT}}"
PLACEHOLDER_LR_PROBE_OUTPUT_ROOT = "{{LR_PROBE_OUTPUT_ROOT}}"
PLACEHOLDER_DERIVED_DATA_ROOT = "{{DERIVED_DATA_ROOT}}"

PLACEHOLDER_ENV_VARS = {
    PLACEHOLDER_DATA_ROOT: "EEG_LLM_DATA_ROOT",
    PLACEHOLDER_MODEL_ROOT: "EEG_LLM_MODEL_ROOT",
    PLACEHOLDER_OUTPUT_ROOT: "EEG_LLM_OUTPUT_ROOT",
    PLACEHOLDER_CACHE_ROOT: "EEG_LLM_CACHE_ROOT",
    PLACEHOLDER_LR_PROBE_OUTPUT_ROOT: "EEG_LLM_LR_PROBE_OUTPUT_ROOT",
    PLACEHOLDER_DERIVED_DATA_ROOT: "EEG_LLM_DERIVED_DATA_ROOT",
}


def _resolve_path(name: str, placeholder: str) -> Path:
    """读取环境变量；未设置时保留原始占位符，不把占位符当作真实目录。"""
    raw = os.environ.get(name, placeholder).strip()
    if raw.startswith("{{") and raw.endswith("}}"):
        return Path(raw)
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def require_resolved_paths(named_paths: dict[str, Path]) -> None:
    """在写文件或读取数据前拒绝未替换的路径占位符。"""
    unresolved = [
        f"{name}={path}"
        for name, path in named_paths.items()
        if "{{" in str(path) and "}}" in str(path)
    ]
    if unresolved:
        env_hint = ", ".join(sorted(set(PLACEHOLDER_ENV_VARS.values())))
        raise RuntimeError(
            "检测到尚未配置的路径占位符：" + "；".join(unresolved)
            + "。请替换 config.py 中的占位符，或设置环境变量：" + env_hint
        )


# 所有需要调用的本地地址集中在这里。替换占位符时请保持训练包与总结包完全一致。
DATA_ROOT = _resolve_path("EEG_LLM_DATA_ROOT", PLACEHOLDER_DATA_ROOT)
MODEL_ROOT = _resolve_path("EEG_LLM_MODEL_ROOT", PLACEHOLDER_MODEL_ROOT)
OUTPUT_ROOT = _resolve_path("EEG_LLM_OUTPUT_ROOT", PLACEHOLDER_OUTPUT_ROOT)
CACHE_ROOT = _resolve_path("EEG_LLM_CACHE_ROOT", PLACEHOLDER_CACHE_ROOT)
LR_PROBE_OUTPUT_ROOT = _resolve_path(
    "EEG_LLM_LR_PROBE_OUTPUT_ROOT", PLACEHOLDER_LR_PROBE_OUTPUT_ROOT
)
DERIVED_DATA_ROOT = _resolve_path(
    "EEG_LLM_DERIVED_DATA_ROOT", PLACEHOLDER_DERIVED_DATA_ROOT
)

# 训练、学习率探针和总结程序共同引用的输入文件。
TRAIN_REGION200 = DATA_ROOT / "train_region200_subject.xlsx"
VAL_REGION200 = DATA_ROOT / "VAL_region200_subject.xlsx"

# build_sentence_person_contrib_dataset.py 的输出（由 DERIVED_DATA_ROOT 占位符统一控制）。
DATASET_PATH = DERIVED_DATA_ROOT / "sentence_person_contrib_dataset.xlsx"
BUILT_PROFILE_PATH = DERIVED_DATA_ROOT / "sentence_person_contrib_dataset_profile.json"

# 先跑 LoRA 模型，最后跑 BERT/MacBERT last2 微调。
MODELS = [
    "RoBERTa",
    "DistilBERTMultilingual",
    "GPT2",
    "Meta-Llama-3.2-1B",
    "Qwen3-0.6B",
    "BERT",
    "MacBERT",
]
FUSION_MODES = ["baseline", "linear_embedding", "gated_fusion"]
MAIN_FEATURE_STRATEGY = "n400_peak_20"
FULL_FEATURE_STRATEGIES = [
    "full_erp",
    "n400_peak_40",
    "n400_trough",
    "n400_all",
    "lpc_peak",
    "lpc_trough",
    "lpc_all",
    "remove_all_peaks",
    "remove_all_troughs",
]
REGION_NAMES = [
    "Frontal", "Fronto-central", "Fronto-temporal", "Central", "Temporal",
    "Centro-parietal", "Parietal", "Parieto-occipital", "Temporo-parietal", "Occipital",
]
REGION_STRATEGIES = [
    f"region_only_{name}" for name in REGION_NAMES
] + [
    f"region_drop_{name}" for name in REGION_NAMES
]
ALL_FEATURE_STRATEGIES = [MAIN_FEATURE_STRATEGY] + FULL_FEATURE_STRATEGIES + REGION_STRATEGIES
FOLD_SEEDS = [42, 43, 44]
N_FOLDS = 5
EPOCHS = 25
USE_EARLY_STOPPING = False
EARLY_STOPPING_START_EPOCH = 10
EARLY_STOPPING_PATIENCE = 5
# 这里是句子组数，不是 subject-person 行数。
# 平均每组约 17 个被试，4 组约 68 个 subject-sentence 观测。
BATCH_SIZE = 4
ACCUM_STEPS = 1
MAX_LENGTH = 128
EEG_DIM_AGGREGATE = 20
EEG_DIM_AGGREGATE_CONTRIB = 64
SUBJECTS_PER_SENTENCE_MEAN = 16.9375

TUNING_POLICY = {
    "BERT": "last2_full",
    "MacBERT": "last2_full",
    "RoBERTa": "lora",
    "DistilBERTMultilingual": "lora",
    "GPT2": "lora",
    "Meta-Llama-3.2-1B": "lora",
    "Qwen3-0.6B": "lora",
}
BACKBONE_LR_BY_MODEL = {
    "BERT": 2e-6,
    "MacBERT": 3e-6,
    "RoBERTa": 3e-5,
    "DistilBERTMultilingual": 2e-5,
    "GPT2": 5e-6,
    "Meta-Llama-3.2-1B": 5e-6,
    "Qwen3-0.6B": 5e-5,
}
HEAD_LR_BY_MODEL = {
    "BERT": 6e-5,
    "MacBERT": 6e-5,
    "RoBERTa": 3e-5,
    "DistilBERTMultilingual": 2e-5,
    "GPT2": 5e-6,
    "Meta-Llama-3.2-1B": 5e-6,
    "Qwen3-0.6B": 5e-5,
}
WEIGHT_DECAY_BY_MODEL = {
    "BERT": 0.05,
    "MacBERT": 0.05,
    "RoBERTa": 0.05,
    "DistilBERTMultilingual": 0.05,
    "GPT2": 0.02,
    "Meta-Llama-3.2-1B": 0.02,
    "Qwen3-0.6B": 0.02,
}
POOLING_BY_MODEL = {
    "BERT": "first_token",
    "MacBERT": "first_token",
    "RoBERTa": "first_token",
    "DistilBERTMultilingual": "first_token",
    "GPT2": "last_token",
    "Meta-Llama-3.2-1B": "last_token",
    "Qwen3-0.6B": "last_token",
}
