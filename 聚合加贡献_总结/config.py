#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""聚合加贡献实验的固定配置。

训练包与独立总结包使用完全相同的相对路径约定。所有路径默认相对于仓库根目录，
也可以通过环境变量覆盖；只要训练端和总结端使用同一环境变量或都保持默认，生产端
输出路径与消费端读取路径就是同一个目录。
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    path = Path(raw).expanduser() if raw else Path(default)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


# 统一的数据、模型、输出、缓存和派生数据根目录。
DATA_ROOT = _env_path("EEG_LLM_DATA_ROOT", REPO_ROOT / "data")
MODEL_ROOT = _env_path("EEG_LLM_MODEL_ROOT", REPO_ROOT / "models")
OUTPUT_ROOT = _env_path(
    "EEG_LLM_OUTPUT_ROOT",
    REPO_ROOT / "outputs" / "aggregate_contrib_runs",
)
CACHE_ROOT = _env_path("EEG_LLM_CACHE_ROOT", REPO_ROOT / ".cache")
LR_PROBE_OUTPUT_ROOT = _env_path(
    "EEG_LLM_LR_PROBE_ROOT",
    OUTPUT_ROOT.parent / "lr_probe_runs",
)
DERIVED_DATA_ROOT = _env_path(
    "EEG_LLM_DERIVED_DATA_ROOT",
    REPO_ROOT / "outputs" / "derived_data",
)

# 训练、学习率探针和总结程序共同引用的输入文件。
TRAIN_REGION200 = DATA_ROOT / "train_region200_subject.xlsx"
VAL_REGION200 = DATA_ROOT / "VAL_region200_subject.xlsx"

# build_sentence_person_contrib_dataset.py 的可移植输出位置（不参与当前主训练流程）。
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
