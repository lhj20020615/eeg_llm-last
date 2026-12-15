#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fixed configuration for the aggregation-and-contribution experiment (placeholder paths).

The training package and standalone summary package use the same placeholders and
resolution rules:
- Real paths are represented by {{...}} placeholders by default.
- Replace a placeholder directly or provide the real path through its environment variable.
- Relative paths are resolved from the repository root; absolute paths are kept as-is.
- The training output directory and summary input directory both use OUTPUT_ROOT.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Canonical placeholder names used throughout the uploaded code.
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
    """Read an environment variable; keep the raw placeholder when it is not configured."""
    raw = os.environ.get(name, placeholder).strip()
    if raw.startswith("{{") and raw.endswith("}}"):
        return Path(raw)
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def require_resolved_paths(named_paths: dict[str, Path]) -> None:
    """Reject unresolved path placeholders before reading or writing files."""
    unresolved = [
        f"{name}={path}"
        for name, path in named_paths.items()
        if "{{" in str(path) and "}}" in str(path)
    ]
    if unresolved:
        env_hint = ", ".join(sorted(set(PLACEHOLDER_ENV_VARS.values())))
        raise RuntimeError(
            "Unresolved path placeholders: " + "; ".join(unresolved)
            + ". Replace the placeholders in config.py or set these environment variables: " + env_hint
        )


# Centralized runtime paths. Keep the training and summary configs identical when replacing placeholders.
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

# Input files shared by training, the learning-rate probe, and the summary package.
TRAIN_REGION200 = DATA_ROOT / "train_region200_subject.xlsx"
VAL_REGION200 = DATA_ROOT / "VAL_region200_subject.xlsx"

# Outputs of build_sentence_person_contrib_dataset.py, controlled by DERIVED_DATA_ROOT.
DATASET_PATH = DERIVED_DATA_ROOT / "sentence_person_contrib_dataset.xlsx"
BUILT_PROFILE_PATH = DERIVED_DATA_ROOT / "sentence_person_contrib_dataset_profile.json"

# Run LoRA models first, then fine-tune the last two layers of BERT/MacBERT.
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
# This is the number of sentence groups, not the number of subject-person rows.
# Each group has about 17 subjects, so four groups contain about 68 subject-sentence observations.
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
