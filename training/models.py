#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model resolution, caching, and download.

The current experiment uses seven models:
BERT, MacBERT, RoBERTa, DistilBERTMultilingual, GPT2,
Meta-Llama-3.2-1B, and Qwen3-0.6B.

Local directories and caches come exclusively from the {{...}} placeholders in
config.py or their matching environment variables. No machine-specific or
server-specific absolute paths are hard-coded.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from config import CACHE_ROOT, MODEL_ROOT, MODELS, REPO_ROOT


def _is_placeholder(path: str | Path) -> bool:
    text = str(path)
    return "{{" in text and "}}" in text


def _resolve_path(value: str | Path) -> Path:
    text = str(value)
    if _is_placeholder(text):
        return Path(text)
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


TMP_DIR = _resolve_path(os.environ.get("XUNLIAN_TMP_DIR", CACHE_ROOT / "tmp"))
os.environ["TMPDIR"] = str(TMP_DIR)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)

MODELSCOPE_CACHE = _resolve_path(
    os.environ.get("MODELSCOPE_CACHE", CACHE_ROOT / "modelscope")
)
HF_HOME = _resolve_path(os.environ.get("HF_HOME", CACHE_ROOT / "huggingface"))
os.environ.setdefault("MODELSCOPE_CACHE", str(MODELSCOPE_CACHE))
os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_HOME))

BIG_CACHE = MODELSCOPE_CACHE
HOME_CACHE = MODELSCOPE_CACHE / "hub" / "models"
HOME_CACHE_ALT = MODELSCOPE_CACHE / "hub"

# The main training entry point overrides this list with --model-root; direct calls use MODEL_ROOT from config.py.
MODEL_ROOT_CANDIDATES = [str(MODEL_ROOT)]
MODEL_ORDER = list(MODELS)
DEFAULT_MODELS_FOR_DOWNLOAD = MODEL_ORDER

MODEL_DIR_ALIASES = {
    "BERT": ["bert-base-chinese", "BERT"],
    "MacBERT": ["chinese-macbert-base", "MacBERT"],
    "RoBERTa": ["chinese-roberta-wwm-ext", "chinese-roberta-wwm-ext-large", "RoBERTa"],
    "DistilBERTMultilingual": [
        "distilbert-base-multilingual-cased",
        "DistilBERTMultilingual",
    ],
    "GPT2": ["gpt2", "GPT2"],
    "Meta-Llama-3.2-1B": [
        "Llama-3___2-1B-Instruct",
        "Llama-3.2-1B-Instruct",
        "Llama-3___2-1B",
        "Llama-3.2-1B",
        "Meta-Llama-3.2-1B",
    ],
    "Qwen3-0.6B": ["Qwen3-0.6B", "Qwen3-0.6B-Instruct"],
}

# Candidate ModelScope IDs downloaded in order when no local model is found.
MODEL_CANDIDATES = {
    "BERT": [
        "tiansz/bert-base-chinese",
        "google-bert/bert-base-chinese",
    ],
    "MacBERT": ["hfl/chinese-macbert-base"],
    "RoBERTa": [
        "hfl/chinese-roberta-wwm-ext-large",
        "damo/nlp_roberta_backbone_base_std",
    ],
    "DistilBERTMultilingual": [
        "distilbert/distilbert-base-multilingual-cased",
    ],
    "GPT2": ["openai-community/gpt2"],
    "Meta-Llama-3.2-1B": [
        "LLM-Research/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-3.2-1B-Instruct",
        "LLM-Research/Llama-3.2-1B",
        "meta-llama/Llama-3.2-1B",
    ],
    "Qwen3-0.6B": ["Qwen/Qwen3-0.6B"],
}

MODEL_LINKS = {
    "BERT": "https://www.modelscope.cn/models/tiansz/bert-base-chinese",
    "MacBERT": "https://www.modelscope.cn/models/hfl/chinese-macbert-base",
    "RoBERTa": "https://www.modelscope.cn/models/hfl/chinese-roberta-wwm-ext-large",
    "DistilBERTMultilingual": "https://www.modelscope.cn/models/distilbert/distilbert-base-multilingual-cased",
    "GPT2": "https://www.modelscope.cn/models/openai-community/gpt2",
    "Meta-Llama-3.2-1B": "https://www.modelscope.cn/models/LLM-Research/Llama-3.2-1B-Instruct",
    "Qwen3-0.6B": "https://www.modelscope.cn/models/Qwen/Qwen3-0.6B",
}

MODEL_KEYWORDS = {
    "BERT": ["bert-base-chinese"],
    "MacBERT": ["chinese-macbert-base"],
    "RoBERTa": ["chinese-roberta-wwm-ext"],
    "DistilBERTMultilingual": ["distilbert-base-multilingual-cased"],
    "GPT2": ["gpt2"],
    "Meta-Llama-3.2-1B": [
        "llama-3.2-1b",
        "llama-3___2-1b",
        "meta-llama-3.2-1b",
    ],
    "Qwen3-0.6B": ["qwen3-0.6b"],
}

# BERT/MacBERT fine-tune the last two layers; the other five models use LoRA.
LORA_FLAGS = {
    "BERT": False,
    "MacBERT": False,
    "RoBERTa": True,
    "DistilBERTMultilingual": True,
    "GPT2": True,
    "Meta-Llama-3.2-1B": True,
    "Qwen3-0.6B": True,
}
LAST_LAYER_MODELS = {"BERT", "MacBERT"}

LORA_TARGET_MODULES = {
    "BERT": ["query", "key", "value"],
    "MacBERT": ["query", "key", "value"],
    "RoBERTa": ["query", "key", "value"],
    "DistilBERTMultilingual": ["q_lin", "k_lin", "v_lin"],
    "GPT2": ["c_attn"],
    "Meta-Llama-3.2-1B": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    "Qwen3-0.6B": ["q_proj", "k_proj", "v_proj", "o_proj"],
}

# Llama keeps the original SEQ_CLS PEFT wrapper; other LoRA models use generic PeftModel.
LORA_TASK_TYPES = {
    "BERT": None,
    "MacBERT": None,
    "RoBERTa": None,
    "DistilBERTMultilingual": None,
    "GPT2": None,
    "Meta-Llama-3.2-1B": "SEQ_CLS",
    "Qwen3-0.6B": None,
}

# Example: FORCE_REDOWNLOAD="GPT2,Qwen3-0.6B" python main.py
FORCE_REDOWNLOAD_MODELS = {
    name.strip()
    for name in os.environ.get("FORCE_REDOWNLOAD", "").split(",")
    if name.strip()
}

_snapshot_download = None

WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)


def get_model_root() -> str:
    """Return the first existing model root, or the first configured root if none exists."""
    for root in MODEL_ROOT_CANDIDATES:
        if Path(root).is_dir():
            return root
    return MODEL_ROOT_CANDIDATES[-1]


def _get_snapshot_download():
    """Lazily import modelscope, installing it automatically if missing."""
    global _snapshot_download
    if _is_placeholder(TMP_DIR) or _is_placeholder(BIG_CACHE):
        raise RuntimeError(
            "Path placeholder is not configured: replace {{CACHE_ROOT}} in config.py "
            "or set EEG_LLM_CACHE_ROOT."
        )
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    if _snapshot_download is not None:
        return _snapshot_download
    try:
        from modelscope import snapshot_download as fn
    except ImportError:
        print("modelscope is not installed; installing automatically ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "modelscope"])
        from modelscope import snapshot_download as fn
    _snapshot_download = fn
    return fn


def _model_root_candidates(name: str) -> list[Path]:
    root = Path(get_model_root())
    return [root / alias for alias in MODEL_DIR_ALIASES[name]]


def _indexed_shards(path: Path, index_name: str) -> list[str]:
    index_path = path / index_name
    if not index_path.exists():
        return []
    with open(index_path, "r", encoding="utf-8") as handle:
        index = json.load(handle)
    return sorted(set(index.get("weight_map", {}).values()))


def has_model_weights(path: str | Path) -> bool:
    """Require all shards for indexed models; check the weight file for single-file models."""
    path = Path(path)
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        shards = _indexed_shards(path, index_name)
        if shards:
            return all((path / shard).exists() for shard in shards)
    return any((path / name).exists() for name in ("model.safetensors", "pytorch_model.bin"))


def find_in_model_root(name: str) -> str | None:
    """First search the MODEL_ROOT/<dir> layout."""
    for candidate in _model_root_candidates(name):
        if (candidate / "config.json").exists() and has_model_weights(candidate):
            return str(candidate)
    return None


def candidate_paths(model_id: str) -> list[Path]:
    """List possible cached directories for a ModelScope ID."""
    return [
        BIG_CACHE / model_id,
        BIG_CACHE / "models" / model_id,
        HOME_CACHE / model_id,
        HOME_CACHE_ALT / model_id,
    ]


def find_cached_model(model_id: str) -> str | None:
    for candidate in candidate_paths(model_id):
        if (candidate / "config.json").exists() and has_model_weights(candidate):
            return str(candidate)
    return None


def find_cached_by_keyword(keywords: list[str]) -> str | None:
    roots = [HOME_CACHE, BIG_CACHE / "models", BIG_CACHE]
    lowered = [keyword.lower() for keyword in keywords]
    for root in roots:
        if not root.exists():
            continue
        for config in root.glob("*/*/config.json"):
            name = config.parent.name.lower()
            if any(keyword in name for keyword in lowered) and has_model_weights(config.parent):
                return str(config.parent)
    return None


def _link_into_model_root(name: str, downloaded_path: str | Path) -> None:
    """Create a symlink between the cache and MODEL_ROOT/<dir> for a stable layout."""
    target = Path(get_model_root()) / MODEL_DIR_ALIASES[name][0]
    if target.exists():
        return
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(downloaded_path, target)
        print(f"Created symlink: {target} -> {downloaded_path}", flush=True)
    except OSError as error:
        print(f"Could not create symlink (training can continue): {target}; {error}", flush=True)


def ensure_model(name: str, verbose: bool = True) -> str:
    """Ensure a model is available: local MODEL_ROOT -> cache -> ModelScope download."""
    if name not in MODEL_DIR_ALIASES:
        raise KeyError(f"Unknown model: {name}")
    if name not in FORCE_REDOWNLOAD_MODELS:
        local = find_in_model_root(name)
        if local:
            if verbose:
                print(f"Model already exists: {name} -> {local}", flush=True)
            return local

        for model_id in MODEL_CANDIDATES[name]:
            existing = find_cached_model(model_id)
            if existing:
                if verbose:
                    print(f"Model already exists in ModelScope cache: {name} -> {existing}", flush=True)
                _link_into_model_root(name, existing)
                return existing

        matched = find_cached_by_keyword(MODEL_KEYWORDS[name])
        if matched:
            if verbose:
                print(f"Model already exists (keyword match): {name} -> {matched}", flush=True)
            _link_into_model_root(name, matched)
            return matched
    elif verbose:
        print(f"Forcing ModelScope redownload: {name}", flush=True)

    snapshot_download = _get_snapshot_download()
    if verbose:
        print(f"ModelScope model page: {MODEL_LINKS[name]}", flush=True)
    tried = []
    for model_id in MODEL_CANDIDATES[name]:
        tried.append(model_id)
        if verbose:
            print(f"Downloading from ModelScope: {name} ({model_id})", flush=True)
        try:
            path = snapshot_download(model_id, cache_dir=str(BIG_CACHE))
        except Exception as error:
            if verbose:
                print(f"  Download failed for {model_id} ({error}); trying the next ID", flush=True)
            continue
        if verbose:
            print(f"Download complete: {name} -> {path}", flush=True)
        _link_into_model_root(name, path)
        return path

    raise RuntimeError(
        f"All candidate IDs failed for {name}: {tried}. "
        "Replace the {{MODEL_ROOT}} placeholder or set EEG_LLM_MODEL_ROOT to the real model root; "
        f"current value: {MODEL_ROOT}. Also check network access and the modelscope installation."
    )


def ensure_all_models(names: list[str], verbose: bool = True):
    paths = {}
    failed = {}
    for name in names:
        try:
            paths[name] = ensure_model(name, verbose=verbose)
        except Exception as error:
            failed[name] = str(error)
            print(f"Failed to prepare model; skipping {name}: {error}", flush=True)
    return paths, failed
