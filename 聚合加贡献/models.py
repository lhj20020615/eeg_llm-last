#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型解析、缓存与下载。

当前实验使用 7 个模型：
BERT、MacBERT、RoBERTa、DistilBERTMultilingual、GPT2、
Meta-Llama-3.2-1B、Qwen3-0.6B。

所有本地目录与缓存统一来自 config.py 中的 {{...}} 占位符或同名环境变量，
不依赖任何本机或服务器绝对路径。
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

# 主训练入口会通过 --model-root 覆盖此列表；直接调用时使用 config.py 中的 MODEL_ROOT 占位符或环境变量。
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

# 本地模型缺失时，从魔搭社区下载的候选 ID（按顺序尝试）。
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

# BERT/MacBERT 微调最后两层；其余五个模型使用 LoRA。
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

# Llama 沿用原实验的 SEQ_CLS PEFT 包装；其余 LoRA 模型使用通用 PeftModel。
LORA_TASK_TYPES = {
    "BERT": None,
    "MacBERT": None,
    "RoBERTa": None,
    "DistilBERTMultilingual": None,
    "GPT2": None,
    "Meta-Llama-3.2-1B": "SEQ_CLS",
    "Qwen3-0.6B": None,
}

# 例如 FORCE_REDOWNLOAD="GPT2,Qwen3-0.6B" python main.py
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
    """返回实际存在的模型根目录；都不存在时返回第一个配置目录。"""
    for root in MODEL_ROOT_CANDIDATES:
        if Path(root).is_dir():
            return root
    return MODEL_ROOT_CANDIDATES[-1]


def _get_snapshot_download():
    """延迟导入 modelscope；缺失时自动安装。"""
    global _snapshot_download
    if _is_placeholder(TMP_DIR) or _is_placeholder(BIG_CACHE):
        raise RuntimeError(
            "路径占位符尚未配置：请替换 config.py 中的 {{CACHE_ROOT}}，"
            "或设置环境变量 EEG_LLM_CACHE_ROOT。"
        )
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    if _snapshot_download is not None:
        return _snapshot_download
    try:
        from modelscope import snapshot_download as fn
    except ImportError:
        print("未安装 modelscope，正在自动安装 ...", flush=True)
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
    """分片模型必须所有 shard 都存在；单文件模型检查权重文件。"""
    path = Path(path)
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        shards = _indexed_shards(path, index_name)
        if shards:
            return all((path / shard).exists() for shard in shards)
    return any((path / name).exists() for name in ("model.safetensors", "pytorch_model.bin"))


def find_in_model_root(name: str) -> str | None:
    """先按 MODEL_ROOT 下的 <dir> 布局查找。"""
    for candidate in _model_root_candidates(name):
        if (candidate / "config.json").exists() and has_model_weights(candidate):
            return str(candidate)
    return None


def candidate_paths(model_id: str) -> list[Path]:
    """列出某个魔搭 ID 可能已经存在的缓存目录。"""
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
    """在缓存和 MODEL_ROOT/<dir> 之间建立软链接，方便固定目录结构。"""
    target = Path(get_model_root()) / MODEL_DIR_ALIASES[name][0]
    if target.exists():
        return
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(downloaded_path, target)
        print(f"已建立软链接：{target} -> {downloaded_path}", flush=True)
    except OSError as error:
        print(f"建立软链接失败（不影响训练）：{target}，原因：{error}", flush=True)


def ensure_model(name: str, verbose: bool = True) -> str:
    """确保模型可用：MODEL_ROOT 本地目录 -> 缓存 -> 从魔搭下载。"""
    if name not in MODEL_DIR_ALIASES:
        raise KeyError(f"未知模型：{name}")
    if name not in FORCE_REDOWNLOAD_MODELS:
        local = find_in_model_root(name)
        if local:
            if verbose:
                print(f"模型已存在：{name} -> {local}", flush=True)
            return local

        for model_id in MODEL_CANDIDATES[name]:
            existing = find_cached_model(model_id)
            if existing:
                if verbose:
                    print(f"模型已存在（魔搭缓存）：{name} -> {existing}", flush=True)
                _link_into_model_root(name, existing)
                return existing

        matched = find_cached_by_keyword(MODEL_KEYWORDS[name])
        if matched:
            if verbose:
                print(f"模型已存在（关键词匹配）：{name} -> {matched}", flush=True)
            _link_into_model_root(name, matched)
            return matched
    elif verbose:
        print(f"强制从魔搭重新下载：{name}", flush=True)

    snapshot_download = _get_snapshot_download()
    if verbose:
        print(f"魔搭模型主页：{MODEL_LINKS[name]}", flush=True)
    tried = []
    for model_id in MODEL_CANDIDATES[name]:
        tried.append(model_id)
        if verbose:
            print(f"正在从魔搭社区下载：{name} ({model_id})", flush=True)
        try:
            path = snapshot_download(model_id, cache_dir=str(BIG_CACHE))
        except Exception as error:
            if verbose:
                print(f"  该 id 下载失败：{model_id}（{error}），尝试下一个 id", flush=True)
            continue
        if verbose:
            print(f"下载完成：{name} -> {path}", flush=True)
        _link_into_model_root(name, path)
        return path

    raise RuntimeError(
        f"{name} 的所有候选 ID 都不可用：{tried}。"
        "请替换 {{MODEL_ROOT}} 占位符，或设置 EEG_LLM_MODEL_ROOT 指向真实模型根目录；"
        f"当前值为：{MODEL_ROOT}。也可确认网络与 modelscope 安装正常。"
    )


def ensure_all_models(names: list[str], verbose: bool = True):
    paths = {}
    failed = {}
    for name in names:
        try:
            paths[name] = ensure_model(name, verbose=verbose)
        except Exception as error:
            failed[name] = str(error)
            print(f"模型准备失败，跳过：{name}，原因：{error}", flush=True)
    return paths, failed
