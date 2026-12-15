#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a sentence-person aggregation/contribution dataset from 200D trial data.

Output: 4065 subject-sentence observations.
Each row contains:
- the sentence text;
- the shared 20D sentence-aggregated EEG representation;
- the subject's contribution ratio relative to the aggregation center;
- the sentence label Score;
- five-fold sentence split columns for seeds 42/43/44.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import (
    BUILT_PROFILE_PATH,
    DATASET_PATH,
    FOLD_SEEDS,
    N_FOLDS,
    TRAIN_REGION200,
    VAL_REGION200,
    require_resolved_paths,
)

BEST5_REGIONS = [
    "Fronto-temporal", "Temporal", "Parieto-occipital",
    "Temporo-parietal", "Occipital",
]


def selected_20d_columns():
    return [
        f"n400_peak_{start}-{start+50}ms_{region}"
        for start in [300, 350, 400, 450]
        for region in BEST5_REGIONS
    ]


def build():
    require_resolved_paths({
        "TRAIN_REGION200": TRAIN_REGION200,
        "VAL_REGION200": VAL_REGION200,
        "DATASET_PATH": DATASET_PATH,
        "BUILT_PROFILE_PATH": BUILT_PROFILE_PATH,
    })
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    train = pd.read_excel(TRAIN_REGION200)
    val = pd.read_excel(VAL_REGION200)
    df = pd.concat([train, val], ignore_index=True)
    cols20 = selected_20d_columns()
    required = {"Subject", "Sentence", "Score", *cols20}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[df["Score"].isin([1, 2, 3])].dropna(subset=list(required)).copy()
    df["Subject"] = df["Subject"].astype(str)
    df["Sentence"] = df["Sentence"].astype(str)
    df["Score"] = df["Score"].astype(int)

    if df[["Subject", "Sentence"]].drop_duplicates().shape[0] != len(df):
        raise ValueError("Duplicate subject-sentence pairs found; this implementation assumes one EEG observation per pair")

    aggregate_columns = [f"aggregate_{column}" for column in cols20]
    rows = []
    sentence_rows = []
    for sentence, group in df.groupby("Sentence", sort=False):
        if group["Score"].nunique() != 1:
            raise ValueError(f"Sentence label is not unique: {sentence}")
        x = group[cols20].to_numpy(np.float32)
        center0 = x.mean(axis=0)
        distances = np.linalg.norm(x - center0, axis=1)
        scale = float(np.median(distances))
        if not np.isfinite(scale) or scale <= 1e-8:
            scale = float(np.std(distances)) or 1.0
        logits = -distances / scale
        logits -= logits.max()
        weights = np.exp(logits)
        weights /= weights.sum()
        aggregate = np.sum(x * weights[:, None], axis=0)
        ratios = weights * len(group)
        label = int(group["Score"].iloc[0])
        sentence_rows.append({
            "Sentence": sentence, "Score": label, "n_subjects": len(group),
            "distance_mean": float(distances.mean()),
            "distance_sd": float(distances.std(ddof=0)),
            "weight_min": float(weights.min()), "weight_max": float(weights.max()),
            "ratio_min": float(ratios.min()), "ratio_max": float(ratios.max()),
            "ratio_sd": float(ratios.std(ddof=0)),
        })
        for row_index, (_, row) in enumerate(group.iterrows()):
            item = {
                "Subject": row["Subject"],
                "Sentence": sentence,
                "Score": label,
                "contribution_weight": float(weights[row_index]),
                "contribution_ratio": float(ratios[row_index]),
                "distance_to_aggregate_center": float(distances[row_index]),
                "sentence_n_subjects": len(group),
            }
            for column, value in zip(aggregate_columns, aggregate):
                item[column] = float(value)
            rows.append(item)

    result = pd.DataFrame(rows).sort_values(["Sentence", "Subject"]).reset_index(drop=True)
    sentence_table = pd.DataFrame(sentence_rows).sort_values("Sentence").reset_index(drop=True)

    for seed in FOLD_SEEDS:
        labels = sentence_table["Score"].to_numpy(int)
        splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        fold_ids = np.zeros(len(sentence_table), dtype=int)
        for fold, (_, val_idx) in enumerate(splitter.split(np.zeros(len(labels)), labels), start=1):
            fold_ids[val_idx] = fold
        sentence_table[f"fold_seed_{seed}"] = fold_ids
        mapping = dict(zip(sentence_table["Sentence"], fold_ids))
        result[f"fold_seed_{seed}"] = result["Sentence"].map(mapping).astype(int)

    result.to_excel(DATASET_PATH, index=False)
    result.to_csv(DATASET_PATH.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    sentence_table.to_csv(DATASET_PATH.parent / "sentence_contribution_summary.csv", index=False, encoding="utf-8-sig")

    profile = {
        "rows": int(len(result)),
        "unique_sentences": int(result["Sentence"].nunique()),
        "subjects": int(result["Subject"].nunique()),
        "subject_sentence_pairs": int(result[["Subject", "Sentence"]].drop_duplicates().shape[0]),
        "subjects_per_sentence": {
            "min": int(sentence_table["n_subjects"].min()),
            "median": float(sentence_table["n_subjects"].median()),
            "max": int(sentence_table["n_subjects"].max()),
        },
        "contribution_ratio": {
            "min": float(result["contribution_ratio"].min()),
            "mean": float(result["contribution_ratio"].mean()),
            "median": float(result["contribution_ratio"].median()),
            "max": float(result["contribution_ratio"].max()),
        },
        "aggregate_columns": aggregate_columns,
        "fold_seeds": FOLD_SEEDS,
        "folds": N_FOLDS,
        "note": "4065 subject-sentence observations nested in 240 sentences; not independent sentences.",
    }
    BUILT_PROFILE_PATH.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(profile, ensure_ascii=False, indent=2))
    print(f"Dataset: {DATASET_PATH}")


if __name__ == "__main__":
    build()
