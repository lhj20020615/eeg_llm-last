from __future__ import annotations

"""Expand each stage result into a table by novelty class.

For each novelty class (LNM/MNM/HNM), report:
- Support
- Precision
- Recall
- F1
- Accuracy_ovr: one-vs-rest accuracy for that class

Also report overall metrics:
- ACC
- Precision/Recall/F1 weighted
- Precision/Recall/F1 macro

Validation is used unless Test metrics are available.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import OUTPUT_ROOT, require_resolved_paths

CLASSES = ["LNM", "MNM", "HNM"]
OVERALL = ["ACC", "Precision_weighted", "Recall_weighted", "F1_weighted", "Precision_macro", "Recall_macro", "F1_macro"]
CLASS_STATS = ["Precision", "Recall", "F1", "Support", "Accuracy_ovr"]


def parse_args():
    p = argparse.ArgumentParser(description="Generate a summary table expanded by LNM/MNM/HNM")
    p.add_argument("--run-root", type=Path, default=OUTPUT_ROOT)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--metric-set", choices=["auto", "validation", "test"], default="auto")
    return p.parse_args()


def parse_stage(stage):
    parts = stage.split("__")
    if len(parts) != 6:
        return None
    model, mode, condition, feature_strategy, seed_tag, fold_tag = parts
    if not re.fullmatch(r"seed\d+", seed_tag) or not re.fullmatch(r"fold\d+", fold_tag):
        return None
    return model, mode, condition, feature_strategy, int(seed_tag[4:]), int(fold_tag[4:])


def choose_metrics(data, mode):
    test = data.get("Test") or data.get("test") or {}
    val = data.get("Validation") or data.get("validation") or {}
    if mode == "test":
        return test
    if mode == "validation":
        return val
    return test if isinstance(test, dict) and test.get("ACC") is not None else val


def class_rows(metrics):
    cm = metrics.get("ConfusionMatrix") or metrics.get("confusion_matrix")
    if cm is None:
        return {}
    cm = np.asarray(cm, dtype=float)
    if cm.shape != (3, 3):
        return {}
    total = float(cm.sum())
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    result = {}
    for index, name in enumerate(CLASSES):
        tp = float(cm[index, index])
        fn = float(support[index] - tp)
        fp = float(predicted[index] - tp)
        tn = float(total - tp - fn - fp)
        result[f"Support_{name}"] = float(support[index])
        result[f"Accuracy_ovr_{name}"] = float((tp + tn) / total) if total else np.nan
    return result


def load_stage_rows(run_root, metric_set):
    rows = []
    paths = sorted((run_root / "training").glob("*/best_result.json"))
    if not paths:
        paths = sorted(run_root.glob("*/training/*/best_result.json"))
    for path in paths:
        parsed = parse_stage(path.parent.name)
        if not parsed:
            continue
        model, mode, condition, feature_strategy, seed, fold = parsed
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        metrics = choose_metrics(data, metric_set)
        if not metrics or metrics.get("ACC") is None:
            print(f"[Skipped] No usable metrics: {path}")
            continue
        row = {"model": model, "mode": mode, "condition": condition, "feature_strategy": feature_strategy, "seed": seed, "fold": fold}
        for metric in OVERALL:
            row[metric] = metrics.get(metric, np.nan)
        for name in CLASSES:
            row[f"Precision_{name}"] = metrics.get(f"Precision_{name}", np.nan)
            row[f"Recall_{name}"] = metrics.get(f"Recall_{name}", np.nan)
            row[f"F1_{name}"] = metrics.get(f"F1_{name}", np.nan)
        row.update(class_rows(metrics))
        rows.append(row)
    return pd.DataFrame(rows)


def make_wide(df):
    group_cols = ["model", "mode", "condition", "feature_strategy"]
    rows = []
    for key, part in df.groupby(group_cols, dropna=False):
        row = {"model": key[0], "mode": key[1], "condition": key[2], "feature_strategy": key[3], "n": len(part)}
        for metric in OVERALL:
            values = part[metric].dropna().to_numpy(float)
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
        for name in CLASSES:
            for stat in CLASS_STATS:
                column = f"{stat}_{name}"
                values = part[column].dropna().to_numpy(float) if column in part else np.array([])
                row[f"{column}_mean"] = float(values.mean()) if len(values) else np.nan
                row[f"{column}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir) if args.out_dir else run_root / "summary"
    require_resolved_paths({"OUTPUT_ROOT": run_root, "OUTPUT_SUMMARY": out_dir})
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_stage_rows(run_root, args.metric_set)
    if df.empty:
        raise SystemExit(f"No usable stages found under: {run_root}")
    wide = make_wide(df)
    df.to_csv(out_dir / "novelty_wide_stage_level.csv", index=False, encoding="utf-8-sig")
    wide.to_csv(out_dir / "novelty_wide_mean_sd.csv", index=False, encoding="utf-8-sig")

    long_rows = []
    for _, row in wide.iterrows():
        for name in CLASSES:
            for stat in CLASS_STATS:
                long_rows.append({
                    "model": row["model"], "mode": row["mode"], "condition": row["condition"], "feature_strategy": row["feature_strategy"],
                    "novelty": name, "metric": stat,
                    "mean": row.get(f"{stat}_{name}_mean"),
                    "sd": row.get(f"{stat}_{name}_sd"),
                    "n": row["n"],
                })
    pd.DataFrame(long_rows).to_csv(out_dir / "novelty_metrics_long.csv", index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(out_dir / "novelty_wide_summary.xlsx", engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="StageLevel", index=False)
        wide.to_excel(writer, sheet_name="MeanSD", index=False)
    print("Wrote:", out_dir / "novelty_wide_mean_sd.csv", flush=True)
    print(wide.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
