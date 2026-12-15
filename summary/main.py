#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone CPU summary program: reads existing best_result.json files without training."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from config import OUTPUT_ROOT, TRAIN_REGION200, VAL_REGION200, require_resolved_paths
from run_aggregate_suite import SUMMARY_CODE_VERSION, summarize, run_post_analyses


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--run-root",type=Path,default=OUTPUT_ROOT)
    p.add_argument("--train-file",type=Path,default=TRAIN_REGION200)
    p.add_argument("--val-file",type=Path,default=VAL_REGION200)
    return p.parse_args()


def resolve_run_root(path):
    path=path.expanduser()
    if (path/"training").is_dir():
        return path
    parent=path.parent
    candidates=[p for p in parent.glob("*") if p.is_dir() and (p/"training").is_dir()] if parent.exists() else []
    if not candidates:
        raise SystemExit(f"Could not find a result directory containing training/: {path}")
    return max(candidates,key=lambda p:p.stat().st_mtime)


def write_plain_summary(run_root,best,payload):
    out=run_root/"summary"; out.mkdir(parents=True,exist_ok=True)
    lines=["# Aggregation + Contribution Experiment Summary","", "## Best Model","",f"- Model: {best['model']}",f"- Fusion mode: {best['mode']}",f"- Sentence-level validation ACC: {best['mean_acc']*100:.2f}%",f"- Macro F1: {best['mean_f1_macro']:.4f}",f"- Weighted F1: {best['mean_f1_weighted']:.4f}","", "## Best Fusion Result per Model",""]
    for c in sorted(payload.get("comparisons",[]),key=lambda x:x.get("mean_delta",-999),reverse=True):
        lines.append(f"- {c['model']} / {c['mode']}: dACC={c['mean_delta']*100:+.2f} pp, improved/worse/tied={c['positive']}/{c['negative']}/{c['zero']}, p_t={c.get('p_t')}, p_Wilcoxon={c.get('p_wilcoxon')}")
    c=payload.get("best_aggregate_vs_contrib")
    lines += ["","## Incremental Effect of Contribution",""]
    lines.append(f"- aggregate_contrib vs aggregate: dACC={c['mean_delta']*100:+.2f} pp, p_t={c.get('p_t')}, p_Wilcoxon={c.get('p_wilcoxon')}, improved/worse/tied={c['positive']}/{c['negative']}/{c['zero']}" if c else "- No aggregate control available")
    abl=payload.get("ablations",[])
    if abl:
        lines += ["","## Feature and Scalp-Region Ablations","", "### Top 10",""]
        for x in sorted(abl,key=lambda x:x.get("mean_acc",-1),reverse=True)[:10]:
            lines.append(f"- {x['feature_strategy']}: ACC={x['mean_acc']*100:.2f}%, dACC={x['delta_vs_reference']*100:+.2f} pp, p_t={x.get('p_t')}, p_Wilcoxon={x.get('p_wilcoxon')}")
        by={x['feature_strategy']:x for x in abl}
        lines += ["","### Key Controls",""]
        for name in ["full_erp","n400_peak_40"]:
            if name in by:
                x=by[name]; lines.append(f"- {name}: ACC={x['mean_acc']*100:.2f}%, dACC vs main 20D={x['delta_vs_reference']*100:+.2f} pp, p_t={x.get('p_t')}, p_Wilcoxon={x.get('p_wilcoxon')}")
    lines += ["","## Metric Definitions","", "- Primary metric is sentence-level: all subject-person logits for each sentence are averaged first.","- 4065 is the number of subject-sentence observations; there are 240 unique sentences.","- Five folds are grouped by sentence, with seeds=42/43/44.","- Reported p-values are raw p-values without cross-model or cross-strategy multiple-comparison correction.","", "## Other Outputs","", "- FINAL_REPORT.txt","- paired_significance.csv","- best5_vs_full_ablation_stats.csv","- novelty_wide_summary.xlsx","- summary_results.xlsx","- reviewer_7_13_update.md","- anova/anova_results.csv","- anova/posthoc_results.csv"]
    text="\n".join(lines)+"\n"
    (out/"FINAL_SUMMARY.md").write_text(text,encoding="utf-8-sig")
    (out/"FINAL_SUMMARY.txt").write_text(text,encoding="utf-8-sig")
    print(text,flush=True)


def main():
    args=parse_args()
    require_resolved_paths({"OUTPUT_ROOT":args.run_root,"TRAIN_REGION200":args.train_file,"VAL_REGION200":args.val_file})
    run_root=resolve_run_root(args.run_root)
    print(f"Summary program version: {SUMMARY_CODE_VERSION}",flush=True)
    print(f"Reading result directory: {run_root}",flush=True)
    summary_args=SimpleNamespace(run_root=run_root,train_file=args.train_file,val_file=args.val_file)
    best,payload=summarize(summary_args)
    run_post_analyses(summary_args,best,payload)
    write_plain_summary(run_root,best,payload)
    print(f"Summary completed: {run_root/'summary'}",flush=True)


if __name__ == "__main__":
    main()
