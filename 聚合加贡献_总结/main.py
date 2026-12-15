#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立 CPU 结果总结程序：只读取已有 best_result.json，不训练模型。"""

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
        raise SystemExit(f"找不到包含 training 的结果目录：{path}")
    return max(candidates,key=lambda p:p.stat().st_mtime)


def write_plain_summary(run_root,best,payload):
    out=run_root/"summary"; out.mkdir(parents=True,exist_ok=True)
    lines=["# 聚合加贡献实验结果总结","", "## 最优模型","",f"- 模型：{best['model']}",f"- 融合方式：{best['mode']}",f"- 句子级验证 ACC：{best['mean_acc']*100:.2f}%",f"- Macro F1：{best['mean_f1_macro']:.4f}",f"- Weighted F1：{best['mean_f1_weighted']:.4f}","", "## 各模型最佳融合结果",""]
    for c in sorted(payload.get("comparisons",[]),key=lambda x:x.get("mean_delta",-999),reverse=True):
        lines.append(f"- {c['model']} / {c['mode']}：ΔACC={c['mean_delta']*100:+.2f} pp，提升/下降/持平={c['positive']}/{c['negative']}/{c['zero']}，p_t={c.get('p_t')}，p_Wilcoxon={c.get('p_wilcoxon')}")
    c=payload.get("best_aggregate_vs_contrib")
    lines += ["","## 贡献值的增量效果",""]
    lines.append(f"- aggregate_contrib vs aggregate：ΔACC={c['mean_delta']*100:+.2f} pp，p_t={c.get('p_t')}，p_Wilcoxon={c.get('p_wilcoxon')}，提升/下降/持平={c['positive']}/{c['negative']}/{c['zero']}" if c else "- 尚无 aggregate 对照")
    abl=payload.get("ablations",[])
    if abl:
        lines += ["","## 特征与脑区消融","", "### 排名前 10",""]
        for x in sorted(abl,key=lambda x:x.get("mean_acc",-1),reverse=True)[:10]:
            lines.append(f"- {x['feature_strategy']}：ACC={x['mean_acc']*100:.2f}%，ΔACC={x['delta_vs_reference']*100:+.2f} pp，p_t={x.get('p_t')}，p_Wilcoxon={x.get('p_wilcoxon')}")
        by={x['feature_strategy']:x for x in abl}
        lines += ["","### 重点对照",""]
        for name in ["full_erp","n400_peak_40"]:
            if name in by:
                x=by[name]; lines.append(f"- {name}：ACC={x['mean_acc']*100:.2f}%，相对主20D ΔACC={x['delta_vs_reference']*100:+.2f} pp，p_t={x.get('p_t')}，p_Wilcoxon={x.get('p_wilcoxon')}")
    lines += ["","## 口径","", "- 主指标为句子级：同一句子全部 subject-person logits 先平均。","- 4065 是 subject-sentence 观测，独立句子数为240。","- 5折按句子分组，seeds=42/43/44。","- p值为原始p值，未做跨模型/跨策略多重校正。","", "## 其他输出","", "- FINAL_REPORT.txt","- paired_significance.csv","- best5_vs_full_ablation_stats.csv","- novelty_wide_summary.xlsx","- summary_results.xlsx","- reviewer_7_13_update.md","- anova/anova_results.csv","- anova/posthoc_results.csv"]
    text="\n".join(lines)+"\n"
    (out/"最终总结.md").write_text(text,encoding="utf-8-sig")
    (out/"最终总结.txt").write_text(text,encoding="utf-8-sig")
    print(text,flush=True)


def main():
    args=parse_args()
    require_resolved_paths({"OUTPUT_ROOT":args.run_root,"TRAIN_REGION200":args.train_file,"VAL_REGION200":args.val_file})
    run_root=resolve_run_root(args.run_root)
    print(f"汇总程序版本：{SUMMARY_CODE_VERSION}",flush=True)
    print(f"读取结果目录：{run_root}",flush=True)
    summary_args=SimpleNamespace(run_root=run_root,train_file=args.train_file,val_file=args.val_file)
    best,payload=summarize(summary_args)
    run_post_analyses(summary_args,best,payload)
    write_plain_summary(run_root,best,payload)
    print(f"总结完成：{run_root/'summary'}",flush=True)


if __name__ == "__main__":
    main()
