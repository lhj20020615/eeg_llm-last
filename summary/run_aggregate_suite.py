#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-shot runner for in-model aggregation + contribution: 5 folds x 3 seeds x 7 models x 3 fusion modes."""

from __future__ import annotations

SUMMARY_CODE_VERSION = "2026-12-07-v4-correct-pairing"

import argparse
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from scipy.stats import t as t_dist, ttest_rel, wilcoxon

from config import BATCH_SIZE, CACHE_ROOT, EARLY_STOPPING_PATIENCE, EARLY_STOPPING_START_EPOCH, EPOCHS, FOLD_SEEDS, FULL_FEATURE_STRATEGIES, FUSION_MODES, MAIN_FEATURE_STRATEGY, MODEL_ROOT, MODELS, N_FOLDS, OUTPUT_ROOT, REGION_STRATEGIES, TRAIN_REGION200, VAL_REGION200, require_resolved_paths


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--train-file",type=Path,default=TRAIN_REGION200)
    p.add_argument("--val-file",type=Path,default=VAL_REGION200)
    p.add_argument("--model-root",type=Path,default=MODEL_ROOT)
    p.add_argument("--run-root",type=Path,default=OUTPUT_ROOT)
    p.add_argument("--selection-only",action="store_true")
    p.add_argument("--summary-only",action="store_true")
    p.add_argument("--skip-ablations",action="store_true")
    p.add_argument("--skip-analyses",action="store_true")
    p.add_argument("--smoke-one",action="store_true")
    p.add_argument("--batch-groups",type=int,default=BATCH_SIZE)
    p.add_argument("--grad-accum",type=int,default=1)
    p.add_argument("--patience",type=int,default=EARLY_STOPPING_PATIENCE)
    p.add_argument("--early-stop-start-epoch",type=int,default=EARLY_STOPPING_START_EPOCH)
    return p.parse_args()


def stage_name(model,mode,condition,feature_strategy,seed,fold): return f"{model}__{mode}__{condition}__{feature_strategy}__seed{seed}__fold{fold}"
def stage_dir(root,model,mode,condition,feature_strategy,seed,fold): return root/"training"/stage_name(model,mode,condition,feature_strategy,seed,fold)


def run_stage(args,model,mode,condition,seed,fold,epochs=EPOCHS,patience=None,feature_strategy=MAIN_FEATURE_STRATEGY):
    sd=stage_dir(args.run_root,model,mode,condition,feature_strategy,seed,fold); sp=sd/"status.json"
    if sp.exists():
        try:
            if json.loads(sp.read_text(encoding="utf-8-sig")).get("status")=="completed": print(f"Already completed; skipping: {stage_name(model,mode,condition,feature_strategy,seed,fold)}",flush=True); return
        except Exception: pass
    patience=args.patience if patience is None else patience
    cmd=[sys.executable,"train_contrib_stage.py","--train-file",str(args.train_file),"--val-file",str(args.val_file),"--model-root",str(args.model_root),"--model-name",model,"--mode",mode,"--condition",condition,"--feature-strategy",feature_strategy,"--fold-seed",str(seed),"--fold",str(fold),"--epochs",str(epochs),"--patience",str(patience),"--early-stop-start-epoch",str(args.early_stop_start_epoch),"--batch-groups",str(args.batch_groups),"--grad-accum",str(args.grad_accum),"--run-root",str(args.run_root)]
    print("\\n["+" ".join(cmd)+"]",flush=True); subprocess.run(cmd,check=True,cwd=Path(__file__).resolve().parent)


def load_result(root,model,mode,condition,feature_strategy,seed,fold):
    p=stage_dir(root,model,mode,condition,feature_strategy,seed,fold)/"best_result.json"
    if not p.exists() or p.stat().st_size==0: return None
    try: return json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception: return None


def collect(root):
    rows=[]
    for d in (root/"training").iterdir() if (root/"training").exists() else []:
        if not d.is_dir(): continue
        parts=d.name.rsplit("__",5)
        if len(parts)!=6:
            continue
        model,mode,condition,feature_strategy,seed_tag,fold_tag=parts
        try: seed=int(seed_tag.removeprefix("seed")); fold=int(fold_tag.removeprefix("fold"))
        except ValueError: continue
        r=load_result(root,model,mode,condition,feature_strategy,seed,fold)
        if not r: continue
        v=r.get("Validation") or r.get("validation") or {}
        tr=r.get("Train") or r.get("train") or {}
        if v.get("ACC") is None: continue
        rows.append({
            "model":model,"mode":mode,"condition":condition,"feature_strategy":feature_strategy,"seed":seed,"fold":fold,
            "best_epoch":r.get("Best Epoch",r.get("best_epoch")),
            "acc":v.get("ACC"),"precision_weighted":v.get("Precision_weighted"),
            "recall_weighted":v.get("Recall_weighted"),"f1_weighted":v.get("F1_weighted"),
            "precision_macro":v.get("Precision_macro"),"recall_macro":v.get("Recall_macro"),
            "f1_macro":v.get("F1_macro"),
            "precision_LNM":v.get("Precision_LNM"),"recall_LNM":v.get("Recall_LNM"),"f1_LNM":v.get("F1_LNM"),
            "precision_MNM":v.get("Precision_MNM"),"recall_MNM":v.get("Recall_MNM"),"f1_MNM":v.get("F1_MNM"),
            "precision_HNM":v.get("Precision_HNM"),"recall_HNM":v.get("Recall_HNM"),"f1_HNM":v.get("F1_HNM"),
            "train_acc":tr.get("ACC"),"gap":(v.get("ACC")-tr.get("ACC")) if v.get("ACC") is not None and tr.get("ACC") is not None else None,
            "use_lora":r.get("Use LoRA",r.get("use_lora")),
            "contribution_entropy_over_n":v.get("contribution_entropy_over_n"),
            "contribution_max_excess":v.get("contribution_max_excess"),
            "contribution_weight_sd":v.get("contribution_weight_sd"),
            "elapsed_sec":r.get("Elapsed Seconds",r.get("elapsed_sec")),
            "mtime":d.stat().st_mtime,
        })
    df=pd.DataFrame(rows)
    if not df.empty:
        keys=["model","mode","condition","feature_strategy","seed","fold"]
        df=df.sort_values("mtime").drop_duplicates(subset=keys,keep="last").drop(columns=["mtime"])
    return df


def paired(df,left,right):
    a=df[df.condition==left][["model","mode","seed","fold","acc"]]
    b=df[df.condition==right][["model","mode","seed","fold","acc"]]
    m=a.merge(b,on=["model","mode","seed","fold"],suffixes=("_left","_right"))
    if m.empty: return None
    diffs=[float(x) for x in (m.acc_left-m.acc_right)]
    result={"n":len(diffs),"mean_delta":statistics.mean(diffs),"median_delta":statistics.median(diffs),"positive":sum(x>0 for x in diffs),"negative":sum(x<0 for x in diffs),"zero":sum(x==0 for x in diffs),"p_t":None,"p_wilcoxon":None,"ci_low":None,"ci_high":None,"dz":None}
    if len(diffs)>1:
        sd=statistics.stdev(diffs)
        if sd>0:
            result["dz"]=statistics.mean(diffs)/sd
        try: result["p_t"]=float(ttest_rel(m.acc_left,m.acc_right).pvalue)
        except Exception: pass
        margin=t_dist.ppf(0.975,len(diffs)-1)*sd/math.sqrt(len(diffs))
        result["ci_low"]=statistics.mean(diffs)-margin; result["ci_high"]=statistics.mean(diffs)+margin
    if len(diffs)>=5:
        try: result["p_wilcoxon"]=1.0 if all(abs(x)<1e-15 for x in diffs) else float(wilcoxon(diffs).pvalue)
        except Exception: pass
    return result


def fmt(value,digits=4,percent=False):
    if value is None or (isinstance(value,float) and not math.isfinite(value)): return "NA"
    return f"{value*100:.{digits}f}%" if percent else f"{value:.{digits}f}"


def fmt_p(value):
    return "NA" if value is None else f"{value:.6g}"


def paired_vs_text_for_mode(df,model,mode):
    keys=["seed","fold","acc"]
    text=df[(df["model"]==model)&(df.condition=="text_only")&(df["mode"]=="baseline")][keys]
    erp=df[(df["model"]==model)&(df.condition=="aggregate_contrib")&(df["mode"]==mode)][keys]
    m=text.merge(erp,on=["seed","fold"],suffixes=("_text","_erp"))
    if m.empty: return None
    diffs=[float(x) for x in (m.acc_erp-m.acc_text)]
    result={"n":len(diffs),"mean_delta":statistics.mean(diffs),"median_delta":statistics.median(diffs),"positive":sum(x>0 for x in diffs),"negative":sum(x<0 for x in diffs),"zero":sum(x==0 for x in diffs),"p_t":None,"p_wilcoxon":None,"ci_low":None,"ci_high":None,"dz":None}
    if len(diffs)>1:
        sd=statistics.stdev(diffs)
        if sd>0: result["dz"]=statistics.mean(diffs)/sd
        result["p_t"]=float(ttest_rel(m.acc_erp,m.acc_text).pvalue)
        margin=t_dist.ppf(0.975,len(diffs)-1)*sd/math.sqrt(len(diffs)); result["ci_low"]=statistics.mean(diffs)-margin; result["ci_high"]=statistics.mean(diffs)+margin
    if len(diffs)>=5:
        try: result["p_wilcoxon"]=1.0 if all(abs(x)<1e-15 for x in diffs) else float(wilcoxon(diffs).pvalue)
        except Exception: pass
    return result


def paired_by_feature_strategy(df,left_strategy,right_strategy):
    keys=["model","mode","seed","fold","acc"]
    a=df[(df.condition=="aggregate_contrib")&(df.feature_strategy==left_strategy)][keys]
    b=df[(df.condition=="aggregate_contrib")&(df.feature_strategy==right_strategy)][keys]
    m=a.merge(b,on=["model","mode","seed","fold"],suffixes=("_left","_right"))
    if m.empty: return None
    diffs=[float(x) for x in (m.acc_left-m.acc_right)]
    result={"n":len(diffs),"mean_delta":statistics.mean(diffs),"median_delta":statistics.median(diffs),"positive":sum(x>0 for x in diffs),"negative":sum(x<0 for x in diffs),"zero":sum(x==0 for x in diffs),"p_t":None,"p_wilcoxon":None,"ci_low":None,"ci_high":None,"dz":None}
    if len(diffs)>1:
        sd=statistics.stdev(diffs)
        if sd>0: result["dz"]=statistics.mean(diffs)/sd
        result["p_t"]=float(ttest_rel(m.acc_left,m.acc_right).pvalue)
        margin=t_dist.ppf(0.975,len(diffs)-1)*sd/math.sqrt(len(diffs)); result["ci_low"]=statistics.mean(diffs)-margin; result["ci_high"]=statistics.mean(diffs)+margin
    if len(diffs)>=5:
        try: result["p_wilcoxon"]=1.0 if all(abs(x)<1e-15 for x in diffs) else float(wilcoxon(diffs).pvalue)
        except Exception: pass
    return result


def summarize(args):
    out=args.run_root/"summary"; out.mkdir(parents=True,exist_ok=True)
    df=collect(args.run_root); df.to_csv(out/"results.csv",index=False,encoding="utf-8-sig")
    if df.empty: raise SystemExit("No valid results found")
    main=df[(df.feature_strategy==MAIN_FEATURE_STRATEGY)&df.condition.isin(["text_only","aggregate_contrib"])].copy()
    grouped=[]
    for (model,mode,condition),g in main.groupby(["model","mode","condition"]):
        grouped.append({
            "model":model,"mode":mode,"condition":condition,"n":len(g),
            "mean_acc":g.acc.mean(),"sd_acc":g.acc.std(ddof=1) if len(g)>1 else 0.0,
            "mean_train_acc":g.train_acc.mean(),"mean_gap":g.gap.mean(),
            "mean_precision_weighted":g.precision_weighted.mean(),
            "mean_recall_weighted":g.recall_weighted.mean(),
            "mean_f1_weighted":g.f1_weighted.mean(),
            "mean_precision_macro":g.precision_macro.mean(),
            "mean_recall_macro":g.recall_macro.mean(),
            "mean_f1_macro":g.f1_macro.mean(),
            "median_epoch":g.best_epoch.median(),
            "mean_f1_LNM":g.f1_LNM.mean(),"mean_f1_MNM":g.f1_MNM.mean(),"mean_f1_HNM":g.f1_HNM.mean(),
            "mean_p_LNM":g.precision_LNM.mean(),"mean_r_LNM":g.recall_LNM.mean(),
            "mean_p_MNM":g.precision_MNM.mean(),"mean_r_MNM":g.recall_MNM.mean(),
            "mean_p_HNM":g.precision_HNM.mean(),"mean_r_HNM":g.recall_HNM.mean(),
        })
    grouped=pd.DataFrame(grouped).sort_values(["model","mode","condition"])
    grouped.to_csv(out/"model_mode_summary.csv",index=False,encoding="utf-8-sig")
    eligible=grouped[grouped.condition=="aggregate_contrib"].sort_values(["mean_acc","mean_f1_macro"],ascending=False)
    best=eligible.iloc[0].to_dict()
    comps=[]
    for model in MODELS:
        for mode in FUSION_MODES:
            st=paired_vs_text_for_mode(main,model,mode)
            if st: comps.append({"model":model,"mode":mode,**st})
    compdf=pd.DataFrame(comps).sort_values("mean_delta",ascending=False)
    compdf.to_csv(out/"aggregate_contrib_vs_text.csv",index=False,encoding="utf-8-sig")
    compdf.to_csv(out/"paired_significance.csv",index=False,encoding="utf-8-sig")
    agg_stat=paired(df[(df.model==best["model"])&(df["mode"]==best["mode"])&(df.feature_strategy==MAIN_FEATURE_STRATEGY)],"aggregate","aggregate_contrib") if not df[df.condition=="aggregate"].empty else None
    ablation_df=df[(df.model==best["model"])&(df["mode"]==best["mode"])&(df.condition=="aggregate_contrib")&(df.feature_strategy!=MAIN_FEATURE_STRATEGY)]
    ablation_rows=[]
    for strategy,g in ablation_df.groupby("feature_strategy"):
        stats=paired_by_feature_strategy(df[(df.model==best["model"])&(df["mode"]==best["mode"])],strategy,MAIN_FEATURE_STRATEGY)
        ablation_rows.append({"model":best["model"],"mode":best["mode"],"feature_strategy":strategy,"n":len(g),"mean_acc":g.acc.mean(),"sd_acc":g.acc.std(ddof=1) if len(g)>1 else 0.0,"mean_f1_macro":g.f1_macro.mean(),"mean_f1_weighted":g.f1_weighted.mean(),"delta_vs_reference":stats["mean_delta"] if stats else None,"p_t":stats["p_t"] if stats else None,"p_wilcoxon":stats["p_wilcoxon"] if stats else None,"positive":stats["positive"] if stats else None,"negative":stats["negative"] if stats else None,"zero":stats["zero"] if stats else None})
    ablation_table=pd.DataFrame(ablation_rows).sort_values(["mean_acc","mean_f1_macro"],ascending=False) if ablation_rows else pd.DataFrame()
    if not ablation_table.empty:
        ablation_table.to_csv(out/"ablation_vs_reference.csv",index=False,encoding="utf-8-sig")
        ablation_table.to_csv(out/"best5_vs_full_ablation_stats.csv",index=False,encoding="utf-8-sig")
    payload={"generated_at":datetime.now().isoformat(timespec="seconds"),"best_cell":best,"comparisons":comps,"best_aggregate_vs_contrib":agg_stat,"ablations":ablation_rows}
    (out/"summary.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")

    lines=["In-Model Aggregation + Contribution: Final Text Evaluation Metrics","",f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}","", "="*100,"1. Model x Condition x Fusion: Validation Overall Metrics","="*100]
    header=f"{'Model':26s} {'Condition/Fusion':28s} {'n':>3s} {'Val ACC':>9s} {'SD':>8s} {'Train ACC':>10s} {'Gap':>8s} {'MacroF1':>9s} {'WeightF1':>9s} {'Median Epoch':>9s}"
    lines += [header,"-"*len(header)]
    order={c:i for i,c in enumerate(["text_only","aggregate","aggregate_contrib"])}
    for _,r in grouped.sort_values(["model","condition","mode"],key=lambda s:s.map(order) if s.name=="condition" else s).iterrows():
        label="text_only" if r.condition=="text_only" else f"{r.condition}:{r['mode']}"
        lines.append(f"{r.model:26s} {label:28s} {int(r.n):>3d} {fmt(r.mean_acc,2,True):>9s} {fmt(r.sd_acc,2,True):>8s} {fmt(r.mean_train_acc,2,True):>10s} {fmt(r.mean_gap,2,True):>8s} {fmt(r.mean_f1_macro):>9s} {fmt(r.mean_f1_weighted):>9s} {fmt(r.median_epoch,1):>9s}")
    lines += ["","="*100,"2. Per-Novelty Metrics: Means","="*100]
    header=f"{'Model':26s} {'Condition/Fusion':28s} {'n':>3s} {'LNM F1':>8s} {'MNM F1':>8s} {'HNM F1':>8s} {'LNM P/R':>17s} {'MNM P/R':>17s} {'HNM P/R':>17s}"
    lines += [header,"-"*len(header)]
    for _,r in grouped.sort_values(["model","condition","mode"],key=lambda s:s.map(order) if s.name=="condition" else s).iterrows():
        label="text_only" if r.condition=="text_only" else f"{r.condition}:{r['mode']}"
        lines.append(f"{r.model:26s} {label:28s} {int(r.n):>3d} {fmt(r.mean_f1_LNM):>8s} {fmt(r.mean_f1_MNM):>8s} {fmt(r.mean_f1_HNM):>8s} {fmt(r.mean_p_LNM,3)+'/'+fmt(r.mean_r_LNM,3):>17s} {fmt(r.mean_p_MNM,3)+'/'+fmt(r.mean_r_MNM,3):>17s} {fmt(r.mean_p_HNM,3)+'/'+fmt(r.mean_r_HNM,3):>17s}")
    lines += ["","="*100,"3. Paired Comparisons: aggregate_contrib vs text_only","="*100,"ACC difference = aggregate_contrib - text_only; p denotes the raw p-value."]
    header=f"{'Model':26s} {'Fusion Mode':20s} {'n':>3s} {'dACC':>9s} {'95% CI':>24s} {'dz':>8s} {'Pos/Neg/Zero':>10s} {'p_t':>12s} {'p_Wilcoxon':>12s}"
    lines += [header,"-"*len(header)]
    for c in comps:
        ci=f"[{c['ci_low']*100:+.2f}, {c['ci_high']*100:+.2f}] pp" if c.get("ci_low") is not None else "NA"
        lines.append(f"{c['model']:26s} {c['mode']:20s} {c['n']:>3d} {c['mean_delta']*100:>+8.2f}pp {ci:>24s} {fmt(c.get('dz'),3):>8s} {c['positive']:>2d}/{c['negative']:>2d}/{c['zero']:>2d} {fmt_p(c.get('p_t')):>12s} {fmt_p(c.get('p_wilcoxon')):>12s}")
    lines += ["","="*100,"4. Best aggregate_contrib Cell","="*100,f"{best['model']} / {best['mode']}: Val ACC={fmt(best['mean_acc'],2,True)}, Macro F1={fmt(best['mean_f1_macro'])}, Weighted F1={fmt(best['mean_f1_weighted'])}"]
    contribution_rows=main[(main.condition=="aggregate_contrib")&main.contribution_entropy_over_n.notna()]
    if not contribution_rows.empty:
        lines += ["",f"Contribution statistics (mean): entropy/n={contribution_rows.contribution_entropy_over_n.mean():.4f}, max_excess={contribution_rows.contribution_max_excess.mean():.4f}, weight_sd={contribution_rows.contribution_weight_sd.mean():.4f}"]
    if agg_stat:
        lines += ["","="*100,"5. Best Cell: aggregate_contrib vs aggregate","="*100,f"dACC={agg_stat['mean_delta']*100:+.2f} pp, 95% CI=[{agg_stat['ci_low']*100:+.2f}, {agg_stat['ci_high']*100:+.2f}] pp, dz={fmt(agg_stat.get('dz'),3)}, improved/worse/tied={agg_stat['positive']}/{agg_stat['negative']}/{agg_stat['zero']}, p_t={fmt_p(agg_stat.get('p_t'))}, p_Wilcoxon={fmt_p(agg_stat.get('p_wilcoxon'))}"]
    lines += ["","="*100,"6. Best Cell Feature and Scalp-Region Ablations: Relative to Main 20D Features","="*100]
    if not ablation_table.empty:
        header=f"{'Feature Strategy':40s} {'n':>3s} {'Val ACC':>9s} {'MacroF1':>9s} {'WeightF1':>9s} {'dACC':>9s} {'Pos/Neg/Zero':>10s} {'p_t':>12s} {'p_Wilcoxon':>12s}"
        lines += [header,"-"*len(header)]
        for _,r in ablation_table.iterrows():
            lines.append(f"{r.feature_strategy:40s} {int(r.n):>3d} {fmt(r.mean_acc,2,True):>9s} {fmt(r.mean_f1_macro):>9s} {fmt(r.mean_f1_weighted):>9s} {r.delta_vs_reference*100:>+8.2f}pp {int(r.positive):>2d}/{int(r.negative):>2d}/{int(r.zero):>2d} {fmt_p(r.p_t):>12s} {fmt_p(r.p_wilcoxon):>12s}")
    else:
        lines.append("No ablation results yet.")
    lines += ["","="*100,"7. Metric Definitions","="*100,"1. The primary metric is sentence-level: all subject-person logits for a sentence are averaged first.","2. Batch size is measured in sentence groups; four groups contain about 68 subject-sentence EEG observations.","3. The 4065 subject-person observations are nested in 240 sentences and are not independent sentences.","4. Five folds are grouped by Sentence, with seeds=42/43/44.","5. Contributions and aggregation are produced internally from the same attention weights.","6. Feature ablations cover full ERP, N400/LPC peak/trough, and removing peak/trough; region ablations cover 10 region-only and 10 region-drop settings."]
    report="\n".join(lines)+"\n"; (out/"FINAL_REPORT.md").write_text(report,encoding="utf-8-sig"); (out/"FINAL_REPORT.txt").write_text(report,encoding="utf-8-sig")
    print("\n"+report,flush=True)
    return best,payload

def run_post_analyses(args,best,payload):
    here=Path(__file__).resolve().parent
    def run(cmd):
        print("\n["+" ".join(str(x) for x in cmd)+"]",flush=True)
        subprocess.run([str(x) for x in cmd],check=True,cwd=here)
    run([sys.executable,"run_region_anova.py","--train",str(args.train_file),"--val",str(args.val_file),"--prefix","n400_peak_,n400_trough_,lpc_peak_,lpc_trough_","--run-dir",str(args.run_root)])
    run([sys.executable,"novelty_wide_summary.py","--run-root",str(args.run_root)])
    run([sys.executable,"summary_results.py","--run-root",str(args.run_root)])
    summary_dir=args.run_root/"summary"
    lines=[
        "# Q7-Q13 Supplementary Experiment Status Report","",
        "## Q7 ERP Statistical Analysis","",
        "- `run_region_anova.py` has been run.",
        f"- 200D ANOVA and post-hoc outputs: `{args.run_root/'anova'}`.","",
        "## Q8 Fine-Tuning Strategy","",
        "- BERT/MacBERT: freeze embeddings and the first 10 layers; fine-tune the last 2 layers.",
        "- RoBERTa/DistilBERT/GPT2/Llama/Qwen: LoRA.","",
        "## Q9 Fusion Modes","",
        "- baseline / linear_embedding / gated_fusion have all been run.","",
        "## Q10 Training Parameters","",
        "- Batch size is measured in sentence groups (default: 4); maximum 25 epochs; early stopping disabled.",
        "- Each model uses its own learning rate; see `model_manifest.json`.","",
        "## Q11 Data Splits","",
        "- Five stratified folds are grouped by sentence, seeds=42/43/44; all subject-person rows for a sentence stay in one fold.",
        "- 4065 is the number of subject-sentence observations; there are 240 unique sentences.","",
        "## Q12 Metric Format","",
        f"- Overall and macro/weighted P/R/F1, plus per-novelty P/R/F1: `{summary_dir/'FINAL_REPORT.txt'}`.",
        f"- novelty wide: `{summary_dir/'novelty_wide_summary.xlsx'}`.",
        f"- Full metrics Excel workbook: `{summary_dir/'summary_results.xlsx'}`.","",
        "## Q13 Paired Significance","",
        f"- Main comparisons: `{summary_dir/'paired_significance.csv'}`.",
        f"- Ablation comparisons: `{summary_dir/'best5_vs_full_ablation_stats.csv'}`.","",
        "## Q14 Automatic Model Selection","",
        f"- Selected best cell: {best['model']} / {best['mode']}.",
        "- Selection rule: mean sentence-level validation ACC over 15 fold-seed runs; ties are resolved by Macro F1.",
        f"- Selection file: `{args.run_root/'selected_cell.json'}`.",
    ]
    (summary_dir/"reviewer_7_13_update.md").write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
    print("\n".join(lines),flush=True)


def main():
    args=parse_args()
    needed={"TRAIN_REGION200":args.train_file,"VAL_REGION200":args.val_file,"OUTPUT_ROOT":args.run_root}
    if not args.summary_only:
        needed["MODEL_ROOT"]=args.model_root
        needed["CACHE_ROOT"]=CACHE_ROOT
    require_resolved_paths(needed)
    args.run_root.mkdir(parents=True,exist_ok=True)
    if args.summary_only:
        best,payload=summarize(args)
        if not args.skip_analyses:
            run_post_analyses(args,best,payload)
        return
    if args.smoke_one:
        for mode in FUSION_MODES:
            run_stage(args,"BERT",mode,"aggregate_contrib",42,1,epochs=1,feature_strategy=MAIN_FEATURE_STRATEGY)
        run_stage(args,"BERT","baseline","text_only",42,1,epochs=1,feature_strategy=MAIN_FEATURE_STRATEGY)
        return
    print("\n===== Main experiment: text_only + aggregate_contrib =====",flush=True)
    for model in MODELS:
        for seed in FOLD_SEEDS:
            for fold in range(1,N_FOLDS+1):
                run_stage(args,model,"baseline","text_only",seed,fold,feature_strategy=MAIN_FEATURE_STRATEGY)
                for mode in FUSION_MODES:
                    run_stage(args,model,mode,"aggregate_contrib",seed,fold,feature_strategy=MAIN_FEATURE_STRATEGY)
    best,payload=summarize(args)
    selection_payload={"overall_best":best,"selection_rule":"Highest mean sentence-level validation ACC across 5 folds × 3 seeds; tie by Macro F1.","main_feature_strategy":MAIN_FEATURE_STRATEGY,"candidates":payload.get("comparisons",[])}
    (args.run_root/"model_reselection.json").write_text(json.dumps(selection_payload,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,"item") else str(x)),encoding="utf-8")
    (args.run_root/"selected_cell.json").write_text(json.dumps(best,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,"item") else str(x)),encoding="utf-8")
    if args.selection_only: return
    if not args.skip_ablations:
        print(f"\n===== Best-cell aggregate-only ablation: {best['model']} / {best['mode']} =====",flush=True)
        for seed in FOLD_SEEDS:
            for fold in range(1,N_FOLDS+1):
                run_stage(args,best["model"],best["mode"],"aggregate",seed,fold,feature_strategy=MAIN_FEATURE_STRATEGY)
        strategies=FULL_FEATURE_STRATEGIES+REGION_STRATEGIES
        print(f"\n===== Best-cell feature/region ablations: {best['model']} / {best['mode']}, {len(strategies)} strategies =====",flush=True)
        for strategy in strategies:
            for seed in FOLD_SEEDS:
                for fold in range(1,N_FOLDS+1):
                    run_stage(args,best["model"],best["mode"],"aggregate_contrib",seed,fold,feature_strategy=strategy)
        best,payload=summarize(args)
    if not args.skip_analyses:
        run_post_analyses(args,best,payload)

if __name__=="__main__": main()
