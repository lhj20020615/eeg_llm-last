#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Learning-rate probe: run only seed=42, fold=1, and 25 epochs for each model."""

from __future__ import annotations
import argparse, csv, json, subprocess, sys
from datetime import datetime
from pathlib import Path
from config import BACKBONE_LR_BY_MODEL, BATCH_SIZE, CACHE_ROOT, EPOCHS, HEAD_LR_BY_MODEL, LR_PROBE_OUTPUT_ROOT, MAIN_FEATURE_STRATEGY, MODEL_ROOT, MODELS, TRAIN_REGION200, TUNING_POLICY, VAL_REGION200, require_resolved_paths
ROOT=Path(__file__).resolve().parent

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42); p.add_argument("--fold",type=int,default=1); p.add_argument("--epochs",type=int,default=EPOCHS)
    p.add_argument("--condition",default="aggregate_contrib",choices=["text_only","aggregate","aggregate_contrib"])
    p.add_argument("--mode",default="gated_fusion",choices=["baseline","linear_embedding","gated_fusion"])
    p.add_argument("--models",nargs="+",default=MODELS,choices=MODELS); p.add_argument("--batch-groups",type=int,default=BATCH_SIZE); p.add_argument("--grad-accum",type=int,default=1)
    p.add_argument("--lora-lr",type=float,default=None); p.add_argument("--bert-backbone-lr",type=float,default=None); p.add_argument("--bert-head-lr",type=float,default=None)
    p.add_argument("--out-root",type=Path,default=LR_PROBE_OUTPUT_ROOT)
    p.add_argument("--run-root",type=Path,default=None,help="Use an existing probe directory so completed stages can be skipped")
    return p.parse_args()

def lrs(model,args):
    if TUNING_POLICY[model]=="lora":
        lr=args.lora_lr if args.lora_lr is not None else BACKBONE_LR_BY_MODEL[model]; return lr,lr
    bb=args.bert_backbone_lr if args.bert_backbone_lr is not None else BACKBONE_LR_BY_MODEL[model]
    hd=args.bert_head_lr if args.bert_head_lr is not None else HEAD_LR_BY_MODEL[model]
    return bb,hd

def main():
    args=parse_args()
    run_root=args.run_root if args.run_root is not None else args.out_root/datetime.now().strftime("run_%Y%m%d_%H%M%S")
    require_resolved_paths({"TRAIN_REGION200":TRAIN_REGION200,"VAL_REGION200":VAL_REGION200,"MODEL_ROOT":MODEL_ROOT,"CACHE_ROOT":CACHE_ROOT,"LR_PROBE_OUTPUT_ROOT":run_root})
    run_root.mkdir(parents=True,exist_ok=True)
    rows=[]; curves=[]
    for model in args.models:
        bb,hd=lrs(model,args); tag=f"{model}__{args.mode}__{args.condition}__{MAIN_FEATURE_STRATEGY}__seed{args.seed}__fold{args.fold}"; stage=run_root/"training"/tag
        cmd=[sys.executable,"train_contrib_stage.py","--train-file",str(TRAIN_REGION200),"--val-file",str(VAL_REGION200),"--model-root",str(MODEL_ROOT),"--model-name",model,"--mode",args.mode,"--condition",args.condition,"--feature-strategy",MAIN_FEATURE_STRATEGY,"--fold-seed",str(args.seed),"--fold",str(args.fold),"--epochs",str(args.epochs),"--patience",str(args.epochs),"--early-stop-start-epoch",str(args.epochs),"--batch-groups",str(args.batch_groups),"--grad-accum",str(args.grad_accum),"--lr-backbone-override",str(bb),"--lr-head-override",str(hd),"--run-root",str(run_root)]
        print("\n["+" ".join(cmd)+"]",flush=True); subprocess.run(cmd,check=True,cwd=ROOT)
        result=json.loads((stage/"best_result.json").read_text(encoding="utf-8-sig")); history=json.loads((stage/"metrics.json").read_text(encoding="utf-8-sig"))
        val=result["Validation"]; train=result["Train"]
        rows.append({"model":model,"policy":TUNING_POLICY[model],"backbone_lr":bb,"head_lr":hd,"best_epoch":result["Best Epoch"],"best_val_acc":val["ACC"],"train_acc_at_best":train["ACC"],"final_train_acc":history[-1]["train"]["ACC"],"final_val_acc":history[-1]["val"]["ACC"],"best_f1_macro":val["F1_macro"]})
        for rec in history: curves.append({"model":model,"epoch":rec["epoch"],"train_acc":rec["train"]["ACC"],"val_acc":rec["val"]["ACC"],"train_f1":rec["train"]["F1_macro"],"val_f1":rec["val"]["F1_macro"]})
    with (run_root/"learning_rate_probe_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with (run_root/"learning_rate_probe_curves.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(curves[0].keys())); w.writeheader(); w.writerows(curves)
    lines=["Learning-Rate Probe Results","",f"seed={args.seed}, fold={args.fold}, epochs={args.epochs}",f"condition={args.condition}, mode={args.mode}, batch_groups={args.batch_groups}","","| Model | Policy | backbone LR | head LR | Best Epoch | Best Val ACC | Train ACC at Best | Final Train ACC | Final Val ACC |","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows: lines.append(f"| {r['model']} | {r['policy']} | {r['backbone_lr']:g} | {r['head_lr']:g} | {r['best_epoch']} | {r['best_val_acc']*100:.2f}% | {r['train_acc_at_best']*100:.2f}% | {r['final_train_acc']*100:.2f}% | {r['final_val_acc']*100:.2f}% |")
    lines+=["","See learning_rate_probe_curves.csv for per-epoch curves."]; report="\n".join(lines)+"\n"; (run_root/"learning_rate_probe_report.txt").write_text(report,encoding="utf-8-sig"); print(report,flush=True); print(f"Output directory: {run_root}")
if __name__=="__main__": main()
