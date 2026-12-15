#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Overall result summary for the current sentence-group experiment; writes summary_results.xlsx."""

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from config import require_resolved_paths

METRICS=["ACC","Precision_weighted","Recall_weighted","F1_weighted","Precision_macro","Recall_macro","F1_macro","Precision_LNM","Recall_LNM","F1_LNM","Precision_MNM","Recall_MNM","F1_MNM","Precision_HNM","Recall_HNM","F1_HNM"]

def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--run-root",type=Path,required=True); p.add_argument("--out-dir",type=Path,default=None); return p.parse_args()

def main():
    args=parse_args(); root=args.run_root; out=args.out_dir or root/"summary"
    require_resolved_paths({"OUTPUT_ROOT":root,"OUTPUT_SUMMARY":out})
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in sorted((root/"training").glob("*/best_result.json")):
        parts=path.parent.name.split("__")
        if len(parts)!=6: continue
        model,mode,condition,feature_strategy,seed_tag,fold_tag=parts
        data=json.loads(path.read_text(encoding="utf-8-sig")); val=data.get("Validation") or data.get("validation") or {}; train=data.get("Train") or data.get("train") or {}
        if val.get("ACC") is None: continue
        row={"suite":root.name,"stage":path.parent.name,"model":model,"mode":mode,"condition":condition,"feature_strategy":feature_strategy,"seed":int(seed_tag[4:]),"fold":int(fold_tag[4:]),"best_epoch":data.get("Best Epoch",data.get("best_epoch")),"use_lora":data.get("Use LoRA",data.get("use_lora")),"lr_backbone":data.get("Learning Rate Backbone"),"lr_head":data.get("Learning Rate Head")}
        for m in METRICS: row[f"val_{m}"]=val.get(m,np.nan); row[f"train_{m}"]=train.get(m,np.nan)
        rows.append(row)
    if not rows: raise SystemExit("No valid results found")
    df=pd.DataFrame(rows); df.to_csv(out/"summary_stage_level.csv",index=False,encoding="utf-8-sig")
    group=["suite","model","mode","condition","feature_strategy"]
    present=[m for m in METRICS if df[f"val_{m}"].notna().any()]
    means=df.groupby(group,dropna=False)[[f"val_{m}" for m in present]].mean().reset_index(); sds=df.groupby(group,dropna=False)[[f"val_{m}" for m in present]].std(ddof=1).reset_index(); n=df.groupby(group,dropna=False).size().rename("n").reset_index()
    summary=means.rename(columns={f"val_{m}":m for m in present})
    for m in present: summary[f"{m}_sd"]=sds[f"val_{m}"]
    summary=summary.merge(n,on=group,how="left"); summary.to_csv(out/"summary_mean_sd.csv",index=False,encoding="utf-8-sig")
    display=summary[group+["n"]+[m for m in ["ACC","F1_weighted","F1_macro","Recall_LNM","Recall_MNM","Recall_HNM"] if m in summary]].copy()
    for m in ["ACC","F1_weighted","F1_macro","Recall_LNM","Recall_MNM","Recall_HNM"]:
        if m in display: display[m]=display[m].map(lambda x:f"{x*100:.2f}%")
    display.to_csv(out/"summary_display.csv",index=False,encoding="utf-8-sig")
    with pd.ExcelWriter(out/"summary_results.xlsx",engine="openpyxl") as w:
        df.to_excel(w,sheet_name="StageLevel",index=False); summary.to_excel(w,sheet_name="MeanSD",index=False); display.to_excel(w,sheet_name="Display",index=False)
    lines=["# Aggregation + Contribution Results Summary","","## Mean +/- SD","","| Model | Fusion | Condition | Feature | n | ACC | Macro F1 | Weighted F1 |","|---|---|---|---|---:|---:|---:|---:|"]
    for _,r in summary.iterrows():
        lines.append(f"| {r.model} | {r.mode} | {r.condition} | {r.feature_strategy} | {int(r.n)} | {r.ACC*100:.2f}% | {r.F1_macro:.4f} | {r.F1_weighted:.4f} |")
    (out/"summary_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
    print("Wrote",out/"summary_results.xlsx")
if __name__=="__main__": main()
