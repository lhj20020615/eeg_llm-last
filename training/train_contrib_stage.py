#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training stage for one model x fusion x condition x fold x seed.

Batch size is measured in sentence groups. Each sentence group contains all
subject-person EEG trials for that sentence; the model learns attention
contributions and aggregates them internally.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, precision_score, recall_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

from config import (
    ACCUM_STEPS, ALL_FEATURE_STRATEGIES, BACKBONE_LR_BY_MODEL, BATCH_SIZE,
    EARLY_STOPPING_PATIENCE, EARLY_STOPPING_START_EPOCH, EPOCHS, HEAD_LR_BY_MODEL,
    MAIN_FEATURE_STRATEGY, MAX_LENGTH, POOLING_BY_MODEL, REGION_NAMES,
    TUNING_POLICY, USE_EARLY_STOPPING, WEIGHT_DECAY_BY_MODEL,
)
from gpu_utils import configure_cuda_visible_devices
import models as model_registry
from models import LAST_LAYER_MODELS, LORA_FLAGS, LORA_TARGET_MODULES, LORA_TASK_TYPES, ensure_model

configure_cuda_visible_devices()
CLASS_NAMES = ["LNM", "MNM", "HNM"]
REGIONS = ["Fronto-temporal", "Temporal", "Parieto-occipital", "Temporo-parietal", "Occipital"]


def args_parser():
    p=argparse.ArgumentParser()
    p.add_argument("--train-file",type=Path,required=True)
    p.add_argument("--val-file",type=Path,required=True)
    p.add_argument("--model-root",type=Path,required=True)
    p.add_argument("--model-name",required=True)
    p.add_argument("--mode",choices=["baseline","linear_embedding","gated_fusion"],required=True)
    p.add_argument("--condition",choices=["text_only","aggregate","aggregate_contrib"],required=True)
    p.add_argument("--feature-strategy",choices=ALL_FEATURE_STRATEGIES,default=MAIN_FEATURE_STRATEGY)
    p.add_argument("--fold-seed",type=int,required=True)
    p.add_argument("--fold",type=int,required=True)
    p.add_argument("--epochs",type=int,default=EPOCHS)
    p.add_argument("--patience",type=int,default=EARLY_STOPPING_PATIENCE)
    p.add_argument("--early-stop-start-epoch",type=int,default=EARLY_STOPPING_START_EPOCH)
    p.add_argument("--batch-groups",type=int,default=BATCH_SIZE)
    p.add_argument("--grad-accum",type=int,default=ACCUM_STEPS)
    p.add_argument("--lr-backbone-override",type=float,default=None)
    p.add_argument("--lr-head-override",type=float,default=None)
    p.add_argument("--run-root",type=Path,required=True)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False


def atomic_json(path,payload):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp"); tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8"); os.replace(tmp,path)


def cols20():
    return [f"n400_peak_{start}-{start+50}ms_{region}" for start in [300,350,400,450] for region in REGIONS]


def feature_columns_for(frame, strategy):
    all_cols = [c for c in frame.columns if c.startswith("n400_peak_") or c.startswith("n400_trough_") or c.startswith("lpc_peak_") or c.startswith("lpc_trough_")]
    if len(all_cols) != 200:
        raise ValueError(f"Expected 200 ERP columns, found {len(all_cols)}")
    if strategy == "n400_peak_20":
        return cols20()
    prefix_map = {
        "n400_peak_40": ("n400_peak_",),
        "n400_trough": ("n400_trough_",),
        "n400_all": ("n400_peak_", "n400_trough_"),
        "lpc_peak": ("lpc_peak_",),
        "lpc_trough": ("lpc_trough_",),
        "lpc_all": ("lpc_peak_", "lpc_trough_"),
        "remove_all_peaks": ("n400_trough_", "lpc_trough_"),
        "remove_all_troughs": ("n400_peak_", "lpc_peak_"),
    }
    if strategy == "full_erp":
        return all_cols
    if strategy in prefix_map:
        return [c for c in all_cols if c.startswith(prefix_map[strategy])]
    if strategy.startswith("region_only_"):
        region = strategy.removeprefix("region_only_")
        if region not in REGION_NAMES: raise ValueError(strategy)
        return [c for c in all_cols if c.endswith("_" + region)]
    if strategy.startswith("region_drop_"):
        region = strategy.removeprefix("region_drop_")
        if region not in REGION_NAMES: raise ValueError(strategy)
        return [c for c in all_cols if not c.endswith("_" + region)]
    raise ValueError(f"Unknown feature strategy: {strategy}")


class GroupDataset(Dataset):
    def __init__(self,groups): self.groups=groups
    def __len__(self): return len(self.groups)
    def __getitem__(self,i): return self.groups[i]


def collate(batch,pad_token_id):
    max_text=max(len(g["input_ids"]) for g in batch); max_trials=max(len(g["eeg"]) for g in batch)
    ids=[]; masks=[]; trial_masks=[]; eeg=np.zeros((len(batch),max_trials,batch[0]["eeg"].shape[1]),dtype=np.float32); labels=[]
    for i,g in enumerate(batch):
        pad=max_text-len(g["input_ids"]); ids.append(g["input_ids"]+[pad_token_id]*pad); masks.append(g["attention_mask"]+[0]*pad)
        n=len(g["eeg"]); eeg[i,:n]=g["eeg"]; trial_masks.append([1]*n+[0]*(max_trials-n)); labels.append(g["label"])
    return ({"input_ids":torch.tensor(ids,dtype=torch.long),"attention_mask":torch.tensor(masks,dtype=torch.long)},torch.tensor(eeg),torch.tensor(trial_masks,dtype=torch.bool),torch.tensor(labels,dtype=torch.long))


class InternalAttentionPool(nn.Module):
    def __init__(self,eeg_dim,hidden=64,dropout=0.1):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(eeg_dim,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,hidden),nn.GELU())
        self.score=nn.Linear(hidden,1)
        self.contrib_proj=nn.Sequential(nn.Linear(hidden*2+3,hidden),nn.LayerNorm(hidden),nn.GELU())
    def forward(self,x,mask,use_contribution):
        h=self.encoder(x); raw=self.score(h).squeeze(-1); scores=raw.masked_fill(~mask,torch.finfo(raw.dtype).min)
        w=torch.softmax(scores,dim=-1); pooled=torch.sum(h*w.unsqueeze(-1),dim=1)
        if not use_contribution: return pooled,w,None
        n=mask.sum(dim=1).clamp_min(1).float(); uniform=mask.float()/n.unsqueeze(1)
        contrast=torch.sum((w-uniform).unsqueeze(-1)*h,dim=1)
        entropy=-(w.clamp_min(1e-9)*torch.log(w.clamp_min(1e-9))).sum(dim=1)
        max_w=w.max(dim=1).values
        std_w=torch.sqrt(torch.clamp(torch.sum(w*w,dim=1)-1.0/n,min=0.0))
        stats=torch.stack([entropy/n,(max_w-1.0/n),std_w],dim=1)
        fused=self.contrib_proj(torch.cat([pooled,contrast,stats],dim=1))
        return fused,w,stats


class FusionModel(nn.Module):
    def __init__(self,model_path,model_name,condition,mode,eeg_dim=20,hidden_pool_dropout=0.1):
        super().__init__(); self.condition=condition; self.mode=mode; self.model_name=model_name
        self.config=AutoConfig.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=True)
        backbone=AutoModel.from_pretrained(str(model_path),config=self.config,local_files_only=True,trust_remote_code=True,low_cpu_mem_usage=False)
        self.use_lora=bool(LORA_FLAGS[model_name])
        self.tuning_policy=TUNING_POLICY[model_name]
        if self.use_lora:
            from peft import LoraConfig,get_peft_model
            backbone=get_peft_model(backbone,LoraConfig(r=8,lora_alpha=32,lora_dropout=0.0,bias="none",task_type=LORA_TASK_TYPES.get(model_name),target_modules=list(LORA_TARGET_MODULES.get(model_name) or [])))
        elif model_name in LAST_LAYER_MODELS:
            for p in backbone.parameters(): p.requires_grad=False
            layers=getattr(backbone,'encoder',None)
            if layers is None or not hasattr(layers,'layer'):
                raise RuntimeError(f'{model_name}: cannot locate encoder.layer')
            for layer in layers.layer[-2:]:
                for p in layer.parameters(): p.requires_grad=True
        self.backbone=backbone; self.pooling_mode=POOLING_BY_MODEL[model_name]; hidden=int(self.config.hidden_size)
        if condition!="text_only":
            self.pool=InternalAttentionPool(eeg_dim=eeg_dim,dropout=hidden_pool_dropout)
        if condition=="text_only":
            self.classifier=nn.Linear(hidden,3)
        elif mode=="baseline":
            baseline_dropout=0.2 if self.use_lora else 0.0
            self.text_proj=nn.Sequential(nn.Linear(hidden,hidden),nn.Tanh(),nn.Dropout(baseline_dropout))
            self.eeg_proj=nn.Linear(64,hidden)
            if not self.use_lora: self.alpha=nn.Parameter(torch.tensor(1.0))
            self.classifier=nn.Linear(hidden*2,3)
        elif mode=="linear_embedding":
            self.text_embedding=nn.Sequential(nn.Linear(hidden,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(0.1))
            self.eeg_embedding=nn.Sequential(nn.Linear(64,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(0.1))
            self.fusion=nn.Sequential(nn.Linear(512,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(0.1))
            self.classifier=nn.Linear(256,3)
        elif mode=="gated_fusion":
            self.text_embedding=nn.Sequential(nn.Linear(hidden,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(0.1))
            self.eeg_embedding=nn.Sequential(nn.Linear(64,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(0.1))
            self.gate=nn.Sequential(nn.Linear(512,256),nn.Sigmoid())
            self.classifier=nn.Linear(256,3)
        else: raise ValueError(mode)
    def forward(self,input_ids,attention_mask,eeg,trial_mask):
        out=self.backbone(input_ids=input_ids,attention_mask=attention_mask)
        if self.pooling_mode=="last_token":
            last=attention_mask.long().cumsum(dim=1).argmax(dim=1)
            text=out.last_hidden_state[torch.arange(out.last_hidden_state.size(0),device=out.last_hidden_state.device),last]
        else: text=out.last_hidden_state[:,0]
        # Models such as Llama may output bfloat16 while fusion heads use float32.
        text=text.float()
        if self.condition=="text_only": return self.classifier(text),None,None
        eeg,w,stats=self.pool(eeg,trial_mask,self.condition=="aggregate_contrib")
        if self.mode=="baseline":
            text=self.text_proj(text); eeg=self.eeg_proj(eeg)
            if hasattr(self,"alpha"): eeg=self.alpha*eeg
            return self.classifier(torch.cat([text,eeg],dim=-1)),w,stats
        text=self.text_embedding(text); eeg=self.eeg_embedding(eeg)
        if self.mode=="linear_embedding": fused=self.fusion(torch.cat([text,eeg],dim=-1))
        else:
            gate=self.gate(torch.cat([text,eeg],dim=-1)); fused=gate*text+(1-gate)*eeg
        return self.classifier(fused),w,stats


def metrics(y,p):
    pr,re,f,support=precision_recall_fscore_support(y,p,labels=[0,1,2],average=None,zero_division=0)
    o={
        "ACC":float(accuracy_score(y,p)),
        "Precision_weighted":float(precision_score(y,p,average="weighted",zero_division=0)),
        "Recall_weighted":float(recall_score(y,p,average="weighted",zero_division=0)),
        "F1_weighted":float(f1_score(y,p,average="weighted",zero_division=0)),
        "Precision_macro":float(precision_score(y,p,average="macro",zero_division=0)),
        "Recall_macro":float(recall_score(y,p,average="macro",zero_division=0)),
        "F1_macro":float(f1_score(y,p,average="macro",zero_division=0)),
        "ConfusionMatrix":confusion_matrix(y,p,labels=[0,1,2]).tolist(),
    }
    for i,n in enumerate(CLASS_NAMES):
        o[f"Precision_{n}"]=float(pr[i]); o[f"Recall_{n}"]=float(re[i]); o[f"F1_{n}"]=float(f[i])
    return o


def evaluate(model,loader,dev):
    model.eval(); ys=[]; ps=[]; stats_all=[]
    with torch.inference_mode():
        for enc,eeg,mask,label in loader:
            enc={k:v.to(dev,non_blocking=True) for k,v in enc.items()}; eeg=eeg.to(dev,non_blocking=True); mask=mask.to(dev,non_blocking=True)
            logits,w,stats=model(**enc,eeg=eeg,trial_mask=mask); ys.extend(label.tolist()); ps.extend(logits.argmax(-1).cpu().tolist())
            if stats is not None: stats_all.append(stats.float().cpu().numpy())
    out=metrics(ys,ps)
    if stats_all:
        a=np.concatenate(stats_all,axis=0); out["contribution_entropy_over_n"]=float(a[:,0].mean());out["contribution_max_excess"]=float(a[:,1].mean());out["contribution_weight_sd"]=float(a[:,2].mean())
    return out


def load_groups(train_file,val_file,tokenizer,seed,fold,feature_strategy):
    df=pd.concat([pd.read_excel(train_file),pd.read_excel(val_file)],ignore_index=True)
    cols=feature_columns_for(df, feature_strategy)
    df=df[df.Score.isin([1,2,3])].dropna(subset=["Sentence","Score",*cols]).copy(); df["Sentence"]=df.Sentence.astype(str)
    groups=[]
    for sentence,part in df.groupby("Sentence",sort=False):
        labels=part.Score.astype(int).unique()
        if len(labels)!=1: raise ValueError(f"Sentence label is not unique: {sentence}")
        enc=tokenizer(sentence,truncation=True,max_length=MAX_LENGTH,return_attention_mask=True)
        groups.append({"sentence":sentence,"label":int(labels[0])-1,"input_ids":enc["input_ids"],"attention_mask":enc["attention_mask"],"eeg":part[cols].to_numpy(np.float32)})
    y=np.array([g["label"] for g in groups])
    splitter=__import__('sklearn.model_selection',fromlist=['StratifiedKFold']).StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
    splits=list(splitter.split(np.zeros(len(groups)),y)); tr,va=splits[fold-1]
    return [groups[i] for i in tr],[groups[i] for i in va],len(cols)


def main():
    args=args_parser(); model_registry.MODEL_ROOT_CANDIDATES=[str(args.model_root)]
    tag=f"{args.model_name}__{args.mode}__{args.condition}__{args.feature_strategy}__seed{args.fold_seed}__fold{args.fold}"
    sd=args.run_root/"training"/tag; sd.mkdir(parents=True,exist_ok=True); sp=sd/"status.json"
    if sp.exists():
        try:
            if json.loads(sp.read_text(encoding="utf-8-sig")).get("status")=="completed": print(f"Already completed; skipping: {tag}"); return
        except Exception: pass
    model_path=ensure_model(args.model_name); tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token or tokenizer.unk_token
    train_groups,val_groups,eeg_dim=load_groups(args.train_file,args.val_file,tokenizer,args.fold_seed,args.fold,args.feature_strategy)
    if not torch.cuda.is_available():
        print(
            "CUDA initialization failed; falling back to CPU is disabled. "
            "Check nvidia-smi, the driver, and CUDA_VISIBLE_DEVICES. "
            "If CPU execution is truly required, explicitly remove this guard and configure it separately.",
            flush=True,
        )
        raise SystemExit(86)
    dev=torch.device("cuda"); set_seed(args.fold_seed*100+args.fold)
    model=FusionModel(model_path,args.model_name,args.condition,args.mode,eeg_dim=eeg_dim).to(dev)
    backbone_lr = args.lr_backbone_override if args.lr_backbone_override is not None else BACKBONE_LR_BY_MODEL[args.model_name]
    head_lr = args.lr_head_override if args.lr_head_override is not None else HEAD_LR_BY_MODEL[args.model_name]
    trainable=[p for p in model.parameters() if p.requires_grad]
    backbone_params=[p for n,p in model.named_parameters() if n.startswith('backbone.') and p.requires_grad]
    head_params=[p for n,p in model.named_parameters() if not n.startswith('backbone.') and p.requires_grad]
    trainable_count=sum(p.numel() for p in trainable)
    total_count=sum(p.numel() for p in model.parameters())
    print(f"Training device: {dev}", flush=True)
    print(f"Trainable parameters: {trainable_count:,} / {total_count:,} ({trainable_count/max(total_count,1)*100:.2f}%)", flush=True)
    print(f"Tuning policy: {model.tuning_policy}", flush=True)
    opt=AdamW([
        {"params":backbone_params,"lr":backbone_lr,"weight_decay":WEIGHT_DECAY_BY_MODEL[args.model_name]},
        {"params":head_params,"lr":head_lr,"weight_decay":WEIGHT_DECAY_BY_MODEL[args.model_name]},
    ])
    lossfn=nn.CrossEntropyLoss(); pad_id=int(tokenizer.pad_token_id or 0)
    tl=DataLoader(GroupDataset(train_groups),batch_size=args.batch_groups,shuffle=True,collate_fn=lambda b: collate(b,pad_id)); vl=DataLoader(GroupDataset(val_groups),batch_size=args.batch_groups,shuffle=False,collate_fn=lambda b: collate(b,pad_id))
    print(
        f"Training config: model={args.model_name}, mode={args.mode}, erp={args.condition}, feature={args.feature_strategy}, "
        f"lr={backbone_lr:g}/{head_lr:g}, "
        f"weight_decay={WEIGHT_DECAY_BY_MODEL[args.model_name]:g}, "
        f"batch={args.batch_groups}(sentence groups), accum={args.grad_accum}, epochs={args.epochs}, "
        f"use_lora={bool(LORA_FLAGS[args.model_name])}, pooling={POOLING_BY_MODEL[args.model_name]}",
        flush=True,
    )
    print(
        f"Data loading optimization: pre-encoding=on, workers=0 (in-model sentence-group aggregation), "
        f"pin_memory={dev.type == 'cuda'}; train sentences={len(train_groups)}, "
        f"val sentences={len(val_groups)}, train subjects={sum(len(g['eeg']) for g in train_groups)}, "
        f"val subjects={sum(len(g['eeg']) for g in val_groups)}",
        flush=True,
    )
    atomic_json(sp,{"status":"running","stage":tag,"model":args.model_name,"mode":args.mode,"condition":args.condition,"fold_seed":args.fold_seed,"fold":args.fold,"use_lora":bool(LORA_FLAGS[args.model_name]),"batch_groups":args.batch_groups,"grad_accum":args.grad_accum,"epochs":args.epochs,"lr_backbone":backbone_lr,"lr_head":head_lr,"weight_decay":WEIGHT_DECAY_BY_MODEL[args.model_name]})
    best=None; state=None; best_ep=0; best_acc=-1.0; stopped_ep=args.epochs; no_improve_count=0; hist=[]; start=time.time(); opt.zero_grad(set_to_none=True); step=0
    for ep in range(1,args.epochs+1):
        model.train()
        for enc,eeg,mask,label in tl:
            enc={k:v.to(dev,non_blocking=True) for k,v in enc.items()}; eeg=eeg.to(dev,non_blocking=True); mask=mask.to(dev,non_blocking=True); label=label.to(dev,non_blocking=True)
            logits,_,_=model(**enc,eeg=eeg,trial_mask=mask); loss=lossfn(logits,label)/args.grad_accum; loss.backward(); step+=1
            if step%args.grad_accum==0:
                torch.nn.utils.clip_grad_norm_(trainable,1.0); opt.step(); opt.zero_grad(set_to_none=True)
        train_metrics=evaluate(model,tl,dev); val_metrics=evaluate(model,vl,dev)
        record={"epoch":ep,"train":train_metrics,"val":val_metrics}
        hist.append(record)
        epoch_dir=sd/"epochs"; epoch_dir.mkdir(parents=True,exist_ok=True)
        atomic_json(epoch_dir/f"epoch_{ep:03d}.json",{"Model":args.model_name,"Mode":args.mode,"ERP Strategy":args.condition,"Run":f"seed{args.fold_seed}_fold{args.fold}",**record})
        improved=val_metrics["ACC"]>best_acc
        if improved:
            best_acc=val_metrics["ACC"]; best=copy.deepcopy(val_metrics); best_ep=ep; state=copy.deepcopy(model.state_dict()); no_improve_count=0
        elif USE_EARLY_STOPPING and ep>=args.early_stop_start_epoch:
            no_improve_count+=1
        print(f"[{tag}] epoch={ep}/{args.epochs} train_acc={train_metrics['ACC']*100:.2f}% val_acc={val_metrics['ACC']*100:.2f}%",flush=True)
        if USE_EARLY_STOPPING and ep>=args.early_stop_start_epoch and no_improve_count>=args.patience:
            stopped_ep=ep
            print(f"Early stopping: validation ACC has not improved for {args.patience} epochs since epoch {args.early_stop_start_epoch}; stopping at epoch={ep}",flush=True)
            break
    model.load_state_dict(state); trainm=evaluate(model,tl,dev); val=evaluate(model,vl,dev)
    result={
        "Model":args.model_name,
        "Mode":args.mode,
        "ERP Strategy":args.condition,
        "Feature Strategy":args.feature_strategy,
        "EEG Dim":eeg_dim,
        "Run":f"seed{args.fold_seed}_fold{args.fold}",
        "Best Epoch":best_ep,
        "Selection Metric":"sentence validation ACC",
        "Train":trainm,
        "Validation":val,
        "Test":None,
        "Device":str(dev),
        "Fold Seed":args.fold_seed,
        "Fold":args.fold,
        "Use LoRA":bool(LORA_FLAGS[args.model_name]),
        "Batch Groups":args.batch_groups,
        "Gradient Accumulation":args.grad_accum,
        "Epochs":args.epochs,
        "Early Stopping Enabled":USE_EARLY_STOPPING,
        "Early Stopping Start Epoch":args.early_stop_start_epoch,
        "Early Stopping Patience":args.patience,
        "Stopped Epoch":stopped_ep,
        "Learning Rate Backbone":backbone_lr,
        "Learning Rate Head":head_lr,
        "Weight Decay":WEIGHT_DECAY_BY_MODEL[args.model_name],
        "Train Sentences":len(train_groups),
        "Validation Sentences":len(val_groups),
        "Train Subject Observations":sum(len(g['eeg']) for g in train_groups),
        "Validation Subject Observations":sum(len(g['eeg']) for g in val_groups),
        "Elapsed Seconds":time.time()-start,
    }
    atomic_json(sd/"best_result.json",result); atomic_json(sd/"metrics.json",hist); atomic_json(sp,{"status":"completed","stage":tag,"model":args.model_name,"mode":args.mode,"condition":args.condition,"fold_seed":args.fold_seed,"fold":args.fold,"use_lora":bool(LORA_FLAGS[args.model_name]),"best_epoch":best_ep,**best}); print(f"Stage completed: {tag}; best epoch: {best_ep}",flush=True)

if __name__=="__main__": main()
