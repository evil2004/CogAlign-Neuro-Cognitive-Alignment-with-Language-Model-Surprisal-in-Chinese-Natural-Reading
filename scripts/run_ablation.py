#!/usr/bin/env python
"""Component ablation on fold 0 (surprisal regression). Item-level rho per variant.
Writes results/tables/surprisal_ablation.csv + figure."""
from __future__ import annotations
import os, sys
os.environ.setdefault("MPLCONFIGDIR","/tmp/matplotlib-cogalign")
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"scripts"))
from cogalign.config import TASK_TYPE_SHIFT_REGRESSION, ExperimentConfig, Paths, default_early_stop_metric
from cogalign.data import prepare_data
from cogalign.surprisal_eval import predict_test_shift_full, corr_with_ci
from run_surprisal import apply_surprisal_target
from cogalign.training import train_model

def item_rho(cfg,data,model):
    subj,pred,true,ridx=predict_test_shift_full(cfg,data,model)
    md=data.meta.iloc[ridx.astype(int)]
    g=pd.DataFrame({"item":md["item_id"].astype(str).to_numpy(),"p":pred,"y":true}).groupby("item").mean()
    from scipy.stats import spearmanr
    return float(spearmanr(g["p"],g["y"]).correlation), corr_with_ci(subj,pred,true,n_boot=500)

import argparse

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--only',default=''); ap.add_argument('--num-workers',type=int,default=4); ap.add_argument('--shard',default='all'); A=ap.parse_args()
    base=ExperimentConfig(paths=Paths(project_root=ROOT),run_name="abl",protocol="blocked",fold=0,
        task_type=TASK_TYPE_SHIFT_REGRESSION,use_semantic_shift=True,lambda_shift=1.0,
        early_stop_metric=default_early_stop_metric(TASK_TYPE_SHIFT_REGRESSION),
        epochs_stage1=6,epochs_stage2=10,device="cuda",early_stop_patience=5,num_workers=A.num_workers)
    data=prepare_data(base); data,_=apply_surprisal_target(data,base.paths.cache_dir,"cuda")
    variants=[
        ("full (EEG+Eye, +adv)", dict(use_eeg=True,use_eye=True,subject_grl_lambda=0.2)),
        ("no subject-adversarial", dict(use_eeg=True,use_eye=True,subject_grl_lambda=0.0)),
        ("+ alignment loss", dict(use_eeg=True,use_eye=True,subject_grl_lambda=0.2,use_alignment=True,lambda_align=0.5)),
        ("EEG only", dict(use_eeg=True,use_eye=False,subject_grl_lambda=0.2)),
        ("Eye only", dict(use_eeg=False,use_eye=True,subject_grl_lambda=0.2)),
    ]
    if A.only:
        keep=set(int(i) for i in A.only.split(','))
        variants=[v for i,v in enumerate(variants) if i in keep]
    rows=[]
    for name,tog in variants:
        cfg=replace(base,**tog)
        m,_=train_model(cfg,data); ir,ci=item_rho(cfg,data,m)
        rows.append({"variant":name,"item_rho":ir,"trial_rho":ci["spearman"],
                     "ci_low":ci["spearman_ci_low"],"ci_high":ci["spearman_ci_high"]})
        print(f"[abl] {name}: item_rho={ir:.3f} trial_rho={ci['spearman']:.3f}",flush=True)
    df=pd.DataFrame(rows); df.to_csv(ROOT/f"results/tables/surprisal_ablation_{A.shard}.csv",index=False)
    if A.shard!="all":
        print(df.to_string(index=False)); print("shard done"); return
    plt.figure(figsize=(7,4)); plt.barh(df["variant"],df["item_rho"],color="#4C72B0")
    plt.xlabel("item-level Spearman rho (fold 0)"); plt.gca().invert_yaxis()
    plt.title("Component ablation (surprisal decoding)"); plt.tight_layout()
    plt.savefig(ROOT/"results/figures/surprisal_ablation.png",dpi=150); plt.close()
    print(df.to_string(index=False)); print("saved ablation table + figure")
if __name__=="__main__": main()
