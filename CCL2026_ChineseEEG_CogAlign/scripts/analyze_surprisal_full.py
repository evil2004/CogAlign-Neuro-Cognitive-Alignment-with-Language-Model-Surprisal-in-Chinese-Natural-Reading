#!/usr/bin/env python
"""Comprehensive surprisal metrics across 7 folds (single-trial + item-level).

For each (fold, model) reads enriched preds npz (subject,pred,true,item_id,n_char,dur)
and computes:
  - single-trial Spearman rho + 95% subject-bootstrap CI + permutation p
  - partial Spearman controlling n_char+dur (+ permutation p)
  - item-level (subject-averaged) Spearman rho + 95% item-bootstrap CI + permutation p
  - binary high-vs-low tercile classification: ROC-AUC + balanced acc (+ perm p)
Aggregates mean+/-std across folds and writes tables + a figure.
"""
from __future__ import annotations
import os, sys, glob
os.environ.setdefault("MPLCONFIGDIR","/tmp/matplotlib-cogalign")
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]; TBL=ROOT/"results"/"tables"; FIG=ROOT/"results"/"figures"
MODELS=["CogAlign_eeg_only","CogAlign_eye_only","CogAlign_fusion"]
RNG=np.random.default_rng(2026); NPERM=2000; NBOOT=1000

def _spear(a,b): 
    r=spearmanr(a,b).correlation; return float(r) if np.isfinite(r) else 0.0

def perm_p(stat_fn, pred, true, obs, groups=None, nperm=NPERM):
    cnt=0
    for _ in range(nperm):
        tp=RNG.permutation(true)
        s=stat_fn(pred,tp)
        if s>=obs: cnt+=1
    return (1+cnt)/(1+nperm)

def boot_ci(stat_fn, pred, true, key, nboot=NBOOT):
    g=np.unique(key); vals=[]
    for _ in range(nboot):
        samp=RNG.choice(g,size=len(g),replace=True)
        m=np.concatenate([np.flatnonzero(key==x) for x in samp])
        if np.unique(pred[m]).size<2 or np.unique(true[m]).size<2: continue
        vals.append(stat_fn(pred[m],true[m]))
    return (float(np.quantile(vals,.025)),float(np.quantile(vals,.975))) if vals else (np.nan,np.nan)

def partial_spear(x,y,Z):
    xr,yr=rankdata(x),rankdata(y)
    Zr=np.column_stack([np.ones(len(xr))]+[rankdata(Z[:,j]) for j in range(Z.shape[1])])
    rx=xr-Zr@np.linalg.lstsq(Zr,xr,rcond=None)[0]
    ry=yr-Zr@np.linalg.lstsq(Zr,yr,rcond=None)[0]
    if np.std(rx)<1e-9 or np.std(ry)<1e-9: return 0.0
    return float(np.corrcoef(rx,ry)[0,1])

rows=[]
for fold in range(7):
    for m in MODELS:
        f=TBL/f"surprisal_cv_fold{fold}_preds_{m}.npz"
        if not f.exists(): continue
        d=np.load(f, allow_pickle=True)
        subj,pred,true=d["subject"],d["pred"],d["true"]
        item=d["item_id"].astype(str); nchar=d["n_char"].astype(float); dur=d["dur"].astype(float)
        # single-trial
        st=_spear(pred,true)
        st_lo,st_hi=boot_ci(_spear,pred,true,subj)
        st_p=perm_p(_spear,pred,true,st)
        # partial n_char+dur
        pr=partial_spear(pred,true,np.column_stack([nchar,dur]))
        # item-level subject-averaged
        df=pd.DataFrame({"item":item,"pred":pred,"true":true})
        g=df.groupby("item").agg(pred=("pred","mean"),true=("true","mean")).reset_index()
        it=_spear(g["pred"].to_numpy(),g["true"].to_numpy())
        it_lo,it_hi=boot_ci(_spear,g["pred"].to_numpy(),g["true"].to_numpy(),g["item"].to_numpy())
        it_p=perm_p(_spear,g["pred"].to_numpy(),g["true"].to_numpy(),it)
        # binary extreme-tercile classification on item level
        q1,q2=np.quantile(g["true"],[1/3,2/3]); lo=g["true"]<=q1; hi=g["true"]>=q2
        sel=lo|hi; ylab=hi[sel].astype(int).to_numpy(); score=g["pred"][sel].to_numpy()
        try: auc=float(roc_auc_score(ylab,score))
        except Exception: auc=np.nan
        bacc=float(balanced_accuracy_score(ylab,(score>=np.median(score)).astype(int))) if sel.sum()>2 else np.nan
        rows.append(dict(fold=fold,model=m,
            trial_spearman=st,trial_ci_low=st_lo,trial_ci_high=st_hi,trial_perm_p=st_p,
            partial_spearman_nchar_dur=pr,
            item_spearman=it,item_ci_low=it_lo,item_ci_high=it_hi,item_perm_p=it_p,
            item_auc_hi_vs_lo=auc,item_bacc=bacc,n_items=len(g)))
        print(f"fold{fold} {m}: trial rho={st:.3f} (p={st_p:.1g}) partial={pr:.3f} item rho={it:.3f} AUC={auc:.3f}",flush=True)

per=pd.DataFrame(rows); per.to_csv(TBL/"surprisal_cv_full_per_fold.csv",index=False)
agg=per.groupby("model").agg(
    trial_rho_mean=("trial_spearman","mean"),trial_rho_std=("trial_spearman","std"),
    partial_rho_mean=("partial_spearman_nchar_dur","mean"),partial_rho_std=("partial_spearman_nchar_dur","std"),
    item_rho_mean=("item_spearman","mean"),item_rho_std=("item_spearman","std"),
    item_auc_mean=("item_auc_hi_vs_lo","mean"),item_auc_std=("item_auc_hi_vs_lo","std"),
    item_bacc_mean=("item_bacc","mean")).reset_index()
agg.to_csv(TBL/"surprisal_cv_full_summary.csv",index=False)
print("\n=== SUMMARY (mean across folds) ===\n",agg.to_string(index=False))

# figure: trial vs item rho per model
order=[m for m in MODELS if m in set(agg.model)]
x=np.arange(len(order)); w=0.35
tr=[float(agg[agg.model==m]["trial_rho_mean"].iloc[0]) for m in order]
trs=[float(agg[agg.model==m]["trial_rho_std"].iloc[0]) for m in order]
it=[float(agg[agg.model==m]["item_rho_mean"].iloc[0]) for m in order]
its=[float(agg[agg.model==m]["item_rho_std"].iloc[0]) for m in order]
plt.figure(figsize=(7,4))
plt.bar(x-w/2,tr,w,yerr=trs,capsize=4,label="single-trial")
plt.bar(x+w/2,it,w,yerr=its,capsize=4,label="item-averaged")
plt.xticks(x,[m.replace("CogAlign_","") for m in order]); plt.ylabel("Spearman rho"); plt.legend()
plt.title("Surprisal decoding: single-trial vs item-level (7-fold CV)"); plt.tight_layout()
plt.savefig(FIG/"surprisal_cv_trial_vs_item.png",dpi=150); plt.close()
print("saved surprisal_cv_full_{per_fold,summary}.csv and figure")
