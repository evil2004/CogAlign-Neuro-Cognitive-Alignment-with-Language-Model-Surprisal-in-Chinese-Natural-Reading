#!/usr/bin/env python
"""Aggregate 7-fold blocked-CV surprisal results: mean+/-std + pooled stats + fig."""
from __future__ import annotations
import os, sys, glob
os.environ.setdefault("MPLCONFIGDIR","/tmp/matplotlib-cogalign")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]; TBL=ROOT/"results"/"tables"; FIG=ROOT/"results"/"figures"
MODELS=["CogAlign_eeg_only","CogAlign_eye_only","CogAlign_fusion"]

# per-fold metrics
rows=[]
for f in sorted(glob.glob(str(TBL/"surprisal_cv_fold*_*_metric.csv"))):
    rows.append(pd.read_csv(f).iloc[0].to_dict())
per=pd.DataFrame(rows)
per.to_csv(TBL/"surprisal_cv_per_fold.csv",index=False)

# mean +/- std per model across folds
agg=per.groupby("model").agg(
    spearman_mean=("spearman","mean"), spearman_std=("spearman","std"),
    pearson_mean=("pearson","mean"),
    tercile_macro_f1_mean=("tercile_macro_f1","mean"), n_folds=("fold","nunique")).reset_index()
agg.to_csv(TBL/"surprisal_cv_summary.csv",index=False)
print("=== per-fold ===\n", per[["fold","model","spearman"]].to_string(index=False))
print("\n=== CV summary (mean+/-std across folds) ===\n", agg.to_string(index=False))

# pooled preds across folds per model -> pooled spearman
pooled={}
for m in MODELS:
    ps,ts=[],[]
    for f in sorted(glob.glob(str(TBL/f"surprisal_cv_fold*_preds_{m}.npz"))):
        d=np.load(f); ps.append(d["pred"]); ts.append(d["true"])
    if ps:
        p=np.concatenate(ps); t=np.concatenate(ts); pooled[m]=(p,t)
        print(f"pooled {m}: spearman={spearmanr(p,t).correlation:.4f} n={len(p)}")

# figure: per-model mean spearman with std error bars
order=[m for m in MODELS if m in set(agg["model"])]
means=[float(agg[agg.model==m]["spearman_mean"].iloc[0]) for m in order]
stds=[float(agg[agg.model==m]["spearman_std"].iloc[0]) for m in order]
plt.figure(figsize=(6,4)); plt.bar(range(len(order)),means,yerr=stds,capsize=5,color=["#4C72B0","#55A868","#C44E52"])
plt.xticks(range(len(order)),[m.replace("CogAlign_","") for m in order]); plt.ylabel("Spearman rho (test)")
plt.axhline(0,color="k",lw=0.8); plt.title("7-fold blocked CV: surprisal decoding"); plt.tight_layout()
plt.savefig(FIG/"surprisal_cv_summary.png",dpi=150); plt.close()
print("saved surprisal_cv_summary.csv / .png")
