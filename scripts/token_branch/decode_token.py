#!/usr/bin/env python
"""Token-level surprisal decoding (ridge baseline), item-disjoint blocked CV,
subject-wise normalization. Reports token-level & row-level Spearman per fold,
mean, and permutation p. Writes results_token/tables/token_decode_summary.csv."""
from __future__ import annotations
import argparse, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
ROOT=Path(__file__).resolve().parents[2]
TBL=ROOT/"results_token"/"tables"
RNG=np.random.default_rng(2026)

def load(subjects):
    Xs=[]; M=[]
    for f in sorted(glob.glob(str(TBL/"token_eeg_*.npz"))):
        d=np.load(f, allow_pickle=True)
        s=str(d["subject"][0]) if len(d["subject"]) else None
        if subjects and s not in subjects: continue
        Xs.append(d["X"]); M.append(pd.DataFrame({k:d[k] for k in ["subject","book","run","row_idx","item_id","surprisal"]}))
    return np.concatenate(Xs), pd.concat(M, ignore_index=True)

def block_assign(meta, n_blocks=7):
    blk=np.full(len(meta),-1)
    for book,g in meta.groupby("book"):
        items=g.drop_duplicates("item_id").sort_values(["run","row_idx"])["item_id"].to_numpy()
        for bid,chunk in enumerate(np.array_split(items,n_blocks)):
            idx=meta.index[meta.item_id.isin(set(chunk))]
            blk[idx]=bid
    return blk

def subj_norm(X, subj, train):
    Xn=X.copy()
    for s in np.unique(subj):
        m=subj==s; tr=m&train
        if tr.sum()<5: 
            mu,sd=X[m].mean(0),X[m].std(0)+1e-6
        else:
            mu,sd=X[tr].mean(0),X[tr].std(0)+1e-6
        Xn[m]=(X[m]-mu)/sd
    return Xn

def perm_p(pred,true,obs,n=1000):
    c=0
    for _ in range(n):
        if spearmanr(pred,RNG.permutation(true)).correlation>=obs: c+=1
    return (1+c)/(1+n)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--subjects",nargs="*",default=None)
    ap.add_argument("--n-blocks",type=int,default=7); ap.add_argument("--alpha",type=float,default=100.0)
    args=ap.parse_args()
    X,meta=load(set(args.subjects) if args.subjects else None)
    meta=meta.reset_index(drop=True); meta["blk"]=block_assign(meta,args.n_blocks)
    subj=meta["subject"].to_numpy(); y=meta["surprisal"].to_numpy(float)
    print(f"[decode] tokens={len(X)} dim={X.shape[1]} subjects={sorted(set(subj))}", flush=True)
    rows=[]
    for fold in range(args.n_blocks):
        test=meta["blk"].to_numpy()==fold; val=meta["blk"].to_numpy()==((fold+1)%args.n_blocks); train=~(test|val)
        Xn=subj_norm(X,subj,train)
        r=Ridge(alpha=args.alpha); r.fit(Xn[train],y[train]); p=r.predict(Xn[test])
        tok_rho=spearmanr(p,y[test]).correlation
        dft=pd.DataFrame({"item":meta.loc[test,"item_id"].to_numpy(),"p":p,"y":y[test]})
        g=dft.groupby("item").mean(numeric_only=True); row_rho=spearmanr(g["p"],g["y"]).correlation
        pp=perm_p(p,y[test],tok_rho,n=500)
        rows.append({"fold":fold,"token_rho":tok_rho,"row_rho":row_rho,"perm_p":pp,"n_test":int(test.sum())})
        print(f"[decode] fold{fold}: token_rho={tok_rho:.3f} row_rho={row_rho:.3f} perm_p={pp:.1g}", flush=True)
    df=pd.DataFrame(rows); df.to_csv(TBL/"token_decode_summary.csv",index=False)
    print("\n=== MEAN ===")
    print(f"token_rho={df.token_rho.mean():.3f}+/-{df.token_rho.std():.3f}  row_rho={df.row_rho.mean():.3f}+/-{df.row_rho.std():.3f}")
    print(f"(frozen row-level baseline EEG item rho=0.310)")

if __name__=="__main__":
    main()
