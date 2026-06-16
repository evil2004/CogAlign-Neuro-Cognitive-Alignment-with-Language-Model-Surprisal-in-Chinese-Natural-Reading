#!/usr/bin/env python
"""Leakage-free item-averaged ERP decoding of row surprisal (ridge).
Average each item's row-epoch across subjects -> population ERP; ridge readout;
item-disjoint blocked CV; train-only standardization. Comparable to row-level
item rho=0.310. Writes results_token/tables/item_erp_decode_summary.csv."""
from __future__ import annotations
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
RNG=np.random.default_rng(2026)

def load_all():
    surp=pd.read_csv(sorted(glob.glob(str(ROOT/"data_cache"/"surprisal"/"surprisal_*.csv")))[0])
    sk={(str(r.book),int(r.run),int(r.row_idx)):float(r.surprisal) for r in surp.itertuples()}
    Xs=[]; META=[]
    for npz in sorted((ROOT/"data_cache"/"epochs").glob("*_0.5_30.npz")):
        d=np.load(npz,allow_pickle=True); X=d["X"].astype(np.float32); meta=pd.DataFrame(d["meta"])
        meta["book"]=meta["book"].astype(str) if "book" in meta else meta["session"].astype(str)
        meta["run"]=meta["run"].astype(int); meta["row_idx"]=meta["row_idx"].astype(int)
        # downsample time 128->16 bins
        n,c,t=X.shape; X=X.reshape(n,c,16,t//16).mean(3).reshape(n,-1)
        meta["surprisal"]=[sk.get((b,r,ri),np.nan) for b,r,ri in zip(meta["book"],meta["run"],meta["row_idx"])]
        meta["item_id"]=meta["book"]+"|"+meta["run"].astype(str)+"|"+meta["row_idx"].astype(str)
        Xs.append(X); META.append(meta[["book","run","row_idx","item_id","surprisal"]])
    return np.concatenate(Xs), pd.concat(META,ignore_index=True)

def main():
    X,meta=load_all(); ok=np.isfinite(meta["surprisal"].to_numpy())
    X=X[ok]; meta=meta[ok].reset_index(drop=True)
    print(f"[item-erp] rows={len(X)} dim={X.shape[1]} items={meta.item_id.nunique()}",flush=True)
    # blocked item split per book
    blk={}
    for book,g in meta.groupby("book"):
        items=g.drop_duplicates("item_id").sort_values(["run","row_idx"])["item_id"].to_numpy()
        for b,ch in enumerate(np.array_split(items,7)):
            for it in ch: blk[it]=b
    meta["blk"]=meta["item_id"].map(blk)
    rows=[]
    for fold in range(7):
        te=meta["blk"].to_numpy()==fold; tr=~te
        mu,sd=X[tr].mean(0),X[tr].std(0)+1e-6; Xn=(X-mu)/sd
        # item-averaged ERP
        def item_avg(mask):
            df=meta[mask].copy(); df["_r"]=np.arange(len(meta))[mask]
            ag=df.groupby("item_id").agg(y=("surprisal","first"))
            Xi=np.stack([Xn[df[df.item_id==it]["_r"].to_numpy()].mean(0) for it in ag.index])
            return Xi, ag["y"].to_numpy(), ag.index.to_numpy()
        Xtr,ytr,_=item_avg(tr); Xte,yte,_=item_avg(te)
        r=Ridge(alpha=1000.0); r.fit(Xtr,ytr); p=r.predict(Xte)
        rho=spearmanr(p,yte).correlation
        rows.append({"fold":fold,"item_rho":rho,"n_items":len(yte)})
        print(f"fold{fold}: item_rho={rho:.3f} n_items={len(yte)}",flush=True)
    df=pd.DataFrame(rows); df.to_csv(ROOT/"results_token"/"tables"/"item_erp_decode_summary.csv",index=False)
    print(f"\nMEAN item_rho={df.item_rho.mean():.3f}+/-{df.item_rho.std():.3f}  (deep row-level item rho=0.310)")
if __name__=="__main__": main()
