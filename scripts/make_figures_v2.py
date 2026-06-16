#!/usr/bin/env python
"""Publication-quality figures for the surprisal study (v2).
Aggregates across all 7 CV folds where applicable; scientific styling.
Figures:
  A decoding density (item-level, pooled folds)  -> fig_decoding_density.png
  B CV forest/dot plot (per-fold + mean95CI)      -> fig_cv_forest.png
  C layer-wise EEG<->GPT-2 CKA line               -> fig_layer_cka.png
  D channel topomap of surprisal sensitivity      -> fig_topomap_sensitivity.png
  E channel x time difference heatmap (hi-lo)     -> fig_channel_time_heatmap.png
  F raw EEG epochs + Chinese text examples        -> fig_eeg_text_examples.png
"""
from __future__ import annotations
import os, sys, glob, warnings
os.environ.setdefault("MPLCONFIGDIR","/tmp/mpl"); warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import spearmanr, rankdata

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"scripts"))
TBL=ROOT/"results/tables"; FIG=ROOT/"results/figures"; FIG.mkdir(parents=True,exist_ok=True)
EPO=ROOT/"data_cache"/"epochs"
CJK=fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")

plt.rcParams.update({"font.size":11,"axes.titlesize":12,"axes.labelsize":11,
    "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150,
    "axes.grid":True,"grid.alpha":0.25,"savefig.bbox":"tight"})
BLUE,RED,GREEN="#2c6fbb","#c0392b","#27ae60"

def partial_rank_resid(x, Z):
    xr=rankdata(x); Zr=np.column_stack([np.ones(len(xr))]+[rankdata(Z[:,j]) for j in range(Z.shape[1])])
    return xr-Zr@np.linalg.lstsq(Zr,xr,rcond=None)[0]

# ---------- A: decoding density (pooled folds, item-level) ----------
def fig_A():
    pe,pt=[],[]
    rhos=[]
    for fold in range(7):
        f=TBL/f"surprisal_cv_fold{fold}_preds_CogAlign_eeg_only.npz"
        if not f.exists(): continue
        d=np.load(f,allow_pickle=True)
        g=pd.DataFrame({"i":d["item_id"].astype(str),"p":d["pred"],"y":d["true"]}).groupby("i").mean()
        # z-score within fold so folds are comparable when pooled
        pz=(g["p"]-g["p"].mean())/(g["p"].std()+1e-9); yz=(g["y"]-g["y"].mean())/(g["y"].std()+1e-9)
        pe.append(pz.to_numpy()); pt.append(yz.to_numpy()); rhos.append(spearmanr(g["p"],g["y"]).correlation)
    P=np.concatenate(pe); Y=np.concatenate(pt)
    fig,ax=plt.subplots(figsize=(5.2,4.6))
    hb=ax.hexbin(Y,P,gridsize=34,cmap="viridis",mincnt=1,linewidths=0.2)
    z=np.polyfit(Y,P,1); xs=np.linspace(Y.min(),Y.max(),50)
    ax.plot(xs,np.polyval(z,xs),color=RED,lw=2.2,label="linear fit")
    cb=fig.colorbar(hb,ax=ax,shrink=0.85); cb.set_label("item count")
    ax.set_xlabel("True surprisal (z)"); ax.set_ylabel("Predicted surprisal (z)")
    ax.set_title(f"EEG decoding of LLM surprisal (item-level)\n"+r"7-fold $\rho$ = "+f"{np.mean(rhos):.3f} ± {np.std(rhos):.3f}")
    ax.legend(loc="upper left",frameon=False)
    fig.savefig(FIG/"fig_decoding_density.png"); plt.close(); print("A ok")

# ---------- B: CV forest/dot plot ----------
def fig_B():
    df=pd.read_csv(TBL/"surprisal_cv_full_per_fold.csv")
    models=["CogAlign_eeg_only","CogAlign_fusion","CogAlign_eye_only"]
    labels=["EEG-only","EEG+Eye","Eye-only"]; cols=[BLUE,RED,GREEN]
    metrics=[("trial_spearman","single-trial ρ"),("item_spearman","item-level ρ")]
    fig,axes=plt.subplots(1,2,figsize=(9.5,4.3),sharey=True)
    for ax,(mc,mt) in zip(axes,metrics):
        for i,(m,lab,c) in enumerate(zip(models,labels,cols)):
            v=df[df.model==m][mc].to_numpy(); y=np.full(len(v),i)+np.random.uniform(-0.08,0.08,len(v))
            ax.scatter(v,y,color=c,alpha=0.6,s=28,zorder=3)
            mu=v.mean(); ci=1.96*v.std(ddof=1)/np.sqrt(len(v))
            ax.errorbar(mu,i,xerr=ci,fmt="o",color="black",ms=7,capsize=4,zorder=4)
        ax.axvline(0,color="grey",lw=1,ls="--")
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        ax.set_xlabel(mt); ax.set_title(mt)
    axes[0].invert_yaxis()
    fig.suptitle("7-fold cross-validation (dots = folds, bar = mean ± 95% CI)",y=1.02)
    fig.savefig(FIG/"fig_cv_forest.png"); plt.close(); print("B ok")

# ---------- C: layer CKA ----------
def fig_C():
    d=pd.read_csv(TBL/"surprisal_blocked_fold0_layer_alignment.csv")
    fig,ax=plt.subplots(figsize=(6,4.2))
    ax.plot(d["layer"],d["cka_eeg"],marker="o",color=BLUE,lw=2,label="EEG embedding")
    ax.plot(d["layer"],d["cka_fused"],marker="s",color=RED,lw=2,label="EEG+Eye fused")
    pk=int(d.loc[d["cka_fused"].idxmax(),"layer"])
    ax.axvline(pk,color="grey",ls="--",lw=1); ax.text(pk+0.2,0.2,f"peak @ layer {pk}",rotation=90,va="bottom",color="grey")
    ax.set_xlabel("GPT-2-Chinese layer (0=embedding … 12=output)"); ax.set_ylabel("linear CKA (item-level)")
    ax.set_title("Representational alignment: EEG ↔ GPT-2 layers"); ax.legend(frameon=False)
    fig.savefig(FIG/"fig_layer_cka.png"); plt.close(); print("C ok")

# ---------- load item-averaged epochs ----------
def load_items():
    surp=pd.read_csv(sorted(glob.glob(str(ROOT/"data_cache"/"surprisal"/"surprisal_*.csv")))[0])
    sk={(str(r.book),int(r.run),int(r.row_idx)):float(r.surprisal) for r in surp.itertuples()}
    # accumulate sum and count per item for mean epoch
    item_sum={}; item_cnt={}; item_y={}; examples=[]
    chnames=None
    for npz in sorted(EPO.glob("*_0.5_30.npz")):
        d=np.load(npz,allow_pickle=True); X=d["X"].astype(np.float32); meta=pd.DataFrame(d["meta"])
        bk="book" if "book" in meta else "session"
        for k,row in enumerate(meta.itertuples()):
            b=str(getattr(row,bk)); run=int(row.run); ri=int(row.row_idx)
            s=sk.get((b,run,ri),np.nan)
            if not np.isfinite(s): continue
            it=f"{b}|{run}|{ri}"
            if it not in item_sum: item_sum[it]=X[k].copy(); item_cnt[it]=1; item_y[it]=s
            else: item_sum[it]+=X[k]; item_cnt[it]+=1
        if "sub-04" in npz.name and "LittlePrince" in npz.name and not examples:
            # keep a few single-trial example epochs + text
            for k,row in enumerate(meta.itertuples()):
                s=sk.get((str(getattr(row,bk)),int(row.run),int(row.row_idx)),np.nan)
                examples.append((str(row.text),s,X[k]))
    items=sorted(item_sum); E=np.stack([item_sum[i]/item_cnt[i] for i in items]); y=np.array([item_y[i] for i in items])
    return items,E,y,examples

# ---------- D + E + F ----------
def fig_DEF():
    items,E,y,examples=load_items()  # E: (n_items,128,128)
    # D: per-channel surprisal sensitivity = |corr(channel mean amplitude, surprisal)|
    chan_feat=E.mean(axis=2)  # (n_items,128) mean over normalized time
    sens=np.array([spearmanr(chan_feat[:,c],y).correlation for c in range(chan_feat.shape[1])])
    # topomap
    try:
        import mne; mne.set_log_level("ERROR")
        from build_epoch_cache import preproc_vhdr
        raw=mne.io.read_raw_brainvision(preproc_vhdr(Path("/data/my/ds004952"),"sub-04","LittlePrince",2),preload=False,verbose=False); raw.pick("eeg")
        info=mne.create_info(raw.ch_names[:len(sens)],250.,"eeg")
        info.set_montage(mne.channels.make_standard_montage("GSN-HydroCel-128"),on_missing="ignore",match_case=False)
        fig,ax=plt.subplots(figsize=(5,4.4))
        im,_=mne.viz.plot_topomap(sens,info,axes=ax,show=False,cmap="RdBu_r",vlim=(-np.nanmax(np.abs(sens)),np.nanmax(np.abs(sens))),contours=6)
        cb=fig.colorbar(im,ax=ax,shrink=0.8); cb.set_label("Spearman ρ (channel ↔ surprisal)")
        ax.set_title("Scalp map of surprisal sensitivity (item-level)")
        fig.savefig(FIG/"fig_topomap_sensitivity.png"); plt.close(); print("D ok")
    except Exception as e:
        print("D failed",e)
    # E: channel x time difference (high - low surprisal tercile)
    q1,q2=np.quantile(y,[1/3,2/3]); hi=E[y>=q2].mean(0); lo=E[y<=q1].mean(0); diff=hi-lo  # (128ch,128t)
    # order channels by sensitivity for readability
    order=np.argsort(sens)
    fig,ax=plt.subplots(figsize=(7,4.6))
    vmax=np.nanpercentile(np.abs(diff),98)
    im=ax.imshow(diff[order],aspect="auto",cmap="RdBu_r",vmin=-vmax,vmax=vmax,
                 extent=[0,1,0,128])
    cb=fig.colorbar(im,ax=ax); cb.set_label("Δ amplitude (high − low surprisal), a.u.")
    ax.set_xlabel("Normalized within-row time"); ax.set_ylabel("EEG channel (sorted by sensitivity)")
    ax.set_title("Channel × time EEG difference map\n(high vs low surprisal items)")
    ax.grid(False)
    fig.savefig(FIG/"fig_channel_time_heatmap.png"); plt.close(); print("E ok")
    # F: raw EEG epochs + text for a high and a low surprisal example
    ex=[e for e in examples if np.isfinite(e[1]) and len(e[0])>=4]
    ex_sorted=sorted(ex,key=lambda t:t[1])
    lowex=ex_sorted[len(ex_sorted)//10]; hiex=ex_sorted[-len(ex_sorted)//10]
    chans=[0,16,32,48,64,80,96,120]
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    for ax,(txt,s,epo),tag,col in zip(axes,[lowex,hiex],["low surprisal","high surprisal"],[GREEN,RED]):
        t=np.linspace(0,1,epo.shape[1])
        for j,ch in enumerate(chans):
            ax.plot(t,epo[ch]/ (np.abs(epo[ch]).max()+1e-6)*0.8 + j,color=col,lw=0.9)
        ax.set_yticks(range(len(chans))); ax.set_yticklabels([f"ch{c}" for c in chans])
        ax.set_xlabel("Normalized within-row time"); ax.grid(False)
        ax.set_title(f"{tag} (surprisal={s:.1f})")
        ax.text(0.5,len(chans)+0.2,txt[:30],fontproperties=CJK,ha="center",va="bottom",fontsize=13)
    fig.suptitle("Example row EEG (normalized) with the read Chinese text",y=1.04)
    fig.savefig(FIG/"fig_eeg_text_examples.png"); plt.close(); print("F ok")

for fn in (fig_A,fig_B,fig_C,fig_DEF):
    try: fn()
    except Exception as e: print(fn.__name__,"ERROR",e)
print("figures v2 done")
