#!/usr/bin/env python
"""TOKEN BRANCH: fixation-locked EEG decoding of per-character surprisal.
Aligns fixation onsets (raw/gaze clock) to preproc-EEG time via per-row
raw<->preproc event correspondence, extracts N400/P600 window features, and
runs ridge item-disjoint CV. Writes results_token/tables/fixation_decode_summary.csv.
Does NOT touch row-level results."""
from __future__ import annotations
import sys, glob, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
warnings.filterwarnings("ignore")
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"scripts"))
from cogalign.events import safe_read_events, raw_events_path, preproc_events_path, pair_rows_rowe
from build_epoch_cache import preproc_vhdr
DR=Path("/data/my/ds004952")
WINS={"N400":(0.2,0.6),"P600":(0.5,0.8)}; BASE=(-0.1,0.0)
RNG=np.random.default_rng(2026)

def row_offsets(sub,book,run):
    """row_idx -> (raw_start, pre_start) to map gaze->preproc time."""
    rp=pair_rows_rowe(safe_read_events(raw_events_path(DR,sub,book,run)))
    pp=pair_rows_rowe(safe_read_events(preproc_events_path(DR,sub,book,run)))
    d={}
    rpm={int(r.row_idx):float(r.start) for r in rp.itertuples()}
    ppm={int(r.row_idx):float(r.start) for r in pp.itertuples()}
    for ri in rpm:
        if ri in ppm: d[ri]=(rpm[ri],ppm[ri])
    return d

def main():
    import mne; mne.set_log_level("ERROR")
    book="LittlePrince"
    surp=pd.read_csv(ROOT/"data_cache"/f"char_surprisal_{book}.csv")
    sk={(int(r.run),int(r.row_idx),int(r.char_idx)):float(r.char_surprisal) for r in surp.itertuples()}
    feats=[]; meta=[]
    for fcsv in sorted(glob.glob(str(ROOT/"data_cache"/"fixations"/f"*_{book}_run-*_fix.csv"))):
        fx=pd.read_csv(fcsv)
        if fx.empty: continue
        sub=str(fx["subject"].iloc[0]); run=int(fx["run"].iloc[0])
        vhdr=preproc_vhdr(DR,sub,book,run)
        if not vhdr.exists(): continue
        try: raw=mne.io.read_raw_brainvision(vhdr,preload=True,verbose=False)
        except Exception as e: print("skip",sub,run,e,flush=True); continue
        raw.pick("eeg"); data=raw.get_data()*1e6; sf=float(raw.info["sfreq"]); T=data.shape[1]
        offs=row_offsets(sub,book,run)
        for r in fx.itertuples():
            ri=int(r.row_idx); key=(run,ri,int(r.char_idx))
            if ri not in offs or key not in sk: continue
            raw_s,pre_s=offs[ri]; on=pre_s+(float(r.fix_onset)-raw_s)
            o=int(on*sf); b0,b1=int((on+BASE[0])*sf),int((on+BASE[1])*sf)
            if b0<0 or int((on+0.8)*sf)>=T: continue
            base=data[:,b0:b1].mean(1,keepdims=True) if b1>b0 else 0.0
            fv=[]
            for w0,w1 in WINS.values():
                fv.append((data[:,int((on+w0)*sf):int((on+w1)*sf)]-base).mean(1))
            feats.append(np.concatenate(fv).astype(np.float32))
            meta.append((sub,run,ri,int(r.char_idx),f"{book}|{run}|{ri}",sk[key]))
        print(f"{sub} run{run}: cum_fix={len(feats)}",flush=True)
    X=np.stack(feats); md=pd.DataFrame(meta,columns=["subject","run","row_idx","char_idx","item_id","surprisal"])
    print(f"[fix-decode] tokens={len(X)} dim={X.shape[1]}",flush=True)
    # item-disjoint blocked CV by item
    items=md.drop_duplicates("item_id").sort_values(["run","row_idx"])["item_id"].to_numpy()
    blocks=np.array_split(items,7); itm2blk={}
    for b,ch in enumerate(blocks):
        for it in ch: itm2blk[it]=b
    md["blk"]=md["item_id"].map(itm2blk); subj=md["subject"].to_numpy(); y=md["surprisal"].to_numpy(float)
    rows=[]
    for fold in range(7):
        te=md["blk"].to_numpy()==fold; tr=~te
        Xn=X.copy()
        for s in np.unique(subj):
            m=subj==s; t=m&tr
            mu,sd=(X[t].mean(0),X[t].std(0)+1e-6) if t.sum()>5 else (X[m].mean(0),X[m].std(0)+1e-6)
            Xn[m]=(X[m]-mu)/sd
        r=Ridge(alpha=100.0); r.fit(Xn[tr],y[tr]); p=r.predict(Xn[te])
        tok=spearmanr(p,y[te]).correlation
        g=pd.DataFrame({"i":md.loc[te,"item_id"].to_numpy(),"p":p,"y":y[te]}).groupby("i").mean()
        rr=spearmanr(g["p"],g["y"]).correlation
        rows.append({"fold":fold,"token_rho":tok,"row_rho":rr,"n":int(te.sum())})
        print(f"fold{fold}: token_rho={tok:.3f} row_rho={rr:.3f}",flush=True)
    df=pd.DataFrame(rows); df.to_csv(ROOT/"results_token"/"tables"/"fixation_decode_summary.csv",index=False)
    print(f"\nMEAN token_rho={df.token_rho.mean():.3f}+/-{df.token_rho.std():.3f}  row_rho={df.row_rho.mean():.3f}+/-{df.row_rho.std():.3f}")
    print("frozen row-level baseline = 0.310")
if __name__=="__main__": main()
