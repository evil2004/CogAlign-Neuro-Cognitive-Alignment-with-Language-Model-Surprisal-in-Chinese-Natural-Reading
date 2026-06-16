#!/usr/bin/env python
"""TOKEN BRANCH (separate; does not touch row-level pipeline).
Build a fixation table per run: detect fixations from raw gaze (I-VT), and map
each fixation to a character index within its row via the monospaced-Chinese
assumption (char i occupies horizontal fraction [i/N,(i+1)/N] of the gaze span
seen in that row). Output: data_cache/fixations/{sub}_{book}_run-{rr}_fix.csv
columns: subject,book,run,row_idx,char_idx,fix_onset,fix_dur,gaze_x,n_char
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from cogalign.config import ExperimentConfig
from cogalign.eye import parse_gaze_from_rar, eye_rar_path
from cogalign.events import safe_read_events, raw_events_path, pair_rows_rowe

DR=Path("/data/my/ds004952")

def detect_fixations(seg: pd.DataFrame):
    """I-VT-ish fixation detection on a row segment; returns list of (onset,dur,xmean)."""
    v=seg.dropna(subset=["gaze_x","gaze_y"])
    if len(v)<3: return []
    t=v["timestamp"].to_numpy(float); x=v["gaze_x"].to_numpy(float); y=v["gaze_y"].to_numpy(float)
    dt=np.diff(t); dt[dt<=0]=np.nanmedian(dt[dt>0]) if np.any(dt>0) else 0.02
    dist=np.sqrt(np.diff(x)**2+np.diff(y)**2); vel=dist/np.maximum(dt,1e-6)
    is_sacc=vel>1.2
    out=[]; i=0
    while i<len(is_sacc):
        j=i
        while j<len(is_sacc) and is_sacc[j]==is_sacc[i]: j+=1
        dur=float(np.nansum(dt[i:j]))
        if (not is_sacc[i]) and dur>=0.08:
            out.append((float(t[i]),dur,float(np.nanmean(x[i:j+1]))))
        i=j
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--subjects",nargs="+",required=True)
    ap.add_argument("--books",nargs="+",default=["LittlePrince"]); a=ap.parse_args()
    out_dir=ROOT/"data_cache"/"fixations"; out_dir.mkdir(parents=True,exist_ok=True)
    # row text from epoch cache meta (already aligned)
    for sub in a.subjects:
        for book in a.books:
            npz=ROOT/"data_cache"/"epochs"/f"epochs_{sub}_{book}_0.5_30.npz"
            if not npz.exists(): print("skip",sub,book,"no epoch cache",flush=True); continue
            meta=pd.DataFrame(np.load(npz,allow_pickle=True)["meta"])
            meta["run"]=meta["run"].astype(int); meta["row_idx"]=meta["row_idx"].astype(int); meta["text"]=meta["text"].astype(str)
            for run in sorted(meta["run"].unique()):
                op=out_dir/f"{sub}_{book}_run-{run:02d}_fix.csv"
                if op.exists(): print("have",op.name,flush=True); continue
                ev=safe_read_events(raw_events_path(DR,sub,book,int(run)))
                pairs=pair_rows_rowe(ev)
                gaze=parse_gaze_from_rar(eye_rar_path(DR,sub,book,int(run)))
                if len(gaze)==0: print("no gaze",sub,book,run,flush=True); continue
                rows=[]
                rtext={int(r.row_idx):r.text for r in meta[meta.run==run].itertuples()}
                for _,p in pairs.iterrows():
                    ri=int(p["row_idx"]); txt=rtext.get(ri,"")
                    N=len(txt)
                    if N<1: continue
                    seg=gaze[(gaze["timestamp"]>=p["start"])&(gaze["timestamp"]<p["end"])]
                    fix=detect_fixations(seg)
                    if not fix: continue
                    xs=np.array([f[2] for f in fix]); 
                    x0,x1=np.nanmin(xs),np.nanmax(xs)
                    span=max(x1-x0,1e-6)
                    for onset,dur,xm in fix:
                        ci=int(np.clip(np.floor((xm-x0)/span*N),0,N-1))
                        rows.append(dict(subject=sub,book=book,run=int(run),row_idx=ri,
                            char_idx=ci,char=txt[ci],fix_onset=onset,fix_dur=dur,gaze_x=xm,n_char=N))
                pd.DataFrame(rows).to_csv(op,index=False)
                print(f"saved {op.name}: {len(rows)} fixations",flush=True)

if __name__=="__main__": main()
