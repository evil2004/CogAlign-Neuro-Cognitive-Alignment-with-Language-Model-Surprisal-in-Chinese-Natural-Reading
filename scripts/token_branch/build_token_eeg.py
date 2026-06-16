#!/usr/bin/env python
"""Extract proportional-onset-locked EEG window features per token.
Windows: N400 [0.2,0.6]s, P600 [0.5,0.8]s, baseline [-0.1,0]s. Compact per-channel
mean-amplitude features. Writes results_token/tables/token_eeg_<subj>_<book>.npz."""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"scripts"))
from build_epoch_cache import preproc_vhdr, list_runs

WINS = {"N400": (0.2,0.6), "P600": (0.5,0.8)}; BASE=(-0.1,0.0)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", required=True)
    ap.add_argument("--books", nargs="+", default=["LittlePrince","GarnettDream"])
    ap.add_argument("--data-root", default="/data/my/ds004952")
    ap.add_argument("--token-table", default=str(ROOT/"results_token"/"tables"/"token_table.csv"))
    args=ap.parse_args()
    root=Path(args.data_root)
    tab=pd.read_csv(args.token_table)
    import mne; mne.set_log_level("ERROR")
    for subj in args.subjects:
        feats=[]; meta=[]
        for book in args.books:
            for run in list_runs(root, subj, book):
                vhdr=preproc_vhdr(root,subj,book,run)
                if not vhdr.exists(): continue
                sub=tab[(tab.subject==subj)&(tab.book==book)&(tab.run==run)]
                if sub.empty: continue
                try:
                    raw=mne.io.read_raw_brainvision(vhdr,preload=True,verbose=False)
                except Exception as exc:
                    print(f"[eeg] skip {subj} {book} run-{run}: {exc}",flush=True); continue
                raw.pick("eeg")
                data=raw.get_data()*1e6; sf=float(raw.info["sfreq"]); T=data.shape[1]
                for _,t in sub.iterrows():
                    on=float(t["onset"]); o=int(on*sf)
                    b0,b1=int((on+BASE[0])*sf),int((on+BASE[1])*sf)
                    if b0<0 or o<0: continue
                    base=data[:,max(b0,0):max(b1,1)].mean(1,keepdims=True) if b1>b0 else 0.0
                    fv=[]
                    ok=True
                    for w0,w1 in WINS.values():
                        s0,s1=int((on+w0)*sf),int((on+w1)*sf)
                        if s1>T: ok=False; break
                        fv.append((data[:,s0:s1]-base).mean(1))
                    if not ok: continue
                    feats.append(np.concatenate(fv).astype(np.float32))
                    meta.append((subj,book,run,int(t["row_idx"]),t["item_id"],float(t["surprisal"])))
        if not feats: print(f"[eeg] {subj}: no tokens"); continue
        X=np.stack(feats); md=pd.DataFrame(meta,columns=["subject","book","run","row_idx","item_id","surprisal"])
        out=ROOT/"results_token"/"tables"/f"token_eeg_{subj}.npz"
        np.savez_compressed(out, X=X, **{c:md[c].to_numpy() for c in md.columns})
        print(f"[eeg] {subj}: tokens={len(X)} feat_dim={X.shape[1]} -> {out.name}", flush=True)

if __name__=="__main__":
    main()
