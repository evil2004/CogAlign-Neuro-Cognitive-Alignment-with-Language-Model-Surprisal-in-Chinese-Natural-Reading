#!/usr/bin/env python
"""Layer-wise EEG/fused <-> GPT-2 representational alignment (CKA).

Uses the cached GPT-2-Chinese hidden states under data_cache/lm_features when
available. This keeps the analysis reproducible without re-downloading or
rescoring the language model.
"""
from __future__ import annotations
import os, sys
os.environ.setdefault("MPLCONFIGDIR","/tmp/matplotlib-cogalign")
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"scripts"))
RUN="surprisal_blocked_fold0"
from cogalign.config import TASK_TYPE_SHIFT_REGRESSION, EYE_FEATURE_NAMES, ExperimentConfig, Paths, default_early_stop_metric
from cogalign.data import prepare_data, PairDataset, sample_split_indices
from cogalign.model import CogAlign, linear_cka
from cogalign.lm_features import build_feature_index, compute_lm_features
from run_surprisal import apply_surprisal_target
from torch.utils.data import DataLoader

dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg=ExperimentConfig(paths=Paths(project_root=ROOT), run_name=RUN, protocol="blocked", fold=0,
    task_type=TASK_TYPE_SHIFT_REGRESSION, use_semantic_shift=True, device=str(dev),
    early_stop_metric=default_early_stop_metric(TASK_TYPE_SHIFT_REGRESSION))
data=prepare_data(cfg); data,res=apply_surprisal_target(data, cfg.paths.cache_dir, str(dev))
model=CogAlign(n_eye_features=len(EYE_FEATURE_NAMES), n_subjects=len(data.subject_to_idx),
    embed_dim=cfg.embed_dim, text_dim=cfg.text_dim, n_channels=cfg.eeg_channels,
    use_eeg=True, use_eye=True, subject_grl_lambda=cfg.subject_grl_lambda, use_semantic_shift=True).to(dev)
model.load_state_dict(torch.load(cfg.paths.model_dir/f"{RUN}_fusion.pt",map_location=dev)); model.eval()

# EEG/fused embeddings on test rows
idx=sample_split_indices(data.meta,"test",cfg.max_samples_per_split,cfg.seed+11)
ds=PairDataset(data,idx,seed=cfg.seed+11); loader=DataLoader(ds,batch_size=cfg.batch_size,shuffle=False)
EZ,FZ,IDX=[],[],[]
with torch.no_grad():
    for b in loader:
        keep=(b["cogload_mask"]>0).numpy()
        enc=model.encode(b["eeg"].to(dev),b["eye"].to(dev))
        EZ.append(enc["eeg_z"].cpu().numpy()[keep]); FZ.append(enc["fused_z"].cpu().numpy()[keep]); IDX.append(b["index"].numpy()[keep])
EZ=np.concatenate(EZ); FZ=np.concatenate(FZ); IDX=np.concatenate(IDX)
meta=data.meta.iloc[IDX].copy()
items=meta["item_id"].astype(str).to_numpy()

lm_res=compute_lm_features(meta, cache_dir=cfg.paths.cache_dir, context_tokens=192, device=str(dev))
lm_idx=build_feature_index(lm_res, meta)
keep=lm_idx>=0
EZ,FZ,meta,items,lm_idx=EZ[keep],FZ[keep],meta.iloc[keep],items[keep],lm_idx[keep]
layer_rows=lm_res.layer_feats[lm_idx]
L=layer_rows.shape[1]

def item_mean(M):
    g=pd.DataFrame(M)
    g["item"]=items
    return g.groupby("item").mean()

EZi=item_mean(EZ)
FZi=item_mean(FZ).loc[EZi.index]

rows=[]
for l in range(L):
    Yl=item_mean(layer_rows[:,l,:]).loc[EZi.index].to_numpy()
    cka_e=float(linear_cka(torch.tensor(EZi.to_numpy()),torch.tensor(Yl)))
    cka_f=float(linear_cka(torch.tensor(FZi.to_numpy()),torch.tensor(Yl)))
    rows.append({"layer":l,"cka_eeg":cka_e,"cka_fused":cka_f})
    print(f"layer {l}: CKA(eeg)={cka_e:.3f} CKA(fused)={cka_f:.3f}",flush=True)
out=pd.DataFrame(rows); out.to_csv(cfg.paths.table_dir/f"{RUN}_layer_alignment.csv",index=False)
plt.figure(figsize=(7,4))
plt.plot(out["layer"],out["cka_eeg"],marker="o",label="EEG embedding")
plt.plot(out["layer"],out["cka_fused"],marker="s",label="fused embedding")
plt.xlabel("GPT-2-Chinese layer (0=embed .. 12)"); plt.ylabel("linear CKA (item-level)")
plt.title("EEG <-> GPT-2 layer-wise representational alignment"); plt.legend(); plt.tight_layout()
plt.savefig(cfg.paths.fig_dir/f"{RUN}_layer_alignment.png",dpi=150); plt.close()
best=out.loc[out["cka_eeg"].idxmax()]
print(f"\nbest EEG-aligned layer = {int(best['layer'])} (CKA={best['cka_eeg']:.3f})")
print("saved layer_alignment.csv/.png")
