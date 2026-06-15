#!/usr/bin/env python
"""Confound-controlled decoding analysis (fold 0 fusion model).

Shows EEG+Eye decode surprisal BEYOND low-level confounds (row length n_char,
reading duration dur). Computes raw Spearman and partial Spearman of model
prediction vs true surprisal after residualizing BOTH on the confounds (rank
space). A partial rho that stays clearly positive means the neural/eye signal is
not merely length/time.
"""
from __future__ import annotations
import os, sys
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cogalign")
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"scripts"))
RUN="surprisal_blocked_fold0"
from cogalign.config import TASK_TYPE_SHIFT_REGRESSION, EYE_FEATURE_NAMES, ExperimentConfig, Paths, default_early_stop_metric
from cogalign.data import prepare_data, PairDataset, sample_split_indices
from cogalign.model import CogAlign
from run_surprisal import apply_surprisal_target
from torch.utils.data import DataLoader

def partial_spearman(x, y, Z):
    """Spearman of x,y after removing linear effect of confounds Z (rank space)."""
    xr, yr = rankdata(x), rankdata(y)
    Zr = np.column_stack([rankdata(Z[:,j]) for j in range(Z.shape[1])])
    Zr = np.column_stack([np.ones(len(xr)), Zr])
    bx,_,_,_ = np.linalg.lstsq(Zr, xr, rcond=None)
    by,_,_,_ = np.linalg.lstsq(Zr, yr, rcond=None)
    rx, ry = xr - Zr@bx, yr - Zr@by
    if np.std(rx)<1e-9 or np.std(ry)<1e-9: return float("nan")
    return float(np.corrcoef(rx, ry)[0,1])

cfg = ExperimentConfig(paths=Paths(project_root=ROOT), run_name=RUN, protocol="blocked", fold=0,
    task_type=TASK_TYPE_SHIFT_REGRESSION, use_semantic_shift=True, device="cuda",
    early_stop_metric=default_early_stop_metric(TASK_TYPE_SHIFT_REGRESSION))
data = prepare_data(cfg); data,res = apply_surprisal_target(data, cfg.paths.cache_dir, "cuda")
dev=torch.device("cuda")
model=CogAlign(n_eye_features=len(EYE_FEATURE_NAMES), n_subjects=len(data.subject_to_idx),
    embed_dim=cfg.embed_dim, text_dim=cfg.text_dim, n_channels=cfg.eeg_channels,
    use_eeg=True, use_eye=True, subject_grl_lambda=cfg.subject_grl_lambda, use_semantic_shift=True).to(dev)
model.load_state_dict(torch.load(cfg.paths.model_dir/f"{RUN}_fusion.pt", map_location=dev)); model.eval()

idx=sample_split_indices(data.meta,"test",cfg.max_samples_per_split,cfg.seed+11)
ds=PairDataset(data,idx,seed=cfg.seed+11); loader=DataLoader(ds,batch_size=cfg.batch_size,shuffle=False)
P,T,IDX=[],[],[]
with torch.no_grad():
    for b in loader:
        keep=(b["cogload_mask"]>0).numpy()
        o=model(b["eeg"].to(dev),b["eye"].to(dev),b["text_pos"].to(dev),b["text_neg"].to(dev))
        P.append(o["semantic_shift_pred"].cpu().numpy()[keep]); T.append(b["semantic_shift"].numpy()[keep]); IDX.append(b["index"].numpy()[keep])
P=np.concatenate(P); T=np.concatenate(T); IDX=np.concatenate(IDX)
meta=data.meta.iloc[IDX]; nchar=meta["n_char"].to_numpy(float); dur=meta["dur"].to_numpy(float)

raw=spearmanr(P,T).correlation
rows=[{"analysis":"raw","partial_spearman":float(raw),"controls":"none"}]
rows.append({"analysis":"partial","partial_spearman":partial_spearman(P,T,nchar[:,None]),"controls":"n_char"})
rows.append({"analysis":"partial","partial_spearman":partial_spearman(P,T,dur[:,None]),"controls":"dur"})
rows.append({"analysis":"partial","partial_spearman":partial_spearman(P,T,np.column_stack([nchar,dur])),"controls":"n_char+dur"})
df=pd.DataFrame(rows); df.to_csv(cfg.paths.table_dir/f"{RUN}_confound_partial.csv",index=False)
print(df.to_string(index=False))
print("saved", cfg.paths.table_dir/f"{RUN}_confound_partial.csv")
