#!/usr/bin/env python
"""Explainability for the surprisal fusion model (Phase 8 / tasks 9.1, 9.2).

Loads the saved fusion checkpoint and computes:
 - EEG time-window occlusion saliency (drop in TEST Spearman when a time window is zeroed),
 - Eye-feature permutation importance (drop in TEST Spearman when a feature is shuffled),
 - qualitative high/low surprisal case studies (text + true + predicted).
Outputs CSVs + figures under results/.
"""
from __future__ import annotations

import os, sys
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cogalign")
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
RUN = "surprisal_blocked_fold0"

from cogalign.config import TASK_TYPE_SHIFT_REGRESSION, EYE_FEATURE_NAMES, ExperimentConfig, Paths, default_early_stop_metric
from cogalign.data import prepare_data, PairDataset, sample_split_indices
from cogalign.model import CogAlign
from run_surprisal import apply_surprisal_target
from torch.utils.data import DataLoader

cfg = ExperimentConfig(paths=Paths(project_root=ROOT), run_name=RUN, protocol="blocked", fold=0,
    task_type=TASK_TYPE_SHIFT_REGRESSION, use_semantic_shift=True, device="cuda",
    early_stop_metric=default_early_stop_metric(TASK_TYPE_SHIFT_REGRESSION))
data = prepare_data(cfg)
data, res = apply_surprisal_target(data, cfg.paths.cache_dir, "cuda")
dev = torch.device("cuda")
model = CogAlign(n_eye_features=len(EYE_FEATURE_NAMES), n_subjects=len(data.subject_to_idx),
                 embed_dim=cfg.embed_dim, text_dim=cfg.text_dim, n_channels=cfg.eeg_channels,
                 use_eeg=True, use_eye=True, subject_grl_lambda=cfg.subject_grl_lambda,
                 use_semantic_shift=True).to(dev)
model.load_state_dict(torch.load(cfg.paths.model_dir / f"{RUN}_fusion.pt", map_location=dev)); model.eval()

idx = sample_split_indices(data.meta, "test", cfg.max_samples_per_split, cfg.seed + 11)
ds = PairDataset(data, idx, seed=cfg.seed + 11)
loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)
EEG, EYE, TXT, TRUE, SUBJ, IDXs = [], [], [], [], [], []
with torch.no_grad():
    for b in loader:
        keep = (b["cogload_mask"] > 0).numpy()
        EEG.append(b["eeg"].numpy()[keep]); EYE.append(b["eye"].numpy()[keep])
        TXT.append(b["text_pos"].numpy()[keep]); TRUE.append(b["semantic_shift"].numpy()[keep])
        IDXs.append(b["index"].numpy()[keep])
EEG=np.concatenate(EEG); EYE=np.concatenate(EYE); TXT=np.concatenate(TXT); TRUE=np.concatenate(TRUE); IDXs=np.concatenate(IDXs)

def predict(eeg, eye):
    out=[]
    with torch.no_grad():
        for s in range(0,len(eeg),cfg.batch_size):
            o=model(torch.tensor(eeg[s:s+cfg.batch_size],device=dev),
                    torch.tensor(eye[s:s+cfg.batch_size],device=dev),
                    torch.tensor(TXT[s:s+cfg.batch_size],device=dev))
            out.append(o["semantic_shift_pred"].cpu().numpy())
    return np.concatenate(out)

base_pred = predict(EEG, EYE); base = spearmanr(base_pred, TRUE).correlation
print(f"base test spearman={base:.4f}")

# --- EEG time-window occlusion saliency (8 windows of 16 samples) ---
rows=[]
for w in range(8):
    e=EEG.copy(); e[:,:,w*16:(w+1)*16]=0.0
    rows.append({"window":w,"t_start":w*16,"t_end":(w+1)*16,"spearman":float(spearmanr(predict(e,EYE),TRUE).correlation),"drop":float(base-spearmanr(predict(e,EYE),TRUE).correlation)})
tw=pd.DataFrame(rows); tw.to_csv(cfg.paths.table_dir/f"{RUN}_time_saliency.csv",index=False)
plt.figure(figsize=(7,3)); plt.plot(tw["window"],tw["drop"],marker="o"); plt.xlabel("EEG time window (of 8)"); plt.ylabel("Spearman drop when occluded"); plt.title("EEG time-window saliency (surprisal)"); plt.tight_layout(); plt.savefig(cfg.paths.fig_dir/f"{RUN}_time_saliency.png",dpi=150); plt.close()

# --- Eye-feature permutation importance ---
rng=np.random.default_rng(cfg.seed); rows=[]
for j,name in enumerate(EYE_FEATURE_NAMES):
    drops=[]
    for _ in range(5):
        e=EYE.copy(); e[:,j]=rng.permutation(e[:,j]); drops.append(base-spearmanr(predict(EEG,e),TRUE).correlation)
    rows.append({"eye_feature":name,"mean_drop":float(np.mean(drops)),"std_drop":float(np.std(drops))})
ei=pd.DataFrame(rows).sort_values("mean_drop",ascending=False); ei.to_csv(cfg.paths.table_dir/f"{RUN}_eye_importance.csv",index=False)
plt.figure(figsize=(8,3)); plt.bar(ei["eye_feature"],ei["mean_drop"]); plt.xticks(rotation=60,ha="right"); plt.ylabel("Spearman drop"); plt.title("Eye-feature permutation importance (surprisal)"); plt.tight_layout(); plt.savefig(cfg.paths.fig_dir/f"{RUN}_eye_importance.png",dpi=150); plt.close()

# --- case studies: extreme/correct/error ---
meta=data.meta.iloc[IDXs].reset_index(drop=True)
cs=pd.DataFrame({"text":meta["text"].values,"book":meta["book"].values,"subject":meta["subject"].values,
                "true_surprisal_z":TRUE,"pred_z":base_pred,"abs_err":np.abs(TRUE-base_pred)})
hi=cs.nlargest(5,"true_surprisal_z"); lo=cs.nsmallest(5,"true_surprisal_z")
best=cs.nsmallest(5,"abs_err"); worst=cs.nlargest(5,"abs_err")
for d,tag in ((hi,"high_surprisal"),(lo,"low_surprisal"),(best,"best_pred"),(worst,"worst_pred")):
    d.assign(case=tag).to_csv(cfg.paths.table_dir/f"{RUN}_cases_{tag}.csv",index=False)
print("time saliency:\n", tw[["window","drop"]].to_string(index=False))
print("eye importance:\n", ei.to_string(index=False))
print("explainability done")
