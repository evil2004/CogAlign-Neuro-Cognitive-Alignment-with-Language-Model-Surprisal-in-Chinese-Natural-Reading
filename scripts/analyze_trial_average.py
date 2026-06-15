#!/usr/bin/env python
"""Iteration A: item-level trial-averaged surprisal decoding (no retrain).

Surprisal is a per-item property; ~10 subjects read each item. Averaging the
fusion model's per-trial predictions across readers of the same item_id denoises
the estimate (classic ERP SNR gain) and is standard in reading-EEG work.
Reports pooled single-trial vs item-averaged Spearman/Pearson on the TEST split.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cogalign.config import TASK_TYPE_SHIFT_REGRESSION, ExperimentConfig, Paths, default_early_stop_metric
from cogalign.data import prepare_data, PairDataset, sample_split_indices
from cogalign.labels import NO_LABEL
from cogalign.surprisal import compute_row_surprisal, attach_surprisal
from cogalign.model import CogAlign
from cogalign.config import EYE_FEATURE_NAMES
from torch.utils.data import DataLoader

RUN = "surprisal_blocked_fold0"

cfg = ExperimentConfig(paths=Paths(project_root=ROOT), run_name=RUN, protocol="blocked", fold=0,
                       task_type=TASK_TYPE_SHIFT_REGRESSION, use_semantic_shift=True, lambda_shift=1.0,
                       early_stop_metric=default_early_stop_metric(TASK_TYPE_SHIFT_REGRESSION), device="cuda")
data = prepare_data(cfg)
res = compute_row_surprisal(data.meta, cache_dir=cfg.paths.cache_dir, device="cuda")
meta = attach_surprisal(data.meta, res)
s = meta["surprisal"].to_numpy(float); valid = np.isfinite(s)
tr = valid & (meta["split"].to_numpy() == "train")
mu, sd = float(np.nanmean(s[tr])), float(np.nanstd(s[tr])) + 1e-8
meta["semantic_shift"] = np.where(valid, (s - mu) / sd, np.nan)
meta["semantic_shift_valid"] = valid
q1, q2 = np.nanquantile(s[tr], [1/3, 2/3])
cls = np.full(len(meta), NO_LABEL, int); cls[valid] = np.digitize(s[valid], [q1, q2]); meta["y_cogload"] = cls
data.meta = meta

model = CogAlign(n_eye_features=len(EYE_FEATURE_NAMES), n_subjects=len(data.subject_to_idx),
                 embed_dim=cfg.embed_dim, text_dim=cfg.text_dim, n_channels=cfg.eeg_channels,
                 use_eeg=True, use_eye=True, subject_grl_lambda=cfg.subject_grl_lambda,
                 use_semantic_shift=True).to("cuda")
model.load_state_dict(torch.load(cfg.paths.model_dir / f"{RUN}_fusion.pt", map_location="cuda"))
model.eval()

idx = sample_split_indices(data.meta, "test", cfg.max_samples_per_split, cfg.seed + 11)
ds = PairDataset(data, idx, seed=cfg.seed + 11)
loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)
items, preds, trues = [], [], []
with torch.no_grad():
    for b in loader:
        bb = {k: v.to("cuda") for k, v in b.items()}
        out = model(bb["eeg"], bb["eye"], bb["text_pos"], bb["text_neg"])
        keep = (bb["cogload_mask"] > 0).cpu().numpy()
        sidx = b["index"].numpy()[keep]
        items.append(data.meta.iloc[sidx]["item_id"].to_numpy())
        preds.append(out["semantic_shift_pred"].cpu().numpy()[keep])
        trues.append(bb["semantic_shift"].cpu().numpy()[keep])
items = np.concatenate(items); pred = np.concatenate(preds); true = np.concatenate(trues)
df = pd.DataFrame({"item_id": items, "pred": pred, "true": true})
g = df.groupby("item_id").agg(pred=("pred","mean"), true=("true","mean"), n=("pred","size")).reset_index()
lines = [
 f"single-trial: n={len(df)} spearman={spearmanr(df.pred,df.true).correlation:.3f} pearson={pearsonr(df.pred,df.true)[0]:.3f}",
 f"item-averaged: n_items={len(g)} mean_readers={g.n.mean():.1f} spearman={spearmanr(g.pred,g.true).correlation:.3f} pearson={pearsonr(g.pred,g.true)[0]:.3f}",
]
g.to_csv(cfg.paths.table_dir / f"{RUN}_item_averaged.csv", index=False)
Path(cfg.paths.log_dir / f"{RUN}_trial_average.txt").write_text("\n".join(lines))
print("\n".join(lines))
