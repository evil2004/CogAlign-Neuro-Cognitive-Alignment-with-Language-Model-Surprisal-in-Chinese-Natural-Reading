"""Evaluation helpers for the surprisal regression experiment (Iteration 1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

from .data import PairDataset, sample_split_indices


@torch.no_grad()
def predict_test_shift(cfg, data, model):
    """Return per-sample (subject, pred, true) for the TEST split shift head."""
    device = next(model.parameters()).device
    model.eval()
    idx = sample_split_indices(data.meta, "test", cfg.max_samples_per_split, cfg.seed + 11)
    ds = PairDataset(data, idx, seed=cfg.seed + 11)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)
    subs, preds, trues = [], [], []
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        out = model(b["eeg"], b["eye"], b["text_pos"], b["text_neg"])
        if "semantic_shift_pred" not in out:
            continue
        keep = b["cogload_mask"] > 0
        if not bool(keep.any()):
            continue
        preds.append(out["semantic_shift_pred"][keep].cpu().numpy())
        trues.append(b["semantic_shift"][keep].cpu().numpy())
        subs.append(batch["subject"].numpy()[keep.cpu().numpy()])
    if not preds:
        return np.array([]), np.array([]), np.array([])
    return (np.concatenate(subs), np.concatenate(preds), np.concatenate(trues))


def corr_with_ci(subject, pred, true, n_boot=1000, seed=2026):
    """Spearman/Pearson with subject-level bootstrap 95% CI."""
    if pred.size < 3 or np.unique(pred).size < 2 or np.unique(true).size < 2:
        return dict(spearman=float("nan"), pearson=float("nan"),
                    spearman_ci_low=float("nan"), spearman_ci_high=float("nan"), n=int(pred.size))
    rho = float(spearmanr(pred, true).correlation)
    r = float(pearsonr(pred, true)[0])
    rng = np.random.default_rng(seed)
    groups = np.unique(subject)
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(groups, size=len(groups), replace=True)
        mask = np.concatenate([np.flatnonzero(subject == g) for g in samp])
        if np.unique(pred[mask]).size < 2 or np.unique(true[mask]).size < 2:
            continue
        boots.append(spearmanr(pred[mask], true[mask]).correlation)
    lo, hi = (float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975))) if boots else (float("nan"), float("nan"))
    return dict(spearman=rho, pearson=r, spearman_ci_low=lo, spearman_ci_high=hi, n=int(pred.size))


def tercile_metrics(true, pred):
    """Macro-F1 / balanced accuracy of predicted vs true terciles (test-internal)."""
    from sklearn.metrics import balanced_accuracy_score, f1_score
    if true.size < 3:
        return dict(tercile_macro_f1=float("nan"), tercile_balanced_accuracy=float("nan"))
    qt = np.quantile(true, [1/3, 2/3]); qp = np.quantile(pred, [1/3, 2/3])
    yt = np.digitize(true, qt); yp = np.digitize(pred, qp)
    return dict(
        tercile_macro_f1=float(f1_score(yt, yp, average="macro", labels=[0,1,2], zero_division=0)),
        tercile_balanced_accuracy=float(balanced_accuracy_score(yt, yp)),
    )


@torch.no_grad()
def predict_test_shift_full(cfg, data, model):
    """Like predict_test_shift but also returns the row index per sample,
    enabling item-level aggregation and confound control downstream."""
    device = next(model.parameters()).device
    model.eval()
    idx = sample_split_indices(data.meta, "test", cfg.max_samples_per_split, cfg.seed + 11)
    ds = PairDataset(data, idx, seed=cfg.seed + 11)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)
    subs, preds, trues, idxs = [], [], [], []
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        out = model(b["eeg"], b["eye"], b["text_pos"], b["text_neg"])
        if "semantic_shift_pred" not in out:
            continue
        keep = (b["cogload_mask"] > 0).cpu().numpy()
        preds.append(out["semantic_shift_pred"].cpu().numpy()[keep])
        trues.append(b["semantic_shift"].cpu().numpy()[keep])
        subs.append(batch["subject"].numpy()[keep])
        idxs.append(batch["index"].numpy()[keep])
    import numpy as _np
    if not preds:
        z = _np.array([])
        return z, z, z, z
    return (_np.concatenate(subs), _np.concatenate(preds),
            _np.concatenate(trues), _np.concatenate(idxs))
