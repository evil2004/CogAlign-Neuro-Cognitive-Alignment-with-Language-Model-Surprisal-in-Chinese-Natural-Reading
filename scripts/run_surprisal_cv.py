#!/usr/bin/env python
"""Multi-fold blocked CV for surprisal decoding (efficient: load epochs once).

Usage: run_surprisal_cv.py --folds 0 3 6 --device cuda
Trains EEG-only / Eye-only / fusion per fold, saves per-(fold,model) TEST
predictions npz and a per-fold metrics CSV. Aggregation is done separately.
"""
from __future__ import annotations
import argparse, sys
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from cogalign.config import (TASK_TYPE_SHIFT_REGRESSION, EYE_FEATURE_NAMES,
    ExperimentConfig, Paths, default_early_stop_metric)
from cogalign.data import (CogData, load_epoch_arrays, attach_eye_features,
    build_model_input_features, PairDataset, sample_split_indices)
from cogalign.labels import NO_LABEL, build_cogload_labels
from cogalign.splits import assign_blocked_splits, check_no_item_leakage, compute_split_audit
from cogalign.surprisal import compute_row_surprisal, attach_surprisal
from cogalign.surprisal_eval import predict_test_shift_full, corr_with_ci, tercile_metrics
from cogalign.training import train_model


def build_fold_data(eeg, text, meta_eye, surp_res, fold, n_blocks, device):
    meta = assign_blocked_splits(meta_eye.copy(), fold=fold, n_blocks=n_blocks)
    check_no_item_leakage(meta)
    meta, _ = build_cogload_labels(meta, text, k=3)
    # surprisal target (train-only standardize + terciles)
    meta = attach_surprisal(meta, surp_res)
    s = meta["surprisal"].to_numpy(float); valid = np.isfinite(s)
    tr = valid & (meta["split"].to_numpy() == "train")
    mu, sd = float(np.nanmean(s[tr])), float(np.nanstd(s[tr])) + 1e-8
    meta["semantic_shift"] = np.where(valid, (s - mu) / sd, np.nan)
    meta["semantic_shift_valid"] = valid
    q1, q2 = np.nanquantile(s[tr], [1/3, 2/3])
    cls = np.full(len(meta), NO_LABEL, int); cls[valid] = np.digitize(s[valid], [q1, q2]); meta["y_cogload"] = cls
    build_model_input_features(meta)
    subj_idx = {x: i for i, x in enumerate(sorted(meta["subject"].unique()))}
    meta["subject_idx"] = meta["subject"].map(subj_idx).astype(int)
    eye = np.array(meta[list(EYE_FEATURE_NAMES)].values, dtype=np.float32)
    eye = np.ascontiguousarray(eye); eye.setflags(write=True)
    sc = StandardScaler(); m = meta["split"].to_numpy() == "train"
    eye[m] = sc.fit_transform(eye[m])
    for sp in ("val", "test"):
        mm = meta["split"].to_numpy() == sp
        if mm.any(): eye[mm] = sc.transform(eye[mm])
    return CogData(eeg=eeg, eye=eye.astype(np.float32), text=text, meta=meta, subject_to_idx=subj_idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-blocks", type=int, default=7)
    ap.add_argument("--epochs-stage1", type=int, default=40)
    ap.add_argument("--epochs-stage2", type=int, default=360)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--fusion", default="gate", choices=["gate", "concat"])
    ap.add_argument("--tag", default="surprisal_cv", help="output filename prefix (avoid clobbering canonical runs)")
    args = ap.parse_args()

    base = ExperimentConfig(paths=Paths(project_root=ROOT), protocol="blocked",
        task_type=TASK_TYPE_SHIFT_REGRESSION, use_semantic_shift=True, lambda_shift=1.0,
        early_stop_metric=default_early_stop_metric(TASK_TYPE_SHIFT_REGRESSION),
        epochs_stage1=args.epochs_stage1, epochs_stage2=args.epochs_stage2,
        device=args.device, early_stop_patience=args.patience,
        num_workers=args.num_workers, batch_size=args.batch_size, fusion=args.fusion)
    print(f"[cv] loading epochs once (folds={args.folds})", flush=True)
    eeg, text, meta0 = load_epoch_arrays(base)
    meta0 = attach_eye_features(base, assign_blocked_splits(meta0.copy(), fold=0, n_blocks=args.n_blocks))
    surp_res = compute_row_surprisal(meta0, cache_dir=base.paths.cache_dir, device=args.device)
    tdir = base.paths.table_dir; tdir.mkdir(parents=True, exist_ok=True)

    variants = [("CogAlign_eeg_only", dict(use_eeg=True, use_eye=False)),
                ("CogAlign_eye_only", dict(use_eeg=False, use_eye=True)),
                ("CogAlign_fusion", dict(use_eeg=True, use_eye=True))]
    for fold in args.folds:
        data = build_fold_data(eeg, text, meta0, surp_res, fold, args.n_blocks, args.device)
        audit = compute_split_audit(data.meta)
        assert audit["item_disjoint"], f"fold {fold} not item-disjoint!"
        for name, tog in variants:
            cfg = replace(base, fold=fold, run_name=f"{args.tag}_fold{fold}", **tog)
            model, _ = train_model(cfg, data)
            subj, pred, true, ridx = predict_test_shift_full(cfg, data, model)
            mrows = data.meta.iloc[ridx.astype(int)]
            np.savez_compressed(tdir / f"{args.tag}_fold{fold}_preds_{name}.npz",
                                subject=subj, pred=pred, true=true, ridx=ridx,
                                item_id=mrows["item_id"].astype(str).to_numpy(),
                                n_char=mrows["n_char"].to_numpy(float),
                                dur=mrows["dur"].to_numpy(float))
            row = {"fold": fold, "model": name}
            row.update(corr_with_ci(subj, pred, true, n_boot=500, seed=2026))
            row.update(tercile_metrics(true, pred))
            pd.DataFrame([row]).to_csv(tdir / f"{args.tag}_fold{fold}_{name}_metric.csv", index=False)
            print(f"[cv] fold{fold} {name}: spearman={row['spearman']:.4f} "
                  f"CI[{row['spearman_ci_low']:.3f},{row['spearman_ci_high']:.3f}]", flush=True)
    print("[cv] done folds", args.folds, flush=True)


if __name__ == "__main__":
    main()
