#!/usr/bin/env python
"""Subject-disjoint CV for surprisal decoding -- the CogAlign v2 HEADLINE protocol.

Two protocols (both leave the test subject entirely out of train+val):
  * ``loso`` : leave-one-subject-out. Test = one held-out subject (all items);
               val = one other held-out subject. Items are SHARED across
               train/test (subject-generalization number; the audit flags the
               residual label-structure leakage risk).
  * ``dual`` : dual-heldout. Test = held-out subject AND a held-out item block;
               train excludes that subject AND the test/val blocks. Subject- AND
               item-disjoint -> the strict headline claim.

Loops one fold per subject (10 folds). Reuses the cached surprisal labels and
the leak-free train-only standardization. Writes per-(fold,model) TEST
prediction npz + a per-fold metric CSV, plus a split audit per fold asserting
subject-disjointness before any training.

Usage:
  run_subject_disjoint_cv.py --protocol dual --device cuda
  run_subject_disjoint_cv.py --protocol loso --subjects sub-04 sub-05  # subset, e.g. smoke
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cogalign.config import (  # noqa: E402
    EYE_FEATURE_NAMES, TASK_TYPE_SHIFT_REGRESSION, ExperimentConfig, Paths,
    default_early_stop_metric,
)
from cogalign.data import (  # noqa: E402
    CogData, attach_eye_features, build_model_input_features, load_epoch_arrays,
)
from cogalign.labels import NO_LABEL, build_cogload_labels  # noqa: E402
from cogalign.splits import (  # noqa: E402
    assign_dual_heldout_splits, assign_loso_splits, check_subject_disjoint,
    compute_split_audit, loso_test_subjects, write_split_audit,
)
from cogalign.surprisal import attach_surprisal, compute_row_surprisal  # noqa: E402
from cogalign.surprisal_eval import corr_with_ci, predict_test_shift_full, tercile_metrics  # noqa: E402
from cogalign.training import train_model  # noqa: E402


def finalize_data(eeg, text, meta_split, surp_res) -> CogData:
    """Attach labels + leak-free train-only standardization to an already-split meta.

    Mirrors the surprisal-label construction in run_surprisal_cv.build_fold_data
    but takes a meta that already carries a ``split`` column (subject-disjoint).
    """
    meta = meta_split.copy()
    meta, _ = build_cogload_labels(meta, text, k=3)
    meta = attach_surprisal(meta, surp_res)
    s = meta["surprisal"].to_numpy(float)
    valid = np.isfinite(s)
    tr = valid & (meta["split"].to_numpy() == "train")
    mu, sd = float(np.nanmean(s[tr])), float(np.nanstd(s[tr])) + 1e-8
    meta["semantic_shift"] = np.where(valid, (s - mu) / sd, np.nan)
    meta["semantic_shift_valid"] = valid
    q1, q2 = np.nanquantile(s[tr], [1 / 3, 2 / 3])  # train-only terciles
    cls = np.full(len(meta), NO_LABEL, int)
    cls[valid] = np.digitize(s[valid], [q1, q2])
    meta["y_cogload"] = cls
    build_model_input_features(meta)  # forbidden-input guard
    subj_idx = {x: i for i, x in enumerate(sorted(meta["subject"].unique()))}
    meta["subject_idx"] = meta["subject"].map(subj_idx).astype(int)
    eye = np.ascontiguousarray(np.array(meta[list(EYE_FEATURE_NAMES)].values, dtype=np.float32))
    eye.setflags(write=True)
    sc = StandardScaler()
    m = meta["split"].to_numpy() == "train"
    eye[m] = sc.fit_transform(eye[m])
    for sp in ("val", "test"):
        mm = meta["split"].to_numpy() == sp
        if mm.any():
            eye[mm] = sc.transform(eye[mm])
    return CogData(eeg=eeg, eye=eye.astype(np.float32), text=text, meta=meta, subject_to_idx=subj_idx)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", choices=["loso", "dual"], default="dual")
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="Subset of subjects to use as the held-out test fold (default: all).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-blocks", type=int, default=7)
    ap.add_argument("--epochs-stage1", type=int, default=40)
    ap.add_argument("--epochs-stage2", type=int, default=360)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-items-per-book", type=int, default=None)
    ap.add_argument("--max-samples-per-split", type=int, default=None)
    ap.add_argument("--eye-source", default="rar", choices=["rar", "zeros"])
    ap.add_argument("--fusion", default="gate", choices=["gate", "concat"])
    ap.add_argument("--run-prefix", default="surprisal", help="output filename prefix")
    args = ap.parse_args()

    base = ExperimentConfig(
        paths=Paths(project_root=ROOT), protocol=args.protocol,
        task_type=TASK_TYPE_SHIFT_REGRESSION, use_semantic_shift=True, lambda_shift=1.0,
        early_stop_metric=default_early_stop_metric(TASK_TYPE_SHIFT_REGRESSION),
        epochs_stage1=args.epochs_stage1, epochs_stage2=args.epochs_stage2,
        device=args.device, early_stop_patience=args.patience,
        num_workers=args.num_workers, batch_size=args.batch_size,
        max_items_per_book=args.max_items_per_book,
        max_samples_per_split=args.max_samples_per_split, eye_source=args.eye_source,
        fusion=args.fusion,
    )
    print(f"[sdcv] loading epochs once (protocol={args.protocol})", flush=True)
    eeg, text, meta0 = load_epoch_arrays(base)
    meta0 = attach_eye_features(base, meta0)
    surp_res = compute_row_surprisal(meta0, cache_dir=base.paths.cache_dir, device=args.device)
    tdir = base.paths.table_dir
    tdir.mkdir(parents=True, exist_ok=True)

    test_subjects = args.subjects or loso_test_subjects(meta0)
    variants = [("CogAlign_eeg_only", dict(use_eeg=True, use_eye=False)),
                ("CogAlign_eye_only", dict(use_eeg=False, use_eye=True)),
                ("CogAlign_fusion", dict(use_eeg=True, use_eye=True))]

    # Track original row positions so we can subset eeg/text after the dual
    # protocol drops "ignore" rows (it resets the index).
    meta0 = meta0.copy()
    meta0["_orig_row"] = np.arange(len(meta0))

    for fold, test_subject in enumerate(test_subjects):
        if args.protocol == "loso":
            meta_split = assign_loso_splits(meta0.copy(), test_subject=test_subject)
        else:
            meta_split = assign_dual_heldout_splits(
                meta0.copy(), fold=fold, n_blocks=args.n_blocks, test_subject=test_subject)
        # HARD GATE: never train a subject-disjoint fold that leaks the test subject.
        check_subject_disjoint(meta_split)
        orig = meta_split["_orig_row"].to_numpy()
        eeg_f = eeg[orig]
        text_f = text[orig]
        meta_f = meta_split.reset_index(drop=True).drop(columns=["_orig_row"])
        data = finalize_data(eeg_f, text_f, meta_f, surp_res)
        run_name = f"{args.run_prefix}_{args.protocol}_{test_subject}"
        audit = compute_split_audit(data.meta)
        write_split_audit(data.meta, base.paths.log_dir, run_name)
        assert audit["subject_disjoint"], f"{run_name} not subject-disjoint!"
        if args.protocol == "dual":
            assert audit["item_disjoint"], f"{run_name} not item-disjoint (dual)!"
        print(f"[sdcv] fold {fold} test={test_subject} kind={audit['protocol_kind']} "
              f"n_test={audit['sample_counts_by_split']['test']}", flush=True)
        for name, tog in variants:
            cfg = replace(base, fold=fold, test_subject=test_subject, run_name=run_name, **tog)
            model, _ = train_model(cfg, data)
            subj, pred, true, ridx = predict_test_shift_full(cfg, data, model)
            mrows = data.meta.iloc[ridx.astype(int)]
            np.savez_compressed(
                tdir / f"{args.run_prefix}_{args.protocol}_{test_subject}_preds_{name}.npz",
                subject=subj, pred=pred, true=true, ridx=ridx,
                item_id=mrows["item_id"].astype(str).to_numpy(),
                n_char=mrows["n_char"].to_numpy(float), dur=mrows["dur"].to_numpy(float))
            row = {"protocol": args.protocol, "fold": fold, "test_subject": test_subject, "model": name}
            row.update(corr_with_ci(subj, pred, true, n_boot=500, seed=2026))
            row.update(tercile_metrics(true, pred))
            pd.DataFrame([row]).to_csv(
                tdir / f"{args.run_prefix}_{args.protocol}_{test_subject}_{name}_metric.csv", index=False)
            print(f"[sdcv] {test_subject} {name}: spearman={row['spearman']:.4f} "
                  f"CI[{row['spearman_ci_low']:.3f},{row['spearman_ci_high']:.3f}]", flush=True)
    print(f"[sdcv] done protocol={args.protocol} folds={len(test_subjects)}", flush=True)


if __name__ == "__main__":
    main()
