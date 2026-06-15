#!/usr/bin/env python
"""Phase 6 cognitive-load baseline suite (tasks 7.1 / 7.2 / 7.3).

Runs every cognitive-load (``y_cogload``) baseline, deep modality variant,
shuffled/leakage control and length/duration audit under ONE shared
item-disjoint blocked split (fold 0 by default), and writes a combined
classification metrics table plus a config + leakage/split audit snapshot.

Example (full real cache, capped deep epochs, GPU):

    LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH \
    python scripts/run_baselines.py \
        --run-name cogload_blocked_fold0_baselines \
        --device cuda --epochs-stage1 6 --epochs-stage2 8

All outputs are written under ``CCL2026_ChineseEEG_CogAlign/results/`` and
existing files are preserved (filenames are keyed by ``run_name``).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cogalign.baselines import (  # noqa: E402
    deep_variant_row,
    flag_suspicious_controls,
    run_sklearn_baselines,
)
from cogalign.config import (  # noqa: E402
    TASK_TYPE_LOAD_CLASSIFICATION,
    ExperimentConfig,
    Paths,
    default_early_stop_metric,
)
from cogalign.data import prepare_data  # noqa: E402
from cogalign.labels import NO_LABEL  # noqa: E402
from cogalign.splits import compute_split_audit  # noqa: E402
from cogalign.training import config_to_dict, train_model  # noqa: E402

_DEFAULTS = ExperimentConfig()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CCL2026 cognitive-load baseline suite.")
    ap.add_argument("--run-name", default="cogload_blocked_fold0_baselines")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--books", nargs="*", default=None)
    ap.add_argument("--max-items-per-book", type=int, default=None)
    ap.add_argument("--max-samples-per-split", type=int, default=None)
    ap.add_argument("--epochs-stage1", type=int, default=6)
    ap.add_argument("--epochs-stage2", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eye-source", choices=["rar", "zeros"], default="rar")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--context-window", type=int, default=_DEFAULTS.context_window)
    ap.add_argument("--early-stop-patience", type=int, default=4)
    ap.add_argument("--skip-deep", action="store_true", help="run only the sklearn baselines/controls/audits")
    return ap.parse_args()


def make_config(args: argparse.Namespace) -> ExperimentConfig:
    workspace_root = ROOT.parent
    paths = Paths(
        project_root=ROOT,
        legacy_epoch_cache=workspace_root / "_archive_legacy" / "NeuroSem_CH" / "data_cache",
    )
    return ExperimentConfig(
        paths=paths,
        subjects=tuple(args.subjects) if args.subjects else _DEFAULTS.subjects,
        books=tuple(args.books) if args.books else _DEFAULTS.books,
        fold=args.fold,
        run_name=args.run_name,
        max_items_per_book=args.max_items_per_book,
        max_samples_per_split=args.max_samples_per_split,
        epochs_stage1=args.epochs_stage1,
        epochs_stage2=args.epochs_stage2,
        batch_size=args.batch_size,
        eye_source=args.eye_source,
        device=args.device,
        protocol="blocked",
        context_window=args.context_window,
        early_stop_patience=args.early_stop_patience,
        task_type=TASK_TYPE_LOAD_CLASSIFICATION,
        early_stop_metric=default_early_stop_metric(TASK_TYPE_LOAD_CLASSIFICATION),
    )


def _class_counts_by_split(meta: pd.DataFrame) -> dict:
    counts: dict[str, dict] = {}
    for split in ("train", "val", "test"):
        sub = meta[(meta["split"] == split) & (meta["y_cogload"] != NO_LABEL)]
        counts[split] = {int(c): int(n) for c, n in sub["y_cogload"].value_counts().sort_index().items()}
    counts["no_label"] = int((meta["y_cogload"] == NO_LABEL).sum())
    return counts


def run_deep_variants(cfg: ExperimentConfig, data) -> list[dict]:
    """Train EEG-only, Eye-only and EEG+Eye fusion CogAlign-Load classifiers."""
    rows = []
    variants = [
        ("CogAlignLoad_eeg_only", dict(use_eeg=True, use_eye=False), "deep EEG-only; early stop val_cogload_macro_f1"),
        ("CogAlignLoad_eye_only", dict(use_eeg=False, use_eye=True), "deep Eye-only; early stop val_cogload_macro_f1"),
        ("CogAlignLoad_fusion", dict(use_eeg=True, use_eye=True), "deep EEG+Eye fusion; early stop val_cogload_macro_f1"),
    ]
    for name, toggles, notes in variants:
        print(f"\n[baselines] === training {name} ({toggles}) ===", flush=True)
        variant_cfg = replace(cfg, **toggles)
        model, _ = train_model(variant_cfg, data)
        rows.append(deep_variant_row(variant_cfg, data, model, name, notes))
        print(f"[baselines] {name}: {rows[-1]}", flush=True)
    return rows


def main() -> None:
    args = parse_args()
    cfg = make_config(args)
    print(
        f"[baselines] run={cfg.run_name} fold={cfg.fold} device={cfg.device} "
        f"subjects={len(cfg.subjects)} books={cfg.books} skip_deep={args.skip_deep}",
        flush=True,
    )
    data = prepare_data(cfg)
    audit = compute_split_audit(data.meta)
    class_counts = _class_counts_by_split(data.meta)
    print(f"[baselines] split audit: {audit}", flush=True)
    print(f"[baselines] cogload class counts: {class_counts}", flush=True)

    sklearn_table, _inp = run_sklearn_baselines(data, seed=cfg.seed)
    rows = sklearn_table.to_dict("records")

    if not args.skip_deep:
        rows.extend(run_deep_variants(cfg, data))

    table = pd.DataFrame(rows)
    # Order: baselines, deep models, controls, then audits.
    cat_order = {"baseline": 0, "deep_model": 1, "control": 2, "leakage_audit": 3}
    table["_o"] = table["category"].map(cat_order).fillna(9)
    table = table.sort_values(["_o", "model"]).drop(columns="_o").reset_index(drop=True)

    cfg.paths.table_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.log_dir.mkdir(parents=True, exist_ok=True)
    table_path = cfg.paths.table_dir / f"{cfg.run_name}_baselines.csv"
    table.to_csv(table_path, index=False)

    flags = flag_suspicious_controls(table)
    chance_bacc = 1.0 / cfg.n_load_classes
    audit_report = {
        "run_name": cfg.run_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task": "semantic_load_classification",
        "protocol": cfg.protocol,
        "fold": cfg.fold,
        "n_load_classes": cfg.n_load_classes,
        "chance_balanced_accuracy": chance_bacc,
        "chance_roc_auc_ovr": 0.5,
        "split_audit": audit,
        "cogload_class_counts": class_counts,
        "suspicious_control_flags": flags,
        "leakage_flag_raised": bool(flags),
        "config": config_to_dict(cfg),
    }
    audit_path = cfg.paths.log_dir / f"{cfg.run_name}_baselines_audit.json"
    audit_path.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[baselines] ===== combined cognitive-load metrics (TEST) =====", flush=True)
    print(table.to_string(index=False), flush=True)
    print(f"\n[baselines] chance balanced_accuracy={chance_bacc:.4f}, chance ROC-AUC=0.5", flush=True)
    if flags:
        print("\n[baselines] *** LEAKAGE FLAG: control/audit scored above chance band ***", flush=True)
        for f in flags:
            print(f"    {f}", flush=True)
        print("[baselines] STOP: perform a leakage audit before interpreting model results.", flush=True)
    print(f"\n[baselines] table : {table_path}", flush=True)
    print(f"[baselines] audit : {audit_path}", flush=True)


if __name__ == "__main__":
    main()
