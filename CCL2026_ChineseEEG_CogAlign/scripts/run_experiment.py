#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cogalign.config import (
    TASK_TYPES,
    ExperimentConfig,
    Paths,
    default_early_stop_metric,
)
from cogalign.data import prepare_data
from cogalign.training import evaluate_model, save_outputs, train_model

# Config defaults reused for CLI flag defaults so unspecified flags preserve the
# existing ExperimentConfig behaviour.
_DEFAULTS = ExperimentConfig()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run CCL2026 CogAlign experiments.")
    ap.add_argument("--run-name", default="smoke_cogalign")
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--books", nargs="*", default=None)
    ap.add_argument("--max-items-per-book", type=int, default=None)
    ap.add_argument("--max-samples-per-split", type=int, default=None)
    ap.add_argument("--epochs-stage1", type=int, default=None)
    ap.add_argument("--epochs-stage2", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--eye-source", choices=["rar", "zeros"], default="rar")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--bootstrap-iters", type=int, default=None)
    ap.add_argument("--protocol", choices=["blocked", "loso", "dual"], default="blocked")
    ap.add_argument("--test-subject", default=None)
    ap.add_argument("--early-stop-patience", type=int, default=None)
    ap.add_argument("--early-stop-min-delta", type=float, default=None)
    # When omitted, the early-stop metric defaults to the per-task-type metric
    # (e.g. val_cogload_macro_f1 for classification) while preserving the
    # val_roc_auc path for the pair/alignment control tasks (Requirement 6.3).
    ap.add_argument("--early-stop-metric", default=None)
    # Phase 5 task-type selector + objective weights (Requirement 7.1, 7.3).
    ap.add_argument("--task-type", choices=list(TASK_TYPES), default=_DEFAULTS.task_type)
    ap.add_argument("--context-window", type=int, default=_DEFAULTS.context_window)
    ap.add_argument("--tercile-strategy", default=_DEFAULTS.tercile_strategy)
    ap.add_argument("--lambda-align", type=float, default=_DEFAULTS.lambda_align)
    ap.add_argument("--lambda-shift", type=float, default=_DEFAULTS.lambda_shift)
    ap.add_argument("--subject-grl-lambda", type=float, default=_DEFAULTS.subject_grl_lambda)
    ap.add_argument("--use-alignment", action="store_true", default=_DEFAULTS.use_alignment)
    ap.add_argument("--use-semantic-shift", action="store_true", default=_DEFAULTS.use_semantic_shift)
    ap.add_argument("--alignment-use-cka", action="store_true", default=_DEFAULTS.alignment_use_cka)
    return ap.parse_args()


def make_config(args: argparse.Namespace) -> ExperimentConfig:
    workspace_root = ROOT.parent
    paths = Paths(project_root=ROOT, legacy_epoch_cache=workspace_root / "_archive_legacy" / "NeuroSem_CH" / "data_cache")
    # Resolve the early-stop metric: an explicit flag wins, otherwise default to
    # the per-task-type metric (classification -> val_cogload_macro_f1,
    # regression -> val_shift_spearman, pair/alignment control -> val_roc_auc).
    early_stop_metric = args.early_stop_metric or default_early_stop_metric(args.task_type)
    # Task-type / objective kwargs shared by both smoke and full configs.
    task_kwargs = dict(
        task_type=args.task_type,
        context_window=args.context_window,
        tercile_strategy=args.tercile_strategy,
        lambda_align=args.lambda_align,
        lambda_shift=args.lambda_shift,
        subject_grl_lambda=args.subject_grl_lambda,
        use_alignment=args.use_alignment,
        use_semantic_shift=args.use_semantic_shift,
        alignment_use_cka=args.alignment_use_cka,
        early_stop_metric=early_stop_metric,
    )
    if args.mode == "smoke":
        subjects = tuple(args.subjects) if args.subjects else ("sub-04", "sub-05")
        books = tuple(args.books) if args.books else ("LittlePrince", "GarnettDream")
        cfg = ExperimentConfig(
            paths=paths,
            subjects=subjects,
            books=books,
            fold=args.fold,
            run_name=args.run_name,
            max_items_per_book=args.max_items_per_book or 105,
            max_samples_per_split=args.max_samples_per_split or 256,
            epochs_stage1=args.epochs_stage1 if args.epochs_stage1 is not None else 1,
            epochs_stage2=args.epochs_stage2 if args.epochs_stage2 is not None else 1,
            batch_size=args.batch_size or 32,
            bootstrap_iters=args.bootstrap_iters if args.bootstrap_iters is not None else 50,
            eye_source=args.eye_source,
            device=args.device,
            protocol=args.protocol,
            test_subject=args.test_subject,
            early_stop_patience=args.early_stop_patience if args.early_stop_patience is not None else 20,
            early_stop_min_delta=args.early_stop_min_delta if args.early_stop_min_delta is not None else 1e-4,
            **task_kwargs,
        )
    else:
        cfg = ExperimentConfig(
            paths=paths,
            subjects=tuple(args.subjects) if args.subjects else ExperimentConfig().subjects,
            books=tuple(args.books) if args.books else ExperimentConfig().books,
            fold=args.fold,
            run_name=args.run_name,
            max_items_per_book=args.max_items_per_book,
            max_samples_per_split=args.max_samples_per_split,
            epochs_stage1=args.epochs_stage1 if args.epochs_stage1 is not None else 6,
            epochs_stage2=args.epochs_stage2 if args.epochs_stage2 is not None else 4,
            batch_size=args.batch_size or 64,
            bootstrap_iters=args.bootstrap_iters if args.bootstrap_iters is not None else 200,
            eye_source=args.eye_source,
            device=args.device,
            protocol=args.protocol,
            test_subject=args.test_subject,
            early_stop_patience=args.early_stop_patience if args.early_stop_patience is not None else 20,
            early_stop_min_delta=args.early_stop_min_delta if args.early_stop_min_delta is not None else 1e-4,
            **task_kwargs,
        )
    return replace(cfg, use_eeg=True, use_eye=True)


def main() -> None:
    args = parse_args()
    cfg = make_config(args)
    print(f"[CogAlign] preparing data: run={cfg.run_name}, mode={args.mode}, subjects={cfg.subjects}, books={cfg.books}", flush=True)
    data = prepare_data(cfg)
    print(f"[CogAlign] samples={len(data.meta)} splits={data.meta['split'].value_counts().to_dict()}", flush=True)
    print("[CogAlign] training model", flush=True)
    model, train_log = train_model(cfg, data)
    print("[CogAlign] evaluating", flush=True)
    outputs = evaluate_model(cfg, data, model)
    save_outputs(cfg, outputs, train_log, model, data)
    print(f"[CogAlign] done. Tables: {cfg.paths.table_dir}", flush=True)
    print(f"[CogAlign] figures: {cfg.paths.fig_dir}", flush=True)


if __name__ == "__main__":
    main()
