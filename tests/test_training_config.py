"""Example/unit tests for the Phase 5 training script (tasks 6.1, 6.2, 6.3).

These tests exercise the EXISTING, already-implemented Phase 5 behaviour and lock
it in; they do not change it. Coverage:

1. ``default_early_stop_metric`` maps each task type to the correct validation
   metric and ``ExperimentConfig`` defaults to the ``pair_control`` task
   (task 6.1 / Requirement 6.3).
2. The ``run_experiment.py`` CLI parses the new flags and ``make_config`` maps
   them into the ``ExperimentConfig`` (including default early-stop-metric
   resolution per task type) (task 6.1 / Requirements 7.1, 7.3, 6.3).
3. A tiny synthetic in-memory train loop for the classification and the
   semantic-shift regression task types: ``train_model`` returns a model and a
   non-empty log, the monitored early-stop metric column exists, and the best
   validation checkpoint is the restored one (tasks 6.2, 6.3 / Requirement 6.3).
4. ``write_config_snapshot`` writes a JSON keyed by ``run_name`` under
   results/logs and ``config_to_dict`` is JSON-serializable (task 6.3 /
   Requirement 10.1).

All data is synthetic and in-memory: no epoch caches or external files are read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make src/ importable without requiring installation.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
for p in (SRC, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cogalign.config import (  # noqa: E402
    EYE_FEATURE_NAMES,
    TASK_TYPE_ALIGNMENT_ANALYSIS,
    TASK_TYPE_LOAD_CLASSIFICATION,
    TASK_TYPE_PAIR_CONTROL,
    TASK_TYPE_SHIFT_REGRESSION,
    TASK_TYPES,
    ExperimentConfig,
    Paths,
    default_early_stop_metric,
)
from cogalign.data import CogData  # noqa: E402
from cogalign.labels import NO_LABEL  # noqa: E402
from cogalign.model import CogAlign  # noqa: E402
from cogalign.training import (  # noqa: E402
    config_to_dict,
    train_model,
    write_config_snapshot,
)


# ===========================================================================
# 1. default_early_stop_metric mapping per task type (task 6.1 / Req 6.3)
# ===========================================================================

def test_experiment_config_defaults_to_pair_control():
    assert ExperimentConfig().task_type == TASK_TYPE_PAIR_CONTROL
    # The frozen default metric for the pair/control task is the pair ROC-AUC.
    assert ExperimentConfig().early_stop_metric == "val_roc_auc"


@pytest.mark.parametrize(
    "task_type,expected_metric",
    [
        (TASK_TYPE_LOAD_CLASSIFICATION, "val_cogload_macro_f1"),
        (TASK_TYPE_SHIFT_REGRESSION, "val_shift_spearman"),
        (TASK_TYPE_PAIR_CONTROL, "val_roc_auc"),
        (TASK_TYPE_ALIGNMENT_ANALYSIS, "val_roc_auc"),
    ],
)
def test_default_early_stop_metric_maps_per_task_type(task_type, expected_metric):
    # Building a config per task type and resolving its default metric.
    cfg = ExperimentConfig(task_type=task_type)
    assert cfg.task_type in TASK_TYPES
    assert default_early_stop_metric(cfg.task_type) == expected_metric


# ===========================================================================
# 2. run_experiment.py CLI -> ExperimentConfig mapping (task 6.1)
# ===========================================================================

def _parse_args(argv: list[str]):
    """Invoke run_experiment.parse_args() with a controlled argv."""
    import run_experiment as rex

    old_argv = sys.argv
    sys.argv = ["run_experiment", *argv]
    try:
        return rex, rex.parse_args()
    finally:
        sys.argv = old_argv


def test_cli_flags_map_into_config_for_classification():
    rex, args = _parse_args(
        [
            "--task-type", "semantic_load_classification",
            "--context-window", "5",
            "--lambda-align", "0.3",
            "--lambda-shift", "0.2",
            "--subject-grl-lambda", "0.4",
            "--use-alignment",
            "--use-semantic-shift",
            "--alignment-use-cka",
        ]
    )
    cfg = rex.make_config(args)
    assert cfg.task_type == TASK_TYPE_LOAD_CLASSIFICATION
    assert cfg.context_window == 5
    assert cfg.lambda_align == pytest.approx(0.3)
    assert cfg.lambda_shift == pytest.approx(0.2)
    assert cfg.subject_grl_lambda == pytest.approx(0.4)
    assert cfg.use_alignment is True
    assert cfg.use_semantic_shift is True
    assert cfg.alignment_use_cka is True
    # No explicit --early-stop-metric => resolves to the classification default.
    assert cfg.early_stop_metric == "val_cogload_macro_f1"


def test_cli_default_early_stop_metric_resolution_per_task():
    rex, args = _parse_args(["--task-type", "semantic_shift_regression"])
    assert rex.make_config(args).early_stop_metric == "val_shift_spearman"

    rex, args = _parse_args(["--task-type", "alignment_analysis"])
    assert rex.make_config(args).early_stop_metric == "val_roc_auc"

    # Default task (no flag) is the pair control -> val_roc_auc.
    rex, args = _parse_args([])
    cfg = rex.make_config(args)
    assert cfg.task_type == TASK_TYPE_PAIR_CONTROL
    assert cfg.early_stop_metric == "val_roc_auc"


def test_cli_explicit_early_stop_metric_overrides_default():
    rex, args = _parse_args(
        ["--task-type", "semantic_load_classification", "--early-stop-metric", "val_cogload_balanced_accuracy"]
    )
    cfg = rex.make_config(args)
    assert cfg.early_stop_metric == "val_cogload_balanced_accuracy"


def test_cli_tercile_strategy_and_defaults_preserved():
    rex, args = _parse_args(["--tercile-strategy", "tercile"])
    cfg = rex.make_config(args)
    assert cfg.tercile_strategy == "tercile"
    # Flags omitted preserve the dataclass defaults.
    assert cfg.use_alignment is False
    assert cfg.use_semantic_shift is False
    assert cfg.alignment_use_cka is False


# ===========================================================================
# 3. Tiny synthetic in-memory train loop (tasks 6.2, 6.3)
# ===========================================================================

# Small dims keep the smoke train loop fast while exercising the real wiring.
_EEG_CH = 8
_EEG_T = 16
_TEXT_DIM = 16
_EMBED = 32


def _make_synth_cogdata(seed: int = 0) -> CogData:
    """Build an in-memory CogData with leak-free contract columns.

    Two subjects read the same items; every item shares ``book``/``n_char`` so
    each split has exact-length same-book hard negatives (required by
    PairDataset). y_cogload mixes the three classes plus the NO_LABEL sentinel.
    """
    rng = np.random.default_rng(seed)
    subjects = ["sub-04", "sub-05"]
    subject_to_idx = {s: i for i, s in enumerate(subjects)}
    book = "A"
    n_char = 5
    plan = {"train": 12, "val": 6, "test": 6}

    rows: list[dict] = []
    row_counter = 0
    for split, n_items in plan.items():
        for it in range(n_items):
            item_id = f"{split}-item-{it}"
            # Sprinkle a few insufficient-context (NO_LABEL) rows.
            y = NO_LABEL if it % 5 == 0 else int([0, 1, 2][it % 3])
            shift = float(rng.uniform(0.0, 1.0))
            for s in subjects:
                rows.append(
                    {
                        "subject": s,
                        "book": book,
                        "run": 1,
                        "row_idx": row_counter,
                        "item_id": item_id,
                        "item_block": 0,
                        "text": item_id,
                        "n_char": n_char,
                        "split": split,
                        "y_cogload": y,
                        "semantic_shift": shift,
                        "subject_idx": subject_to_idx[s],
                    }
                )
            row_counter += 1

    meta = pd.DataFrame(rows)
    n = len(meta)
    eeg = rng.normal(size=(n, _EEG_CH, _EEG_T)).astype(np.float32)
    eye = rng.normal(size=(n, len(EYE_FEATURE_NAMES))).astype(np.float32)
    text = rng.normal(size=(n, _TEXT_DIM)).astype(np.float32)
    return CogData(eeg=eeg, eye=eye, text=text, meta=meta, subject_to_idx=subject_to_idx)


def _smoke_config(task_type: str, early_stop_metric: str, **extra) -> ExperimentConfig:
    return ExperimentConfig(
        eeg_channels=_EEG_CH,
        eeg_time=_EEG_T,
        text_dim=_TEXT_DIM,
        embed_dim=_EMBED,
        batch_size=8,
        epochs_stage1=1,
        epochs_stage2=2,
        task_type=task_type,
        early_stop_metric=early_stop_metric,
        early_stop_patience=20,
        bootstrap_iters=10,
        device="cpu",
        num_workers=0,
        **extra,
    )


def _assert_best_checkpoint_restored(log_df: pd.DataFrame, metric_col: str) -> None:
    """The restored best checkpoint must be the epoch with the best metric."""
    assert metric_col in log_df.columns
    best_epoch = int(log_df["best_epoch"].iloc[-1])
    assert best_epoch >= 1
    best_row = log_df[log_df["epoch"] == best_epoch].iloc[0]
    # Higher-is-better metrics: the best epoch holds the maximum observed value.
    assert np.isclose(float(best_row[metric_col]), float(log_df[metric_col].max()))


def test_train_loop_classification_returns_model_and_log():
    data = _make_synth_cogdata(seed=1)
    cfg = _smoke_config(TASK_TYPE_LOAD_CLASSIFICATION, "val_cogload_macro_f1")
    model, log_df = train_model(cfg, data)

    assert isinstance(model, CogAlign)
    assert not log_df.empty
    # The monitored early-stop metric column is present.
    assert "val_cogload_macro_f1" in log_df.columns
    # One log row per trained epoch (<= total epochs, may stop early).
    assert len(log_df) <= cfg.epochs_stage1 + cfg.epochs_stage2
    _assert_best_checkpoint_restored(log_df, cfg.early_stop_metric)


def test_train_loop_regression_with_semantic_shift():
    data = _make_synth_cogdata(seed=2)
    cfg = _smoke_config(
        TASK_TYPE_SHIFT_REGRESSION,
        "val_shift_spearman",
        use_semantic_shift=True,
        lambda_shift=1.0,
    )
    model, log_df = train_model(cfg, data)

    assert isinstance(model, CogAlign)
    assert model.use_semantic_shift is True
    assert not log_df.empty
    # The regression monitored metric column is present.
    assert "val_shift_spearman" in log_df.columns
    _assert_best_checkpoint_restored(log_df, cfg.early_stop_metric)


# ===========================================================================
# 4. write_config_snapshot + config_to_dict (task 6.3 / Req 10.1)
# ===========================================================================

def test_write_config_snapshot_keyed_by_run_name(tmp_path):
    paths = Paths(results_dir=tmp_path)
    cfg = ExperimentConfig(paths=paths, run_name="unit_snap", task_type=TASK_TYPE_LOAD_CLASSIFICATION)
    out = write_config_snapshot(cfg)

    assert out.exists()
    # Keyed by run_name and placed under results/logs.
    assert out.name == "unit_snap_config_snapshot.json"
    assert out.parent == tmp_path / "logs"

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["run_name"] == "unit_snap"
    assert payload["task_type"] == TASK_TYPE_LOAD_CLASSIFICATION
    # Nested derived paths are serialized as strings.
    assert isinstance(payload["paths"]["log_dir"], str)


def test_config_to_dict_is_json_serializable():
    cfg = ExperimentConfig(run_name="serialize_me")
    d = config_to_dict(cfg)
    # Round-trips cleanly (tuples -> lists, Path -> str).
    text = json.dumps(d)
    restored = json.loads(text)
    assert restored["run_name"] == "serialize_me"
    assert isinstance(restored["subjects"], list)
    assert isinstance(restored["paths"]["project_root"], str)
