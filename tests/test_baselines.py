"""Unit tests for the Phase 6 cognitive-load baseline suite (tasks 7.1/7.2/7.3)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cogalign.baselines import (  # noqa: E402
    BaselineInputs,
    build_baseline_inputs,
    chance_majority_row,
    cogload_labeled_indices,
    duration_only_audit_row,
    eeg_handcrafted_features,
    eeg_handcrafted_logreg_row,
    flag_suspicious_controls,
    label_shuffled_control_row,
    length_only_audit_row,
    run_sklearn_baselines,
    shuffled_eeg_control_row,
)
from cogalign.labels import NO_LABEL  # noqa: E402
from cogalign.metrics import multiclass_proba_metrics  # noqa: E402


# --------------------------------------------------------------------------
# multiclass_proba_metrics
# --------------------------------------------------------------------------
def test_proba_metrics_perfect_classifier():
    y = np.array([0, 1, 2, 0, 1, 2])
    proba = np.eye(3)[y]  # one-hot, perfect
    m = multiclass_proba_metrics(y, proba)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["balanced_accuracy"] == pytest.approx(1.0)
    assert m["roc_auc_ovr_macro"] == pytest.approx(1.0)
    assert m["pr_auc_macro"] == pytest.approx(1.0)
    assert m["n"] == 6


def test_proba_metrics_constant_prior_is_chance():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=300)
    prior = np.array([np.mean(y == c) for c in (0, 1, 2)])
    proba = np.tile(prior, (y.size, 1))
    m = multiclass_proba_metrics(y, proba)
    # Constant scores => ROC-AUC is exactly chance (0.5) for every OvR split.
    assert m["roc_auc_ovr_macro"] == pytest.approx(0.5, abs=1e-9)
    # Predicting the single majority class gives balanced accuracy ~ 1/3.
    assert m["balanced_accuracy"] == pytest.approx(1.0 / 3.0, abs=0.05)


def test_proba_metrics_bounds_and_nan_safety():
    m = multiclass_proba_metrics(np.array([]), np.empty((0, 3)))
    assert m["n"] == 0
    assert np.isnan(m["macro_f1"])
    # Single class present -> ROC-AUC undefined (NaN), no exception.
    y = np.zeros(10, dtype=int)
    proba = np.tile([0.5, 0.3, 0.2], (10, 1))
    m2 = multiclass_proba_metrics(y, proba)
    assert np.isnan(m2["roc_auc_ovr_macro"])


# --------------------------------------------------------------------------
# handcrafted feature extraction
# --------------------------------------------------------------------------
def test_eeg_handcrafted_shape_and_finiteness():
    eeg = np.random.default_rng(1).standard_normal((20, 128, 128)).astype(np.float32)
    feats = eeg_handcrafted_features(eeg)
    assert feats.shape == (20, 3 + 16 + 16)
    assert np.isfinite(feats).all()


# --------------------------------------------------------------------------
# synthetic dataset for the baseline rows
# --------------------------------------------------------------------------
class _FakeData:
    def __init__(self, eeg, meta):
        self.eeg = eeg
        self.meta = meta


def _make_fake_data(n_per_split=120, signal=True, seed=3):
    """Build a tiny CogData-like object with a learnable EEG->label signal."""
    rng = np.random.default_rng(seed)
    frames = []
    eeg_blocks = []
    for split in ("train", "val", "test"):
        y = rng.integers(0, 3, size=n_per_split)
        eeg = rng.standard_normal((n_per_split, 128, 128)).astype(np.float32) * 0.1
        if signal:
            # Inject a class-dependent offset so the handcrafted mean separates classes.
            for i, cls in enumerate(y):
                eeg[i] += (cls - 1) * 0.8
        eeg_blocks.append(eeg)
        frames.append(
            pd.DataFrame(
                {
                    "split": split,
                    "y_cogload": y,
                    # n_char / dur deliberately independent of the label.
                    "n_char": rng.integers(5, 15, size=n_per_split),
                    "dur": rng.uniform(1.0, 5.0, size=n_per_split),
                }
            )
        )
    meta = pd.concat(frames, ignore_index=True)
    eeg = np.concatenate(eeg_blocks, axis=0)
    return _FakeData(eeg, meta)


def test_cogload_labeled_indices_excludes_no_label():
    meta = pd.DataFrame(
        {"split": ["train", "train", "test"], "y_cogload": [0, NO_LABEL, 2]}
    )
    assert cogload_labeled_indices(meta, "train").tolist() == [0]
    assert cogload_labeled_indices(meta, "test").tolist() == [2]


def test_handcrafted_logreg_beats_chance_with_signal():
    data = _make_fake_data(signal=True)
    inp = build_baseline_inputs(data)
    chance = chance_majority_row(inp)
    model = eeg_handcrafted_logreg_row(inp)
    # With an injected EEG signal the handcrafted model should clear chance.
    assert model["balanced_accuracy"] > chance["balanced_accuracy"] + 0.1
    assert model["balanced_accuracy"] > 0.5


def test_controls_and_audits_are_near_chance():
    data = _make_fake_data(signal=True)
    inp = build_baseline_inputs(data)
    shuffled = shuffled_eeg_control_row(inp)
    label_shuf = label_shuffled_control_row(inp)
    length = length_only_audit_row(inp)
    dur = duration_only_audit_row(inp)
    for row in (shuffled, label_shuf, length, dur):
        # Even with EEG signal present, breaking the mapping (or using a
        # label-independent feature) collapses balanced accuracy toward 1/3.
        assert row["balanced_accuracy"] < 0.48, row


def test_flag_suspicious_controls_detects_leak():
    table = pd.DataFrame(
        [
            {"model": "shuffled_eeg_control", "category": "control",
             "balanced_accuracy": 0.34, "roc_auc_ovr_macro": 0.50},
            {"model": "length_only_audit", "category": "leakage_audit",
             "balanced_accuracy": 0.72, "roc_auc_ovr_macro": 0.81},
        ]
    )
    flags = flag_suspicious_controls(table)
    assert len(flags) == 1
    assert flags[0]["model"] == "length_only_audit"


def test_run_sklearn_baselines_returns_all_rows():
    data = _make_fake_data(signal=True)
    table, inp = run_sklearn_baselines(data)
    expected = {
        "chance_majority",
        "eeg_handcrafted_logreg",
        "shuffled_eeg_control",
        "label_shuffled_control",
        "length_only_audit",
        "duration_only_audit",
    }
    assert set(table["model"]) == expected
    assert isinstance(inp, BaselineInputs)
    # No control/audit should trip the leakage flag on clean synthetic data.
    assert flag_suspicious_controls(table) == []
