"""Tests for the cognitive-load label builder (src/cogalign/labels.py).

Covers Phase 2 tasks 3.1 (semantic_shift) and 3.2 (train-only terciles), plus the
optional 3.3 leakage audit checks. Includes:

- Example/unit tests for ``semantic_shift`` with hand-checked 3-row vectors.
- Property 1 (train-only fitting invariance) implemented as a single Hypothesis
  property test running >= 100 iterations.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

# Make src/ importable without requiring installation.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cogalign.labels import (  # noqa: E402
    NO_LABEL,
    assign_cogload_classes,
    build_cogload_labels,
    compute_semantic_shift,
    fit_cogload_thresholds,
    persist_cogload_labels,
)


def _meta(n: int, split: str = "train", subject: str = "sub-04", run: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "subject": [subject] * n,
            "book": ["LittlePrince"] * n,
            "run": [run] * n,
            "row_idx": list(range(n)),
            "item_id": [f"item-{i}" for i in range(n)],
            "split": [split] * n,
        }
    )


# ---------------------------------------------------------------------------
# Example / unit tests: semantic_shift with hand-checked 3-row vectors
# ---------------------------------------------------------------------------

def test_semantic_shift_handchecked_three_rows():
    # Three orthogonal unit vectors in 3-D.
    bert = np.array(
        [
            [1.0, 0.0, 0.0],  # row 0: no context -> insufficient
            [0.0, 1.0, 0.0],  # row 1: context = row 0
            [1.0, 1.0, 0.0],  # row 2: context = mean(row0,row1)
        ],
        dtype=np.float64,
    )
    out = compute_semantic_shift(_meta(3), bert, k=3, min_context_rows=1)

    # Row 0: insufficient context -> NaN / invalid.
    assert math.isnan(out.loc[0, "semantic_shift"])
    assert not bool(out.loc[0, "semantic_shift_valid"])

    # Row 1: current=(0,1,0), context=(1,0,0) -> cosine 0 -> shift 1.0.
    assert bool(out.loc[1, "semantic_shift_valid"])
    assert out.loc[1, "semantic_shift"] == pytest.approx(1.0)

    # Row 2: current=(1,1,0), context=mean((1,0,0),(0,1,0))=(0.5,0.5,0).
    # cosine = (0.5+0.5)/(sqrt(2)*sqrt(0.5)) = 1 / 1 = 1 -> shift 0.0.
    assert out.loc[2, "semantic_shift"] == pytest.approx(0.0, abs=1e-12)


def test_semantic_shift_identical_rows_give_zero_shift():
    bert = np.array([[0.3, 0.4, 0.0]] * 3, dtype=np.float64)
    out = compute_semantic_shift(_meta(3), bert, k=3, min_context_rows=1)
    # Identical embeddings -> cosine 1 -> shift 0 for every contexted row.
    assert math.isnan(out.loc[0, "semantic_shift"])
    assert out.loc[1, "semantic_shift"] == pytest.approx(0.0, abs=1e-12)
    assert out.loc[2, "semantic_shift"] == pytest.approx(0.0, abs=1e-12)


def test_semantic_shift_window_k_uses_only_previous_k_rows():
    # 4 rows; with k=2, row 3 context = mean(row1,row2), ignoring row0.
    bert = np.array(
        [
            [10.0, 0.0],  # row 0 (should be ignored by k=2 at row 3)
            [1.0, 0.0],   # row 1
            [0.0, 1.0],   # row 2
            [1.0, 1.0],   # row 3
        ],
        dtype=np.float64,
    )
    out = compute_semantic_shift(_meta(4), bert, k=2, min_context_rows=1)
    # context for row3 = mean((1,0),(0,1)) = (0.5,0.5); current (1,1)
    # cosine = 1.0 -> shift 0.0
    assert out.loc[3, "semantic_shift"] == pytest.approx(0.0, abs=1e-12)


def test_min_context_rows_masks_more_first_rows():
    bert = np.eye(4, dtype=np.float64)
    out = compute_semantic_shift(_meta(4), bert, k=3, min_context_rows=2)
    # Rows 0 and 1 lack 2 predecessors -> invalid; rows 2,3 valid.
    assert not bool(out.loc[0, "semantic_shift_valid"])
    assert not bool(out.loc[1, "semantic_shift_valid"])
    assert bool(out.loc[2, "semantic_shift_valid"])
    assert bool(out.loc[3, "semantic_shift_valid"])


def test_semantic_shift_independent_per_subject_run():
    # Two subjects, same book/run row sequence -> each gets its own first-row mask.
    meta = pd.concat([_meta(3, subject="sub-04"), _meta(3, subject="sub-05")], ignore_index=True)
    bert = np.tile(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), (2, 1))
    out = compute_semantic_shift(meta, bert, k=3, min_context_rows=1)
    first_rows = out[out["row_idx"] == 0]
    assert (~first_rows["semantic_shift_valid"]).all()
    assert int(out["semantic_shift_valid"].sum()) == 4  # 2 valid per subject


def test_compute_semantic_shift_rejects_misaligned_embeddings():
    with pytest.raises(ValueError):
        compute_semantic_shift(_meta(3), np.zeros((2, 4)), k=3)


# ---------------------------------------------------------------------------
# Threshold fitting + class assignment unit tests
# ---------------------------------------------------------------------------

def test_classes_are_three_terciles_and_deterministic():
    shift = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=float)
    split = np.array(["train"] * 9)
    th = fit_cogload_thresholds(shift, split)
    classes = assign_cogload_classes(shift, th)
    # Three classes present and ordered.
    assert set(np.unique(classes)).issubset({0, 1, 2})
    assert classes[0] == 0 and classes[-1] == 2
    # Determinism: same inputs -> same output.
    classes2 = assign_cogload_classes(shift, th)
    assert np.array_equal(classes, classes2)


def test_nan_rows_get_no_label_sentinel():
    shift = np.array([0.1, np.nan, 0.9], dtype=float)
    split = np.array(["train", "train", "train"])
    valid = np.array([True, False, True])
    th = fit_cogload_thresholds(shift, split, valid=valid)
    classes = assign_cogload_classes(shift, th, valid=valid)
    assert classes[1] == NO_LABEL


def test_build_and_persist_roundtrip(tmp_path):
    meta = _meta(9)
    meta.loc[3:6, "split"] = "val"
    meta.loc[6:, "split"] = "test"
    rng = np.random.default_rng(0)
    bert = rng.normal(size=(9, 16))
    labeled, th = build_cogload_labels(meta, bert, k=3)
    assert "y_cogload" in labeled.columns
    paths = persist_cogload_labels(labeled, th, tmp_path, run_name="unit_run")
    assert paths["labels"].exists() and paths["thresholds"].exists()
    loaded = pd.read_csv(paths["labels"])
    assert "y_cogload" in loaded.columns
    # BERT vectors must never be persisted in the labels file.
    assert not any(c.startswith("bert") for c in loaded.columns)


# ---------------------------------------------------------------------------
# Optional task 3.3: threshold-leakage audit checks
# ---------------------------------------------------------------------------

def test_thresholds_not_refit_on_val_test():
    # Fitting on the full data restricted to train must equal a train-only fit:
    # val/test rows do not participate.
    shift = np.arange(30, dtype=float) / 30.0
    split = np.array(["train"] * 10 + ["val"] * 10 + ["test"] * 10)
    th_full = fit_cogload_thresholds(shift, split)
    th_train_only = fit_cogload_thresholds(shift[:10], np.array(["train"] * 10))
    assert th_full.q1 == pytest.approx(th_train_only.q1)
    assert th_full.q2 == pytest.approx(th_train_only.q2)


# ---------------------------------------------------------------------------
# Property 1 (single property test, >= 100 iterations)
# Feature: ccl2026-cogalign-next, Property 1: For any dataset and any
# train/val/test split, the cognitive-load tercile thresholds are a deterministic
# function of the train items only: arbitrarily mutating val/test rows and
# re-fitting leaves the fitted thresholds unchanged.
# Validates: Requirements 2.2, 3.3, 4.1, 5.3, 6.3
# ---------------------------------------------------------------------------

_FINITE = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


@st.composite
def _split_dataset(draw):
    n_train = draw(st.integers(min_value=1, max_value=40))
    n_val = draw(st.integers(min_value=0, max_value=40))
    n_test = draw(st.integers(min_value=0, max_value=40))
    train = draw(st.lists(_FINITE, min_size=n_train, max_size=n_train))
    val = draw(st.lists(_FINITE, min_size=n_val, max_size=n_val))
    test = draw(st.lists(_FINITE, min_size=n_test, max_size=n_test))
    shift = np.array(train + val + test, dtype=float)
    split = np.array(["train"] * n_train + ["val"] * n_val + ["test"] * n_test)
    # New, arbitrary values to overwrite val/test rows with.
    new_val = draw(st.lists(_FINITE, min_size=n_val, max_size=n_val))
    new_test = draw(st.lists(_FINITE, min_size=n_test, max_size=n_test))
    return shift, split, np.array(new_val, dtype=float), np.array(new_test, dtype=float)


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=_split_dataset())
def test_property1_train_only_threshold_fitting_invariance(data):
    # Feature: ccl2026-cogalign-next, Property 1: train-only fitting invariance.
    shift, split, new_val, new_test = data

    th_before = fit_cogload_thresholds(shift, split)

    mutated = shift.copy()
    mutated[split == "val"] = new_val
    mutated[split == "test"] = new_test

    th_after = fit_cogload_thresholds(mutated, split)

    assert th_after.q1 == th_before.q1
    assert th_after.q2 == th_before.q2
    assert th_after.n_train_valid == th_before.n_train_valid
