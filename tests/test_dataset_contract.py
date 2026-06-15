"""Tests for the Phase 3 dataset extension and leak-free input contract.

Covers spec tasks 4.1 (cognitive-load targets on the row-level dataset), 4.2
(leak-free model-input contract) and 4.3 (split-audit utility), plus three of the
design ## Correctness Properties implemented as single Hypothesis property tests
(each >= 100 iterations):

- Property 2: forbidden inputs never appear in the assembled model-input set.
- Property 3: splits are item-disjoint.
- Property 5: item_id is deterministic and injective over distinct rows.
"""

from __future__ import annotations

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

from cogalign.config import EYE_FEATURE_NAMES, FORBIDDEN_MODEL_COLUMNS  # noqa: E402
from cogalign.data import (  # noqa: E402
    CogData,
    PairDataset,
    allowed_model_input_keys,
    assert_no_forbidden_inputs,
    build_model_input_features,
    is_forbidden_input_key,
)
from cogalign.labels import NO_LABEL  # noqa: E402
from cogalign.splits import (  # noqa: E402
    add_item_ids,
    assign_blocked_splits,
    check_no_item_leakage,
    compute_split_audit,
    write_split_audit,
)


# ---------------------------------------------------------------------------
# Unit tests: leak-free input contract (task 4.2)
# ---------------------------------------------------------------------------

def test_allowed_keys_are_only_eye_features_and_quality():
    keys = set(allowed_model_input_keys(include_quality=True))
    assert set(EYE_FEATURE_NAMES).issubset(keys)
    assert "eye_missing" in keys
    # The allow-list must never contain a forbidden field.
    assert not any(is_forbidden_input_key(k) for k in keys)


@pytest.mark.parametrize(
    "bad_key",
    ["subject", "book", "session", "run", "row_idx", "item_id", "text", "n_char",
     "dur", "raw_duration", "n_samples", "bert_embedding", "semantic_shift",
     "y_cogload", "subject_idx", "text_hash"],
)
def test_is_forbidden_input_key_flags_known_leaks(bad_key):
    assert is_forbidden_input_key(bad_key)


def test_assert_no_forbidden_inputs_raises_on_leak():
    with pytest.raises(ValueError):
        assert_no_forbidden_inputs(list(EYE_FEATURE_NAMES) + ["item_id"])


def test_build_model_input_features_drops_forbidden_columns():
    n = 5
    meta = pd.DataFrame({name: np.arange(n, dtype=float) for name in EYE_FEATURE_NAMES})
    meta["eye_missing"] = 0.0
    # Inject every forbidden column we can think of.
    for c in ("subject", "book", "run", "row_idx", "item_id", "text", "n_char",
              "dur", "n_samples", "bert_embedding", "semantic_shift", "y_cogload"):
        meta[c] = 1
    feats = build_model_input_features(meta)
    assert set(feats.columns).issubset(set(allowed_model_input_keys()))
    assert not any(is_forbidden_input_key(c) for c in feats.columns)
    # BERT / target distance are never present.
    assert "bert_embedding" not in feats.columns
    assert "semantic_shift" not in feats.columns


# ---------------------------------------------------------------------------
# Unit tests: dataset cognitive-load targets + maskability (task 4.1)
# ---------------------------------------------------------------------------

def _synthetic_cogdata(y_cogload: list[int]) -> CogData:
    n = len(y_cogload)
    rng = np.random.default_rng(0)
    meta = pd.DataFrame(
        {
            "book": ["A"] * n,
            "n_char": [5] * n,
            "item_id": [f"item-{i}" for i in range(n)],
            "y_cogload": y_cogload,
            "semantic_shift": [float(i) / 10.0 for i in range(n)],
            "subject_idx": [0] * n,
            "split": ["train"] * n,
        }
    )
    return CogData(
        eeg=rng.normal(size=(n, 8, 8)).astype(np.float32),
        eye=rng.normal(size=(n, len(EYE_FEATURE_NAMES))).astype(np.float32),
        text=rng.normal(size=(n, 12)).astype(np.float32),
        meta=meta,
        subject_to_idx={"sub-04": 0},
    )


def test_pair_dataset_returns_cogload_targets_and_mask():
    data = _synthetic_cogdata([0, 1, 2, NO_LABEL])
    ds = PairDataset(data, np.arange(4), seed=1)
    seen = {}
    for pos in range(len(ds)):
        item = ds[pos]
        assert {"cogload", "cogload_mask", "semantic_shift"}.issubset(item.keys())
        idx = int(item["index"])
        y = int(item["cogload"])
        seen[idx] = y
        expected_mask = 0.0 if y == NO_LABEL else 1.0
        assert float(item["cogload_mask"]) == expected_mask
        assert item["semantic_shift"].dtype.is_floating_point
    # The NO_LABEL row is still present (excludable, not deleted).
    assert NO_LABEL in seen.values()


def test_no_label_rows_are_retained_not_dropped():
    data = _synthetic_cogdata([0, NO_LABEL, 2, NO_LABEL])
    ds = PairDataset(data, np.arange(4), seed=2)
    # All four rows remain available; masking handles exclusion downstream.
    assert len(ds) == 4
    masks = [float(ds[p]["cogload_mask"]) for p in range(len(ds))]
    assert masks.count(0.0) == 2


# ---------------------------------------------------------------------------
# Unit tests: split-audit utility (task 4.3)
# ---------------------------------------------------------------------------

def _multi_subject_meta(n_items: int = 12, n_subjects: int = 3) -> pd.DataFrame:
    rows = []
    for s in range(n_subjects):
        for i in range(n_items):
            rows.append(
                {
                    "subject": f"sub-{s:02d}",
                    "book": "A",
                    "run": 1,
                    "row_idx": i,
                    "text": f"t{i}",
                }
            )
    return pd.DataFrame(rows)


def test_compute_split_audit_reports_disjoint_counts():
    meta = assign_blocked_splits(_multi_subject_meta(), fold=0, n_blocks=4)
    audit = compute_split_audit(meta)
    assert audit["item_overlap_counts"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert audit["item_disjoint"] is True
    assert audit["n_samples"] == len(meta)
    assert sum(audit["sample_counts_by_split"].values()) <= len(meta)


def test_write_split_audit_writes_json(tmp_path):
    meta = assign_blocked_splits(_multi_subject_meta(), fold=0, n_blocks=4)
    path = write_split_audit(meta, tmp_path, run_name="unit_audit")
    assert path.exists()
    import json

    payload = json.loads(path.read_text())
    assert payload["run_name"] == "unit_audit"
    assert "item_overlap_counts" in payload and "unique_items_by_split" in payload


# ---------------------------------------------------------------------------
# Property 2 (single property test, >= 100 iterations)
# Feature: ccl2026-cogalign-next, Property 2: For any generated sample, the
# assembled EEG/Eye model-input feature set contains none of the forbidden
# fields (subject, book/session, run, row_idx, item_id, raw text,
# n_char/character count, raw reading duration, eye sample count).
# Validates: Requirements 3.4, 4.2, 5.4, 2.3
# ---------------------------------------------------------------------------

_FORBIDDEN_POOL = tuple(FORBIDDEN_MODEL_COLUMNS) + (
    "bert_embedding",
    "bert_vec",
    "text_embedding",
    "semantic_shift",
    "y_cogload",
    "subject_idx",
    "text_hash",
)
_BENIGN_NAMES = st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=8).filter(
    lambda s: not is_forbidden_input_key(s) and s not in EYE_FEATURE_NAMES and s != "eye_missing"
)


@st.composite
def _meta_with_forbidden(draw):
    n = draw(st.integers(min_value=1, max_value=6))
    cols: dict[str, list] = {}
    # Always include the legitimate eye features + quality mask.
    for name in EYE_FEATURE_NAMES:
        cols[name] = list(np.arange(n, dtype=float))
    cols["eye_missing"] = [0.0] * n
    # Inject an arbitrary subset of forbidden columns.
    for c in draw(st.lists(st.sampled_from(_FORBIDDEN_POOL), unique=True)):
        cols[c] = list(range(n))
    # Inject arbitrary benign extra columns (also excluded by the allow-list).
    for c in draw(st.lists(_BENIGN_NAMES, unique=True, max_size=4)):
        cols.setdefault(c, list(range(n)))
    return pd.DataFrame(cols)


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(meta=_meta_with_forbidden())
def test_property2_forbidden_fields_never_model_inputs(meta):
    # Feature: ccl2026-cogalign-next, Property 2: forbidden fields never inputs.
    feats = build_model_input_features(meta, include_quality=True)
    assert not any(is_forbidden_input_key(c) for c in feats.columns)
    # Assembled keys are a subset of the explicit allow-list.
    assert set(feats.columns).issubset(set(allowed_model_input_keys(include_quality=True)))


# ---------------------------------------------------------------------------
# Property 3 (single property test, >= 100 iterations)
# Feature: ccl2026-cogalign-next, Property 3: For any multi-subject dataset and
# resulting split assignment, all samples sharing an item_id are assigned to
# exactly one split, and the train/val/test item_id sets are pairwise disjoint.
# Validates: Requirements 6.1
# ---------------------------------------------------------------------------

_TOKEN = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=6)


@st.composite
def _multi_subject_dataset(draw):
    n_books = draw(st.integers(min_value=1, max_value=2))
    n_subjects = draw(st.integers(min_value=1, max_value=4))
    n_blocks = draw(st.integers(min_value=2, max_value=7))
    fold = draw(st.integers(min_value=0, max_value=6))
    rows = []
    for b in range(n_books):
        book = f"book{b}"
        n_rows = draw(st.integers(min_value=1, max_value=12))
        # distinct row texts within the book
        texts = [f"r{b}_{i}_{draw(_TOKEN)}" for i in range(n_rows)]
        for s in range(n_subjects):
            for i, text in enumerate(texts):
                rows.append(
                    {
                        "subject": f"sub-{s:02d}",
                        "book": book,
                        "run": 1,
                        "row_idx": i,
                        "text": text,
                    }
                )
    return pd.DataFrame(rows), fold, n_blocks


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=_multi_subject_dataset())
def test_property3_splits_are_item_disjoint(data):
    # Feature: ccl2026-cogalign-next, Property 3: splits are item-disjoint.
    meta, fold, n_blocks = data
    out = assign_blocked_splits(meta, fold=fold, n_blocks=n_blocks)

    # (a) Every item_id maps to exactly one split.
    per_item_splits = out.groupby("item_id")["split"].nunique()
    assert (per_item_splits == 1).all()

    # (b) Train/val/test item_id sets are pairwise disjoint.
    sets = {s: set(out.loc[out["split"] == s, "item_id"]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])

    # The repo's own leakage guard must agree.
    check_no_item_leakage(out)


# ---------------------------------------------------------------------------
# Property 5 (single property test, >= 100 iterations)
# Feature: ccl2026-cogalign-next, Property 5: For any set of rows,
# item_id = book|run|row_idx|text_hash is deterministic (identical row content
# yields identical item_id) and injective over distinct rows (distinct rows
# yield distinct item_id).
# Validates: Requirements 3.1, 3.2
# ---------------------------------------------------------------------------

# Constrain tokens to alphanumerics so the '|' delimiters remain unambiguous
# (real book names / Chinese text never contain the "|run-"/"|row-" delimiters).
_SAFE_TOKEN = st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEF0123456789", min_size=1, max_size=8)


@st.composite
def _distinct_rows(draw):
    n = draw(st.integers(min_value=1, max_value=20))
    seen = set()
    rows = []
    attempts = 0
    while len(rows) < n and attempts < n * 20:
        attempts += 1
        row = (
            draw(_SAFE_TOKEN),                       # book
            draw(st.integers(min_value=0, max_value=99)),    # run
            draw(st.integers(min_value=0, max_value=9999)),  # row_idx
            draw(_SAFE_TOKEN),                       # text
        )
        if row in seen:
            continue
        seen.add(row)
        rows.append(row)
    return pd.DataFrame(rows, columns=["book", "run", "row_idx", "text"])


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(df=_distinct_rows())
def test_property5_item_id_deterministic_and_injective(df):
    # Feature: ccl2026-cogalign-next, Property 5: item_id deterministic + injective.
    out1 = add_item_ids(df)
    out2 = add_item_ids(df.copy())

    # Deterministic: identical content -> identical item_id.
    assert list(out1["item_id"]) == list(out2["item_id"])

    # Injective: distinct (book, run, row_idx, text) -> distinct item_id.
    n_distinct_rows = len(df.drop_duplicates(["book", "run", "row_idx", "text"]))
    n_distinct_ids = out1["item_id"].nunique()
    assert n_distinct_ids == n_distinct_rows
