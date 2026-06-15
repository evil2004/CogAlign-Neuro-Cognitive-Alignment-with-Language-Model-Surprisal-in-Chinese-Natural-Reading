"""Cognitive-load label builder (Phase 2, New Label Builder).

This module turns frozen BERT-base-Chinese row embeddings into the main-task
labels used by the CCL2026 CogAlign-Load branch:

1. ``semantic_shift`` (Requirements 5.1, 5.2) - a continuous, per-row measure of
   contextual semantic-integration demand, computed from the *frozen* BERT row
   embedding of the current row against the mean of the previous ``k`` context
   rows in reading order (default ``k = 3``, configurable):

       semantic_shift(row_i) = 1 - cosine( BERT(row_i),
                                            mean(BERT(row_{i-1 .. i-k})) )

   The computation runs independently per ``(subject, book, run)`` reading-order
   sequence so each participant's traversal of a text gets its own context.

2. ``y_cogload`` low/medium/high tercile classes in ``{0, 1, 2}`` (Requirements
   5.3, 6.3) whose thresholds are fitted on **train items only** and applied
   unchanged to validation/test.

Leakage rules enforced here:
- BERT embeddings are used **only** to build labels. They are never returned as a
  model input feature. The classifier branch consumes EEG/Eye only.
- Tercile thresholds are a deterministic function of the train split alone.

Insufficient-context handling (documented contract):
- For each ``(subject, book, run)`` sequence the row at reading position ``p``
  uses the previous ``min(p, k)`` rows as context.
- A row is considered to have sufficient context when it has at least
  ``min_context_rows`` predecessors in its sequence (default ``1``). The very
  first row(s) of every sequence therefore have *insufficient context*.
- Insufficient-context rows get ``semantic_shift = NaN`` and
  ``semantic_shift_valid = False`` rather than a silently fabricated ``0.0``.
  They are excluded from threshold fitting and receive ``y_cogload = -1``
  (the explicit "no label" sentinel), so they can be masked downstream instead
  of contaminating the train statistics.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Default context window (number of previous rows averaged into the context).
DEFAULT_CONTEXT_WINDOW = 3
# Minimum number of in-sequence predecessors required to emit a label.
DEFAULT_MIN_CONTEXT_ROWS = 1
# Ordering / grouping contract for reading-order sequences.
SEQUENCE_GROUP_KEYS = ("subject", "book", "run")
SEQUENCE_ORDER_KEY = "row_idx"
# Sentinel class id for rows without a valid semantic_shift label.
NO_LABEL = -1


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two 1-D vectors, robust to zero vectors."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_semantic_shift(
    meta: pd.DataFrame,
    bert_embeddings: np.ndarray,
    k: int = DEFAULT_CONTEXT_WINDOW,
    min_context_rows: int = DEFAULT_MIN_CONTEXT_ROWS,
    group_keys: tuple[str, ...] = SEQUENCE_GROUP_KEYS,
    order_key: str = SEQUENCE_ORDER_KEY,
) -> pd.DataFrame:
    """Compute per-row ``semantic_shift`` from frozen BERT row embeddings.

    Parameters
    ----------
    meta:
        Row-level metadata. Must contain ``group_keys`` and ``order_key`` and be
        row-aligned with ``bert_embeddings`` (row ``j`` of ``meta`` corresponds to
        ``bert_embeddings[j]``).
    bert_embeddings:
        ``(N, D)`` array of frozen BERT-base-Chinese row embeddings.
    k:
        Context window size (number of previous rows averaged). Default 3.
    min_context_rows:
        Minimum predecessors required for a valid label. Rows with fewer are
        marked insufficient (``NaN`` shift, ``valid = False``).

    Returns
    -------
    A copy of ``meta`` with two added columns:
    - ``semantic_shift`` : float, ``NaN`` where context is insufficient.
    - ``semantic_shift_valid`` : bool, ``True`` where a real value was computed.

    Notes
    -----
    BERT embeddings are consumed here purely to construct the label and are not
    propagated into any model-input feature set.
    """
    if k < 1:
        raise ValueError(f"context window k must be >= 1, got {k}")
    if min_context_rows < 1:
        raise ValueError(f"min_context_rows must be >= 1, got {min_context_rows}")
    bert = np.asarray(bert_embeddings, dtype=np.float64)
    if bert.ndim != 2:
        raise ValueError(f"bert_embeddings must be 2-D, got shape {bert.shape}")
    if bert.shape[0] != len(meta):
        raise ValueError(
            f"bert_embeddings rows ({bert.shape[0]}) must match meta rows ({len(meta)})"
        )

    out = meta.copy()
    # Preserve original row alignment with the embedding matrix.
    out["_row"] = np.arange(len(out))
    shift = np.full(len(out), np.nan, dtype=np.float64)
    valid = np.zeros(len(out), dtype=bool)

    for _, group in out.groupby(list(group_keys), sort=False):
        ordered = group.sort_values(order_key)
        rows = ordered["_row"].to_numpy()
        for pos in range(len(rows)):
            n_ctx = min(pos, k)
            if n_ctx < min_context_rows:
                # Insufficient context: leave NaN / invalid.
                continue
            current = bert[rows[pos]]
            ctx_rows = rows[pos - n_ctx : pos]
            context = bert[ctx_rows].mean(axis=0)
            shift[rows[pos]] = 1.0 - _cosine(current, context)
            valid[rows[pos]] = True

    out["semantic_shift"] = shift
    out["semantic_shift_valid"] = valid
    out = out.drop(columns=["_row"])
    return out


@dataclass(frozen=True)
class CogLoadThresholds:
    """Tercile thresholds fitted on train items only."""

    q1: float
    q2: float
    strategy: str
    n_train_valid: int
    context_window: int

    def to_dict(self) -> dict:
        return asdict(self)


def fit_cogload_thresholds(
    semantic_shift: np.ndarray | pd.Series,
    split: np.ndarray | pd.Series,
    valid: np.ndarray | pd.Series | None = None,
    strategy: str = "tercile",
    context_window: int = DEFAULT_CONTEXT_WINDOW,
) -> CogLoadThresholds:
    """Fit low/med/high tercile thresholds using TRAIN rows only.

    The thresholds are the 1/3 and 2/3 empirical quantiles of the valid
    ``semantic_shift`` values whose ``split == "train"``. Validation/test rows are
    never consulted, which makes the fit invariant to any mutation of val/test
    rows (Property 1 / Requirements 5.3, 6.3).
    """
    if strategy != "tercile":
        raise ValueError(f"unsupported strategy: {strategy!r}")
    shift = np.asarray(semantic_shift, dtype=np.float64)
    split = np.asarray(split)
    if valid is None:
        valid_mask = ~np.isnan(shift)
    else:
        valid_mask = np.asarray(valid, dtype=bool) & ~np.isnan(shift)

    train_mask = (split == "train") & valid_mask
    train_vals = shift[train_mask]
    if train_vals.size == 0:
        raise ValueError("No valid train-split semantic_shift values to fit thresholds.")
    q1, q2 = np.quantile(train_vals, [1.0 / 3.0, 2.0 / 3.0])
    return CogLoadThresholds(
        q1=float(q1),
        q2=float(q2),
        strategy=strategy,
        n_train_valid=int(train_vals.size),
        context_window=int(context_window),
    )


def assign_cogload_classes(
    semantic_shift: np.ndarray | pd.Series,
    thresholds: CogLoadThresholds,
    valid: np.ndarray | pd.Series | None = None,
) -> np.ndarray:
    """Map ``semantic_shift`` to {0,1,2} using fitted thresholds.

    Assignment is deterministic: ``shift < q1 -> 0`` (low), ``q1 <= shift < q2 ->
    1`` (medium), ``shift >= q2 -> 2`` (high). Insufficient-context / NaN rows get
    the ``NO_LABEL`` (-1) sentinel.
    """
    shift = np.asarray(semantic_shift, dtype=np.float64)
    if valid is None:
        valid_mask = ~np.isnan(shift)
    else:
        valid_mask = np.asarray(valid, dtype=bool) & ~np.isnan(shift)

    classes = np.full(shift.shape, NO_LABEL, dtype=np.int64)
    safe = np.where(valid_mask, shift, 0.0)
    digitized = np.digitize(safe, [thresholds.q1, thresholds.q2]).astype(np.int64)
    classes[valid_mask] = digitized[valid_mask]
    return classes


def build_cogload_labels(
    meta: pd.DataFrame,
    bert_embeddings: np.ndarray,
    k: int = DEFAULT_CONTEXT_WINDOW,
    min_context_rows: int = DEFAULT_MIN_CONTEXT_ROWS,
    strategy: str = "tercile",
) -> tuple[pd.DataFrame, CogLoadThresholds]:
    """End-to-end label build: semantic_shift -> train-only terciles -> classes.

    ``meta`` must already carry a ``split`` column ("train"/"val"/"test").
    Returns the augmented metadata and the fitted thresholds.
    """
    if "split" not in meta.columns:
        raise ValueError("meta must contain a 'split' column before labeling.")
    labeled = compute_semantic_shift(
        meta,
        bert_embeddings,
        k=k,
        min_context_rows=min_context_rows,
    )
    thresholds = fit_cogload_thresholds(
        labeled["semantic_shift"],
        labeled["split"],
        valid=labeled["semantic_shift_valid"],
        strategy=strategy,
        context_window=k,
    )
    labeled["y_cogload"] = assign_cogload_classes(
        labeled["semantic_shift"],
        thresholds,
        valid=labeled["semantic_shift_valid"],
    )
    labeled["cogload_q1"] = thresholds.q1
    labeled["cogload_q2"] = thresholds.q2
    return labeled, thresholds


def persist_cogload_labels(
    meta: pd.DataFrame,
    thresholds: CogLoadThresholds,
    out_dir: Path | str,
    run_name: str,
    extra_metadata: dict | None = None,
) -> dict[str, Path]:
    """Persist labels + thresholds + metadata under ``out_dir``.

    Writes two files keyed by ``run_name``:
    - ``{run_name}_cogload_labels.csv`` : per-row labels (id columns + shift +
      validity + class). BERT vectors are intentionally not written.
    - ``{run_name}_cogload_thresholds.json`` : fitted thresholds + run metadata.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    id_cols = [
        c
        for c in ("subject", "book", "run", "row_idx", "item_id", "split")
        if c in meta.columns
    ]
    label_cols = id_cols + [
        c
        for c in ("semantic_shift", "semantic_shift_valid", "y_cogload")
        if c in meta.columns
    ]
    labels_path = out_dir / f"{run_name}_cogload_labels.csv"
    meta[label_cols].to_csv(labels_path, index=False)

    n_valid = int(meta.get("semantic_shift_valid", pd.Series(dtype=bool)).sum())
    class_counts = (
        meta.loc[meta["y_cogload"] != NO_LABEL, "y_cogload"].value_counts().sort_index()
        if "y_cogload" in meta.columns
        else pd.Series(dtype=int)
    )
    split_class_counts = {}
    if {"split", "y_cogload"}.issubset(meta.columns):
        for split_name in ("train", "val", "test"):
            sub = meta[(meta["split"] == split_name) & (meta["y_cogload"] != NO_LABEL)]
            split_class_counts[split_name] = {
                int(cls): int(cnt) for cls, cnt in sub["y_cogload"].value_counts().sort_index().items()
            }

    metadata = {
        "run_name": run_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "thresholds": thresholds.to_dict(),
        "label_source": "frozen BERT-base-Chinese row embeddings",
        "semantic_shift_formula": "1 - cosine(BERT(row_i), mean(BERT(row_{i-1..i-k})))",
        "context_window_k": thresholds.context_window,
        "no_label_sentinel": NO_LABEL,
        "n_rows": int(len(meta)),
        "n_valid_semantic_shift": n_valid,
        "n_insufficient_context": int(len(meta) - n_valid),
        "class_counts": {int(cls): int(cnt) for cls, cnt in class_counts.items()},
        "class_counts_by_split": split_class_counts,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    thresholds_path = out_dir / f"{run_name}_cogload_thresholds.json"
    thresholds_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))

    return {"labels": labels_path, "thresholds": thresholds_path}
