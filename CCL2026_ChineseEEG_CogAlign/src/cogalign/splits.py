from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def add_item_ids(meta: pd.DataFrame) -> pd.DataFrame:
    out = meta.copy()
    out["item_id"] = (
        out["book"].astype(str)
        + "|run-"
        + out["run"].astype(int).astype(str).str.zfill(2)
        + "|row-"
        + out["row_idx"].astype(int).astype(str).str.zfill(4)
        + "|"
        + out["text"].astype(str)
    )
    return out


def assign_blocked_splits(meta: pd.DataFrame, fold: int = 0, n_blocks: int = 7) -> pd.DataFrame:
    """Assign item-disjoint train/val/test splits by contiguous text blocks."""
    out = add_item_ids(meta)
    item_rows = (
        out[["book", "run", "row_idx", "text", "item_id"]]
        .drop_duplicates("item_id")
        .sort_values(["book", "run", "row_idx", "text"])
        .reset_index(drop=True)
    )
    block_lookup: dict[str, int] = {}
    for _, group in item_rows.groupby("book", sort=False):
        indices = group.index.to_numpy()
        for block_id, block_indices in enumerate(np.array_split(indices, n_blocks)):
            for idx in block_indices:
                block_lookup[str(item_rows.loc[idx, "item_id"])] = block_id
    out["item_block"] = out["item_id"].map(block_lookup).astype(int)
    test_block = fold % n_blocks
    val_block = (fold + 1) % n_blocks
    out["split"] = "train"
    out.loc[out["item_block"] == val_block, "split"] = "val"
    out.loc[out["item_block"] == test_block, "split"] = "test"
    return out


def check_no_item_leakage(meta: pd.DataFrame) -> None:
    sets = {s: set(meta.loc[meta["split"] == s, "item_id"]) for s in ("train", "val", "test")}
    overlaps = {
        "train_val": sets["train"] & sets["val"],
        "train_test": sets["train"] & sets["test"],
        "val_test": sets["val"] & sets["test"],
    }
    bad = {k: len(v) for k, v in overlaps.items() if v}
    if bad:
        raise RuntimeError(f"Item leakage detected: {bad}")


def compute_split_audit(meta: pd.DataFrame) -> dict:
    """Compute a leakage/split audit summary for ``meta`` (Requirement 6.1).

    Returns a JSON-serializable dict with per-split unique ``item_id`` counts,
    per-split sample counts and the pairwise train/val/test ``item_id`` overlap
    counts. Zero overlaps confirm an item-disjoint split.
    """
    splits = ("train", "val", "test")
    sets = {s: set(meta.loc[meta["split"] == s, "item_id"]) for s in splits}
    return {
        "n_samples": int(len(meta)),
        "sample_counts_by_split": {
            s: int((meta["split"] == s).sum()) for s in splits
        },
        "unique_items_by_split": {s: int(len(sets[s])) for s in splits},
        "item_overlap_counts": {
            "train_val": int(len(sets["train"] & sets["val"])),
            "train_test": int(len(sets["train"] & sets["test"])),
            "val_test": int(len(sets["val"] & sets["test"])),
        },
        "item_disjoint": bool(
            not (sets["train"] & sets["val"])
            and not (sets["train"] & sets["test"])
            and not (sets["val"] & sets["test"])
        ),
    }


def write_split_audit(meta: pd.DataFrame, out_dir: "Path | str", run_name: str) -> "Path":
    """Write the split audit (see :func:`compute_split_audit`) as JSON.

    The file is saved to ``out_dir`` (typically ``results/logs/``) as
    ``{run_name}_split_audit.json`` and the path is returned.
    """
    from pathlib import Path as _Path

    out_dir = _Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = compute_split_audit(meta)
    audit["run_name"] = run_name
    path = out_dir / f"{run_name}_split_audit.json"
    path.write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    return path


def assign_loso_splits(meta: pd.DataFrame, test_subject: str | None = None) -> pd.DataFrame:
    """Leave-one-subject-out split for subject generalization."""
    out = add_item_ids(meta)
    subjects = sorted(out["subject"].unique())
    if not subjects:
        raise RuntimeError("No subjects available for LOSO split.")
    test_subject = test_subject or subjects[-1]
    val_subject = next(s for s in subjects if s != test_subject)
    out["split"] = "train"
    out.loc[out["subject"] == val_subject, "split"] = "val"
    out.loc[out["subject"] == test_subject, "split"] = "test"
    out["item_block"] = -1
    return out


def assign_dual_heldout_splits(
    meta: pd.DataFrame,
    fold: int = 0,
    n_blocks: int = 7,
    test_subject: str | None = None,
) -> pd.DataFrame:
    """Hold out both a subject and a contiguous item block for strict testing."""
    out = assign_blocked_splits(meta, fold=fold, n_blocks=n_blocks)
    subjects = sorted(out["subject"].unique())
    test_subject = test_subject or subjects[-1]
    test_block = fold % n_blocks
    val_block = (fold + 1) % n_blocks
    out["split"] = "ignore"
    train_mask = (out["subject"] != test_subject) & (~out["item_block"].isin([test_block, val_block]))
    val_mask = (out["subject"] != test_subject) & (out["item_block"] == val_block)
    test_mask = (out["subject"] == test_subject) & (out["item_block"] == test_block)
    out.loc[train_mask, "split"] = "train"
    out.loc[val_mask, "split"] = "val"
    out.loc[test_mask, "split"] = "test"
    out = out[out["split"].isin(["train", "val", "test"])].reset_index(drop=True)
    return out


def limit_items_per_book(meta: pd.DataFrame, max_items_per_book: int | None) -> pd.DataFrame:
    if max_items_per_book is None:
        return meta
    keep: set[str] = set()
    tmp = add_item_ids(meta)
    item_rows = (
        tmp[["book", "run", "row_idx", "text", "item_id"]]
        .drop_duplicates("item_id")
        .sort_values(["book", "run", "row_idx", "text"])
    )
    for _, group in item_rows.groupby("book", sort=False):
        keep.update(group.head(max_items_per_book)["item_id"].tolist())
    return tmp[tmp["item_id"].isin(keep)].reset_index(drop=True)
