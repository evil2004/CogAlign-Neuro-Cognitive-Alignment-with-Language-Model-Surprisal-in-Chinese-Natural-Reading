from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from .config import EYE_FEATURE_NAMES, FORBIDDEN_MODEL_COLUMNS, ExperimentConfig
from .eye import build_eye_features_for_run
from .labels import NO_LABEL, build_cogload_labels
from .splits import (
    assign_blocked_splits,
    assign_dual_heldout_splits,
    assign_loso_splits,
    check_no_item_leakage,
    limit_items_per_book,
)

# ---------------------------------------------------------------------------
# Leak-free model-input contract (Phase 3, task 4.2)
# ---------------------------------------------------------------------------
# The EEG/Eye encoder branch may only consume the raw EEG epoch tensor plus the
# leak-free, train-normalized eye feature columns (and an optional eye quality
# mask). EVERY other field is forbidden as a classifier input. This is enforced
# by an explicit allow-list + an assertion guard so forbidden fields cannot
# silently reach the encoder.

# Permitted tabular feature keys for the Eye branch.
ALLOWED_EYE_FEATURE_KEYS: tuple[str, ...] = tuple(EYE_FEATURE_NAMES)
# Eye-quality mask is a derived flag (0/1 missingness), not a leaky raw field.
ALLOWED_QUALITY_KEYS: tuple[str, ...] = ("eye_missing",)

# Substrings that mark a column as a forbidden input regardless of exact name
# (frozen BERT vectors / language-model embeddings and the text-hash component).
FORBIDDEN_KEY_SUBSTRINGS: tuple[str, ...] = ("bert", "embedding", "text_hash")
# Additional explicitly forbidden keys: targets, label-derived distances and
# nuisance ids that must never be a positive predictive input.
FORBIDDEN_EXTRA_KEYS: tuple[str, ...] = (
    "semantic_shift",          # the label-derived "target distance"
    "semantic_shift_valid",
    "y_cogload",               # the classification target itself
    "cogload_q1",
    "cogload_q2",
    "subject_idx",             # adversarial nuisance target, never a positive input
    "item_block",
    "split",
)


def is_forbidden_input_key(key: str) -> bool:
    """Return True if ``key`` must never be passed to the EEG/Eye encoder."""
    lowered = str(key).lower()
    if key in FORBIDDEN_MODEL_COLUMNS:
        return True
    if key in FORBIDDEN_EXTRA_KEYS:
        return True
    return any(sub in lowered for sub in FORBIDDEN_KEY_SUBSTRINGS)


def assert_no_forbidden_inputs(feature_keys) -> None:
    """Raise ``ValueError`` if any forbidden field is present in ``feature_keys``.

    Used as an explicit guard so forbidden fields (raw text, BERT embeddings,
    text length / n_char, row_idx, run/book/session/subject id, item_id, raw
    duration, eye sample count, target distance) cannot reach the encoder.
    """
    offending = sorted({k for k in feature_keys if is_forbidden_input_key(k)})
    if offending:
        raise ValueError(
            "Forbidden fields would reach the EEG/Eye encoder: "
            f"{offending}. Model inputs are restricted to the leak-free eye "
            "features (and optional eye-quality mask); EEG is provided as a raw "
            "epoch tensor."
        )


def allowed_model_input_keys(include_quality: bool = True) -> tuple[str, ...]:
    """Return the permitted tabular model-input feature keys (guarded)."""
    keys = ALLOWED_EYE_FEATURE_KEYS
    if include_quality:
        keys = keys + ALLOWED_QUALITY_KEYS
    # Defensive: the allow-list itself must never contain a forbidden field.
    assert_no_forbidden_inputs(keys)
    return keys


def build_model_input_features(meta: pd.DataFrame, include_quality: bool = True) -> pd.DataFrame:
    """Assemble the EEG/Eye model-input feature table with ONLY permitted keys.

    This is the single choke point for tabular features handed to the encoder.
    It selects exclusively from the allow-list and asserts the result is
    forbidden-field free, so leaky columns present in ``meta`` (text, BERT,
    n_char, ids, duration, n_samples, target distance) can never pass through.
    """
    keys = [k for k in allowed_model_input_keys(include_quality) if k in meta.columns]
    assert_no_forbidden_inputs(keys)
    return meta[keys].copy()


@dataclass
class CogData:
    eeg: np.ndarray
    eye: np.ndarray
    text: np.ndarray
    meta: pd.DataFrame
    subject_to_idx: dict[str, int]
    eye_scaler: StandardScaler | None = None


def _epoch_files(cache_root: Path, subjects: tuple[str, ...], books: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for subject in subjects:
        for book in books:
            path = cache_root / f"epochs_{subject}_{book}_0.5_30.npz"
            if path.exists():
                files.append(path)
    return files


def load_epoch_arrays(cfg: ExperimentConfig) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    cache_root = cfg.paths.epoch_cache
    files = _epoch_files(cache_root, cfg.subjects, cfg.books)
    if not files:
        cache_root = cfg.paths.legacy_epoch_cache
        files = _epoch_files(cache_root, cfg.subjects, cfg.books)
    if not files:
        raise FileNotFoundError(f"No epoch caches found in {cfg.paths.epoch_cache} or {cfg.paths.legacy_epoch_cache}")
    eeg_list: list[np.ndarray] = []
    text_list: list[np.ndarray] = []
    meta_list: list[pd.DataFrame] = []
    for path in files:
        data = np.load(path, allow_pickle=True)
        meta = pd.DataFrame(data["meta"])
        meta = meta.rename(columns={"session": "book"})
        meta["book"] = meta["book"].astype(str)
        meta["subject"] = meta["subject"].astype(str)
        meta["run"] = meta["run"].astype(int)
        meta["row_idx"] = meta["row_idx"].astype(int)
        meta["text"] = meta["text"].astype(str)
        meta = limit_items_per_book(meta, cfg.max_items_per_book)
        if meta.empty:
            continue
        local_idx = meta.index.to_numpy()
        eeg_list.append(data["X"][local_idx].astype(np.float32))
        text_list.append(data["E"][local_idx].astype(np.float32))
        meta_list.append(meta.reset_index(drop=True))
    if not eeg_list:
        raise RuntimeError("All epoch files were filtered out.")
    eeg = np.concatenate(eeg_list, axis=0)
    text = np.concatenate(text_list, axis=0)
    meta = pd.concat(meta_list, ignore_index=True)
    return eeg, text, meta


def attach_eye_features(cfg: ExperimentConfig, meta: pd.DataFrame) -> pd.DataFrame:
    if cfg.eye_source == "zeros":
        out = meta.copy()
        for name in EYE_FEATURE_NAMES:
            out[name] = 0.0
        out["eye_missing"] = 1.0
        return out
    frames = []
    keys = meta[["subject", "book", "run"]].drop_duplicates().itertuples(index=False)
    for subject, book, run in keys:
        frames.append(
            build_eye_features_for_run(
                cfg.paths.data_root,
                cfg.paths.eye_run_cache,
                str(subject),
                str(book),
                int(run),
            )
        )
    eye_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out = meta.merge(eye_df, on=["subject", "book", "run", "row_idx"], how="left")
    for name in EYE_FEATURE_NAMES:
        out[name] = pd.to_numeric(out.get(name, 0.0), errors="coerce").fillna(0.0)
    out["eye_missing"] = pd.to_numeric(out.get("eye_missing", 1.0), errors="coerce").fillna(1.0)
    return out


def add_semantic_shift(meta: pd.DataFrame, text: np.ndarray) -> pd.DataFrame:
    """Deprecated legacy semantic-shift helper.

    Retained for backward compatibility only. ``prepare_data`` now delegates to
    :func:`cogalign.labels.build_cogload_labels`, which computes per-(subject,
    book, run) semantic_shift with an explicit insufficient-context (NO_LABEL)
    contract. Prefer that path.
    """
    out = meta.copy()
    out["_row"] = np.arange(len(out))
    item_first = (
        out[["item_id", "book", "run", "row_idx", "_row"]]
        .drop_duplicates("item_id")
        .sort_values(["book", "run", "row_idx"])
        .reset_index(drop=True)
    )
    shifts: dict[str, float] = {}
    for _, group in item_first.groupby("book", sort=False):
        rows = group["_row"].to_numpy()
        embeds = text[rows]
        norms = np.linalg.norm(embeds, axis=1, keepdims=True) + 1e-8
        embeds = embeds / norms
        for pos, (_, item) in enumerate(group.iterrows()):
            if pos == 0:
                shifts[str(item["item_id"])] = 0.0
            else:
                start = max(0, pos - 3)
                ctx = embeds[start:pos].mean(axis=0)
                ctx = ctx / (np.linalg.norm(ctx) + 1e-8)
                shifts[str(item["item_id"])] = float(1.0 - np.dot(embeds[pos], ctx))
    out["semantic_shift"] = out["item_id"].map(shifts).astype(float)
    out = out.drop(columns=["_row"])
    return out


def fit_cogload_labels(meta: pd.DataFrame) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Deprecated legacy tercile fitter (see :func:`add_semantic_shift`)."""
    out = meta.copy()
    train_vals = out.loc[out["split"] == "train", "semantic_shift"].to_numpy(dtype=float)
    q1, q2 = np.quantile(train_vals, [1.0 / 3.0, 2.0 / 3.0])
    out["y_cogload"] = np.digitize(out["semantic_shift"].to_numpy(dtype=float), [q1, q2]).astype(int)
    return out, (float(q1), float(q2))


def prepare_data(cfg: ExperimentConfig) -> CogData:
    for path in (cfg.paths.cache_dir, cfg.paths.table_dir, cfg.paths.fig_dir, cfg.paths.log_dir, cfg.paths.model_dir):
        path.mkdir(parents=True, exist_ok=True)
    eeg, text, meta = load_epoch_arrays(cfg)
    if cfg.protocol == "blocked":
        meta = assign_blocked_splits(meta, fold=cfg.fold, n_blocks=cfg.n_blocks)
        check_no_item_leakage(meta)
    elif cfg.protocol == "loso":
        meta = assign_loso_splits(meta, test_subject=cfg.test_subject)
    elif cfg.protocol == "dual":
        meta = assign_dual_heldout_splits(meta, fold=cfg.fold, n_blocks=cfg.n_blocks, test_subject=cfg.test_subject)
    else:
        raise ValueError(f"Unknown protocol: {cfg.protocol}")
    # Cognitive-load targets via the Phase 2 label builder (labels.py). This
    # computes per-(subject, book, run) semantic_shift from the frozen BERT row
    # embeddings, fits tercile thresholds on TRAIN rows only, and assigns
    # y_cogload in {0,1,2}. Rows with insufficient reading-order context get the
    # NO_LABEL (-1) sentinel and a semantic_shift_valid=False flag so they can be
    # masked out of the cognitive-load task instead of contaminating it.
    meta, thresholds = build_cogload_labels(
        meta, text, k=cfg.context_window, strategy=cfg.tercile_strategy
    )
    meta = attach_eye_features(cfg, meta)
    # Guard: assembling the model-input feature table must be forbidden-field
    # free. This fails fast if a leaky column ever slips into the allow-list.
    build_model_input_features(meta)
    subject_to_idx = {s: i for i, s in enumerate(sorted(meta["subject"].unique()))}
    meta["subject_idx"] = meta["subject"].map(subject_to_idx).astype(int)

    eye = meta[list(EYE_FEATURE_NAMES)].to_numpy(dtype=np.float32)
    scaler = StandardScaler()
    train_mask = meta["split"].to_numpy() == "train"
    if eye[train_mask].shape[0] > 0:
        eye[train_mask] = scaler.fit_transform(eye[train_mask])
        for split in ("val", "test"):
            mask = meta["split"].to_numpy() == split
            if mask.any():
                eye[mask] = scaler.transform(eye[mask])
    return CogData(eeg=eeg, eye=eye.astype(np.float32), text=text, meta=meta, subject_to_idx=subject_to_idx, eye_scaler=scaler)


def sample_split_indices(meta: pd.DataFrame, split: str, max_samples: int | None, seed: int) -> np.ndarray:
    idx = np.flatnonzero(meta["split"].to_numpy() == split)
    if max_samples is None or len(idx) <= max_samples:
        return idx
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=max_samples, replace=False))


class PairDataset(Dataset):
    def __init__(self, data: CogData, indices: np.ndarray, seed: int = 2026):
        self.data = data
        self.books = data.meta["book"].astype(str).to_numpy()
        self.n_chars = data.meta["n_char"].astype(int).to_numpy()
        self.item_ids = data.meta["item_id"].astype(str).to_numpy()
        self.y_cogload = data.meta["y_cogload"].astype(int).to_numpy()
        if "semantic_shift" in data.meta.columns:
            self.semantic_shift = data.meta["semantic_shift"].to_numpy(dtype=np.float32)
        else:
            self.semantic_shift = np.full(len(data.meta), np.nan, dtype=np.float32)
        self.group_to_indices = self._build_groups(np.asarray(indices, dtype=int))
        self.indices = self._filter_exact_negative_indices(np.asarray(indices, dtype=int))
        if len(self.indices) == 0:
            raise RuntimeError("No samples have exact-length same-book hard negatives in this split.")
        self.rng = np.random.default_rng(seed)
        self.negatives = self._build_negative_indices()

    def _build_groups(self, indices: np.ndarray) -> dict[tuple[str, int], np.ndarray]:
        groups: dict[tuple[str, int], list[int]] = {}
        for idx in indices:
            key = (self.books[int(idx)], int(self.n_chars[int(idx)]))
            groups.setdefault(key, []).append(int(idx))
        return {k: np.asarray(v, dtype=int) for k, v in groups.items()}

    def _filter_exact_negative_indices(self, indices: np.ndarray) -> np.ndarray:
        keep_groups = [
            group
            for group in self.group_to_indices.values()
            if len(np.unique(self.item_ids[group])) > 1
        ]
        if not keep_groups:
            return np.asarray([], dtype=int)
        return np.sort(np.concatenate(keep_groups).astype(int))

    def _build_negative_indices(self) -> np.ndarray:
        neg_by_index: dict[int, int] = {}
        for group in self.group_to_indices.values():
            item_ids = self.item_ids[group]
            unique_items = np.unique(item_ids)
            if len(unique_items) <= 1:
                continue
            for item_id in unique_items:
                current = group[item_ids == item_id]
                candidates = group[item_ids != item_id]
                choices = self.rng.choice(candidates, size=len(current), replace=True)
                for idx, neg_idx in zip(current, choices):
                    neg_by_index[int(idx)] = int(neg_idx)
        return np.asarray([neg_by_index[int(idx)] for idx in self.indices], dtype=int)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> dict[str, torch.Tensor]:
        idx = int(self.indices[pos])
        neg_idx = int(self.negatives[pos])
        meta = self.data.meta.iloc[idx]
        y_cogload = int(meta["y_cogload"])
        # NO_LABEL (-1) rows have insufficient reading-order context. They are
        # kept in the dataset (for the alignment / pair tasks) but flagged with a
        # zero mask so the cognitive-load objective can exclude them. cogload is
        # left as NO_LABEL; the CE loss ignores it via ignore_index=NO_LABEL.
        shift = float(self.semantic_shift[idx])
        return {
            "eeg": torch.from_numpy(self.data.eeg[idx]),
            "eye": torch.from_numpy(self.data.eye[idx]),
            "text_pos": torch.from_numpy(self.data.text[idx]),
            "text_neg": torch.from_numpy(self.data.text[neg_idx]),
            "cogload": torch.tensor(y_cogload, dtype=torch.long),
            "cogload_mask": torch.tensor(0.0 if y_cogload == NO_LABEL else 1.0, dtype=torch.float32),
            "semantic_shift": torch.tensor(shift, dtype=torch.float32),
            "subject": torch.tensor(int(meta["subject_idx"]), dtype=torch.long),
            "index": torch.tensor(idx, dtype=torch.long),
            "neg_index": torch.tensor(neg_idx, dtype=torch.long),
        }
