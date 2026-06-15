"""Cognitive-load baseline suite (Phase 6, tasks 7.1 / 7.2 / 7.3).

This module evaluates the MAIN task -- cognitive-load tercile classification
(``y_cogload`` in {0,1,2}) -- on the item-disjoint blocked TEST split, under a
single shared protocol, with leakage-free inputs. It produces one combined
classification metrics table covering:

* 7.1 chance / handcrafted baselines
    - ``chance_majority``  : predict the train majority class (prior probas).
    - ``eeg_handcrafted_logreg`` : handcrafted EEG features + logistic regression
      (train-only scaler + fit), predicting ``y_cogload``.

* 7.2 deep modality variants (wired in :mod:`run_baselines`, evaluated here)
    - EEG-only, Eye-only and EEG+Eye fusion CogAlign-Load classifiers.

* 7.3 shuffled / leakage controls
    - ``shuffled_eeg_control``  : permute EEG epochs across samples within each
      split, then refit the handcrafted logistic baseline. Should drop to chance.
    - ``label_shuffled_control``: permute ``y_cogload`` within train, refit, and
      evaluate against the true test labels. Should be chance.
    - ``length_only_audit`` / ``duration_only_audit`` : predict ``y_cogload`` from
      ``n_char`` alone / ``dur`` alone (logistic). These MUST be near chance by
      design (the terciles are defined on BERT semantic-shift, not length/time).
      They are reported as a leakage AUDIT, never as legitimate baselines.

Leakage rules:
- ``y_cogload`` rows equal to the ``NO_LABEL`` (-1) sentinel (insufficient
  reading-order context) are excluded everywhere.
- Tercile thresholds and every scaler / model are fit on the TRAIN split only.
- ``n_char`` and ``dur`` are *forbidden* model inputs and are used here solely to
  build the deliberate length/duration leakage AUDIT rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .labels import NO_LABEL
from .metrics import multiclass_proba_metrics

# Categories used in the combined table.
CAT_BASELINE = "baseline"
CAT_DEEP = "deep_model"
CAT_CONTROL = "control"
CAT_AUDIT = "leakage_audit"

# A control / audit row is "suspiciously above chance" (and therefore a leakage
# flag) when its balanced accuracy or OvR ROC-AUC clears these bands. For a
# 3-class roughly-balanced problem, chance balanced accuracy ~ 1/3 and chance
# ROC-AUC ~ 0.5; the bands leave headroom for sampling noise.
CONTROL_BACC_BAND = 0.42
CONTROL_AUC_BAND = 0.58


def cogload_labeled_indices(meta: pd.DataFrame, split: str) -> np.ndarray:
    """Row indices for a split, excluding NO_LABEL (insufficient-context) rows."""
    split_mask = meta["split"].to_numpy() == split
    label_mask = meta["y_cogload"].to_numpy() != NO_LABEL
    return np.flatnonzero(split_mask & label_mask)


def eeg_handcrafted_features(eeg: np.ndarray) -> np.ndarray:
    """Leak-free handcrafted EEG features (per-epoch summary statistics).

    Mirrors the handcrafted feature set used elsewhere in the project: global
    mean / std / mean-abs amplitude plus the per-channel mean and std for the
    first 16 channels. Operates only on the channel-by-time EEG tensor, so no
    forbidden metadata (length, duration, ids) can enter.
    """
    eeg = np.asarray(eeg, dtype=np.float32)
    mean_ch = eeg.mean(axis=2)
    std_ch = eeg.std(axis=2)
    abs_mean = np.abs(eeg).mean(axis=2)
    return np.concatenate(
        [
            mean_ch.mean(axis=1, keepdims=True),
            std_ch.mean(axis=1, keepdims=True),
            abs_mean.mean(axis=1, keepdims=True),
            mean_ch[:, :16],
            std_ch[:, :16],
        ],
        axis=1,
    ).astype(np.float32)


def _prior_probabilities(y_train: np.ndarray, labels: tuple[int, ...]) -> np.ndarray:
    counts = np.array([(y_train == c).sum() for c in labels], dtype=float)
    total = counts.sum()
    if total <= 0:
        return np.full(len(labels), 1.0 / len(labels))
    return counts / total


def _fit_logreg_proba(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    labels: tuple[int, ...],
    standardize: bool = True,
    seed: int = 2026,
) -> np.ndarray:
    """Fit a multinomial logistic regression (train-only) and return test probas.

    Always returns an ``(n_test, len(labels))`` matrix whose columns are aligned
    to ``labels`` (zero-filled for any class absent from ``y_train``).
    """
    x_train = np.asarray(x_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    if x_train.ndim == 1:
        x_train = x_train.reshape(-1, 1)
        x_test = x_test.reshape(-1, 1)
    if standardize:
        scaler = StandardScaler().fit(x_train)
        x_train = scaler.transform(x_train)
        x_test = scaler.transform(x_test)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    clf.fit(x_train, y_train)
    raw = clf.predict_proba(x_test)
    # Re-map to the canonical label ordering.
    proba = np.zeros((x_test.shape[0], len(labels)), dtype=float)
    for col, cls in enumerate(clf.classes_):
        if cls in labels:
            proba[:, labels.index(int(cls))] = raw[:, col]
    return proba


@dataclass
class BaselineInputs:
    """Pre-extracted, leak-free arrays for the cognitive-load baselines."""

    eeg_hand_train: np.ndarray
    eeg_hand_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    n_char_train: np.ndarray
    n_char_test: np.ndarray
    dur_train: np.ndarray
    dur_test: np.ndarray
    labels: tuple[int, ...]
    train_idx: np.ndarray
    test_idx: np.ndarray


def build_baseline_inputs(data, labels: tuple[int, ...] = (0, 1, 2)) -> BaselineInputs:
    """Extract handcrafted EEG features, labels and audit columns per split."""
    meta = data.meta
    train_idx = cogload_labeled_indices(meta, "train")
    test_idx = cogload_labeled_indices(meta, "test")
    hand = eeg_handcrafted_features(data.eeg)
    return BaselineInputs(
        eeg_hand_train=hand[train_idx],
        eeg_hand_test=hand[test_idx],
        y_train=meta["y_cogload"].to_numpy()[train_idx].astype(int),
        y_test=meta["y_cogload"].to_numpy()[test_idx].astype(int),
        n_char_train=meta["n_char"].to_numpy(dtype=float)[train_idx],
        n_char_test=meta["n_char"].to_numpy(dtype=float)[test_idx],
        dur_train=meta["dur"].to_numpy(dtype=float)[train_idx],
        dur_test=meta["dur"].to_numpy(dtype=float)[test_idx],
        labels=labels,
        train_idx=train_idx,
        test_idx=test_idx,
    )


def _row(model: str, category: str, metrics: dict, notes: str = "") -> dict:
    return {
        "model": model,
        "category": category,
        "split": "test",
        "macro_f1": metrics.get("macro_f1", float("nan")),
        "balanced_accuracy": metrics.get("balanced_accuracy", float("nan")),
        "roc_auc_ovr_macro": metrics.get("roc_auc_ovr_macro", float("nan")),
        "pr_auc_macro": metrics.get("pr_auc_macro", float("nan")),
        "n_test": metrics.get("n", float("nan")),
        "notes": notes,
    }


def chance_majority_row(inp: BaselineInputs) -> dict:
    """Majority-class / prior baseline (canonical chance reference)."""
    prior = _prior_probabilities(inp.y_train, inp.labels)
    proba = np.tile(prior, (inp.y_test.size, 1))
    metrics = multiclass_proba_metrics(inp.y_test, proba, labels=inp.labels)
    maj = inp.labels[int(np.argmax(prior))]
    return _row(
        "chance_majority",
        CAT_BASELINE,
        metrics,
        notes=f"predict train majority class {maj}; prior={np.round(prior,3).tolist()}",
    )


def eeg_handcrafted_logreg_row(inp: BaselineInputs, seed: int = 2026) -> dict:
    """Handcrafted EEG features + logistic regression (train-only fit)."""
    proba = _fit_logreg_proba(
        inp.eeg_hand_train, inp.y_train, inp.eeg_hand_test, inp.labels, seed=seed
    )
    metrics = multiclass_proba_metrics(inp.y_test, proba, labels=inp.labels)
    return _row(
        "eeg_handcrafted_logreg",
        CAT_BASELINE,
        metrics,
        notes=f"{inp.eeg_hand_train.shape[1]} handcrafted EEG features; StandardScaler+LogReg",
    )


def shuffled_eeg_control_row(inp: BaselineInputs, seed: int = 2026) -> dict:
    """Permute EEG epochs across samples within each split, then refit logreg.

    Destroys the EEG<->label correspondence, so a leak-free model must collapse
    to chance.
    """
    rng = np.random.default_rng(seed)
    x_train = inp.eeg_hand_train[rng.permutation(inp.eeg_hand_train.shape[0])]
    x_test = inp.eeg_hand_test[rng.permutation(inp.eeg_hand_test.shape[0])]
    proba = _fit_logreg_proba(x_train, inp.y_train, x_test, inp.labels, seed=seed)
    metrics = multiclass_proba_metrics(inp.y_test, proba, labels=inp.labels)
    return _row(
        "shuffled_eeg_control",
        CAT_CONTROL,
        metrics,
        notes="EEG epochs permuted within split; expected ~chance",
    )


def label_shuffled_control_row(inp: BaselineInputs, seed: int = 2026) -> dict:
    """Permute ``y_cogload`` within train, refit, evaluate on true test labels."""
    rng = np.random.default_rng(seed + 7)
    y_shuf = inp.y_train[rng.permutation(inp.y_train.size)]
    proba = _fit_logreg_proba(
        inp.eeg_hand_train, y_shuf, inp.eeg_hand_test, inp.labels, seed=seed
    )
    metrics = multiclass_proba_metrics(inp.y_test, proba, labels=inp.labels)
    return _row(
        "label_shuffled_control",
        CAT_CONTROL,
        metrics,
        notes="train labels permuted; expected ~chance",
    )


def length_only_audit_row(inp: BaselineInputs, seed: int = 2026) -> dict:
    """Predict ``y_cogload`` from ``n_char`` alone (leakage AUDIT, not a baseline)."""
    proba = _fit_logreg_proba(
        inp.n_char_train, inp.y_train, inp.n_char_test, inp.labels, seed=seed
    )
    metrics = multiclass_proba_metrics(inp.y_test, proba, labels=inp.labels)
    return _row(
        "length_only_audit",
        CAT_AUDIT,
        metrics,
        notes="n_char-only logistic; MUST be ~chance by design (forbidden input)",
    )


def duration_only_audit_row(inp: BaselineInputs, seed: int = 2026) -> dict:
    """Predict ``y_cogload`` from ``dur`` alone (leakage AUDIT, not a baseline)."""
    proba = _fit_logreg_proba(
        inp.dur_train, inp.y_train, inp.dur_test, inp.labels, seed=seed
    )
    metrics = multiclass_proba_metrics(inp.y_test, proba, labels=inp.labels)
    return _row(
        "duration_only_audit",
        CAT_AUDIT,
        notes="dur-only logistic; MUST be ~chance by design (forbidden input)",
        metrics=metrics,
    )


def run_sklearn_baselines(data, seed: int = 2026) -> tuple[pd.DataFrame, BaselineInputs]:
    """Run all non-deep baselines/controls/audits and return a metrics frame."""
    inp = build_baseline_inputs(data)
    rows = [
        chance_majority_row(inp),
        eeg_handcrafted_logreg_row(inp, seed=seed),
        shuffled_eeg_control_row(inp, seed=seed),
        label_shuffled_control_row(inp, seed=seed),
        length_only_audit_row(inp, seed=seed),
        duration_only_audit_row(inp, seed=seed),
    ]
    return pd.DataFrame(rows), inp


def flag_suspicious_controls(table: pd.DataFrame) -> list[dict]:
    """Return control/audit rows that score suspiciously above the chance band.

    A nonempty result means a leakage audit must be performed before any model
    result is interpreted (design Error Handling / Requirement 9.3).
    """
    flags = []
    suspect = table[table["category"].isin([CAT_CONTROL, CAT_AUDIT])]
    for _, row in suspect.iterrows():
        bacc = float(row.get("balanced_accuracy", float("nan")))
        auc = float(row.get("roc_auc_ovr_macro", float("nan")))
        over_bacc = np.isfinite(bacc) and bacc > CONTROL_BACC_BAND
        over_auc = np.isfinite(auc) and auc > CONTROL_AUC_BAND
        if over_bacc or over_auc:
            flags.append(
                {
                    "model": row["model"],
                    "category": row["category"],
                    "balanced_accuracy": bacc,
                    "roc_auc_ovr_macro": auc,
                    "bacc_band": CONTROL_BACC_BAND,
                    "auc_band": CONTROL_AUC_BAND,
                }
            )
    return flags


def predict_cogload_proba(cfg, data, model, indices: np.ndarray) -> np.ndarray:
    """Softmax probabilities from the (fused) cognitive-load head over ``indices``.

    For EEG-only / Eye-only configurations the fused embedding collapses to the
    active modality inside ``CogAlign.encode``, so the fused head is the correct
    per-variant classifier. Torch is imported lazily so the sklearn baselines and
    their unit tests do not require it.
    """
    import torch

    device = next(model.parameters()).device
    model.eval()
    out = []
    indices = np.asarray(indices, dtype=int)
    with torch.no_grad():
        for start in range(0, len(indices), cfg.batch_size):
            idx = indices[start : start + cfg.batch_size]
            eeg = torch.from_numpy(data.eeg[idx]).to(device)
            eye = torch.from_numpy(data.eye[idx]).to(device)
            enc = model.encode(eeg, eye)
            logits = model.cogload_head(enc["fused_z"])
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, cfg.n_load_classes))


def deep_variant_row(
    cfg, data, model, model_name: str, notes: str, labels: tuple[int, ...] = (0, 1, 2)
) -> dict:
    """Evaluate a trained deep CogAlign-Load variant on the labeled TEST split."""
    test_idx = cogload_labeled_indices(data.meta, "test")
    y_test = data.meta["y_cogload"].to_numpy()[test_idx].astype(int)
    proba = predict_cogload_proba(cfg, data, model, test_idx)
    metrics = multiclass_proba_metrics(y_test, proba, labels=labels)
    return _row(model_name, CAT_DEEP, metrics, notes=notes)
