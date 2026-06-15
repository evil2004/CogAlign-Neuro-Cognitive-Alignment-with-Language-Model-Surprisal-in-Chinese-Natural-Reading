from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Macro-F1 and balanced accuracy for (multi-class) hard predictions.

    Used for the cognitive-load classification head (EEG/Eye/fused) during
    validation-driven early stopping. Returns NaN-safe zeros for empty inputs.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0:
        return {"macro_f1": 0.0, "balanced_accuracy": 0.0}
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def multiclass_proba_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    labels: tuple[int, ...] = (0, 1, 2),
) -> dict[str, float]:
    """Full classification metrics from predicted class probabilities.

    Used for the cognitive-load baselines on the TEST split. Returns macro-F1
    and balanced accuracy (from the arg-max hard prediction) plus the one-vs-rest
    macro ROC-AUC and macro PR-AUC computed from the probability columns. All
    quantities are NaN-safe: degenerate inputs (single class present, constant
    scores, empty arrays) return NaN for the affected metric rather than raising.

    ``proba`` is an ``(N, n_classes)`` array whose column ``k`` is the predicted
    probability of class ``labels[k]``.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    if y_true.size == 0 or proba.ndim != 2:
        return {
            "macro_f1": float("nan"),
            "balanced_accuracy": float("nan"),
            "roc_auc_ovr_macro": float("nan"),
            "pr_auc_macro": float("nan"),
            "n": int(y_true.size),
        }
    label_list = list(labels)
    y_pred = np.asarray(label_list)[proba.argmax(axis=1)]
    hard = multiclass_metrics(y_true, y_pred)
    out = {
        "macro_f1": hard["macro_f1"],
        "balanced_accuracy": hard["balanced_accuracy"],
        "n": int(y_true.size),
    }
    # One-vs-rest macro ROC-AUC. Requires >= 2 classes present in y_true.
    try:
        out["roc_auc_ovr_macro"] = float(
            roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=label_list)
        )
    except ValueError:
        out["roc_auc_ovr_macro"] = float("nan")
    # Macro one-vs-rest PR-AUC (average precision), averaged over classes that
    # are actually present (both positive and negative examples exist).
    aps: list[float] = []
    for k, cls in enumerate(label_list):
        yk = (y_true == cls).astype(int)
        if yk.sum() == 0 or yk.sum() == yk.size:
            continue
        aps.append(float(average_precision_score(yk, proba[:, k])))
    out["pr_auc_macro"] = float(np.mean(aps)) if aps else float("nan")
    return out


def choose_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    thresholds = np.quantile(score, np.linspace(0.02, 0.98, 97))
    best_t = 0.0
    best_f1 = -1.0
    for t in thresholds:
        pred = (score >= t).astype(int)
        val = f1_score(y_true, pred, average="macro", zero_division=0)
        if val > best_f1:
            best_f1 = val
            best_t = float(t)
    return best_t


def binary_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (score >= threshold).astype(int)
    out = {
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "threshold": float(threshold),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, score))
        out["pr_auc"] = float(average_precision_score(y_true, score))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def bootstrap_ci(
    frame: pd.DataFrame,
    score_col: str,
    label_col: str = "label",
    group_col: str = "subject",
    threshold: float = 0.0,
    n_iter: int = 200,
    seed: int = 2026,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    groups = frame[group_col].dropna().unique()
    values = []
    for _ in range(n_iter):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        boot = pd.concat([frame[frame[group_col] == g] for g in sampled], ignore_index=True)
        values.append(binary_metrics(boot[label_col].to_numpy(), boot[score_col].to_numpy(), threshold)["macro_f1"])
    arr = np.asarray(values)
    return {
        "macro_f1_ci_low": float(np.quantile(arr, 0.025)),
        "macro_f1_ci_high": float(np.quantile(arr, 0.975)),
    }


def paired_wilcoxon(frame: pd.DataFrame, main_col: str, baseline_col: str, label_col: str = "label") -> dict[str, float]:
    main_correct = ((frame[main_col].to_numpy() >= 0.0).astype(int) == frame[label_col].to_numpy()).astype(float)
    base_correct = ((frame[baseline_col].to_numpy() >= 0.0).astype(int) == frame[label_col].to_numpy()).astype(float)
    diff = main_correct - base_correct
    if np.allclose(diff, 0):
        p = 1.0
        stat = 0.0
    else:
        stat, p = wilcoxon(diff)
    return {"wilcoxon_stat": float(stat), "p_value": float(p), "mean_accuracy_delta": float(diff.mean())}


def retrieval_metrics(ranks: np.ndarray, pool_size: int) -> dict[str, float]:
    ranks = np.asarray(ranks, dtype=float)
    return {
        "pool_size": int(pool_size),
        "top1": float(np.mean(ranks <= 1)),
        "top5": float(np.mean(ranks <= min(5, pool_size))),
        "mrr": float(np.mean(1.0 / ranks)),
    }
