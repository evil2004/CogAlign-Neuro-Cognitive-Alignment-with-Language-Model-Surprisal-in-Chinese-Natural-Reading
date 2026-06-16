from __future__ import annotations

import json
import os
import copy
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cogalign")
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader

from .config import EYE_FEATURE_NAMES, ExperimentConfig
from .config import (
    TASK_TYPE_ALIGNMENT_ANALYSIS,
    TASK_TYPE_LOAD_CLASSIFICATION,
    TASK_TYPE_PAIR_CONTROL,
    TASK_TYPE_SHIFT_REGRESSION,
)
from .data import CogData, PairDataset, sample_split_indices
from .labels import NO_LABEL
from .metrics import (
    binary_metrics,
    bootstrap_ci,
    choose_threshold,
    multiclass_metrics,
    retrieval_metrics,
)
from .model import CogAlign, info_nce
from .splits import write_split_audit


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _device(cfg: ExperimentConfig) -> torch.device:
    if cfg.device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_model(cfg: ExperimentConfig, data: CogData) -> tuple[CogAlign, pd.DataFrame]:
    set_seed(cfg.seed)
    device = _device(cfg)
    train_idx = sample_split_indices(data.meta, "train", cfg.max_samples_per_split, cfg.seed)
    val_idx = sample_split_indices(data.meta, "val", cfg.max_samples_per_split, cfg.seed + 1)
    train_ds = PairDataset(data, train_idx, seed=cfg.seed)
    val_ds = PairDataset(data, val_idx, seed=cfg.seed + 1)
    print(
        f"[CogAlign] pair datasets: train={len(train_ds)} val={len(val_ds)} "
        f"(raw train={len(train_idx)} raw val={len(val_idx)})",
        flush=True,
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    model = CogAlign(
        n_eye_features=len(EYE_FEATURE_NAMES),
        n_subjects=len(data.subject_to_idx),
        embed_dim=cfg.embed_dim,
        text_dim=cfg.text_dim,
        n_channels=cfg.eeg_channels,
        use_eeg=cfg.use_eeg,
        use_eye=cfg.use_eye,
        subject_grl_lambda=cfg.subject_grl_lambda,
        n_load_classes=cfg.n_load_classes,
        use_semantic_shift=cfg.use_semantic_shift,
        use_alignment=cfg.use_alignment,
        fusion=cfg.fusion,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    logs = []
    total_epochs = cfg.epochs_stage1 + cfg.epochs_stage2
    best_metric = -float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    early_stop_counter = 0
    higher_is_better = _metric_higher_is_better(cfg.early_stop_metric)
    for epoch in range(total_epochs):
        stage = 1 if epoch < cfg.epochs_stage1 else 2
        model.train()
        running = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(batch["eeg"], batch["eye"], batch["text_pos"], batch["text_neg"])
            text_z = out["text_pos_z"]
            # Representation alignment (InfoNCE) between each neuro branch and text.
            align_nce = (
                cfg.lambda_eeg * info_nce(out["eeg_z"], text_z, cfg.temperature)
                + cfg.lambda_eye * info_nce(out["eye_z"], text_z, cfg.temperature)
                + cfg.lambda_fused * info_nce(out["fused_z"], text_z, cfg.temperature)
            )
            labels = torch.cat([torch.ones_like(out["pair_pos"]), torch.zeros_like(out["pair_neg"])])
            logits = torch.cat([out["pair_pos"], out["pair_neg"]])
            pair_loss = F.binary_cross_entropy_with_logits(logits, labels)
            # Cognitive-load CE on EEG/Eye/fused heads. NO_LABEL (-1)
            # insufficient-context rows are excluded via ignore_index; guard
            # against an all-masked batch (CE over an empty target is NaN).
            cog_loss_fused = _masked_ce(out["cogload_logits_fused"], batch["cogload"])
            cog_loss_eeg = _masked_ce(out["cogload_logits_eeg"], batch["cogload"])
            cog_loss_eye = _masked_ce(out["cogload_logits_eye"], batch["cogload"])
            cog_loss = cog_loss_fused  # legacy/back-compat (fused head)
            cog_loss_total = (cog_loss_fused + cog_loss_eeg + cog_loss_eye) / 3.0
            subj_loss = F.cross_entropy(out["subject_logits"], batch["subject"])
            shift_loss = _masked_shift_mse(out, batch) if cfg.use_semantic_shift else torch.zeros((), device=device)
            align_loss = (
                model.alignment_loss(out, text_z, temperature=cfg.temperature, use_cka=cfg.alignment_use_cka)
                if cfg.use_alignment
                else torch.zeros((), device=device)
            )

            if cfg.task_type == TASK_TYPE_LOAD_CLASSIFICATION:
                # Primary: cognitive-load CE on EEG/Eye/fused embeddings.
                loss = cog_loss_total + cfg.lambda_subject * subj_loss
                if stage == 1:
                    # Light representation warmup helps the shared encoders.
                    loss = loss + 0.1 * align_nce
                if cfg.use_alignment:
                    loss = loss + cfg.lambda_align * align_loss
            elif cfg.task_type == TASK_TYPE_SHIFT_REGRESSION:
                # Primary: continuous semantic-shift regression (MSE).
                loss = cfg.lambda_shift * shift_loss if cfg.lambda_shift > 0 else shift_loss
                loss = loss + cfg.lambda_subject * subj_loss
                if stage == 1:
                    loss = loss + 0.1 * align_nce
                if cfg.use_alignment:
                    loss = loss + cfg.lambda_align * align_loss
            elif cfg.task_type == TASK_TYPE_ALIGNMENT_ANALYSIS:
                # Primary: emphasize neuro<->language representation alignment.
                primary_align = cfg.lambda_align * align_loss if cfg.use_alignment else align_nce
                loss = primary_align + align_nce + cfg.lambda_subject * subj_loss
                if stage == 2:
                    loss = loss + cfg.lambda_cog * cog_loss
            else:  # TASK_TYPE_PAIR_CONTROL (existing exact-row behaviour)
                loss = align_nce
                if stage == 1:
                    loss = loss + 0.2 * cfg.lambda_pair * pair_loss + cfg.lambda_subject * subj_loss
                else:
                    loss = (
                        loss
                        + cfg.lambda_pair * pair_loss
                        + cfg.lambda_cog * cog_loss
                        + cfg.lambda_subject * subj_loss
                    )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running.append(
                [
                    float(loss.item()),
                    float(pair_loss.item()),
                    float(cog_loss_total.item()),
                    float(subj_loss.item()),
                    float(shift_loss.item()),
                    float(align_loss.item()),
                ]
            )
        val_pair = evaluate_pairs(cfg, data, model, val_loader, split="val_raw")
        threshold = choose_threshold(val_pair["label"].to_numpy(), val_pair["score_fused"].to_numpy())
        val_metrics = binary_metrics(val_pair["label"].to_numpy(), val_pair["score_fused"].to_numpy(), threshold)
        # Cognitive-load validation metrics on the EEG/Eye/fused head (NO_LABEL
        # rows excluded). Drives early stopping for the classification task.
        val_cog = evaluate_cogload(cfg, data, model, val_loader)
        # Semantic-shift validation rank correlation (regression task).
        val_shift = evaluate_shift(cfg, data, model, val_loader)
        row = {
            "epoch": epoch + 1,
            "stage": stage,
            "loss": float(np.mean([x[0] for x in running])),
            "pair_loss": float(np.mean([x[1] for x in running])),
            "cog_loss": float(np.mean([x[2] for x in running])),
            "subject_loss": float(np.mean([x[3] for x in running])),
            "shift_loss": float(np.mean([x[4] for x in running])),
            "align_loss": float(np.mean([x[5] for x in running])),
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_cogload_macro_f1": val_cog["fused_macro_f1"],
            "val_cogload_balanced_accuracy": val_cog["fused_balanced_accuracy"],
            "val_cogload_macro_f1_eeg": val_cog["eeg_macro_f1"],
            "val_cogload_macro_f1_eye": val_cog["eye_macro_f1"],
            "val_cogload_n": val_cog["n"],
            "val_shift_spearman": val_shift["spearman"],
            "val_shift_n": val_shift["n"],
        }
        metric_value = float(row.get(cfg.early_stop_metric, row["val_roc_auc"]))
        signed_value = metric_value if higher_is_better else -metric_value
        improved = signed_value > best_metric + cfg.early_stop_min_delta
        if improved:
            best_metric = signed_value
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            early_stop_counter = 0
        elif stage == 2:
            early_stop_counter += 1
        row["best_epoch"] = best_epoch
        row["best_metric"] = metric_value if improved else row.get("best_metric_value", best_metric if higher_is_better else -best_metric)
        row["best_metric_value"] = best_metric if higher_is_better else -best_metric
        row["is_best"] = bool(improved)
        row["early_stop_counter"] = early_stop_counter
        logs.append(row)
        print(
            "[CogAlign] epoch "
            f"{epoch + 1}/{total_epochs} stage={stage} task={cfg.task_type} loss={row['loss']:.4f} "
            f"val_f1={row['val_macro_f1']:.4f} val_auc={row['val_roc_auc']:.4f} "
            f"val_cog_f1={row['val_cogload_macro_f1']:.4f} "
            f"best_epoch={best_epoch} best_{cfg.early_stop_metric}={row['best_metric_value']:.4f} "
            f"patience={early_stop_counter}/{cfg.early_stop_patience}",
            flush=True,
        )
        if stage == 2 and early_stop_counter >= cfg.early_stop_patience:
            print(
                f"[CogAlign] early stopping at epoch {epoch + 1}; "
                f"restoring best epoch {best_epoch} ({cfg.early_stop_metric}={row['best_metric_value']:.4f})",
                flush=True,
            )
            break
    log_df = pd.DataFrame(logs)
    model.load_state_dict(best_state)
    return model, log_df


def _metric_higher_is_better(metric_name: str) -> bool:
    """Whether a larger value of ``metric_name`` indicates a better model.

    All currently supported early-stop metrics (ROC-AUC, macro-F1, balanced
    accuracy, Spearman correlation) are higher-is-better. Loss-style metrics
    (containing ``loss``/``mse``/``rmse``/``mae``) are lower-is-better.
    """
    lowered = metric_name.lower()
    return not any(tok in lowered for tok in ("loss", "mse", "rmse", "mae"))


def _masked_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy that ignores NO_LABEL rows and is safe on all-masked batches."""
    if (target != NO_LABEL).any():
        return F.cross_entropy(logits, target, ignore_index=NO_LABEL)
    return torch.zeros((), device=logits.device)


def _masked_shift_mse(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Masked MSE for the semantic-shift regression head(s).

    Uses ``cogload_mask`` (0 for NO_LABEL/insufficient-context rows) so invalid
    rows never contribute, and replaces any NaN target with 0 before masking.
    """
    mask = batch["cogload_mask"]
    denom = mask.sum()
    if float(denom) <= 0 or "semantic_shift_pred" not in out:
        return torch.zeros((), device=mask.device)
    target = torch.nan_to_num(batch["semantic_shift"], nan=0.0)
    total = torch.zeros((), device=mask.device)
    n_heads = 0
    for key in ("semantic_shift_pred", "semantic_shift_pred_eeg", "semantic_shift_pred_eye"):
        if key in out:
            total = total + ((out[key] - target) ** 2 * mask).sum() / denom
            n_heads += 1
    return total / max(n_heads, 1)


@torch.no_grad()
def evaluate_cogload(cfg: ExperimentConfig, data: CogData, model: CogAlign, loader: DataLoader) -> dict[str, float]:
    """Cognitive-load validation metrics on the EEG/Eye/fused heads.

    NO_LABEL (insufficient-context) rows are excluded. Returns macro-F1 and
    balanced accuracy for the fused head plus macro-F1 for the EEG/Eye heads.
    """
    device = next(model.parameters()).device
    model.eval()
    preds = {"fused": [], "eeg": [], "eye": []}
    targets = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch["eeg"], batch["eye"], batch["text_pos"], batch["text_neg"])
        keep = batch["cogload"] != NO_LABEL
        if not bool(keep.any()):
            continue
        targets.append(batch["cogload"][keep].cpu().numpy())
        preds["fused"].append(out["cogload_logits_fused"][keep].argmax(dim=1).cpu().numpy())
        preds["eeg"].append(out["cogload_logits_eeg"][keep].argmax(dim=1).cpu().numpy())
        preds["eye"].append(out["cogload_logits_eye"][keep].argmax(dim=1).cpu().numpy())
    if not targets:
        return {
            "fused_macro_f1": 0.0,
            "fused_balanced_accuracy": 0.0,
            "eeg_macro_f1": 0.0,
            "eye_macro_f1": 0.0,
            "n": 0,
        }
    y_true = np.concatenate(targets)
    fused = multiclass_metrics(y_true, np.concatenate(preds["fused"]))
    eeg = multiclass_metrics(y_true, np.concatenate(preds["eeg"]))
    eye = multiclass_metrics(y_true, np.concatenate(preds["eye"]))
    return {
        "fused_macro_f1": fused["macro_f1"],
        "fused_balanced_accuracy": fused["balanced_accuracy"],
        "eeg_macro_f1": eeg["macro_f1"],
        "eye_macro_f1": eye["macro_f1"],
        "n": int(y_true.size),
    }


@torch.no_grad()
def evaluate_shift(cfg: ExperimentConfig, data: CogData, model: CogAlign, loader: DataLoader) -> dict[str, float]:
    """Semantic-shift validation rank correlation on the fused regression head.

    Returns Spearman correlation between predicted and true semantic_shift over
    valid rows. If the regression head is disabled or there are too few valid
    rows, returns 0.0 (NaN-safe).
    """
    if not cfg.use_semantic_shift:
        return {"spearman": 0.0, "n": 0}
    device = next(model.parameters()).device
    model.eval()
    pred_list, true_list = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch["eeg"], batch["eye"], batch["text_pos"], batch["text_neg"])
        if "semantic_shift_pred" not in out:
            continue
        keep = batch["cogload_mask"] > 0
        if not bool(keep.any()):
            continue
        pred_list.append(out["semantic_shift_pred"][keep].cpu().numpy())
        true_list.append(batch["semantic_shift"][keep].cpu().numpy())
    if not pred_list:
        return {"spearman": 0.0, "n": 0}
    pred = np.concatenate(pred_list)
    true = np.concatenate(true_list)
    if pred.size < 2 or np.unique(pred).size < 2 or np.unique(true).size < 2:
        return {"spearman": 0.0, "n": int(pred.size)}
    from scipy.stats import spearmanr

    rho, _ = spearmanr(pred, true)
    return {"spearman": float(rho) if np.isfinite(rho) else 0.0, "n": int(pred.size)}


@torch.no_grad()
def evaluate_pairs(
    cfg: ExperimentConfig,
    data: CogData,
    model: CogAlign,
    loader: DataLoader,
    split: str,
) -> pd.DataFrame:
    device = next(model.parameters()).device
    model.eval()
    rows = []
    for batch in loader:
        raw = batch
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch["eeg"], batch["eye"], batch["text_pos"], batch["text_neg"])
        for mode, score_tensor in {
            "score_fused_pos": out["pair_pos"],
            "score_fused_neg": out["pair_neg"],
        }.items():
            label = 1 if mode.endswith("_pos") else 0
            indices = raw["index"].numpy() if label == 1 else raw["neg_index"].numpy()
            sample_indices = raw["index"].numpy()
            scores_fused = score_tensor.detach().cpu().numpy()
            eeg_scores = cosine_scores(out["eeg_z"], out["text_pos_z" if label == 1 else "text_neg_z"])
            eye_scores = cosine_scores(out["eye_z"], out["text_pos_z" if label == 1 else "text_neg_z"])
            for i, idx in enumerate(indices):
                meta = data.meta.iloc[int(sample_indices[i])]
                cand = data.meta.iloc[int(idx)]
                rows.append(
                    {
                        "split": split,
                        "sample_index": int(sample_indices[i]),
                        "candidate_index": int(idx),
                        "label": label,
                        "score_fused": float(scores_fused[i]),
                        "score_eeg": float(eeg_scores[i]),
                        "score_eye": float(eye_scores[i]),
                        "subject": meta["subject"],
                        "book": meta["book"],
                        "item_block": int(meta["item_block"]),
                        "candidate_item_id": cand["item_id"],
                        "sample_item_id": meta["item_id"],
                        "sample_text": meta["text"],
                        "candidate_text": cand["text"],
                        "n_char_gap": abs(float(meta["n_char"]) - float(cand["n_char"])),
                    }
                )
    return pd.DataFrame(rows)


def cosine_scores(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    return F.cosine_similarity(F.normalize(a, dim=1), F.normalize(b, dim=1), dim=1).detach().cpu().numpy()


def evaluate_model(cfg: ExperimentConfig, data: CogData, model: CogAlign) -> dict[str, pd.DataFrame]:
    outputs: dict[str, pd.DataFrame] = {}
    thresholds = {}
    for split, seed in (("val", cfg.seed + 10), ("test", cfg.seed + 11)):
        idx = sample_split_indices(data.meta, split, cfg.max_samples_per_split, seed)
        ds = PairDataset(data, idx, seed=seed)
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
        outputs[f"{split}_pairs"] = evaluate_pairs(cfg, data, model, loader, split=split)
    for score_col in ("score_fused", "score_eeg", "score_eye"):
        thresholds[score_col] = choose_threshold(
            outputs["val_pairs"]["label"].to_numpy(),
            outputs["val_pairs"][score_col].to_numpy(),
        )
    metric_rows = []
    for split in ("val", "test"):
        frame = outputs[f"{split}_pairs"]
        for score_col, model_name in (
            ("score_fused", "CogAlign_fused"),
            ("score_eeg", "EEG_only_shared"),
            ("score_eye", "Eye_only_shared"),
        ):
            vals = binary_metrics(frame["label"].to_numpy(), frame[score_col].to_numpy(), thresholds[score_col])
            vals.update({"split": split, "model": model_name, "score_col": score_col})
            if split == "test":
                vals.update(
                    bootstrap_ci(
                        frame,
                        score_col=score_col,
                        threshold=thresholds[score_col],
                        n_iter=cfg.bootstrap_iters,
                        seed=cfg.seed,
                    )
                )
            metric_rows.append(vals)
        chance_score = np.zeros(len(frame), dtype=float)
        chance_vals = binary_metrics(frame["label"].to_numpy(), chance_score, 0.5)
        chance_vals.update({"split": split, "model": "constant_chance", "score_col": "constant"})
        metric_rows.append(chance_vals)
        length_score = -frame["n_char_gap"].to_numpy(dtype=float)
        length_t = choose_threshold(outputs["val_pairs"]["label"].to_numpy(), -outputs["val_pairs"]["n_char_gap"].to_numpy(dtype=float))
        length_vals = binary_metrics(frame["label"].to_numpy(), length_score, length_t)
        length_vals.update({"split": split, "model": "length_gap_control", "score_col": "n_char_gap"})
        metric_rows.append(length_vals)
    outputs["metrics"] = pd.DataFrame(metric_rows)
    outputs["retrieval"] = evaluate_retrieval(cfg, data, model)
    outputs["ridge_baseline"] = evaluate_ridge_baseline(cfg, data)
    outputs["significance"] = significance_table(outputs["test_pairs"])
    outputs["thresholds"] = pd.DataFrame([{"score_col": k, "threshold": v} for k, v in thresholds.items()])
    outputs["interpretability"] = collect_interpretability(cfg, data, model)
    return outputs


@torch.no_grad()
def encode_all(cfg: ExperimentConfig, data: CogData, model: CogAlign, indices: np.ndarray) -> dict[str, np.ndarray]:
    device = next(model.parameters()).device
    model.eval()
    eeg_z, eye_z, fused_z, text_z = [], [], [], []
    for start in range(0, len(indices), cfg.batch_size):
        idx = indices[start : start + cfg.batch_size]
        eeg = torch.from_numpy(data.eeg[idx]).to(device)
        eye = torch.from_numpy(data.eye[idx]).to(device)
        text = torch.from_numpy(data.text[idx]).to(device)
        enc = model.encode(eeg, eye)
        eeg_z.append(enc["eeg_z"].cpu().numpy())
        eye_z.append(enc["eye_z"].cpu().numpy())
        fused_z.append(enc["fused_z"].cpu().numpy())
        text_z.append(model.text_encode(text).cpu().numpy())
    return {
        "eeg": np.concatenate(eeg_z),
        "eye": np.concatenate(eye_z),
        "fused": np.concatenate(fused_z),
        "text": np.concatenate(text_z),
    }


def evaluate_retrieval(cfg: ExperimentConfig, data: CogData, model: CogAlign) -> pd.DataFrame:
    rows = []
    test_idx = sample_split_indices(data.meta, "test", cfg.max_samples_per_split, cfg.seed + 22)
    embeds = encode_all(cfg, data, model, test_idx)
    meta = data.meta.iloc[test_idx].reset_index(drop=True)
    text_norm = normalize(embeds["text"])
    fused_norm = normalize(embeds["fused"])
    rng = np.random.default_rng(cfg.seed)
    buckets = exact_length_buckets(meta)
    for pool in cfg.retrieval_pools:
        ranks = []
        effective_sizes = []
        for i, row in meta.iterrows():
            group = buckets.get((str(row["book"]), int(row["n_char"])), np.asarray([], dtype=int))
            hard = group[meta.iloc[group]["item_id"].to_numpy() != row["item_id"]]
            n_neg = min(pool - 1, len(hard))
            if n_neg <= 0:
                continue
            chosen = rng.choice(hard, size=n_neg, replace=False)
            candidate_positions = np.concatenate([[i], chosen])
            scores = fused_norm[i] @ text_norm[candidate_positions].T
            order = np.argsort(-scores)
            rank = int(np.flatnonzero(order == 0)[0] + 1)
            ranks.append(rank)
            effective_sizes.append(1 + n_neg)
        if ranks:
            row = retrieval_metrics(np.asarray(ranks), pool_size=int(np.median(effective_sizes)))
            row.update(
                {
                    "model": "CogAlign_fused",
                    "split": "test",
                    "n_queries": len(ranks),
                    "requested_pool_size": int(pool),
                    "median_effective_pool_size": float(np.median(effective_sizes)),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def eeg_handcrafted(eeg: np.ndarray) -> np.ndarray:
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


def evaluate_ridge_baseline(cfg: ExperimentConfig, data: CogData) -> pd.DataFrame:
    train_idx = sample_split_indices(data.meta, "train", cfg.max_samples_per_split, cfg.seed + 31)
    test_idx = sample_split_indices(data.meta, "test", cfg.max_samples_per_split, cfg.seed + 32)
    if len(train_idx) < 10 or len(test_idx) < 10:
        return pd.DataFrame()
    ridge = Ridge(alpha=10.0)
    ridge.fit(eeg_handcrafted(data.eeg[train_idx]), data.text[train_idx])
    pred = ridge.predict(eeg_handcrafted(data.eeg[test_idx]))
    pred = normalize(pred)
    text = normalize(data.text[test_idx])
    meta = data.meta.iloc[test_idx].reset_index(drop=True)
    rng = np.random.default_rng(cfg.seed)
    buckets = exact_length_buckets(meta)
    rows = []
    for pool in cfg.retrieval_pools:
        ranks = []
        effective_sizes = []
        for i, row in meta.iterrows():
            group = buckets.get((str(row["book"]), int(row["n_char"])), np.asarray([], dtype=int))
            exact = group[meta.iloc[group]["item_id"].to_numpy() != row["item_id"]]
            n_neg = min(pool - 1, len(exact))
            if n_neg <= 0:
                continue
            chosen = rng.choice(exact, size=n_neg, replace=False)
            candidate_positions = np.concatenate([[i], chosen])
            scores = pred[i] @ text[candidate_positions].T
            rank = int(np.flatnonzero(np.argsort(-scores) == 0)[0] + 1)
            ranks.append(rank)
            effective_sizes.append(1 + n_neg)
        if ranks:
            vals = retrieval_metrics(np.asarray(ranks), pool_size=int(np.median(effective_sizes)))
            vals.update(
                {
                    "model": "EEG_handcrafted_ridge",
                    "split": "test",
                    "n_queries": len(ranks),
                    "requested_pool_size": int(pool),
                    "median_effective_pool_size": float(np.median(effective_sizes)),
                }
            )
            rows.append(vals)
    return pd.DataFrame(rows)


def exact_length_buckets(meta: pd.DataFrame) -> dict[tuple[str, int], np.ndarray]:
    buckets: dict[tuple[str, int], list[int]] = {}
    for i, row in meta.iterrows():
        buckets.setdefault((str(row["book"]), int(row["n_char"])), []).append(int(i))
    return {k: np.asarray(v, dtype=int) for k, v in buckets.items()}


def significance_table(pair_frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for base in ("score_eeg", "score_eye"):
        main_correct = ((pair_frame["score_fused"] >= 0).astype(int) == pair_frame["label"]).astype(float)
        base_correct = ((pair_frame[base] >= 0).astype(int) == pair_frame["label"]).astype(float)
        diff = main_correct - base_correct
        if np.allclose(diff, 0):
            p = 1.0
        else:
            from scipy.stats import wilcoxon

            _, p = wilcoxon(diff)
        rows.append({"comparison": f"CogAlign_fused_vs_{base}", "mean_accuracy_delta": float(diff.mean()), "p_value": float(p)})
    return pd.DataFrame(rows)


@torch.no_grad()
def collect_interpretability(cfg: ExperimentConfig, data: CogData, model: CogAlign) -> pd.DataFrame:
    idx = sample_split_indices(data.meta, "test", min(cfg.max_samples_per_split or 256, 256), cfg.seed + 44)
    if len(idx) == 0:
        return pd.DataFrame()
    device = next(model.parameters()).device
    chan = []
    gates = []
    for start in range(0, len(idx), cfg.batch_size):
        sub = idx[start : start + cfg.batch_size]
        enc = model.encode(torch.from_numpy(data.eeg[sub]).to(device), torch.from_numpy(data.eye[sub]).to(device))
        chan.append(enc["chan_attn"].cpu().numpy())
        gates.append(enc["fusion_gate"].cpu().numpy())
    mean_chan = np.concatenate(chan).mean(axis=0)
    rows = [{"feature": f"channel_{i:03d}", "importance": float(v)} for i, v in enumerate(mean_chan)]
    rows.append({"feature": "mean_fusion_gate_eeg_weight", "importance": float(np.concatenate(gates).mean())})
    return pd.DataFrame(rows)


def config_to_dict(cfg: ExperimentConfig) -> dict[str, object]:
    """Serialize an ExperimentConfig to a JSON-friendly dict.

    Tuples become lists and Path objects become strings (handled here for the
    nested ``Paths`` object). This is the single source for both the on-disk
    config snapshot and any programmatic inspection.
    """
    from dataclasses import asdict

    def _coerce(value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, tuple):
            return [_coerce(v) for v in value]
        if isinstance(value, list):
            return [_coerce(v) for v in value]
        if isinstance(value, dict):
            return {str(k): _coerce(v) for k, v in value.items()}
        return value

    raw = asdict(cfg)
    snapshot = {k: _coerce(v) for k, v in raw.items()}
    # Include derived Paths properties that are not plain dataclass fields.
    snapshot["paths"] = {
        "project_root": str(cfg.paths.project_root),
        "data_root": str(cfg.paths.data_root),
        "cache_dir": str(cfg.paths.cache_dir),
        "results_dir": str(cfg.paths.results_dir),
        "table_dir": str(cfg.paths.table_dir),
        "fig_dir": str(cfg.paths.fig_dir),
        "log_dir": str(cfg.paths.log_dir),
        "model_dir": str(cfg.paths.model_dir),
        "epoch_cache": str(cfg.paths.epoch_cache),
    }
    return snapshot


def write_config_snapshot(cfg: ExperimentConfig) -> Path:
    """Persist a JSON snapshot of ``cfg`` under results/logs/, keyed by run_name.

    Returns the path written. Previous runs are preserved because the filename
    is unique per ``run_name``.
    """
    cfg.paths.log_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.paths.log_dir / f"{cfg.run_name}_config_snapshot.json"
    path.write_text(json.dumps(config_to_dict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def save_outputs(cfg: ExperimentConfig, outputs: dict[str, pd.DataFrame], train_log: pd.DataFrame, model: CogAlign, data: CogData) -> None:
    cfg.paths.table_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.fig_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.log_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.model_dir.mkdir(parents=True, exist_ok=True)
    train_log.to_csv(cfg.paths.log_dir / f"{cfg.run_name}_train_log.csv", index=False)
    # Config snapshot (Requirement 10.1): serialize the ExperimentConfig to JSON
    # under results/logs/ keyed by run_name so each run is fully reproducible.
    write_config_snapshot(cfg)
    for name, frame in outputs.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(cfg.paths.table_dir / f"{cfg.run_name}_{name}.csv", index=False)
    torch.save(model.state_dict(), cfg.paths.model_dir / f"{cfg.run_name}_model.pt")
    leak_report = {
        "n_samples": int(len(data.meta)),
        "split_counts": data.meta["split"].value_counts().to_dict(),
        "unique_items_by_split": data.meta.groupby("split")["item_id"].nunique().to_dict(),
        "item_overlap_train_val": int(len(set(data.meta.loc[data.meta.split == "train", "item_id"]) & set(data.meta.loc[data.meta.split == "val", "item_id"]))),
        "item_overlap_train_test": int(len(set(data.meta.loc[data.meta.split == "train", "item_id"]) & set(data.meta.loc[data.meta.split == "test", "item_id"]))),
        "item_overlap_val_test": int(len(set(data.meta.loc[data.meta.split == "val", "item_id"]) & set(data.meta.loc[data.meta.split == "test", "item_id"]))),
    }
    (cfg.paths.log_dir / f"{cfg.run_name}_leakage_audit.json").write_text(json.dumps(leak_report, indent=2, ensure_ascii=False))
    # Dedicated split audit (item-overlap + per-split unique item_id counts).
    write_split_audit(data.meta, cfg.paths.log_dir, cfg.run_name)
    plot_metrics(cfg, outputs)
    write_paper_results(cfg, outputs, leak_report)


def plot_metrics(cfg: ExperimentConfig, outputs: dict[str, pd.DataFrame]) -> None:
    metrics = outputs.get("metrics", pd.DataFrame())
    if not metrics.empty:
        test = metrics[metrics["split"] == "test"]
        plt.figure(figsize=(8, 4))
        plt.bar(test["model"], test["roc_auc"].fillna(0.0))
        plt.xticks(rotation=25, ha="right")
        plt.ylabel("ROC-AUC")
        plt.tight_layout()
        plt.savefig(cfg.paths.fig_dir / f"{cfg.run_name}_pair_auc.png", dpi=160)
        plt.close()
    retr = outputs.get("retrieval", pd.DataFrame())
    if not retr.empty:
        plt.figure(figsize=(6, 4))
        plt.bar(retr["pool_size"].astype(str), retr["top1"])
        plt.xlabel("Candidate pool")
        plt.ylabel("Top-1")
        plt.tight_layout()
        plt.savefig(cfg.paths.fig_dir / f"{cfg.run_name}_retrieval_top1.png", dpi=160)
        plt.close()
    interp = outputs.get("interpretability", pd.DataFrame())
    if not interp.empty:
        top = interp[interp["feature"].str.startswith("channel_")].nlargest(20, "importance")
        plt.figure(figsize=(8, 4))
        plt.bar(top["feature"], top["importance"])
        plt.xticks(rotation=70, ha="right")
        plt.ylabel("Mean attention")
        plt.tight_layout()
        plt.savefig(cfg.paths.fig_dir / f"{cfg.run_name}_channel_attention_top20.png", dpi=160)
        plt.close()


def write_paper_results(cfg: ExperimentConfig, outputs: dict[str, pd.DataFrame], leak_report: dict[str, object]) -> None:
    metrics = outputs.get("metrics", pd.DataFrame())
    retr = outputs.get("retrieval", pd.DataFrame())
    sig = outputs.get("significance", pd.DataFrame())
    lines = [
        "# PAPER_RESULTS",
        "",
        "This file is generated by the new CogAlign pipeline. It does not reuse old TNSA_Net result tables.",
        "",
        "## Leakage Audit",
        "",
        f"- Samples: {leak_report['n_samples']}",
        f"- Split counts: {leak_report['split_counts']}",
        f"- Item overlaps train/val/test: {leak_report['item_overlap_train_val']}, {leak_report['item_overlap_train_test']}, {leak_report['item_overlap_val_test']}",
        "",
        "## Main Pairwise Results",
        "",
    ]
    if not metrics.empty:
        lines.append(_frame_as_text_table(metrics))
    lines.extend(["", "## Retrieval Results", ""])
    if not retr.empty:
        lines.append(_frame_as_text_table(retr))
    lines.extend(["", "## Statistical Tests", ""])
    if not sig.empty:
        lines.append(_frame_as_text_table(sig))
    lines.extend(
        [
            "",
            "## Paper-ready Interpretation",
            "",
            "CogAlign evaluates whether natural-reading EEG and eye movements align with the actually read Chinese text under item-disjoint blocked splits. Positive evidence requires the fused neuro-cognitive branch to outperform EEG-only, Eye-only, constant chance, and length-gap controls while keeping all text-item identities disjoint across train, validation, and test.",
        ]
    )
    (cfg.paths.project_root / "PAPER_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def _frame_as_text_table(frame: pd.DataFrame) -> str:
    """Render a dependency-free table for generated markdown reports."""
    return "```text\n" + frame.to_string(index=False) + "\n```"
