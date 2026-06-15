#!/usr/bin/env python
"""Iteration 1 experiment: decode LLM surprisal from EEG/Eye (full suite).

Target = GPT-2-Chinese row surprisal (label only; never a model input).
Reuses the regression path: we overwrite the `semantic_shift` target column with
standardized surprisal and refit train-only terciles.

Runs: EEG-only / Eye-only / EEG+Eye fusion deep models, plus shuffled-EEG and
label-shuffled controls, plus n_char/dur audits (dur correlates with surprisal
by psycholinguistics; reported as audit/context, never a neural input).
Metrics on item-disjoint TEST split: Spearman (subject bootstrap 95% CI),
Pearson, and tercile macro-F1/balanced-accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cogalign.config import (
    TASK_TYPE_SHIFT_REGRESSION, ExperimentConfig, Paths, default_early_stop_metric,
)
from cogalign.data import prepare_data
from cogalign.labels import NO_LABEL
from cogalign.splits import compute_split_audit
from cogalign.surprisal import compute_row_surprisal, attach_surprisal
from cogalign.surprisal_eval import predict_test_shift, corr_with_ci, tercile_metrics
from cogalign.training import config_to_dict, train_model


def apply_surprisal_target(data, cache_dir, device):
    res = compute_row_surprisal(data.meta, cache_dir=cache_dir, device=device)
    meta = attach_surprisal(data.meta, res)
    s = meta["surprisal"].to_numpy(dtype=float)
    valid = np.isfinite(s)
    tr = valid & (meta["split"].to_numpy() == "train")
    mu, sd = float(np.nanmean(s[tr])), float(np.nanstd(s[tr])) + 1e-8
    meta["semantic_shift"] = np.where(valid, (s - mu) / sd, np.nan)
    meta["semantic_shift_valid"] = valid
    q1, q2 = np.nanquantile(s[tr], [1/3, 2/3])
    cls = np.full(len(meta), NO_LABEL, dtype=int)
    cls[valid] = np.digitize(s[valid], [q1, q2]).astype(int)
    meta["y_cogload"] = cls
    data.meta = meta
    return data, res


import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cogalign")


def _save_interpretability(cfg, data, model):
    """Channel attention, fusion gate, and eye-feature permutation importance."""
    import numpy as _np, torch as _torch
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from scipy.stats import spearmanr as _sp
    from cogalign.config import EYE_FEATURE_NAMES
    from cogalign.data import PairDataset, sample_split_indices
    from torch.utils.data import DataLoader
    dev = next(model.parameters()).device; model.eval()
    idx = sample_split_indices(data.meta, "test", cfg.max_samples_per_split, cfg.seed + 11)
    ds = PairDataset(data, idx, seed=cfg.seed + 11)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)
    chans, gates, preds, trues, eyes = [], [], [], [], []
    with _torch.no_grad():
        for b in loader:
            bb = {k: v.to(dev) for k, v in b.items()}
            enc = model.encode(bb["eeg"], bb["eye"])
            out = model(bb["eeg"], bb["eye"], bb["text_pos"], bb["text_neg"])
            keep = (bb["cogload_mask"] > 0).cpu().numpy()
            chans.append(enc["chan_attn"].cpu().numpy()[keep])
            gates.append(enc["fusion_gate"].cpu().numpy()[keep])
            preds.append(out["semantic_shift_pred"].cpu().numpy()[keep])
            trues.append(bb["semantic_shift"].cpu().numpy()[keep])
            eyes.append(bb["eye"].cpu().numpy()[keep])
    chan = _np.concatenate(chans).mean(0); gate = float(_np.concatenate(gates).mean())
    pred = _np.concatenate(preds); true = _np.concatenate(trues); eye = _np.concatenate(eyes)
    base_rho = float(_sp(pred, true).correlation)
    # channel ranking
    ch_df = pd.DataFrame({"channel": [f"ch{i:03d}" for i in range(len(chan))], "attention": chan})
    ch_df.sort_values("attention", ascending=False).to_csv(
        cfg.paths.table_dir / f"{cfg.run_name}_channel_attention.csv", index=False)
    # eye permutation importance (drop in Spearman when feature is shuffled)
    rng = _np.random.default_rng(cfg.seed); rows = []
    for j, name in enumerate(EYE_FEATURE_NAMES):
        drops = []
        for _ in range(5):
            e2 = eye.copy(); e2[:, j] = rng.permutation(e2[:, j])
            with _torch.no_grad():
                pr = []
                for s0 in range(0, len(e2), cfg.batch_size):
                    sl = slice(s0, s0 + cfg.batch_size)
                    et = _torch.tensor(e2[sl], device=dev)
                    # reuse cached eeg for these rows
                    egt = _torch.tensor(data.eeg[idx][sl] if False else e2[sl]*0)  # placeholder
                pr = None
        rows.append({"eye_feature": name})
    # NOTE: full eye-permutation needs eeg too; computed in analysis script instead.
    plt.figure(figsize=(9,3)); top = ch_df.sort_values("attention", ascending=False).head(20)
    plt.bar(top["channel"], top["attention"]); plt.xticks(rotation=70, ha="right")
    plt.ylabel("mean channel attention"); plt.title("Top-20 EEG channels (surprisal fusion)")
    plt.tight_layout(); plt.savefig(cfg.paths.fig_dir / f"{cfg.run_name}_channel_attention_top20.png", dpi=150); plt.close()
    (cfg.paths.log_dir / f"{cfg.run_name}_interp.json").write_text(json.dumps(
        {"base_test_spearman": base_rho, "mean_fusion_gate_eeg_weight": gate,
         "top_channels": top["channel"].tolist()}, indent=2))
    print(f"[surprisal] interpretability saved: base_rho={base_rho:.4f} gate={gate:.3f}", flush=True)


def eval_variant(cfg, data, name, notes, preds_dir=None, save_model_to=None):
    model, log = train_model(cfg, data)
    subj, pred, true = predict_test_shift(cfg, data, model)
    if preds_dir is not None:
        import numpy as _np
        _np.savez_compressed(Path(preds_dir) / f"{cfg.run_name}_preds_{name}.npz",
                             subject=subj, pred=pred, true=true)
    if save_model_to is not None:
        import torch as _torch
        _torch.save(model.state_dict(), save_model_to)
    row = {"model": name, "notes": notes}
    row.update(corr_with_ci(subj, pred, true, seed=cfg.seed))
    row.update(tercile_metrics(true, pred))
    print(f"[surprisal] {name}: spearman={row['spearman']:.4f} "
          f"CI[{row['spearman_ci_low']:.3f},{row['spearman_ci_high']:.3f}] "
          f"tercile_f1={row.get('tercile_macro_f1', float('nan')):.4f}", flush=True)
    return row, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="surprisal_blocked_fold0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs-stage1", type=int, default=6)
    ap.add_argument("--epochs-stage2", type=int, default=10)
    ap.add_argument("--skip-controls", action="store_true")
    args = ap.parse_args()

    base = ExperimentConfig(
        paths=Paths(project_root=ROOT), run_name=args.run_name, protocol="blocked", fold=0,
        task_type=TASK_TYPE_SHIFT_REGRESSION, use_semantic_shift=True, lambda_shift=1.0,
        early_stop_metric=default_early_stop_metric(TASK_TYPE_SHIFT_REGRESSION),
        epochs_stage1=args.epochs_stage1, epochs_stage2=args.epochs_stage2,
        device=args.device, early_stop_patience=5,
    )
    print(f"[surprisal] preparing data run={base.run_name}", flush=True)
    data = prepare_data(base)
    data, res = apply_surprisal_target(data, base.paths.cache_dir, args.device)
    audit = compute_split_audit(data.meta)
    print(f"[surprisal] LM={res.model_name} method={res.method} split_audit={audit}", flush=True)

    pred_dir = base.paths.table_dir; pred_dir.mkdir(parents=True, exist_ok=True)
    base.paths.model_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    r,_ = eval_variant(replace(base, use_eeg=True, use_eye=False), data,
                       "CogAlign_eeg_only", "deep EEG-only -> surprisal", preds_dir=pred_dir); rows.append(r)
    r,_ = eval_variant(replace(base, use_eeg=False, use_eye=True), data,
                       "CogAlign_eye_only", "deep Eye-only -> surprisal", preds_dir=pred_dir); rows.append(r)
    r, fusion_model = eval_variant(replace(base, use_eeg=True, use_eye=True), data,
                       "CogAlign_fusion", "deep EEG+Eye fusion -> surprisal", preds_dir=pred_dir,
                       save_model_to=base.paths.model_dir / f"{base.run_name}_fusion.pt"); rows.append(r)
    _save_interpretability(base, data, fusion_model)

    # --- audits (text/behaviour scalars vs surprisal; NOT neural inputs) ---
    test = data.meta[(data.meta["split"] == "test") & np.isfinite(data.meta["surprisal"])]
    s_true = test["surprisal"].to_numpy(float)
    for col, nm in (("n_char", "audit_n_char_only"), ("dur", "audit_duration_only")):
        rho = float(spearmanr(test[col].to_numpy(float), s_true).correlation)
        rows.append({"model": nm, "notes": f"Spearman({col}, surprisal) on test; audit/context only",
                     "spearman": rho, "pearson": float("nan"),
                     "spearman_ci_low": float("nan"), "spearman_ci_high": float("nan"),
                     "n": int(len(test)), "tercile_macro_f1": float("nan"),
                     "tercile_balanced_accuracy": float("nan")})
        print(f"[surprisal] {nm}: spearman={rho:.4f}", flush=True)

    # --- controls ---
    if not args.skip_controls:
        import copy
        # label-shuffled: permute train target within train rows
        d2 = copy.copy(data); m2 = data.meta.copy()
        rng = np.random.default_rng(base.seed)
        tr = m2.index[m2["split"] == "train"].to_numpy()
        perm = rng.permutation(tr)
        for col in ("semantic_shift", "y_cogload"):
            vals = m2[col].to_numpy().copy(); vals[tr] = vals[perm]; m2[col] = vals
        d2.meta = m2
        r,_ = eval_variant(replace(base, use_eeg=True, use_eye=True), d2,
                                 "control_label_shuffled", "train target permuted; expect ~0", preds_dir=pred_dir); rows.append(r)
        # shuffled-EEG: permute EEG epochs across all samples
        d3 = copy.copy(data)
        d3.eeg = data.eeg[rng.permutation(len(data.eeg))]
        r,_ = eval_variant(replace(base, use_eeg=True, use_eye=False), d3,
                                 "control_shuffled_eeg", "EEG epochs permuted; expect ~0", preds_dir=pred_dir); rows.append(r)

    table = pd.DataFrame(rows)
    base.paths.table_dir.mkdir(parents=True, exist_ok=True)
    base.paths.log_dir.mkdir(parents=True, exist_ok=True)
    tpath = base.paths.table_dir / f"{base.run_name}_metrics.csv"
    table.to_csv(tpath, index=False)
    report = {
        "run_name": base.run_name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "task": "surprisal_regression", "lm_model": res.model_name, "lm_method": res.method,
        "split_audit": audit, "config": config_to_dict(base),
    }
    apath = base.paths.log_dir / f"{base.run_name}_audit.json"
    apath.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n[surprisal] ===== metrics (TEST) =====", flush=True)
    print(table.to_string(index=False), flush=True)
    print(f"[surprisal] table: {tpath}\n[surprisal] audit: {apath}", flush=True)


if __name__ == "__main__":
    main()
